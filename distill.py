import argparse
from contextlib import nullcontext
import copy
from dataclasses import asdict
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from .config import Config
    from .dataset import SyntheticWarehouseDataset, WarehouseVideoDataset
    from .dit import ActionDiT, _actions_to_vec
    from .tokenizer import TinyVAE
    from .train import frames_to_latents, set_seed
except ImportError:
    from config import Config
    from dataset import SyntheticWarehouseDataset, WarehouseVideoDataset
    from dit import ActionDiT, _actions_to_vec
    from tokenizer import TinyVAE
    from train import frames_to_latents, set_seed

def _predict_x0(
    model: ActionDiT,
    ctx: torch.Tensor,
    z_t: torch.Tensor,
    t_val: torch.Tensor,
    acts: torch.Tensor,
    acts_vec: torch.Tensor,
    ctx_noise: float,
    anchor_ctx: bool,
):
    """Evaluate DiT velocity and map (z_t, t) -> predicted clean latent x0 = z_t - t * v."""
    b, k = ctx.shape[:2]
    tv = torch.full((b, k + 1), ctx_noise, device=z_t.device, dtype=z_t.dtype)
    if anchor_ctx and k >= 2:
        tv[:, 0] = 0.0
    tv[:, -1] = t_val
    v = model(torch.cat([ctx, z_t], dim=1), tv, acts, a_vec=acts_vec)[:, -1:]
    t_broad = t_val.view(b, 1, 1, 1, 1)
    return z_t - t_broad * v

def consistency_distillation_loss(
    student: ActionDiT,
    ema_student: ActionDiT,
    teacher: ActionDiT,
    latents: torch.Tensor,
    actions: torch.Tensor,
    cfg: Config,
    teacher_steps: int = 50,
    substeps: int = 2,
) -> torch.Tensor:
    """
    Consistency Distillation for Action-Conditioned Flow Matching.
    Compresses a multi-step teacher ODE trajectory (e.g., 50 steps) into a 2-4 step student.
    """
    b, t_len = latents.shape[:2]
    assert t_len >= 2, "Need at least 2 frames for consistency distillation"

    k = min(cfg.ctx_frames, t_len - 1)
    start = 0 if t_len == k + 1 else int(torch.randint(0, t_len - k, (1,)).item())
    ctx_clean = latents[:, start : start + k]
    target_z0 = latents[:, start + k : start + k + 1]
    acts = actions[:, start : start + k + 1]

    anchor_ctx = getattr(cfg, "anchor_ctx", True) and k >= 2
    if anchor_ctx:
        dyn = ctx_clean[:, 1:]
        dyn = (1.0 - cfg.ctx_noise) * dyn + cfg.ctx_noise * torch.randn_like(dyn)
        ctx = torch.cat([ctx_clean[:, :1], dyn], dim=1)
        acts = torch.cat([torch.zeros_like(acts[:, :1]), acts[:, 1:]], dim=1)
    else:
        ctx = (1.0 - cfg.ctx_noise) * ctx_clean + cfg.ctx_noise * torch.randn_like(ctx_clean)

    acts_vec = _actions_to_vec(acts, getattr(cfg, "action_vec_dim", 3)).to(latents.dtype)

    # Sample discrete step index n in [1, teacher_steps] -> t_n in (0, 1], t_prev = t_{n-1}
    step_idx = torch.randint(1, teacher_steps + 1, (b,), device=latents.device)
    t_n = step_idx.float() / teacher_steps
    t_prev = (step_idx - 1).float() / teacher_steps

    eps = torch.randn_like(target_z0)
    z_tn = (1.0 - t_n.view(b, 1, 1, 1, 1)) * target_z0 + t_n.view(b, 1, 1, 1, 1) * eps

    # Integrate frozen teacher from t_n -> t_prev using `substeps` Euler steps
    with torch.no_grad():
        z_teacher = z_tn
        dt = (t_prev - t_n) / substeps
        for s in range(substeps):
            t_cur = t_n + s * dt
            tv = torch.full((b, k + 1), cfg.ctx_noise, device=latents.device, dtype=latents.dtype)
            if anchor_ctx:
                tv[:, 0] = 0.0
            tv[:, -1] = t_cur
            v_t = teacher(torch.cat([ctx, z_teacher], dim=1), tv, acts, a_vec=acts_vec)[:, -1:]
            z_teacher = z_teacher + dt.view(b, 1, 1, 1, 1) * v_t

        mask_zero = (step_idx == 1).view(b, 1, 1, 1, 1)
        x0_ema = _predict_x0(ema_student, ctx, z_teacher, t_prev, acts, acts_vec, cfg.ctx_noise, anchor_ctx)
        x0_target = torch.where(mask_zero, z_teacher, x0_ema)

    x0_student = _predict_x0(student, ctx, z_tn, t_n, acts, acts_vec, cfg.ctx_noise, anchor_ctx)
    return F.mse_loss(x0_student, x0_target)

@torch.no_grad()
def _update_ema(ema_model: ActionDiT, model: ActionDiT, decay: float = 0.99):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.detach(), 1.0 - decay)

def distill(
    teacher_ckpt: str | None,
    data_dir: str,
    out_dir: str,
    teacher_steps: int = 50,
    student_steps: int = 4,
    epochs: int = 10,
    batch_size: int = 4,
    lr: float = 1e-4,
    ema_decay: float = 0.99,
    synthetic: bool = False,
    num_episodes: int = 64,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if teacher_ckpt:
        ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=True)
        cfg = Config.from_dict(ckpt.get("config"))
        vae = TinyVAE(cfg).to(device)
        teacher = ActionDiT(cfg).to(device)
        vae.load_state_dict(ckpt["vae"])
        teacher.load_state_dict(ckpt["dit"])
    else:
        cfg = Config(data_dir=data_dir, batch_size=batch_size)
        vae = TinyVAE(cfg).to(device)
        teacher = ActionDiT(cfg).to(device)
        print("Warning: no --teacher checkpoint provided; distilling from untrained teacher.")

    cfg.steps = student_steps
    cfg.data_dir = data_dir
    cfg.batch_size = batch_size

    vae.eval()
    teacher.eval()
    for p in (*vae.parameters(), *teacher.parameters()):
        p.requires_grad_(False)

    student = copy.deepcopy(teacher).train()
    # The teacher is frozen above; deepcopy preserves requires_grad=False.
    # Re-enable gradients on the student so consistency loss can train it.
    for p in student.parameters():
        p.requires_grad_(True)
    ema_student = copy.deepcopy(student).eval()
    for p in ema_student.parameters():
        p.requires_grad_(False)

    if synthetic:
        dataset = SyntheticWarehouseDataset(num_episodes, cfg.img_size, cfg.seq_len)
    else:
        dataset = WarehouseVideoDataset(cfg.data_dir, cfg.img_size, cfg.seq_len)

    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, pin_memory=device == "cuda")
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-2)
    use_amp = cfg.use_amp and str(device).startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (use_amp and amp_dtype == torch.float16) else None

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        total = 0.0
        for frames, actions in loader:
            frames = frames.to(device, non_blocking=True)
            actions = actions.to(device, non_blocking=True)
            latents = frames_to_latents(vae, frames)

            opt.zero_grad(set_to_none=True)
            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with amp_ctx:
                loss = consistency_distillation_loss(
                    student, ema_student, teacher, latents, actions, cfg, teacher_steps=teacher_steps
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), cfg.grad_clip)
                opt.step()

            _update_ema(ema_student, student, decay=ema_decay)
            total += loss.item()

        avg_loss = total / len(loader)
        print(f"[Distill] Epoch {epoch:03d}/{epochs:03d} | cd_loss: {avg_loss:.5f} | steps: {teacher_steps}->{student_steps}")

        payload = {
            "epoch": epoch,
            "loss": avg_loss,
            "teacher_steps": teacher_steps,
            "config": asdict(cfg),
            "vae": vae.state_dict(),
            "dit": ema_student.state_dict(),
            "optimizer": opt.state_dict(),
        }
        torch.save(payload, out_path / "distilled_latest.pt")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(payload, out_path / "distilled_best.pt")

    print(f"Distillation complete. Saved to '{out_path / 'distilled_best.pt'}'.")

def parse_args():
    p = argparse.ArgumentParser(description="Consistency Distillation (50-step -> 2-4 step WorldForge DiT)")
    p.add_argument("--teacher", type=str, default="", help="Path to trained teacher checkpoint (e.g. checkpoints/best.pt)")
    p.add_argument("--data-dir", type=str, default=Config.data_dir)
    p.add_argument("--out-dir", type=str, default=Config.checkpoint_dir)
    p.add_argument("--teacher-steps", type=int, default=50)
    p.add_argument("--student-steps", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--synthetic", action="store_true", help="Run distillation on synthetic warehouse trajectories")
    p.add_argument("--num-episodes", type=int, default=64)
    return p.parse_args()

def main():
    set_seed(Config.seed)
    args = parse_args()
    distill(
        teacher_ckpt=args.teacher or None,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        teacher_steps=args.teacher_steps,
        student_steps=args.student_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        synthetic=args.synthetic,
        num_episodes=args.num_episodes,
    )

if __name__ == "__main__":
    main()
