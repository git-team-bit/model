import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from .config import ACTIONS, Config
    from .dataset import SyntheticWarehouseDataset, WarehouseVideoDataset
    from .dit import ActionDiT, diffusion_forcing_loss
    from .engine import WorldEngine
    from .inference import build_engine
    from .tokenizer import TinyVAE
except ImportError:
    from config import ACTIONS, Config
    from dataset import SyntheticWarehouseDataset, WarehouseVideoDataset
    from dit import ActionDiT, diffusion_forcing_loss
    from engine import WorldEngine
    from inference import build_engine
    from tokenizer import TinyVAE


@torch.inference_mode()
def check_action_sensitivity(
    engine: WorldEngine,
    init_image: np.ndarray,
    strict: bool = True,
) -> dict[str, float]:
    """Verify different actions produce distinct DiT/frame responses from the same initial state."""
    engine.reset(init_image)
    cfg = engine.cfg
    k = len(engine.lat)
    ctx = torch.cat(list(engine.lat), 1)
    z_noise = torch.randn_like(ctx[:, :1])
    t = torch.full((1, k + 1), cfg.ctx_noise, device=engine.dev)
    t[:, -1] = 0.75

    velocities = {}
    for idx, name in enumerate(ACTIONS):
        acts = torch.tensor([list(engine.act) + [idx]], device=engine.dev)
        v = engine.dit(torch.cat([ctx, z_noise], 1), t, acts)[:, -1:]
        velocities[name] = v

    base_v = velocities["NOOP"]
    diffs = {
        name: float((v - base_v).abs().mean().item())
        for name, v in velocities.items()
        if name != "NOOP"
    }

    # Also verify decoded RGB frames differ between MOVE_FORWARD and TURN_LEFT from identical init
    torch.manual_seed(42)
    engine.reset(init_image)
    f_fwd = engine.step("MOVE_FORWARD").astype(np.float32)
    torch.manual_seed(42)
    engine.reset(init_image)
    f_left = engine.step("TURN_LEFT").astype(np.float32)
    diffs["rgb_fwd_vs_turn_left"] = float(np.abs(f_fwd - f_left).mean())

    if strict:
        assert all(d > 0.0 for d in diffs.values()), f"Zero action sensitivity detected: {diffs}"
    return diffs


@torch.inference_mode()
def evaluate_action_contrast(
    vae: TinyVAE,
    dit: ActionDiT,
    loader: DataLoader,
    device: str,
) -> dict[str, float]:
    """Compare true-action loss vs wrong-action loss to measure real action conditioning."""
    vae.eval()
    dit.eval()
    true_losses, wrong_losses = [], []

    for frames, actions in loader:
        frames = frames.to(device)
        actions = actions.to(device)
        b, t, c, h, w = frames.shape
        z = vae.encode(frames.view(b * t, c, h, w))
        _, lc, lh, lw = z.shape
        z = z.view(b, t, lc, lh, lw)

        wrong_actions = (actions + 1) % len(ACTIONS)
        torch.manual_seed(0)
        l_true = diffusion_forcing_loss(dit, z, actions).item()
        torch.manual_seed(0)
        l_wrong = diffusion_forcing_loss(dit, z, wrong_actions).item()
        true_losses.append(l_true)
        wrong_losses.append(l_wrong)

    mean_true = float(np.mean(true_losses))
    mean_wrong = float(np.mean(wrong_losses))
    return {
        "true_action_loss": mean_true,
        "wrong_action_loss": mean_wrong,
        "action_gain": mean_wrong - mean_true,
    }


@torch.inference_mode()
def evaluate_long_run_consistency(
    engine: WorldEngine,
    init_image: np.ndarray,
    steps: int = 48,
) -> dict[str, float]:
    """Run a rollout longer than max_frames and verify latent stability and NOOP consistency."""
    first = engine.reset(init_image)
    ref_std = engine._ref_std or 1.0
    prev = first.astype(np.float32)

    frame_deltas = []
    latent_stds = []
    action_cycle = ["MOVE_FORWARD", "TURN_LEFT", "MOVE_FORWARD", "TURN_RIGHT", "PICK_OBJECT"]

    for i in range(steps):
        act = action_cycle[i % len(action_cycle)]
        cur = engine.step(act)
        assert np.isfinite(cur).all(), f"Non-finite frame at rollout step {i}"
        cur_f = cur.astype(np.float32)
        frame_deltas.append(float(np.abs(cur_f - prev).mean()))
        latent_stds.append(float(engine.lat[-1].float().std().item()))
        prev = cur_f

    # Verify idle NOOP frames in stream() preserve scene identically
    idle_frames = list(engine.stream(fps=120, max_frames=4, skip_noop=True))
    idle_drift = float(np.abs(idle_frames[-1].astype(np.float32) - idle_frames[0].astype(np.float32)).max())
    assert idle_drift == 0.0, f"Expected zero drift on idle NOOP stream, got {idle_drift}"

    max_std_ratio = max(latent_stds) / max(ref_std, 1e-4)
    assert max_std_ratio <= 3.0, f"Latent std drifted excessively: ratio={max_std_ratio:.2f}"

    return {
        "rollout_steps": steps,
        "mean_frame_delta_l1": float(np.mean(frame_deltas)),
        "max_latent_std_ratio": float(max_std_ratio),
        "idle_noop_max_drift": idle_drift,
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate WorldForge action response and long-run consistency")
    p.add_argument("--checkpoint", type=str, default="", help="Path to trained checkpoint (.pt)")
    p.add_argument("--data-dir", type=str, default=Config.data_dir)
    p.add_argument("--synthetic", action="store_true", help="Evaluate using synthetic warehouse trajectories")
    p.add_argument("--steps", type=int, default=48, help="Rollout steps for long-run consistency test")
    args = p.parse_args()

    eng = build_engine(args.checkpoint or None)
    cfg = eng.cfg
    init_img = np.random.randint(0, 255, (180, 320, 3), dtype=np.uint8)

    diffs = check_action_sensitivity(eng, init_img, strict=bool(args.checkpoint))
    print("Action sensitivity (mean |dv| vs NOOP):", {k: round(v, 5) for k, v in diffs.items()})
    if not args.checkpoint and all(v == 0.0 for v in diffs.values()):
        print("Note: Untrained AdaLN-Zero weights output zero action diff until trained (pass --checkpoint).")

    consistency = evaluate_long_run_consistency(eng, init_img, steps=args.steps)
    print("Long-run consistency:", consistency)

    if args.synthetic:
        ds = SyntheticWarehouseDataset(16, cfg.img_size, cfg.seq_len)
    else:
        ds = WarehouseVideoDataset(args.data_dir, cfg.img_size, cfg.seq_len)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False)
    contrast = evaluate_action_contrast(eng.vae, eng.dit, loader, eng.dev)
    print("Action-conditioning contrast:", {k: round(v, 5) for k, v in contrast.items()})


if __name__ == "__main__":
    main()
