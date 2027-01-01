import argparse
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from .config import ACTIONS, Config
    from .dataset import SyntheticWarehouseDataset, WarehouseVideoDataset
    from .dit import ActionDiT, diffusion_forcing_loss, rollout_consistency_loss
    from .tokenizer import TinyVAE
except ImportError:
    from config import ACTIONS, Config
    from dataset import SyntheticWarehouseDataset, WarehouseVideoDataset
    from dit import ActionDiT, diffusion_forcing_loss, rollout_consistency_loss
    from tokenizer import TinyVAE


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def frames_to_latents(vae: TinyVAE, frames: torch.Tensor) -> torch.Tensor:
    """Convert (B, T, 3, H, W) frames into latent tensors (B, T, C, H_lat, W_lat)."""
    b, t, c, h, w = frames.shape
    latents = vae.encode(frames.view(b * t, c, h, w))
    _, lc, lh, lw = latents.shape
    return latents.view(b, t, lc, lh, lw)


def save_checkpoint(
    path: Path,
    vae: TinyVAE,
    dit: ActionDiT,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    epoch: int,
    loss: float,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "loss": loss,
            "config": asdict(cfg),
            "vae": vae.state_dict(),
            "dit": dit.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        path,
    )


def train_vae(vae: TinyVAE, loader: DataLoader, cfg: Config, device: str):
    vae.train()
    opt = torch.optim.AdamW(vae.parameters(), lr=cfg.learning_rate)
    for epoch in range(1, cfg.vae_epochs + 1):
        total = 0.0
        for frames, _ in loader:
            b, t, c, h, w = frames.shape
            x = frames.to(device).view(b * t, c, h, w)
            recon = vae.decode(vae.encode(x))
            loss = F.mse_loss(recon, x) + 0.1 * F.l1_loss(recon, x)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), cfg.grad_clip)
            opt.step()
            total += loss.item()
        print(f"[VAE] Epoch {epoch:03d}/{cfg.vae_epochs:03d} | recon_loss: {total / len(loader):.4f}")


def train_dit(
    vae: TinyVAE,
    dit: ActionDiT,
    loader: DataLoader,
    cfg: Config,
    device: str,
    start_epoch: int = 1,
    optimizer: torch.optim.Optimizer | None = None,
):
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    dit.train()
    if optimizer is None:
        optimizer = torch.optim.AdamW(dit.parameters(), lr=cfg.learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
    use_amp = cfg.use_amp and str(device).startswith("cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (use_amp and amp_dtype == torch.float16) else None

    ckpt_dir = Path(cfg.checkpoint_dir)
    best_loss = float("inf")

    for epoch in range(start_epoch, cfg.epochs + 1):
        total = 0.0
        for frames, actions in loader:
            frames = frames.to(device, non_blocking=True)
            actions = actions.to(device, non_blocking=True)

            latents = frames_to_latents(vae, frames)

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with amp_ctx:
                loss = diffusion_forcing_loss(dit, latents, actions)
                if getattr(cfg, "rollout_weight", 0.0) > 0:
                    loss = loss + cfg.rollout_weight * rollout_consistency_loss(
                        dit,
                        latents,
                        actions,
                        ctx_frames=cfg.ctx_frames,
                        steps=min(2, cfg.steps),
                        ctx_noise=cfg.ctx_noise,
                    )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(dit.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dit.parameters(), cfg.grad_clip)
                optimizer.step()

            total += loss.item()

        scheduler.step()
        avg_loss = total / len(loader)
        print(f"[DiT] Epoch {epoch:03d}/{cfg.epochs:03d} | loss: {avg_loss:.4f} | lr: {scheduler.get_last_lr()[0]:.2e}")

        save_checkpoint(ckpt_dir / "latest.pt", vae, dit, optimizer, cfg, epoch, avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            save_checkpoint(ckpt_dir / "best.pt", vae, dit, optimizer, cfg, epoch, avg_loss)
        if cfg.save_every > 0 and epoch % cfg.save_every == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", vae, dit, optimizer, cfg, epoch, avg_loss)


def parse_args():
    p = argparse.ArgumentParser(description="Train WorldForge Action-Conditioned DiT")
    p.add_argument("--data-dir", type=str, default=Config.data_dir)
    p.add_argument("--checkpoint-dir", type=str, default=Config.checkpoint_dir)
    p.add_argument("--img-size", type=int, default=Config.img_size)
    p.add_argument("--seq-len", type=int, default=Config.seq_len)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--vae-epochs", type=int, default=Config.vae_epochs)
    p.add_argument("--lr", type=float, default=Config.learning_rate)
    p.add_argument("--freeze-vae", action="store_true", help="Skip TinyVAE warmup (use if VAE is pretrained)")
    p.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    p.add_argument("--synthetic", action="store_true", help="Train on synthetic warehouse trajectories")
    p.add_argument("--num-episodes", type=int, default=64, help="Synthetic episode count when --synthetic is set")
    return p.parse_args()


def main():
    args = parse_args()
    ckpt = None
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        cfg = Config.from_dict(ckpt.get("config"))
        cfg.epochs = args.epochs
        cfg.batch_size = args.batch_size
        cfg.learning_rate = args.lr
        cfg.data_dir = args.data_dir
        cfg.checkpoint_dir = args.checkpoint_dir
        cfg.vae_epochs = 0 if args.freeze_vae else args.vae_epochs
    else:
        cfg = Config(
            img_size=args.img_size,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            vae_epochs=0 if args.freeze_vae else args.vae_epochs,
            learning_rate=args.lr,
            data_dir=args.data_dir,
            checkpoint_dir=args.checkpoint_dir,
        )
    set_seed(cfg.seed)
    print(f"Training on {device} | img_size={cfg.img_size} | seq_len={cfg.seq_len} | actions={ACTIONS}")

    if args.synthetic:
        dataset = SyntheticWarehouseDataset(args.num_episodes, cfg.img_size, cfg.seq_len)
    else:
        dataset = WarehouseVideoDataset(cfg.data_dir, cfg.img_size, cfg.seq_len)

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=device == "cuda",
    )
    print(f"Loaded {len(dataset)} training clips")

    vae = TinyVAE(cfg).to(device)
    dit = ActionDiT(cfg).to(device)
    opt = torch.optim.AdamW(dit.parameters(), lr=cfg.learning_rate, weight_decay=1e-2)
    start_epoch = 1

    if ckpt is not None:
        vae.load_state_dict(ckpt["vae"])
        dit.load_state_dict(ckpt["dit"])
        opt.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")
    elif cfg.vae_epochs > 0:
        train_vae(vae, loader, cfg, device)

    train_dit(vae, dit, loader, cfg, device, start_epoch=start_epoch, optimizer=opt)
    print(f"Training complete. Checkpoints saved in '{cfg.checkpoint_dir}'.")


if __name__ == "__main__":
    main()
