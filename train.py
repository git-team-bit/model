import argparse
from contextlib import nullcontext
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from .config import ACTIONS, Config
    from .dit import ActionDiT, diffusion_forcing_loss
    from .tokenizer import TinyVAE
except ImportError:
    from config import ACTIONS, Config
    from dit import ActionDiT, diffusion_forcing_loss
    from tokenizer import TinyVAE

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
ACTION_TO_ID = {name.upper(): idx for idx, name in enumerate(ACTIONS)}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def action_to_id(value) -> int:
    if isinstance(value, (int, np.integer)):
        idx = int(value)
        if 0 <= idx < len(ACTIONS):
            return idx
        raise ValueError(f"Action id {idx} out of range [0, {len(ACTIONS) - 1}]")
    text = str(value).strip()
    if text.isdigit():
        return action_to_id(int(text))
    key = text.upper()
    if key in ACTION_TO_ID:
        return ACTION_TO_ID[key]
    raise ValueError(f"Unknown action '{value}'. Expected one of {ACTIONS}")


def load_actions(action_path: Path, num_frames: int) -> torch.Tensor:
    """Load action annotations and align so actions[i] produced frames[i]."""
    suffix = action_path.suffix.lower()
    raw_actions = []
    if suffix == ".json":
        data = json.loads(action_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            if "actions" in data:
                raw_actions = data["actions"]
            elif "frames" in data:
                raw_actions = [item["action"] if isinstance(item, dict) else item for item in data["frames"]]
            else:
                raise ValueError(f"Unsupported JSON format in {action_path}")
        elif isinstance(data, list):
            raw_actions = [item["action"] if isinstance(item, dict) else item for item in data]
        else:
            raise ValueError(f"Unsupported JSON root type in {action_path}")
    elif suffix == ".csv":
        with action_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames and "action" in reader.fieldnames:
                raw_actions = [row["action"] for row in reader]
            else:
                f.seek(0)
                raw_actions = [row[0] for row in csv.reader(f) if row]
    elif suffix == ".npy":
        raw_actions = np.load(action_path).tolist()
    else:
        raise ValueError(f"Unsupported action file format: {action_path}")

    ids = [action_to_id(a) for a in raw_actions]
    if len(ids) == num_frames - 1:
        ids = [0] + ids
    elif len(ids) < num_frames:
        ids = ids + [0] * (num_frames - len(ids))
    elif len(ids) > num_frames:
        ids = ids[:num_frames]
    return torch.tensor(ids, dtype=torch.long)


def _preprocess_frames(frames_rgb: list[np.ndarray], img_size: int) -> torch.Tensor:
    arr = np.stack([np.ascontiguousarray(f[..., :3]) for f in frames_rgb], axis=0)
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if x.shape[-2:] != (img_size, img_size):
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return x


def extract_frames_from_video(video_path: Path, img_size: int) -> torch.Tensor:
    """Extract all RGB frames from a video file as (N, 3, img_size, img_size) in [-1, 1]."""
    try:
        import cv2
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        frames = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            raise RuntimeError(f"No frames extracted from video: {video_path}")
        return _preprocess_frames(frames, img_size)

    try:
        from torchvision.io import read_video
    except ImportError as exc:
        raise ImportError(
            "Install `opencv-python` or `torchvision` to extract frames from video files."
        ) from exc

    video, _, _ = read_video(str(video_path), pts_unit="sec")
    if video.numel() == 0:
        raise RuntimeError(f"No frames extracted from video: {video_path}")
    x = video.permute(0, 3, 1, 2).float() / 127.5 - 1.0
    if x.shape[-2:] != (img_size, img_size):
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return x


def extract_frames_from_dir(frame_dir: Path, img_size: int) -> torch.Tensor:
    """Load sorted image frames from a directory as (N, 3, img_size, img_size) in [-1, 1]."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Install `pillow` to load image frame directories.") from exc

    image_paths = sorted(p for p in frame_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        raise RuntimeError(f"No image frames found in {frame_dir}")
    frames = [np.array(Image.open(p).convert("RGB")) for p in image_paths]
    return _preprocess_frames(frames, img_size)


def _find_action_file(episode_path: Path) -> Path | None:
    if episode_path.is_file():
        actions_sibling = episode_path.parent.parent / "actions"
        candidates = [
            episode_path.with_suffix(".json"),
            episode_path.with_suffix(".csv"),
            episode_path.with_suffix(".npy"),
            actions_sibling / f"{episode_path.stem}.json",
            actions_sibling / f"{episode_path.stem}.csv",
            actions_sibling / f"{episode_path.stem}.npy",
            episode_path.parent / "actions.json",
            episode_path.parent / "actions.csv",
            episode_path.parent / "actions.npy",
        ]
    else:
        candidates = [
            episode_path / "actions.json",
            episode_path / "actions.csv",
            episode_path / "actions.npy",
        ]
    for path in candidates:
        if path.exists():
            return path
    return None


class WarehouseVideoDataset(Dataset):
    """Loads warehouse video files or frame folders paired with per-frame action labels."""

    def __init__(self, data_dir: str, img_size: int, seq_len: int, stride: int = 1):
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(
                f"Dataset directory '{root}' does not exist. "
                "Add warehouse videos/frames or pass `--synthetic` to test training."
            )

        self.clips: list[tuple[torch.Tensor, torch.Tensor]] = []
        episodes: list[tuple[torch.Tensor, torch.Tensor]] = []

        for entry in sorted(root.rglob("*")):
            if entry.is_file() and entry.suffix.lower() in VIDEO_EXTS:
                act_file = _find_action_file(entry)
                if act_file is None:
                    continue
                frames = extract_frames_from_video(entry, img_size)
                actions = load_actions(act_file, len(frames))
                episodes.append((frames, actions))
            elif entry.is_dir():
                has_images = any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in entry.iterdir())
                if not has_images:
                    continue
                act_file = _find_action_file(entry)
                if act_file is None:
                    continue
                frames = extract_frames_from_dir(entry, img_size)
                actions = load_actions(act_file, len(frames))
                episodes.append((frames, actions))

        if not episodes:
            raise RuntimeError(
                f"No valid (video/frames + actions) episodes found under '{root}'. "
                "Expected `.mp4` + `<name>.json/.csv` or frame folders + `actions.json/.csv`."
            )

        for frames, actions in episodes:
            n = len(frames)
            if n < seq_len:
                pad_n = seq_len - n
                pad_frames = frames[:1].repeat(pad_n, 1, 1, 1)
                pad_actions = torch.zeros(pad_n, dtype=torch.long)
                frames = torch.cat([pad_frames, frames], dim=0)
                actions = torch.cat([pad_actions, actions], dim=0)
                self.clips.append((frames, actions))
            else:
                for start in range(0, n - seq_len + 1, stride):
                    self.clips.append((frames[start : start + seq_len], actions[start : start + seq_len]))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        return self.clips[idx]


class SyntheticWarehouseDataset(Dataset):
    """Procedural warehouse-aisle trajectories for end-to-end training verification."""

    def __init__(self, num_episodes: int, img_size: int, seq_len: int):
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        for ep in range(num_episodes):
            x_pos, box_scale, picked = 0.0, 0.25, False
            frames, acts = [], []
            for t in range(seq_len):
                act = 0 if t == 0 else random.randint(0, len(ACTIONS) - 1)
                name = ACTIONS[act]
                if name == "MOVE_FORWARD":
                    box_scale = min(0.65, box_scale + 0.06)
                elif name == "MOVE_BACKWARD":
                    box_scale = max(0.12, box_scale - 0.06)
                elif name == "TURN_LEFT":
                    x_pos = max(-0.6, x_pos - 0.15)
                elif name == "TURN_RIGHT":
                    x_pos = min(0.6, x_pos + 0.15)
                elif name == "PICK_OBJECT":
                    picked = True
                frames.append(self._render_aisle(img_size, x_pos, box_scale, picked, ep))
                acts.append(act)
            self.samples.append((torch.stack(frames, dim=0), torch.tensor(acts, dtype=torch.long)))

    @staticmethod
    def _render_aisle(size: int, x_pos: float, box_scale: float, picked: bool, seed_idx: int) -> torch.Tensor:
        img = np.zeros((size, size, 3), dtype=np.float32)
        # Floor and ceiling shading
        img[: size // 2] = [0.22, 0.24, 0.28]
        img[size // 2 :] = [0.35, 0.32, 0.28]
        # Side warehouse racks
        rack_w = max(2, int(size * 0.14))
        img[:, :rack_w] = [0.18, 0.30, 0.48]
        img[:, -rack_w:] = [0.18, 0.30, 0.48]
        # Target pallet/object in aisle
        if not picked:
            half = max(2, int(size * box_scale * 0.5))
            cx = int(size * (0.5 + x_pos * 0.35))
            cy = int(size * 0.62)
            y0, y1 = max(0, cy - half), min(size, cy + half)
            x0, x1 = max(0, cx - half), min(size, cx + half)
            color = [0.85, 0.52, 0.15] if seed_idx % 2 == 0 else [0.25, 0.72, 0.38]
            img[y0:y1, x0:x1] = color
        return torch.from_numpy(img).permute(2, 0, 1) * 2.0 - 1.0

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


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
    device = "cuda" if torch.cuda.is_available() else "cpu"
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

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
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
