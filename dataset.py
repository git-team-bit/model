import argparse
import csv
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from .config import ACTIONS, resolve_action
    from .tokenizer import preprocess_frames
except ImportError:
    from config import ACTIONS, resolve_action
    from tokenizer import preprocess_frames

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def action_to_id(value) -> int:
    if isinstance(value, np.integer):
        value = int(value)
    return resolve_action(value)


def _align_sequence(ids: list[int], num_frames: int) -> torch.Tensor:
    if len(ids) == num_frames - 1:
        ids = [0] + ids
    elif len(ids) < num_frames:
        ids = ids + [0] * (num_frames - len(ids))
    elif len(ids) > num_frames:
        ids = ids[:num_frames]
    return torch.tensor(ids, dtype=torch.long)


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
                raw_actions = data["frames"]
            else:
                raise ValueError(f"Unsupported JSON format in {action_path}")
        elif isinstance(data, list):
            raw_actions = data
        else:
            raise ValueError(f"Unsupported JSON root type in {action_path}")

        # Support explicit frame-indexed dicts: [{"frame": 0, "action": "MOVE_FORWARD"}, ...]
        if raw_actions and isinstance(raw_actions[0], dict) and "frame" in raw_actions[0]:
            aligned = [0] * num_frames
            for item in raw_actions:
                frame_id = item.get("frame")
                if not isinstance(frame_id, int) or frame_id < 0:
                    raise ValueError(f"Invalid frame index in {action_path}: {frame_id}")
                if frame_id < num_frames:
                    aligned[frame_id] = action_to_id(item["action"])
            return torch.tensor(aligned, dtype=torch.long)

        raw_actions = [item["action"] if isinstance(item, dict) else item for item in raw_actions]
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

    return _align_sequence([action_to_id(a) for a in raw_actions], num_frames)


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
        return preprocess_frames(frames, img_size)

    try:
        from torchvision.io import read_video
    except ImportError as exc:
        raise ImportError(
            "Install `opencv-python-headless` or `torchvision` to extract frames from video files."
        ) from exc

    video, _, _ = read_video(str(video_path), pts_unit="sec")
    if video.numel() == 0:
        raise RuntimeError(f"No frames extracted from video: {video_path}")
    return preprocess_frames(video.permute(0, 3, 1, 2), img_size)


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
    return preprocess_frames(frames, img_size)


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


def _slice_episodes(
    episodes: list[tuple[torch.Tensor, torch.Tensor]],
    seq_len: int,
    stride: int = 1,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    clips = []
    for frames, actions in episodes:
        n = len(frames)
        if n < seq_len:
            pad_n = seq_len - n
            pad_frames = frames[:1].repeat(pad_n, 1, 1, 1)
            pad_actions = torch.zeros(pad_n, dtype=torch.long)
            clips.append((torch.cat([pad_frames, frames], dim=0), torch.cat([pad_actions, actions], dim=0)))
        else:
            for start in range(0, n - seq_len + 1, stride):
                clips.append((frames[start : start + seq_len], actions[start : start + seq_len]))
    return clips


class WarehouseVideoDataset(Dataset):
    """Single canonical dataset loader for warehouse videos or frame folders paired with actions."""

    def __init__(self, data_dir: str, img_size: int, seq_len: int, stride: int = 1):
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(
                f"Dataset directory '{root}' does not exist. "
                "Add warehouse videos/frames or pass `--synthetic` to test training."
            )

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
                "Expected e.g. `dataset/videos/<name>.mp4` + `dataset/actions/<name>.json` "
                "or frame folders + `actions.json`."
            )

        self.clips = _slice_episodes(episodes, seq_len, stride)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        return self.clips[idx]


class WorldForgeDataset(Dataset):
    """Backwards-compatible wrapper for explicit (video_dir, action_dir) pairs using the shared loader."""

    def __init__(
        self,
        video_dir: str,
        action_dir: str,
        image_size: int = 64,
        sequence_length: int = 5,
        stride: int = 1,
    ):
        v_dir, a_dir = Path(video_dir), Path(action_dir)
        if not v_dir.is_dir():
            raise FileNotFoundError(f"Video directory not found: {v_dir}")
        if not a_dir.is_dir():
            raise FileNotFoundError(f"Action directory not found: {a_dir}")

        episodes: list[tuple[torch.Tensor, torch.Tensor]] = []
        for entry in sorted(v_dir.iterdir()):
            if not entry.is_file() or entry.suffix.lower() not in VIDEO_EXTS:
                continue
            act_file = next(
                (a_dir / f"{entry.stem}{ext}" for ext in (".json", ".csv", ".npy") if (a_dir / f"{entry.stem}{ext}").exists()),
                None,
            )
            if act_file is None:
                continue
            frames = extract_frames_from_video(entry, image_size)
            actions = load_actions(act_file, len(frames))
            episodes.append((frames, actions))

        if not episodes:
            raise RuntimeError(f"No valid video-action pairs found in {v_dir} and {a_dir}.")

        self.clips = _slice_episodes(episodes, sequence_length, stride)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        frames, actions = self.clips[idx]
        return {"frames": frames, "actions": actions}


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
        img[: size // 2] = [0.22, 0.24, 0.28]
        img[size // 2 :] = [0.35, 0.32, 0.28]
        rack_w = max(2, int(size * 0.14))
        img[:, :rack_w] = [0.18, 0.30, 0.48]
        img[:, -rack_w:] = [0.18, 0.30, 0.48]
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


def export_synthetic_episodes(out_dir: str = "dataset", num_episodes: int = 8, img_size: int = 64, seq_len: int = 8):
    """Write sample synthetic episodes as videos/*.mp4 + actions/*.json for pipeline testing."""
    import cv2

    root = Path(out_dir)
    v_dir, a_dir = root / "videos", root / "actions"
    v_dir.mkdir(parents=True, exist_ok=True)
    a_dir.mkdir(parents=True, exist_ok=True)

    ds = SyntheticWarehouseDataset(num_episodes, img_size, seq_len)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for idx, (frames, acts) in enumerate(ds):
        v_path = v_dir / f"warehouse_{idx:03d}.mp4"
        a_path = a_dir / f"warehouse_{idx:03d}.json"
        writer = cv2.VideoWriter(str(v_path), fourcc, 8.0, (img_size, img_size))
        for f in frames:
            rgb = ((f.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        writer.release()
        records = [{"frame": i, "action": ACTIONS[int(a)]} for i, a in enumerate(acts)]
        a_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Exported {num_episodes} episodes to {v_dir} and {a_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Validate or export WorldForge warehouse datasets")
    p.add_argument("--data-dir", type=str, default="dataset")
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=8)
    p.add_argument("--export-synthetic", type=int, default=0, help="Export N synthetic mp4+json episodes")
    args = p.parse_args()

    if args.export_synthetic > 0:
        export_synthetic_episodes(args.data_dir, args.export_synthetic, args.img_size, args.seq_len)

    ds = WarehouseVideoDataset(args.data_dir, args.img_size, args.seq_len)
    counts = {name: 0 for name in ACTIONS}
    for _, acts in ds:
        for a in acts.tolist():
            counts[ACTIONS[a]] += 1
    print(f"Validated {len(ds)} clips in '{args.data_dir}' | frame shape={tuple(ds[0][0].shape)} | actions={counts}")
