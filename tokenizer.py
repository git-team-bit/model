import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resize_letterbox_tensor(x: torch.Tensor, img_size: int) -> torch.Tensor:
    """Resize (N, 3, H, W) tensor in [-1, 1] preserving aspect ratio with antialiasing and -1 padding."""
    _, _, h, w = x.shape
    if (h, w) == (img_size, img_size):
        return x

    scale = img_size / max(h, w)
    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))
    if (new_h, new_w) != (h, w):
        x = F.interpolate(
            x,
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    pad_h = img_size - new_h
    pad_w = img_size - new_w
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        x = F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), value=-1.0)
    return x


def preprocess_frames(frames, img_size: int) -> torch.Tensor:
    """
    Shared training/inference preprocessing:
    converts RGB images or tensors to (N, 3, img_size, img_size) float32 in [-1, 1],
    preserving aspect ratio with antialiased bilinear resizing and symmetric black padding.
    """
    if isinstance(frames, torch.Tensor):
        x = frames
        if x.ndim == 3:
            x = x.unsqueeze(0)
        if x.dtype == torch.uint8:
            x = x.float() / 127.5 - 1.0
        else:
            x = x.float()
        return _resize_letterbox_tensor(x, img_size)

    if isinstance(frames, np.ndarray):
        frame_list = [frames] if frames.ndim == 3 else list(frames)
    else:
        frame_list = list(frames)

    if not frame_list:
        raise ValueError("Expected at least one frame to preprocess")

    shapes = {f.shape[:2] for f in frame_list}
    if len(shapes) == 1:
        arr = np.stack([np.ascontiguousarray(f[..., :3]) for f in frame_list], axis=0)
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        return _resize_letterbox_tensor(x, img_size)

    processed = []
    for f in frame_list:
        arr = np.ascontiguousarray(f[..., :3])
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        processed.append(_resize_letterbox_tensor(t, img_size))
    return torch.cat(processed, dim=0)


class TinyVAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.vae_down == 8, "TinyVAE is hard-wired for 8x downsampling"
        c = cfg.latent_ch
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, c, 3, 1, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(c, 64, 3, 1, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
        )

    def encode(self, x):
        return self.enc(x)

    def decode(self, z):
        return self.dec(z).clamp(-1, 1)
