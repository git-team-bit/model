from collections import deque
from contextlib import nullcontext
import io
import numpy as np
import torch
import torch.nn.functional as F

try:
    from .config import Config, resolve_action
    from .dit import ActionDiT
    from .tokenizer import TinyVAE
except ImportError:
    from config import Config, resolve_action
    from dit import ActionDiT
    from tokenizer import TinyVAE


def _to_rgb_array(image) -> np.ndarray:
    """Normalize np.ndarray, PIL.Image, or raw image bytes into contiguous uint8 RGB (H, W, 3)."""
    if isinstance(image, (bytes, bytearray, memoryview)):
        from PIL import Image

        with Image.open(io.BytesIO(bytes(image))) as pil_img:
            arr = np.array(pil_img.convert("RGB"))
    elif not isinstance(image, np.ndarray):
        arr = np.array(image.convert("RGB")) if hasattr(image, "convert") else np.asarray(image)
    else:
        arr = image

    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image with 3 channels, got shape {arr.shape}")

    return np.ascontiguousarray(arr)


class WorldEngine:
    """Gym-style: reset(image) -> frame, step(action) -> frame. Frames are uint8 (H,W,3)."""

    def __init__(self, vae, dit, cfg, device="cpu", _compiled: bool = False):
        self.vae, self.dit, self.cfg, self.dev = vae.eval(), dit.eval(), cfg, device
        if not _compiled and getattr(cfg, "use_compile", False) and hasattr(torch, "compile"):
            self.dit = torch.compile(self.dit, mode="reduce-overhead")
            self._compiled = True
        else:
            self._compiled = _compiled
        self.lat = deque(maxlen=cfg.ctx_frames)
        self.act = deque(maxlen=cfg.ctx_frames)

    def new_session(self) -> "WorldEngine":
        """Create an isolated per-user session sharing loaded VAE/DiT weights in memory."""
        return WorldEngine(self.vae, self.dit, self.cfg, self.dev, _compiled=self._compiled)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str | None = None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
        cfg = Config(**ckpt["config"])
        vae = TinyVAE(cfg).to(dev)
        dit = ActionDiT(cfg).to(dev)
        vae.load_state_dict(ckpt["vae"])
        dit.load_state_dict(ckpt["dit"])
        return cls(vae, dit, cfg, dev)

    def _amp_ctx(self):
        if getattr(self.cfg, "use_amp", False) and str(self.dev).startswith("cuda"):
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _to_img(self, z):
        img = self.vae.decode(z[:, 0].float())
        return ((img + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1)[0].cpu().numpy()

    @torch.inference_mode()
    def get_last_frame(self) -> np.ndarray:
        assert len(self.lat) > 0, "Call reset(image) before get_last_frame()"
        return self._to_img(self.lat[-1])

    @torch.inference_mode()
    def reset(self, image) -> np.ndarray:
        arr = _to_rgb_array(image)
        x = torch.from_numpy(arr).permute(2, 0, 1)[None].float().to(self.dev) / 127.5 - 1
        x = F.interpolate(x, size=(self.cfg.img_size,) * 2, mode="bilinear", align_corners=False)
        with self._amp_ctx():
            z = self.vae.encode(x).unsqueeze(1)
        self.lat.clear()
        self.act.clear()
        for _ in range(self.cfg.ctx_frames):
            self.lat.append(z)
            self.act.append(0)
        return self._to_img(z)

    @torch.inference_mode()
    def step(self, action: int | str) -> np.ndarray:
        assert len(self.lat) > 0, "Call reset(image) before step(action)"
        action_id = resolve_action(action)
        cfg = self.cfg
        k = len(self.lat)
        ctx = torch.cat(list(self.lat), 1)
        ctx = (1 - cfg.ctx_noise) * ctx + cfg.ctx_noise * torch.randn_like(ctx)
        z = torch.randn_like(ctx[:, :1])
        acts = torch.tensor([list(self.act) + [action_id]], device=self.dev)
        ts = torch.linspace(1, 0, cfg.steps + 1).tolist()
        with self._amp_ctx():
            for i in range(cfg.steps):
                t, tn = ts[i], ts[i + 1]
                tv = torch.full((1, k + 1), cfg.ctx_noise, device=self.dev)
                tv[:, -1] = t
                v = self.dit(torch.cat([ctx, z], 1), tv, acts)[:, -1:]
                z = z + (tn - t) * v
        self.lat.append(z)
        self.act.append(action_id)
        return self._to_img(z)
