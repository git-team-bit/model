from collections import deque
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn.functional as F

try:
    from .config import Config
    from .dit import ActionDiT
    from .tokenizer import TinyVAE
except ImportError:
    from config import Config
    from dit import ActionDiT
    from tokenizer import TinyVAE


class WorldEngine:
    """Gym-style: reset(image) -> frame, step(action_id) -> frame. Frames are uint8 (H,W,3)."""

    def __init__(self, vae, dit, cfg, device="cpu"):
        self.vae, self.dit, self.cfg, self.dev = vae.eval(), dit.eval(), cfg, device
        if getattr(cfg, "use_compile", False) and hasattr(torch, "compile"):
            self.dit = torch.compile(self.dit, mode="reduce-overhead")
        self.lat = deque(maxlen=cfg.ctx_frames)
        self.act = deque(maxlen=cfg.ctx_frames)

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
    def reset(self, image: np.ndarray):
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        elif image.shape[2] > 3:
            image = image[..., :3]
        image = np.ascontiguousarray(image)

        x = torch.from_numpy(image).permute(2, 0, 1)[None].float().to(self.dev) / 127.5 - 1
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
    def step(self, action: int):
        assert len(self.lat) > 0, "Call reset(image) before step(action)"
        cfg = self.cfg
        k = len(self.lat)
        ctx = torch.cat(list(self.lat), 1)
        ctx = (1 - cfg.ctx_noise) * ctx + cfg.ctx_noise * torch.randn_like(ctx)
        z = torch.randn_like(ctx[:, :1])
        acts = torch.tensor([list(self.act) + [action]], device=self.dev)
        ts = torch.linspace(1, 0, cfg.steps + 1).tolist()
        with self._amp_ctx():
            for i in range(cfg.steps):
                t, tn = ts[i], ts[i + 1]
                tv = torch.full((1, k + 1), cfg.ctx_noise, device=self.dev)
                tv[:, -1] = t
                v = self.dit(torch.cat([ctx, z], 1), tv, acts)[:, -1:]
                z = z + (tn - t) * v
        self.lat.append(z)
        self.act.append(action)
        return self._to_img(z)