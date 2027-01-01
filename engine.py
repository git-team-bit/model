import asyncio
from collections import deque
from contextlib import nullcontext
import io
import threading
import time
import numpy as np
import torch
import torch.nn.functional as F

try:
    from .config import Config, resolve_action_input
    from .dit import ActionDiT
    from .tokenizer import TinyVAE, preprocess_frames
except ImportError:
    from config import Config, resolve_action_input
    from dit import ActionDiT
    from tokenizer import TinyVAE, preprocess_frames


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


def _encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    """Encode a uint8 RGB (H, W, 3) frame into JPEG bytes."""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
    except ImportError:
        import cv2

        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG")
        return enc.tobytes()


class WorldEngine:
    """Gym + real-time streaming engine: reset(image), step(action), stream(), astream()."""

    def __init__(self, vae, dit, cfg, device="cpu", _compiled: bool = False):
        self.vae, self.dit, self.cfg, self.dev = vae.eval(), dit.eval(), cfg, device
        if not _compiled and getattr(cfg, "use_compile", False) and hasattr(torch, "compile"):
            self.dit = torch.compile(self.dit, mode="reduce-overhead")
            self._compiled = True
        else:
            self._compiled = _compiled
        self.lat = deque(maxlen=cfg.ctx_frames)
        self.act = deque(maxlen=cfg.ctx_frames)
        self.act_vec = deque(maxlen=cfg.ctx_frames)
        self._vec_dim = getattr(cfg, "action_vec_dim", 3)
        self._zero_vec = [0.0] * self._vec_dim
        self._lock = threading.Lock()
        self._action_lock = threading.Lock()
        self._action_queue: deque[tuple[int, list[float]]] = deque(maxlen=getattr(cfg, "max_action_queue", 2))
        self._held_action: tuple[int, list[float]] = (0, list(self._zero_vec))
        self._stop_event = threading.Event()
        self._last_frame: np.ndarray | None = None
        self._anchor_z: torch.Tensor | None = None
        self._ref_std: float | None = None

    def new_session(self) -> "WorldEngine":
        """Create an isolated per-user session sharing loaded VAE/DiT weights in memory."""
        return WorldEngine(self.vae, self.dit, self.cfg, self.dev, _compiled=self._compiled)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str, device: str | None = None):
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=dev, weights_only=True)
        cfg = Config.from_dict(ckpt.get("config"))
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
        disp = getattr(self.cfg, "display_size", self.cfg.img_size) or self.cfg.img_size
        if disp > 0 and img.shape[-1] != disp:
            img = F.interpolate(img, size=(disp, disp), mode="bilinear", align_corners=False, antialias=True)
        return ((img + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1)[0].cpu().numpy()

    def _clear_action_queue(self):
        with self._action_lock:
            self._action_queue.clear()

    def push_action(self, action):
        """Queue a discrete or continuous joystick action (bounded to latest actions)."""
        parsed = resolve_action_input(action, self._vec_dim)
        with self._action_lock:
            self._action_queue.append(parsed)

    def set_action(self, action):
        """Set the held discrete or continuous joystick action for the active stream."""
        self._held_action = resolve_action_input(action, self._vec_dim)

    def stop_stream(self):
        """Signal an active or pending stream(), astream(), or stream_jpeg() to stop cleanly."""
        self._stop_event.set()

    def _next_stream_action(self, idle_action, action_source) -> tuple[int, list[float]]:
        if action_source is not None:
            raw = action_source() if callable(action_source) else next(action_source)
            return resolve_action_input(raw, self._vec_dim)
        with self._action_lock:
            if self._action_queue:
                return self._action_queue.popleft()
        held_id, held_vec = self._held_action
        if held_id != 0 or any(abs(v) > 1e-4 for v in held_vec):
            return held_id, held_vec
        return resolve_action_input(idle_action, self._vec_dim)

    @staticmethod
    def _is_idle(action_id: int, action_vec: list[float]) -> bool:
        return action_id == 0 and all(abs(v) <= 1e-4 for v in action_vec)

    def _stabilize_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Prevent latent drift/explosion during long autoregressive rollouts."""
        clamp_val = getattr(self.cfg, "latent_clamp", 6.0)
        z = z.clamp(-clamp_val, clamp_val)
        if self._ref_std is not None and self._ref_std > 1e-4:
            cur_std = z.float().std().item()
            max_std = 2.5 * self._ref_std
            if cur_std > max_std and cur_std > 1e-4:
                z = z * (max_std / cur_std)
        return z

    @torch.inference_mode()
    def get_last_frame(self) -> np.ndarray:
        with self._lock:
            assert len(self.lat) > 0, "Call reset(image) before get_last_frame()"
            if self._last_frame is None:
                self._last_frame = self._to_img(self.lat[-1])
            return self._last_frame.copy()

    @torch.inference_mode()
    def reset(self, image) -> np.ndarray:
        arr = _to_rgb_array(image)
        x = preprocess_frames(arr, self.cfg.img_size).to(self.dev)
        with self._lock:
            with self._amp_ctx():
                z = self.vae.encode(x).unsqueeze(1)
            self.lat.clear()
            self.act.clear()
            self.act_vec.clear()
            self._clear_action_queue()
            self._held_action = (0, list(self._zero_vec))
            self._stop_event.clear()
            self._anchor_z = z
            self._ref_std = max(float(z.float().std().item()), 1e-4)
            for _ in range(self.cfg.ctx_frames):
                self.lat.append(z)
                self.act.append(0)
                self.act_vec.append(list(self._zero_vec))
            self._last_frame = self._to_img(z)
            return self._last_frame.copy()

    @torch.inference_mode()
    def step(self, action=0) -> np.ndarray:
        action_id, action_vec = resolve_action_input(action, self._vec_dim)
        with self._lock:
            assert len(self.lat) > 0, "Call reset(image) before step(action)"
            cfg = self.cfg
            use_anchor = getattr(cfg, "anchor_ctx", True) and self._anchor_z is not None and cfg.ctx_frames >= 2
            if use_anchor:
                recent_lat = list(self.lat)[-(cfg.ctx_frames - 1) :]
                recent_act = list(self.act)[-(cfg.ctx_frames - 1) :]
                recent_vec = list(self.act_vec)[-(cfg.ctx_frames - 1) :]
                dyn_ctx = torch.cat(recent_lat, 1)
                dyn_ctx = (1 - cfg.ctx_noise) * dyn_ctx + cfg.ctx_noise * torch.randn_like(dyn_ctx)
                ctx = torch.cat([self._anchor_z, dyn_ctx], 1)
                acts = torch.tensor([[0] + recent_act + [action_id]], device=self.dev)
                vecs = torch.tensor([[self._zero_vec] + recent_vec + [action_vec]], device=self.dev, dtype=torch.float32)
            else:
                ctx = torch.cat(list(self.lat), 1)
                ctx = (1 - cfg.ctx_noise) * ctx + cfg.ctx_noise * torch.randn_like(ctx)
                acts = torch.tensor([list(self.act) + [action_id]], device=self.dev)
                vecs = torch.tensor([list(self.act_vec) + [action_vec]], device=self.dev, dtype=torch.float32)

            k = ctx.shape[1]
            z = torch.randn_like(ctx[:, :1])
            ts = torch.linspace(1, 0, cfg.steps + 1).tolist()
            with self._amp_ctx():
                for i in range(cfg.steps):
                    t, tn = ts[i], ts[i + 1]
                    tv = torch.full((1, k + 1), cfg.ctx_noise, device=self.dev)
                    if use_anchor:
                        tv[:, 0] = 0.0
                    tv[:, -1] = t
                    v = self.dit(torch.cat([ctx, z], 1), tv, acts, a_vec=vecs)[:, -1:]
                    z = z + (tn - t) * v
            z = self._stabilize_latent(z)
            self.lat.append(z)
            self.act.append(action_id)
            self.act_vec.append(action_vec)
            self._last_frame = self._to_img(z)
            return self._last_frame.copy()

    def stream(
        self,
        init_image=None,
        fps: float = 15.0,
        idle_action="NOOP",
        action_source=None,
        max_frames: int | None = None,
        skip_noop: bool = True,
    ):
        """Yield live RGB uint8 (H, W, 3) frames continuously at up to `fps`."""
        if self._stop_event.is_set():
            return

        interval = 1.0 / fps if fps > 0 else 0.0
        count = 0

        if init_image is not None:
            yield self.reset(init_image)
            count += 1
        elif len(self.lat) > 0:
            yield self.get_last_frame()
            count += 1
        else:
            raise RuntimeError("Pass `init_image` to stream() or call reset(image) first.")

        while not self._stop_event.is_set() and (max_frames is None or count < max_frames):
            t0 = time.perf_counter()
            try:
                action_id, action_vec = self._next_stream_action(idle_action, action_source)
            except StopIteration:
                break
            if skip_noop and self._is_idle(action_id, action_vec):
                yield self.get_last_frame()
            else:
                yield self.step(action_vec)
            count += 1
            sleep_s = interval - (time.perf_counter() - t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    def stream_jpeg(
        self,
        init_image=None,
        fps: float = 15.0,
        quality: int = 80,
        idle_action="NOOP",
        action_source=None,
        max_frames: int | None = None,
        skip_noop: bool = True,
    ):
        """Yield live JPEG-encoded frame bytes (for MJPEG / WebSocket streaming)."""
        for frame in self.stream(
            init_image=init_image,
            fps=fps,
            idle_action=idle_action,
            action_source=action_source,
            max_frames=max_frames,
            skip_noop=skip_noop,
        ):
            yield _encode_jpeg(frame, quality=quality)

    async def astream(
        self,
        init_image=None,
        fps: float = 15.0,
        idle_action="NOOP",
        action_source=None,
        max_frames: int | None = None,
        skip_noop: bool = True,
    ):
        """Async generator yielding live RGB uint8 (H, W, 3) frames without blocking event loops."""
        if self._stop_event.is_set():
            return

        interval = 1.0 / fps if fps > 0 else 0.0
        count = 0

        if init_image is not None:
            yield await asyncio.to_thread(self.reset, init_image)
            count += 1
        elif len(self.lat) > 0:
            yield await asyncio.to_thread(self.get_last_frame)
            count += 1
        else:
            raise RuntimeError("Pass `init_image` to astream() or call reset(image) first.")

        while not self._stop_event.is_set() and (max_frames is None or count < max_frames):
            t0 = time.perf_counter()
            try:
                action_id, action_vec = self._next_stream_action(idle_action, action_source)
            except StopIteration:
                break
            if skip_noop and self._is_idle(action_id, action_vec):
                yield await asyncio.to_thread(self.get_last_frame)
            else:
                yield await asyncio.to_thread(self.step, action_vec)
            count += 1
            sleep_s = interval - (time.perf_counter() - t0)
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)
