import time
import numpy as np
import torch

try:                                   # works with `python -m worldforge_ai.smoke_test`
    from .config import Config, ACTIONS
    from .tokenizer import TinyVAE
    from .dit import ActionDiT, diffusion_forcing_loss
    from .engine import WorldEngine
except ImportError:                    # ...and with `python smoke_test.py`
    from config import Config, ACTIONS
    from tokenizer import TinyVAE
    from dit import ActionDiT, diffusion_forcing_loss
    from engine import WorldEngine

cfg = Config()
dev = "cuda" if torch.cuda.is_available() else "cpu"
vae, dit = TinyVAE(cfg).to(dev), ActionDiT(cfg).to(dev)
print("DiT params (M):", sum(p.numel() for p in dit.parameters()) / 1e6)

# 1) VAE shape check
x = torch.randn(2, 3, cfg.img_size, cfg.img_size, device=dev)
z1 = vae.encode(x)
assert z1.shape == (2, cfg.latent_ch, cfg.lat, cfg.lat), z1.shape
assert vae.decode(z1).shape == x.shape

# 2) DiT forward + loss + backward
z = torch.randn(2, 5, cfg.latent_ch, cfg.lat, cfg.lat, device=dev)
a = torch.randint(0, cfg.num_actions, (2, 5), device=dev)
t = torch.rand(2, 5, device=dev)
assert dit(z, t, a).shape == z.shape
loss = diffusion_forcing_loss(dit, z, a); loss.backward()
print("loss:", loss.item())

# 3) Can the DiT overfit one tiny batch? (catches sign/shape bugs in the loss)
opt = torch.optim.AdamW(dit.parameters(), 1e-3)
first = None
for i in range(60):
    opt.zero_grad(); l = diffusion_forcing_loss(dit, z, a); l.backward(); opt.step()
    first = first or l.item()
print(f"overfit check: {first:.3f} -> {l.item():.3f}")

# 4) Engine
eng = WorldEngine(vae, dit, cfg, dev)
f = eng.reset(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
print("reset frame:", f.shape)
for name in ["MOVE_FORWARD", "TURN_LEFT", "PICK_OBJECT"]:
    f = eng.step(ACTIONS.index(name)); print(name, f.shape, f.dtype)

# 5) Speed
for _ in range(3): eng.step(1)
if dev == "cuda": torch.cuda.synchronize()
t0 = time.time(); N = 20
for _ in range(N): eng.step(1)
if dev == "cuda": torch.cuda.synchronize()
ms = (time.time() - t0) / N * 1000
print(f"{ms:.1f} ms/frame -> {1000/ms:.1f} FPS on {dev}")