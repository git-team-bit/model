import time
import numpy as np
import torch
from .config import Config, ACTIONS
from .tokenizer import TinyVAE
from .dit import ActionDiT, diffusion_forcing_loss
from .engine import WorldEngine

cfg = Config()
dev = "cuda" if torch.cuda.is_available() else "cpu"
vae, dit = TinyVAE(cfg).to(dev), ActionDiT(cfg).to(dev)
print("DiT params (M):", sum(p.numel() for p in dit.parameters()) / 1e6)

z = torch.randn(2, 5, cfg.latent_ch, cfg.lat, cfg.lat, device=dev)
a = torch.randint(0, cfg.num_actions, (2, 5), device=dev)
loss = diffusion_forcing_loss(dit, z, a); loss.backward()
print("loss:", loss.item())

eng = WorldEngine(vae, dit, cfg, dev)
f = eng.reset(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
print("reset frame:", f.shape)
for name in ["MOVE_FORWARD", "TURN_LEFT", "PICK_OBJECT"]:
    f = eng.step(ACTIONS.index(name)); print(name, f.shape, f.dtype)

for _ in range(3): eng.step(1)
t0 = time.time(); N = 20
for _ in range(N): eng.step(1)
if dev == "cuda": torch.cuda.synchronize()
ms = (time.time() - t0) / N * 1000
print(f"{ms:.1f} ms/frame -> {1000/ms:.1f} FPS")