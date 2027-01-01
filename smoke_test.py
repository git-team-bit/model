import time
import numpy as np
import torch

try:                                   # works with `python -m worldforge_ai.smoke_test`
    from .config import Config, ACTIONS
    from .tokenizer import TinyVAE
    from .dit import ActionDiT, diffusion_forcing_loss
    from .engine import WorldEngine
    from .evaluate import check_action_sensitivity, evaluate_long_run_consistency
    from .distill import consistency_distillation_loss
except ImportError:                    # ...and with `python smoke_test.py`
    from config import Config, ACTIONS
    from tokenizer import TinyVAE
    from dit import ActionDiT, diffusion_forcing_loss
    from engine import WorldEngine
    from evaluate import check_action_sensitivity, evaluate_long_run_consistency
    from distill import consistency_distillation_loss

cfg = Config()
dev = "cuda" if torch.cuda.is_available() else "cpu"
vae, dit = TinyVAE(cfg).to(dev), ActionDiT(cfg).to(dev)
print("DiT params (M):", sum(p.numel() for p in dit.parameters()) / 1e6)

x = torch.randn(2, 3, cfg.img_size, cfg.img_size, device=dev)
z1 = vae.encode(x)
assert z1.shape == (2, cfg.latent_ch, cfg.lat, cfg.lat), z1.shape
assert vae.decode(z1).shape == x.shape

z = torch.randn(2, 5, cfg.latent_ch, cfg.lat, cfg.lat, device=dev)
a = torch.randint(0, cfg.num_actions, (2, 5), device=dev)
t = torch.rand(2, 5, device=dev)
assert dit(z, t, a).shape == z.shape
loss = diffusion_forcing_loss(dit, z, a); loss.backward()
print("loss:", loss.item())

opt = torch.optim.AdamW(dit.parameters(), 1e-3)
first = None
for i in range(60):
    opt.zero_grad(); l = diffusion_forcing_loss(dit, z, a); l.backward(); opt.step()
    first = first or l.item()
print(f"overfit check: {first:.3f} -> {l.item():.3f}")

eng = WorldEngine(vae, dit, cfg, dev)
f = eng.reset(np.random.randint(0, 255, (180, 320, 3), dtype=np.uint8))  # 16:9 aspect-ratio test
assert Config.from_dict({"img_size": cfg.img_size, "legacy_unused_key": 99}).img_size == cfg.img_size
print("reset frame:", f.shape)
for name in ["MOVE_FORWARD", "TURN_LEFT", "PICK_OBJECT"]:
    f = eng.step(ACTIONS.index(name)); print(name, f.shape, f.dtype)
s2 = eng.new_session()
s2.reset(f)
assert s2.step("MOVE_FORWARD").shape == (cfg.display_size, cfg.display_size, 3)
assert s2.step([0.6, -0.4, 0.0]).shape == f.shape
assert s2.step({"vx": 0.5, "yaw": 0.2, "pick": 0}).shape == f.shape
s2.push_action("TURN_LEFT")
streamed = list(s2.stream(fps=60, max_frames=3))
assert len(streamed) == 3 and streamed[0].shape == f.shape
s2.stop_stream()
assert list(s2.stream(fps=60, max_frames=3)) == []
s2.reset(f)
for act in ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]:
    s2.push_action(act)
assert len(s2._action_queue) == 2

# Action-response, consistency distillation & long-run (> max_frames) checks
cd_loss = consistency_distillation_loss(dit, dit, dit, z, a, cfg, teacher_steps=8, substeps=1)
assert torch.isfinite(cd_loss)
diffs = check_action_sensitivity(s2, f, strict=True)
consistency = evaluate_long_run_consistency(s2, f, steps=cfg.max_frames + 8)
print("distill loss ok:", round(cd_loss.item(), 4))
print("action sensitivity ok:", {k: round(v, 4) for k, v in diffs.items()})
print("long-run consistency ok:", consistency)

for _ in range(3): eng.step(1)
if dev == "cuda": torch.cuda.synchronize()
t0 = time.time(); N = 20
for _ in range(N): eng.step(1)
if dev == "cuda": torch.cuda.synchronize()
ms = (time.time() - t0) / N * 1000
print(f"{ms:.1f} ms/frame -> {1000/ms:.1f} FPS on {dev}")

def benchmark_device(target_dev, warmup=3, runs=20):
    b_vae = TinyVAE(cfg).to(target_dev)
    b_dit = ActionDiT(cfg).to(target_dev)
    b_eng = WorldEngine(b_vae, b_dit, cfg, target_dev)
    init_img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)

    if target_dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t_reset = time.perf_counter()
    b_eng.reset(init_img)
    if target_dev == "cuda":
        torch.cuda.synchronize()
    reset_ms = (time.perf_counter() - t_reset) * 1000

    for i in range(warmup):
        b_eng.step(i % cfg.num_actions)

    latencies = []
    for i in range(runs):
        if target_dev == "cuda":
            torch.cuda.synchronize()
        t_start = time.perf_counter()
        b_eng.step(i % cfg.num_actions)
        if target_dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t_start) * 1000)

    arr = np.array(latencies)
    mean_ms, p50_ms, p95_ms = arr.mean(), np.percentile(arr, 50), np.percentile(arr, 95)
    vram_info = f" | peak VRAM: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB" if target_dev == "cuda" else ""
    label = f"cuda ({torch.cuda.get_device_name(0)})" if target_dev == "cuda" else "cpu"
    print(f"[Benchmark {label}] reset: {reset_ms:.1f} ms | step mean: {mean_ms:.1f} ms (p50: {p50_ms:.1f}, p95: {p95_ms:.1f}) -> {1000/mean_ms:.1f} FPS{vram_info}")

print("\n--- 6) GPU/CPU Inference Benchmark ---")
benchmark_device("cpu")
if torch.cuda.is_available():
    benchmark_device("cuda")
else:
    print("[Benchmark cuda] skipped (CUDA not available)")