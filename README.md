# WorldForge — Module 2: AI Generation Module (PyTorch)

Action-conditioned Diffusion Transformer (`ActionDiT`) + latent `TinyVAE` + real-time streaming `WorldEngine` for WorldForge.

## Requirements
- **Python 3.10+**
- Optional CUDA GPU (runs on CPU as well; `use_compile=False` by default for cross-platform compatibility)

## Setup

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Verify Installation, Action Response & Benchmark
```bash
python smoke_test.py
python evaluate.py --synthetic            # action sensitivity & long-run rollout check
python evaluate.py --checkpoint checkpoints/best.pt
```

See [docs/PRETRAINED_MODELS_RESEARCH.md](docs/PRETRAINED_MODELS_RESEARCH.md) for our pretrained video-generation model comparison (Wan2.1, LTX-Video, CogVideoX, NVIDIA Cosmos, DIAMOND/Oasis) and warehouse dataset sourcing guide.

## Dataset Layout & Training
Place paired videos and JSON annotations in `dataset/`:
```text
dataset/
├── videos/
│   └── episode_01.mp4
└── actions/
    └── episode_01.json
```
Supported JSON formats (actions aligned per frame):
- `[{"frame": 0, "action": "NOOP"}, {"frame": 1, "action": "MOVE_FORWARD"}, ...]`
- `["NOOP", "MOVE_FORWARD", "TURN_LEFT", ...]`
- `{"actions": ["NOOP", "MOVE_FORWARD", ...]}`

Frames from training and inference share the same aspect-ratio-preserving letterbox preprocessing with antialiased bilinear resizing.

Run training & consistency distillation:
```bash
python dataset.py --data-dir dataset                 # validate videos + actions alignment
python train.py --epochs 20                          # train teacher on dataset/ (saves checkpoints/best.pt)
python distill.py --teacher checkpoints/best.pt --teacher-steps 50 --student-steps 4
python evaluate.py --checkpoint checkpoints/distilled_best.pt
```
For quick verification without real warehouse footage yet:
```bash
python train.py --synthetic --epochs 10
python distill.py --teacher checkpoints/best.pt --synthetic --epochs 5
```
Checkpoints are saved to `checkpoints/best.pt`, `checkpoints/latest.pt`, and `checkpoints/distilled_best.pt`.

## Architecture Notes
- **Tokenizer (`TinyVAE` 2D vs. 3D Causal VAE):** For the interactive MVP, `TinyVAE` runs as a fast per-frame 2D spatial autoencoder (`8×` downsampling) so `WorldEngine` can stream **one frame immediately per user action** without waiting to buffer a multi-frame temporal VAE chunk. For higher visual fidelity in production, swap `TinyVAE` for a pretrained 3D causal video VAE (e.g., `Wan-VAE` or `CogVideoX` 3D VAE — see [docs/PRETRAINED_MODELS_RESEARCH.md](docs/PRETRAINED_MODELS_RESEARCH.md)).
- **Resolution (`img_size` vs. `display_size`):** Internal diffusion defaults to `img_size=64` for fast CPU/low-VRAM prototyping while `WorldEngine` outputs antialiased `display_size=256` RGB frames (`256×256`) for the React UI. On GPU, train with `--img-size 128` or `--img-size 256` for sharper native detail.
- **Discrete + Continuous Joystick Actions:** `ActionDiT` and `WorldEngine` accept both discrete actions (`"MOVE_FORWARD"` / `0..5`) and continuous joystick vectors (`[vx, yaw, pick]` or `{"vx": 0.6, "yaw": -0.4, "pick": 0}`).

## Integration Contract (Modules 1, 3 & 4)

### 1. Real-Time Frame Stream (Recommended for FastAPI / WebRTC)
`WorldEngine` supports thread-safe continuous streaming via `stream()` (sync RGB generator), `astream()` (async RGB generator for FastAPI / `aiortc` WebRTC), and `stream_jpeg()` (JPEG bytes for MJPEG / WebSockets).

```python
from inference import build_engine

# Load model once at FastAPI startup
base_engine = build_engine("checkpoints/best.pt")

# Create an isolated session per client (shares VRAM weights)
session = base_engine.new_session()

# Async real-time stream (starts from uploaded warehouse image)
async for frame in session.astream(init_image=uploaded_image_bytes, fps=15):
    # Push `frame` (uint8 RGB) into WebRTC VideoTrack:
    # av.VideoFrame.from_ndarray(frame, format="rgb24")
    ...

# While streaming, Module 3 / 4 sends live user controls:
session.set_action("MOVE_FORWARD")             # held key
session.set_action([0.6, -0.4, 0.0])           # or continuous joystick [vx, yaw, pick]
session.push_action("PICK_OBJECT")             # one-shot action queued cleanly (bounded)
session.set_action("NOOP")                     # key released (idle repeats last frame)
session.stop_stream()                          # stop on client disconnect
```

### 2. Single-Step Mode (`reset` + `step`)
```python
first_frame = session.reset(uploaded_image_bytes)   # -> uint8 np.ndarray (256, 256, 3) RGB
next_frame = session.step("MOVE_FORWARD")         # accepts str, int (0..5), or [vx, yaw, pick]
next_frame = session.step([0.6, -0.4, 0.0])         # continuous joystick vector
```

### Supported Actions (`config.ACTIONS`)
| ID | Action |
| :---: | :--- |
| `0` | `NOOP` |
| `1` | `MOVE_FORWARD` |
| `2` | `MOVE_BACKWARD` |
| `3` | `TURN_LEFT` |
| `4` | `TURN_RIGHT` |
| `5` | `PICK_OBJECT` |
