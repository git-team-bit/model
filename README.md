# WorldForge — Module 2: AI Generation Module (PyTorch)

Action-conditioned Diffusion Transformer (`ActionDiT`) + latent `TinyVAE` + autoregressive `WorldEngine` for WorldForge.

## Setup
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Verify Installation & Benchmark
```bash
python smoke_test.py
```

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

Run training:
```bash
python train.py                        # loads from dataset/ by default
python train.py --synthetic --epochs 5 # quick synthetic verification
```
Checkpoints are saved to `checkpoints/best.pt` and `checkpoints/latest.pt`.

## Integration Contract (Modules 1, 3 & 4)
```python
from inference import build_engine

# Load model once at FastAPI startup
base_engine = build_engine("checkpoints/best.pt")

# Create an isolated session per WebRTC client (shares VRAM weights)
session = base_engine.new_session()

# Module 1 upload (accepts np.ndarray, PIL.Image, or raw image bytes)
first_frame = session.reset(uploaded_image_bytes)   # -> uint8 np.ndarray (H, W, 3) RGB

# Module 3/4 action step (accepts action ID 0..5 or string name)
next_frame = session.step("MOVE_FORWARD")         # -> uint8 np.ndarray (H, W, 3) RGB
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
