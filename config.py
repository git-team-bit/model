from dataclasses import dataclass, fields

ACTIONS = ["NOOP", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]
ACTION_TO_ID = {name: idx for idx, name in enumerate(ACTIONS)}

# Canonical [vx, yaw, pick] vectors for discrete actions
DISCRETE_TO_VEC = {
    0: [0.0, 0.0, 0.0],   # NOOP
    1: [1.0, 0.0, 0.0],   # MOVE_FORWARD
    2: [-1.0, 0.0, 0.0],  # MOVE_BACKWARD
    3: [0.0, -1.0, 0.0],  # TURN_LEFT
    4: [0.0, 1.0, 0.0],   # TURN_RIGHT
    5: [0.0, 0.0, 1.0],   # PICK_OBJECT
}


def resolve_action(action: int | str) -> int:
    """Convert an action name (str) or ID (int) into a validated action index."""
    if isinstance(action, bool):
        raise ValueError(f"Invalid boolean action: {action}")
    if isinstance(action, int):
        if 0 <= action < len(ACTIONS):
            return action
        raise ValueError(f"Action id {action} out of range [0, {len(ACTIONS) - 1}]")
    text = str(action).strip()
    if text.isdigit():
        return resolve_action(int(text))
    key = text.upper()
    if key in ACTION_TO_ID:
        return ACTION_TO_ID[key]
    raise ValueError(f"Unknown action '{action}'. Expected one of {ACTIONS}")


def resolve_action_input(action, vec_dim: int = 3) -> tuple[int, list[float]]:
    """
    Normalize either a discrete action (int | str) or a continuous joystick vector
    ([vx, yaw, pick] or {"vx": ..., "yaw": ..., "pick": ...}) into (discrete_id, float_vec).
    """
    if isinstance(action, dict):
        raw = [
            float(action.get("vx", action.get("y", 0.0))),
            float(action.get("yaw", action.get("x", 0.0))),
            float(action.get("pick", 0.0)),
        ]
    elif isinstance(action, (list, tuple)) or hasattr(action, "__array__"):
        raw = [float(v) for v in list(action)]
    else:
        aid = resolve_action(action)
        vec = list(DISCRETE_TO_VEC[aid])
        return aid, (vec + [0.0] * vec_dim)[:vec_dim]

    vec = [(max(-1.0, min(1.0, v)) if i < 2 else max(0.0, min(1.0, v))) for i, v in enumerate(raw[:vec_dim])]
    if len(vec) < vec_dim:
        vec.extend([0.0] * (vec_dim - len(vec)))

    vx = vec[0] if vec_dim >= 1 else 0.0
    yaw = vec[1] if vec_dim >= 2 else 0.0
    pick = vec[2] if vec_dim >= 3 else 0.0
    if pick >= 0.5:
        aid = 5
    elif abs(vx) >= abs(yaw) and abs(vx) > 0.15:
        aid = 1 if vx > 0 else 2
    elif abs(yaw) > 0.15:
        aid = 4 if yaw > 0 else 3
    else:
        aid = 0
    return aid, vec


@dataclass
class Config:
    img_size: int = 64
    display_size: int = 256
    latent_ch: int = 4
    vae_down: int = 8
    patch: int = 2
    dim: int = 128
    depth: int = 4
    heads: int = 4
    ctx_frames: int = 4
    max_frames: int = 16
    num_actions: int = len(ACTIONS)
    action_vec_dim: int = 3
    steps: int = 4
    ctx_noise: float = 0.1
    anchor_ctx: bool = True
    latent_clamp: float = 6.0
    rollout_weight: float = 0.2
    use_amp: bool = True
    use_compile: bool = False
    batch_size: int = 4
    learning_rate: float = 1e-4
    epochs: int = 20
    vae_epochs: int = 10
    seq_len: int = 8
    grad_clip: float = 1.0
    data_dir: str = "dataset"
    checkpoint_dir: str = "checkpoints"
    save_every: int = 5
    seed: int = 42

    def __post_init__(self):
        assert self.img_size % self.vae_down == 0, "img_size must be divisible by vae_down"
        assert self.lat % self.patch == 0, "latent size must be divisible by patch"
        assert self.dim % self.heads == 0, "dim must be divisible by heads"
        assert self.max_frames >= self.ctx_frames + 1, "max_frames must be >= ctx_frames + 1"
        assert self.seq_len <= self.max_frames, "seq_len must be <= max_frames"

    @classmethod
    def from_dict(cls, data: dict | None) -> "Config":
        """Load Config safely from a checkpoint dict, ignoring unknown/legacy keys."""
        if not data:
            return cls()
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in valid})

    @property
    def lat(self):
        return self.img_size // self.vae_down
