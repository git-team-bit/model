from dataclasses import dataclass

ACTIONS = ["NOOP", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]
ACTION_TO_ID = {name: idx for idx, name in enumerate(ACTIONS)}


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


@dataclass
class Config:
    img_size: int = 64
    latent_ch: int = 4
    vae_down: int = 8
    patch: int = 2
    dim: int = 128
    depth: int = 4
    heads: int = 4
    ctx_frames: int = 4
    max_frames: int = 16
    num_actions: int = len(ACTIONS)
    steps: int = 4
    ctx_noise: float = 0.1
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

    @property
    def lat(self):
        return self.img_size // self.vae_down
