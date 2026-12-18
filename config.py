from dataclasses import dataclass

ACTIONS = ["NOOP", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]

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
    # batch_size: int = 2
    # learning_rate: float = 1e-4
    # epochs: int = 20
    # checkpoint_dir: str = "checkpoints"
    # seed: int = 42

    def __post_init__(self):
        assert self.img_size % self.vae_down == 0, "img_size must be divisible by vae_down"
        assert self.lat % self.patch == 0, "latent size must be divisible by patch"
        assert self.dim % self.heads == 0, "dim must be divisible by heads"
        assert self.max_frames >= self.ctx_frames + 1, "max_frames must be >= ctx_frames + 1"

    @property
    def lat(self):
        return self.img_size // self.vae_down