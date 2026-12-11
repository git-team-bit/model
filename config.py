from dataclasses import dataclass

ACTIONS = ["NOOP", "MOVE_FORWARD", "MOVE_BACKWARD", "TURN_LEFT", "TURN_RIGHT", "PICK_OBJECT"]

@dataclass
class Config:
    img_size: int = 64        # raise to 256 later
    latent_ch: int = 4
    vae_down: int = 8         # spatial compression
    patch: int = 2
    dim: int = 128
    depth: int = 4
    heads: int = 4
    ctx_frames: int = 4       # how many previous frames the model sees
    max_frames: int = 16
    num_actions: int = len(ACTIONS)
    steps: int = 4            # inference denoising steps (2-4 after distillation)
    ctx_noise: float = 0.1    # noise added to context frames to reduce drift

    @property
    def lat(self):            # latent height/width
        return self.img_size // self.vae_down