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
    # batch_size: int = 2
    # learning_rate: float = 1e-4
    # epochs: int = 20
    # checkpoint_dir: str = "checkpoints"
    # use_amp: bool = True
    # seed: int = 42 

    @property
    def lat(self):            
        return self.img_size // self.vae_down