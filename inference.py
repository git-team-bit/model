import torch

try:
    from .config import Config
    from .dit import ActionDiT
    from .engine import WorldEngine
    from .tokenizer import TinyVAE
except ImportError:
    from config import Config
    from dit import ActionDiT
    from engine import WorldEngine
    from tokenizer import TinyVAE


def build_engine(ckpt_path=None, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if ckpt_path:
        return WorldEngine.from_checkpoint(ckpt_path, device=device)
    cfg = Config()
    vae, dit = TinyVAE(cfg).to(device), ActionDiT(cfg).to(device)
    return WorldEngine(vae, dit, cfg, device)
