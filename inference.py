import torch
from .config import Config, ACTIONS
from .tokenizer import TinyVAE
from .dit import ActionDiT
from .engine import WorldEngine


def build_engine(ckpt_path=None, device=None):
    cfg = Config()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    vae, dit = TinyVAE(cfg).to(device), ActionDiT(cfg).to(device)
    if ckpt_path: 
        ck = torch.load(ckpt_path, map_location=device)
        vae.load_state_dict(ck["vae"])
        dit.load_state_dict(ck["dit"])
    return WorldEngine(vae, dit, cfg, device)