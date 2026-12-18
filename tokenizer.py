import torch
import torch.nn as nn

class TinyVAE(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        assert cfg.vae_down == 8, "TinyVAE is hard-wired for 8x downsampling"
        c=cfg.latent_ch
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(64, c, 3, 1, 1),
        )
        self.dec = nn.Sequential(
            nn.Conv2d(c, 64, 3, 1, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
        )
    def encode(self,x):
        return self.enc(x)
    def decode(self,z):
        return self.dec(z).clamp(-1,1)