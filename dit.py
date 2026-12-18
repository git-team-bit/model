import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def t_embed(t,dim=256):
    half =dim // 2
    freqs =torch.exp(-math.log(10000)*  torch.arange(half, device=t.device)/half)
    a=(t*1000)[...,None]*freqs
    return torch.cat([a.cos(),a.sin()],-1)

class Block(nn.Module):
    def __init__(self,dim,heads):
        super().__init__()
        self.h=heads
        self.n1=nn.LayerNorm(dim,elementwise_affine=False)
        self.n2=nn.LayerNorm(dim,elementwise_affine=False)
        self.qkv=nn.Linear(dim,3*dim)
        self.proj=nn.Linear(dim,dim)
        self.mlp=nn.Sequential(nn.Linear(dim,4*dim),nn.GELU(),nn.Linear(4*dim, dim))
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(dim,6*dim))
        nn.init.zeros_(self.mod[1].weight)
        nn.init.zeros_(self.mod[1].bias)

    def forward(self,x,c,mask):
        s1,b1,g1,s2,b2,g2=self.mod(c).chunk(6,-1)
        B,L,D= x.shape
        h=self.n1(x)*(1+s1)+b1
        q,k,v=self.qkv(h).view(B,L,3,self.h, D// self.h).permute(2,0,3,1,4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x=x+g1*self.proj(a.transpose(1,2).reshape(B,L,D))
        h=self.n2(x)*(1+s2)+b2
        return x+g2*self.mlp(h)

class ActionDiT(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        D,p,c=cfg.dim,cfg.patch,cfg.latent_ch
        n=(cfg.lat//p)**2
        self.patch = nn.Conv2d(c, D, p, p)
        self.pos_s = nn.Parameter(torch.zeros(1, 1, n, D))
        self.pos_t = nn.Parameter(torch.zeros(1, cfg.max_frames, 1, D))
        nn.init.normal_(self.pos_s, std=0.02)
        nn.init.normal_(self.pos_t, std=0.02)
        self.t_mlp = nn.Sequential(nn.Linear(256, D), nn.SiLU(), nn.Linear(D, D))
        self.act = nn.Embedding(cfg.num_actions, D)
        self.blocks = nn.ModuleList([Block(D, cfg.heads) for _ in range(cfg.depth)])
        self.fn = nn.LayerNorm(D, elementwise_affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        nn.init.zeros_(self.final_mod[1].weight)
        nn.init.zeros_(self.final_mod[1].bias)
        self.out = nn.Linear(D, p * p * c)

    def forward(self, x, t, a):
        """x: (B,T,C,H,W) noisy latents | t: (B,T) noise level in [0,1] | a: (B,T) action ids
        returns predicted velocity (B,T,C,H,W). a[:, i] is the action that produced frame i."""
        B, T, C, H, W = x.shape
        assert T <= self.cfg.max_frames, f"T={T} exceeds max_frames={self.cfg.max_frames}"
        p = self.cfg.patch
        tok = self.patch(x.flatten(0, 1)).flatten(2).transpose(1, 2)
        n = tok.shape[1]
        tok = tok.view(B, T, n, -1) + self.pos_s + self.pos_t[:, :T]
        c = self.t_mlp(t_embed(t)) + self.act(a)
        c = c.unsqueeze(2).expand(-1, -1, n, -1).reshape(B, T * n, -1)
        h = tok.reshape(B, T * n, -1)

        fid = torch.arange(T, device=x.device).repeat_interleave(n)
        mask = fid[:, None] >= fid[None, :]

        for blk in self.blocks:
            h = blk(h, c, mask)

        sh, sc = self.final_mod(c).chunk(2, -1)
        h = self.out(self.fn(h) * (1 + sc) + sh)
        hh, ww = H // p, W // p
        h = h.view(B * T, hh, ww, p, p, C).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(B, T, C, H, W)


def diffusion_forcing_loss(model, z, a):
    """z: clean latents (B,T,C,H,W), a: (B,T). Flow matching with an independent noise level per frame."""
    B, T = z.shape[:2]
    t = torch.rand(B, T, device=z.device)
    eps = torch.randn_like(z)
    tt = t.view(B, T, 1, 1, 1)
    x = (1 - tt) * z + tt * eps
    return F.mse_loss(model(x, t, a), eps - z)