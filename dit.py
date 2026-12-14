import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def t_embed(t,dim=256):
    half =dim // 2
    freqs =torch.exp(-math.log(10000)*  torch.arrange(half, device=t.device)/half)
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
        self.mlp=nn.Sequencial(nn.Linear(dim,4*dim),nn.GELU(),nn.Linear(4*dim, dim))
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(dim,6*dim))
        nn.init.zeros_(self.mod[1].weight)
        nn.init.zeros_(self.mod[1].bias)

    def forward(self,x,c,mask):
        s1,b1,g1,s2,b2,g2=self.mod(c).chunk(6,-1)
        B,L,D= x.shape
        h=self.n1(x)*(1+s1)+b1
        q,k,v=self.qkv(h).view(B,L,3,self.h, D// self.h).permute(2,0,3,1,4)
        a=F.scaled_dot_prouct_attention(q,k,v,attn_mask=mask)
        x=x+g1*self.proj(a.transpose(1,2).reshape(B,L,D))
        h=self.n2(x)*(1+s2)+b2
        return x+g2*self.mlp(h)

class ActionDiT(nn.Module):
    def __init__(self,cfg):
        self().__init__()
        self.cfg=cfg
        D,p,c=cfg.dim,cfg.patch,cfg.latent_ch
        n=(cfg.lat//p)**2
        self.pathc=nn.Conv2d(C,D,p,p)
        self.pos_s=nn.parameter(torch.zeros(1,1,n,D))
        self.pos_t=nn.parameter(torch.zeros(1,cfg.max_frames,1,D))
        nn.init.normal_(self.pos_s,std=0.02)
        nn.init.normal_(self.pos_t,std=0.02)
        self.t_mlp=nn.Sequential(nn.Linear(256,D)nn.SiLU(),nn.Linear(D,D))
        self.act=nn.Embedding(cfg.num_actions,D)
        self.blocks=nn.ModuleList([block(D,cfg.heads)for _ in range(cfg.depth)])
        self.fn=nn.LayerNorm(D,elementwise_affine=False)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(D, 2 * D))
        self.out = nn.Linear(D, p * p * C)