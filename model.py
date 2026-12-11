import math
import torch
from torch import nn
from torch.nn import functional as F
from positional import Dynamics


class Block(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        d, h = cfg["width"], cfg["heads"]
        if d % h:
            raise ValueError("width must be divisible by heads")
        self.heads = h
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg["mlp"]), nn.GELU(), nn.Linear(cfg["mlp"], d))
        self.adaptive = kind.startswith("adaptive_")
        self.pe = Dynamics(kind.removeprefix("adaptive_"), h, d//h)
        if self.adaptive:
            # No random draw: keep common trunk initialization aligned.
            self.time_weight = nn.Parameter(torch.zeros(d))
            self.time_bias = nn.Parameter(torch.zeros(()))

    def apply_time(self, x, positions, center, key=False):
        if positions.ndim == 1:
            return self.pe.transform(x, positions, center, key)
        t = (positions - center).float()[:,None,:,None]
        angle = t * self.pe.frequencies()[...,None,:]
        scale = (t * self.pe.rates()[...,None,:] * (1 if key else -1)).exp()
        a,b = x.float().unflatten(-1,(-1,2)).unbind(-1)
        c,s = angle.cos(),angle.sin()
        return torch.stack(((a*c-b*s)*scale,(a*s+b*c)*scale),-1).flatten(-2)

    def forward(self, x, start, offset, previous):
        h = self.norm(x)
        q, k, v = self.qkv(h).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        if previous:
            k, v = [torch.cat((a,b), dim=2) for a,b in zip(previous[:2],(k,v))]
        cache = k, v  # Raw keys allow a shared center to change at each decoding step.
        L = k.size(2)
        pos = torch.arange(L, device=x.device) + offset
        center = offset + L//2
        times = pos
        if self.adaptive:
            # Positive bounded increments; no normalization over future tokens.
            dt = 1 + .25 * (h.float() @ self.time_weight.float() + self.time_bias.float()).tanh()
            tau = dt.cumsum(-1)
            if previous:
                past = previous[2]
                tau = torch.cat((past, tau + past[:,-1:]), dim=-1)
            times, center = tau, tau[:,L//2:L//2+1]
            cache = k, v, tau
        # Bound the intermediate exponent at the configured maximum rate.
        if L > 1400 and self.pe.kind in ("multiscale","hybrid","learnable","learnable_freq"):
            # Recenter each query tile at its final token and omit keys
            # that are future to the entire tile. K has nonpositive scale
            # exponent and Q's positive exponent is bounded by the tile span.
            chunks = []
            for s in range(0,q.size(2),128):
                lo = start+s
                hi = min(start+q.size(2),lo+128)
                tile_center = times[...,hi-1:hi]
                query = self.apply_time(q[:,:,s:s+128],times[...,lo:hi],tile_center)
                keys = self.apply_time(k[:,:,:hi],times[...,:hi],tile_center,key=True)
                gap = pos[lo:hi,None]-pos[None,:hi]
                mask = torch.zeros_like(gap,dtype=query.dtype).masked_fill(gap<0,-torch.inf)
                chunks.append(F.scaled_dot_product_attention(
                    query,keys,v[:,:,:hi].to(query.dtype),attn_mask=mask))
            out = torch.cat(chunks,2)
        else:
            q = self.apply_time(q,times[...,start:],center)
            k = self.apply_time(k,times,center,key=True)
            mask = None
            if start or self.pe.kind == "alibi":
                gap = pos[start:,None]-pos
                mask = torch.zeros_like(gap,dtype=q.dtype).masked_fill(gap<0,-torch.inf)
                if self.pe.kind == "alibi":
                    if self.heads & (self.heads-1):
                        raise ValueError("ALiBi requires power-of-two heads in this implementation")
                    slopes = 2**(-8*torch.arange(1,self.heads+1,device=x.device)/self.heads)
                    mask = mask - slopes[:,None,None]*gap
            out = F.scaled_dot_product_attention(q,k,v.to(q.dtype),attn_mask=mask,is_causal=mask is None)
        x = x + self.out(out.transpose(1,2).flatten(-2).to(x.dtype))
        return x + self.mlp(x), cache


class Decoder(nn.Module):
    def __init__(self, cfg, kind):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(cfg["vocab"],cfg["width"])
        self.blocks = nn.ModuleList(Block(cfg,kind) for _ in range(cfg["layers"]))
        self.norm = nn.LayerNorm(cfg["width"])
        nn.init.normal_(self.emb.weight,std=.02)

    def forward(self, tokens, offset=0, cache=None, return_cache=False):
        start = cache[0][0].size(2) if cache else 0
        x = self.emb(tokens)
        if self.kind == "sinusoidal":
            p = torch.arange(start+offset,start+offset+tokens.size(1),device=x.device)
            phase = p[:,None]*10000**(-torch.arange(0,x.size(-1),2,device=x.device)/x.size(-1))
            x = x + torch.stack((phase.sin(),phase.cos()),-1).flatten(-2)
        new = []
        for i,block in enumerate(self.blocks):
            x, state = block(x,start,offset,cache[i] if cache else None)
            new.append(state)
        logits = F.linear(self.norm(x),self.emb.weight)
        return (logits,new) if return_cache else logits
