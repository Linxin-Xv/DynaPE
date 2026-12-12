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
        self.pe = Dynamics(kind, h, d//h)
        if kind in ("adaptive_time","adaptive_spiral"):
            self.step_weight = nn.Parameter(torch.zeros(d))
            self.step_bias = nn.Parameter(torch.zeros(()))

        if kind in ("selective_decay", "dual_clock"):
            clocks = 2 if kind == "dual_clock" else 1
            self.step_gates = nn.Parameter(torch.zeros(clocks, h, d))
            self.step_offsets = nn.Parameter(torch.zeros(clocks, h))

    def forward(self, x, start, offset, previous):
        h = self.norm(x)
        q, k, v = self.qkv(h).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        if previous:
            k, v = [torch.cat((a,b), dim=2) for a,b in zip(previous,(k,v))]
        cache = k, v  # Raw keys allow a shared center to change at each decoding step.
        L = k.size(2)
        pos = torch.arange(L, device=x.device) + offset
        center = offset + L//2
        coord = pos
        decay = None
        if hasattr(self, "step_gates"):
            if L > 4096:
                raise ValueError("per-head clocks support up to 4096 tokens")
            gates = torch.einsum("btd,chd->cbht", h.float(), self.step_gates)
            gates = gates + self.step_offsets[:, None, :, None]
            steps = [2 * gates[0].sigmoid()]
            if self.pe.kind == "dual_clock":
                steps.append(1 + .5 * gates[1].tanh())
            times = torch.stack(steps).cumsum(-1)
            if previous:
                old = previous[2]
                times = torch.cat((old, times + old[..., -1:]), dim=-1)
            cache = k, v, times
            # Center both Q and K with the same origin, including cached keys.
            decay = times[0] - (times[0, ..., :1] + times[0, ..., -1:]) / 2
            if len(steps) == 2:
                coord, center = times[1], L // 2 + 1
        if hasattr(self,"step_weight"):
            steps = .5 + torch.sigmoid(h.float() @ self.step_weight + self.step_bias)
            self.scale_penalty = (steps.mean(1)-1).square().mean()
            new_time = steps.cumsum(1)
            if previous:
                coord = torch.cat((previous[2],new_time + previous[2][:,-1:]),dim=1)
            else:
                coord = new_time - 1
            cache = k, v, coord
            # Drop the common absolute offset; the relative kernel is translation invariant.
            center = L//2
            if L > 4096:
                raise ValueError("adaptive time is validated up to 4096 tokens")
        if L>4096 and self.pe.kind=="matrix_block":
            raise ValueError("matrix blocks are validated up to length 4096")
        # Bound the intermediate exponent at the configured maximum rate.
        if L > 4096 and self.pe.kind in ("multiscale","low_protect","hybrid","learnable","learnable_freq"):
            # Relative tile implementation avoids reciprocal key overflow.
            scores = []
            for s in range(0,q.size(2),16):
                qp = pos[start+s:start+s+16]
                gap = qp[:,None] - pos
                dist = gap.clamp_min(0)[...,None]  # Future slots are masked below.
                omega = self.pe.frequencies().reshape(-1,1,1,q.size(-1)//2)
                angle = -dist * omega
                scale = (-dist * self.pe.rates()[:,None,None]).exp()
                a,b = q[:,:,s:s+16].float().unflatten(-1,(-1,2)).unbind(-1)
                c,d = k.float().unflatten(-1,(-1,2)).unbind(-1)
                dot = a.unsqueeze(3)*c.unsqueeze(2) + b.unsqueeze(3)*d.unsqueeze(2)
                cross = b.unsqueeze(3)*c.unsqueeze(2) - a.unsqueeze(3)*d.unsqueeze(2)
                logits = ((dot*angle.cos()+cross*angle.sin())*scale).sum(-1)/math.sqrt(q.size(-1))
                scores.append(logits.masked_fill(gap<0,-torch.inf).softmax(-1) @ v.float())
            out = torch.cat(scores,2)
        else:
            if (decay is not None and L > 700) or (L > 1400 and self.pe.kind in ("multiscale","low_protect","hybrid","learnable","learnable_freq","matrix_block")) or (L > 900 and self.pe.kind == "adaptive_spiral"):
                q, k = q.double(), k.double()
            q = self.pe.transform(q,coord[...,start:],center, decay=None if decay is None else decay[..., start:])
            k = self.pe.transform(k,coord,center,key=True, decay=decay)
            mask = None
            if start or self.pe.kind == "alibi":
                gap = pos[start:,None]-pos
                mask = torch.zeros_like(gap,dtype=q.dtype).masked_fill(gap<0,-torch.inf)
                if self.pe.kind == "alibi":
                    if self.heads & (self.heads-1):
                        raise ValueError("ALiBi requires power-of-two heads in this implementation")
                    slopes = 2**(-8*torch.arange(1,self.heads+1,device=x.device)/self.heads)
                    mask = mask - slopes[:,None,None]*gap
            if q.dtype == torch.float64:
                # Mask future logits before softmax, including extreme reciprocal scales.
                scores = (q @ k.transpose(-1, -2)) / math.sqrt(q.size(-1))
                scores.masked_fill_(pos[start:, None] < pos, -torch.inf)
                out = scores.softmax(-1) @ v.double()
            else:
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
