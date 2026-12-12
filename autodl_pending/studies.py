"""Full-sequence teacher-forced controls for the DynaPE follow-up studies."""
import json
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from benchmarks import batch, stream
from model import Block, Decoder
def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


BASE = json.loads(Path(__file__).with_name("config.json").read_bytes())
CUSTOM = {"rotation_only", "rotation_fixed_decay", "shared_clock", "selective_rope_softmax"}


class StudyBlock(Block):
    def __init__(self, cfg, kind):
        super().__init__(cfg, "rope" if kind in {"rotation_only", "selective_rope_softmax"} else "multiscale")
        self.variant = kind
        width = cfg["width"]
        if kind == "selective_rope_softmax":
            dim = width // self.heads
            self.angle_weight = nn.Parameter(torch.zeros(self.heads, dim, dim // 2))
        else:
            self.speed = nn.Parameter(torch.zeros(self.heads, width))
            self.bias = nn.Parameter(torch.zeros(self.heads))

    def forward(self, x, start, offset, previous):
        if start or offset or previous is not None:
            raise ValueError("Study controls require full sequences")
        h = self.norm(x)
        q, k, v = self.qkv(h).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        if self.variant == "selective_rope_softmax":
            increments = self.pe.omega + torch.einsum("bhtd,hdp->bhtp", q, self.angle_weight)
            angle = increments.cumsum(2)
            cosine, sine = angle.cos(), angle.sin()

            def rotate(z):
                a, b = z.unflatten(-1, (-1, 2)).unbind(-1)
                return torch.stack((a*cosine-b*sine, a*sine+b*cosine), -1).flatten(-2)

            q, k = rotate(q), rotate(k)
        else:
            gate = F.linear(h, self.speed, self.bias).transpose(1, 2)
            if self.variant == "shared_clock":
                times = (2 * gate.sigmoid()).cumsum(-1)
                decay = times - (times[..., :1] + times[..., -1:]) / 2
            else:
                times = (1 + 0.5 * gate.tanh()).cumsum(-1)
                decay = torch.arange(x.size(1), device=x.device) - x.size(1)//2
            if x.size(1) > 700:
                q, k = q.double(), k.double()
            center = x.size(1)//2 + 1
            q = self.pe.transform(q, times, center, decay=decay)
            k = self.pe.transform(k, times, center, key=True, decay=decay)
        if q.dtype == torch.float64:
            scores = q @ k.transpose(-1, -2) / q.size(-1)**0.5
            future = torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool).triu(1)
            out = scores.masked_fill_(future, -torch.inf).softmax(-1) @ v.double()
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(out.transpose(1, 2).flatten(-2).to(x.dtype))
        return x + self.mlp(x), None


def build(kind, seed):
    torch.manual_seed(seed)
    if kind not in CUSTOM:
        return Decoder(BASE, kind)
    model = Decoder(BASE, "rope")
    # Preserve the backbone initialization of all existing baselines.
    for i, original in enumerate(model.blocks):
        block = StudyBlock(BASE, kind)
        for name in ("norm", "qkv", "out", "mlp"):
            setattr(block, name, getattr(original, name))
        model.blocks[i] = block
    model.kind = kind
    return model


def context_data(length, size, rng):
    # Each adjacent pair contains exactly one KEEP. Flipping all markers
    # changes every answer while preserving the data and output length.
    n = (length - 1) // 5
    values = torch.randint(4, BASE["vocab"], (size, n, 2), generator=rng)
    values[:, :, 1] = 4 + (values[:, :, 0] - 4 + torch.randint(
        1, BASE["vocab"] - 4, (size, n), generator=rng)) % (BASE["vocab"] - 4)
    choice = torch.randint(2, (size, n), generator=rng)
    markers = torch.stack((1 + choice, 2 - choice), -1)
    prefix = torch.stack((markers, values), -1).flatten(1)
    outputs = []
    for index in (choice, 1-choice):
        answer = values.gather(2, index.unsqueeze(-1)).squeeze(-1)
        x = torch.zeros(size, length, dtype=torch.long)
        x[:, :4*n] = prefix
        if outputs:
            x[:, :4*n:2] = 3 - x[:, :4*n:2]
        x[:, 4*n] = 3
        x[:, 4*n+1:5*n+1] = answer
        y = torch.full_like(x, -100)
        y[:, 4*n:5*n] = answer
        outputs.append((x,y))
    return outputs


def sample(suite, length, seed, split, index, size):
    if suite == "context":
        return context_data(length, size, stream(seed, split, suite, length, index))
    return [batch("variable_copy",length,size,seed,"round3-full/"+split,index,BASE["vocab"],3)[:2]]


def fit(model, suite, length, seed, folder, steps, size, device, monitor=False):
    import time
    opt = torch.optim.AdamW(model.parameters(), lr=BASE["lr"], weight_decay=BASE["weight_decay"])
    checkpoint = folder / "checkpoint.pt"
    start = 0
    logs = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        logs = state.get("logs", [])
    model.train()
    for i in range(start, steps):
        tick = time.perf_counter()
        x,y = sample(suite, length, seed, "train", i, size)[0]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x.to(device)).flatten(0,1), y.to(device).flatten())
        if not loss.isfinite():
            raise ValueError("Nonfinite loss")
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), BASE["clip"], error_if_nonfinite=True)
        opt.step()
        if monitor:
            row = dict(update=i+1,loss=loss.item(),gradient_norm=norm.item(),
                       tokens=x.numel(),seconds=time.perf_counter()-tick)
            if i+1 in (100,500,1000,2000,3000,5000,7500,steps):
                model.eval()
                with torch.no_grad():
                    total = correct = 0
                    for j in range(16):
                        vx,vy = sample(suite,length,seed,"validation",j,4)[0]
                        pred = model(vx.to(device)).argmax(-1).cpu()
                        correct += int((pred==vy).sum())
                        total += int((vy!=-100).sum())
                    row["validation"] = dict(accuracy=correct/total)
                model.train()
            logs.append(row)
        if (i+1)%100 == 0 or i+1 == steps:
            torch.save(dict(step=i+1, model=model.state_dict(), optimizer=opt.state_dict(),logs=logs), folder/"pending.pt")
            os.replace(folder/"pending.pt", checkpoint)
            if monitor:
                save(folder/"train.json",logs)
            print(folder, i+1, loss.item(), norm.item(), flush=True)


