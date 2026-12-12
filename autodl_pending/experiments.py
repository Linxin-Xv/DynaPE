"""Matched evaluation streams and decoders copied from the local DynaPE experiments."""
import copy
import math
import numpy as np
import torch
from torch.nn import functional as F
from benchmarks import batch
from studies import BASE, StudyBlock, build, sample as marked, save

class RotaryBlock(StudyBlock):
    """Store rotated keys and cumulative phase increments for causal decoding."""
    def forward(self,x,start,offset,previous):
        if offset:
            raise ValueError("Only zero-offset tests are supported")
        h = self.norm(x)
        q,k,v = self.qkv(h).unflatten(-1,(3,self.heads,-1)).permute(2,0,3,1,4)
        inc = torch.einsum("bhtd,hdp->bhtp",q,self.angle_weight)
        if not self.linear:
            inc = inc+self.pe.omega
        if previous is not None:
            inc = torch.cat((previous[2],inc),2)
        phase = inc.cumsum(2)[:,:,start:]
        c,s = phase.cos(), phase.sin()
        def rotate(z):
            a,b = z.unflatten(-1,(-1,2)).unbind(-1)
            return torch.stack((a*c-b*s,b*c+a*s),-1).flatten(-2)
        q,k = rotate(q),rotate(k)
        if previous is not None:
            k = torch.cat((previous[0],k),2)
            v = torch.cat((previous[1],v),2)
        if self.linear:
            # Eq. 13 evaluated as a dense causal product, without softmax.
            out = (q @ k.transpose(-1,-2)).tril(diagonal=start) @ v
        elif start:
            mask = torch.ones(q.size(2),k.size(2),device=x.device,dtype=torch.bool).tril(start)
            out = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + self.out(out.transpose(1,2).flatten(-2))
        return x+self.mlp(x),(k,v,inc)


def make(kind,seed):
    if kind not in ("selective_rope_softmax","selective_rope_linear"):
        return build(kind,seed)
    model = build("rope",seed)
    for i,old in enumerate(model.blocks):
        block = RotaryBlock(BASE,"selective_rope_softmax")
        for name in ("norm","qkv","out","mlp"):
            setattr(block,name,getattr(old,name))
        block.linear = kind=="selective_rope_linear"
        if block.linear:
            torch.nn.init.normal_(block.angle_weight,std=block.angle_weight.size(1)**-0.5)
        model.blocks[i] = block
    model.kind = kind
    return model


def fixed(model, clocks):
    result = copy.deepcopy(model)
    for block in result.blocks:
        for clock in clocks:
            block.step_gates[clock].zero_()
            block.step_offsets[clock].zero_()
    return result


def sample(split, length=512, n=256):
    rows = [batch("variable_copy", length, 1, 42, "round3-full/"+split, i, 256, 3)
            for i in range(n)]
    return torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])


def hits(net, data, device):
    x, y = data
    return torch.cat([(net(a.to(device)).argmax(-1).cpu()==b).sum(1)
                      for a,b in zip(x.split(4),y.split(4))]).numpy()


def cached_lookup(net, table):
    clone = fixed(net, [0])
    elapsed = {}
    for i, block in enumerate(clone.blocks):
        transform = block.pe.transform
        def override(x, positions, center, key=False, decay=None, fn=transform, layer=i):
            t = elapsed[layer]
            dt = t - (t[...,:1]+t[...,-1:])/2
            return fn(x, positions, center, key=key, decay=dt[..., -x.size(2):])
        block.pe.transform = override

    def forward(x, cache=None, return_cache=False):
        nonlocal history
        history = x if cache is None else torch.cat([history,x],1)
        for i in range(len(clone.blocks)):
            elapsed[i] = table[:,i][history].transpose(1,2).contiguous().cumsum(-1)
        return clone(x, cache=cache, return_cache=return_cache)
    history = None
    return forward


def controls(sd, table, freq, speed=None):
    group = table.clone()
    group[4:] = (table[4:]*freq[4:,None,None]).sum(0)/freq[4:].sum()
    mean = (table[1:]*freq[1:,None,None]).sum(0)/freq[1:].sum()
    nets = dict(unit=fixed(sd,[0]), head_mean=cached_lookup(sd,mean.expand_as(table)),
                role=cached_lookup(sd,group), token=cached_lookup(sd,table))
    if speed is not None:
        net = fixed(sd,[0])
        for b in net.blocks:
            b.step_offsets.fill_(math.log(speed/(2-speed)))
        nets["constant"] = net
    return nets


def greedy(net, x, y):
    targets = y[0].ne(-100).nonzero().flatten()
    start = targets[0].item()
    out,cache = net(x[:,:start+1],return_cache=True)
    preds = []
    for j in range(len(targets)):
        if j:
            out,cache = net(preds[-1],cache=cache,return_cache=True)
        preds.append(out[:,-1:].argmax(-1))
    ok = torch.cat(preds,1).cpu()==y[:,targets]
    return ok.sum(1).tolist(), ok.size(1)


def record(path, counts, scores, **extra):
    c = np.asarray(counts)
    values = {k:np.array(v) for k,v in scores.items()}
    acc = {k:100*v.sum()/c.sum() for k,v in values.items()}
    exact = {k:100*(v==c).mean() for k,v in values.items()}
    save(path,dict(accuracy_pct=acc,exact_pct=exact,counts=c.tolist(),
                   hits={k:v.tolist() for k,v in values.items()},**extra))
    print(path, {k:round(float(v),2) for k,v in acc.items()},flush=True)


@torch.inference_mode()
def marked_eval(model, kind, seed, device, smoke):
    nets = {kind:model.eval()}
    batches = 1 if smoke else 32
    if kind=="selective_decay":
        sums = torch.zeros(256,4,4,dtype=torch.double)
        freq = torch.zeros(256)
        for j in range(batches):
            x,_ = marked("context",64,42,"verify-cal-v1",j,8)[0]
            _,cache = model(x.to(device),return_cache=True)
            t = torch.stack([c[2][0] for c in cache],2).cpu()
            steps = t.diff(dim=-1,prepend=torch.zeros_like(t[...,:1]))
            sums.index_add_(0,x.flatten(),steps.permute(0,3,2,1).flatten(0,1).double())
            freq += x.flatten().bincount(minlength=256)
        table = (sums/freq.clamp_min(1)[:,None,None]).float()
        table[freq==0] = 1.
        nets.update(controls(model,table.to(device),freq.to(device)))
    for length in (64,128):
        scores = {k:[] for k in nets}
        both = {k:[] for k in nets}
        for j in range(batches):
            pair = marked("context",length,42,"verify-test-v1",j,8)
            for k,net in nets.items():
                ok = []
                for x,y in pair:
                    mask = y!=-100
                    ok.append((net(x.to(device)).argmax(-1).cpu()==y)[mask].view(len(x),-1))
                scores[k].extend((ok[0].sum(1)+ok[1].sum(1)).tolist())
                both[k].extend((ok[0][:,0]&ok[1][:,0]).tolist())
        record(OUT/f"context-{kind}-{length}-{seed}.json",
               [2*((length-1)//5)]*(batches*8),scores,both_first=both,
               both_first_pct={k:100*np.mean(v) for k,v in both.items()})


@torch.inference_mode()
def evaluate(net,kind,seed,device,smoke):
    net.eval()
    for length in ([64] if smoke else [512,256,384,768,1024]):
        for mode in (["tf","ar"] if length in (64,256,512) else ["tf"]):
            key = f"copy-{mode}-{length}"
            dest = OUT/f"{key}-{kind}-{seed}.json"
            if dest.exists():
                continue
            if mode=="tf":
                x,y = sample("verification-tf-v1",length,4 if smoke else 256)
                correct = hits(net,(x,y),device)
                counts = (y!=-100).sum(1).tolist()
            else:
                correct,counts = [],[]
                for j in range(2 if smoke else 64):
                    x,y,_ = batch("variable_copy",length,4,42,"verification-ar-v1",j,256,3)
                    ok,n = greedy(net,x.to(device),y)
                    correct.extend(ok)
                    counts.extend([n]*len(x))
            record(dest,counts,{kind:correct})
    data = sample("clock-heldout-v1",512,4 if smoke else 256)
    counts = (data[1]!=-100).sum(1).tolist()
    record(OUT/f"primary-{kind}-{seed}.json",counts,{kind:hits(net,data,device)})
