"""Online independent batches, with a deterministic stream per experiment coordinate."""
import hashlib
import torch


def stream(seed, split, task, length, index):
    payload = repr((seed,split,task,length,index)).encode()
    return torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(payload).digest()[:8],"little"))


def batch(task,L,B,seed,split,index,vocab=64,pairs=3):
    g = stream(seed,split,task,L,index)
    def rand(high,*shape):
        return torch.randint(high,shape,generator=g)
    if L < 8 or vocab < 16:
        raise ValueError("length >= 8 and vocab >= 16 required")
    if task in ("variable_copy", "controlled_mqar", "selective_forget"):
        from round3_tasks import generate
        return generate(task, L, B, g, vocab, pairs)
    if task in ("position","state","goal"):
        from extra_tasks import generate
        return generate(task,L,B,g,vocab)
    x = torch.zeros(B,L,dtype=torch.long)
    y = torch.full_like(x,-100)
    dist = torch.full_like(x,-1)
    rows = torch.arange(B)
    if task in ("fflm","fflm_lm"):
        # Interleaved instruction and bit; the first operation initializes the state.
        n = L//2
        op = rand(4,B,n)
        op = torch.where(op==0,2,torch.where((op==1) & (task=="fflm_lm"),4,3))
        op[:,0], op[:,-1] = 2,4
        bits = rand(2,B,n)
        slots = torch.arange(n)
        last = torch.where(op==2, slots, 0).cummax(dim=1).values
        state = bits.gather(1,last)
        read = op==4
        x[:,:2*n:2] = op
        x[:,1:2*n:2] = torch.where(read,state,bits)
        y[:,:2*n:2] = torch.where(read,state,-100)
        dist[:,:2*n:2] = torch.where(read,2*(slots-last)-1,-1)
        if task=="fflm_lm":
            y[:,:2*n-1] = x[:,1:2*n]
    elif task=="mqar":
        if 4*pairs>L or pairs>=vocab//2:
            raise ValueError("not enough query slots or symbols")
        slots = (L-2*pairs)//2
        weights = torch.arange(1,slots+1).float()**(-.99)
        for b in range(B):
            keys = torch.randperm(vocab//2-1,generator=g)[:pairs]+1
            values = torch.randperm(vocab//2,generator=g)[:pairs]+vocab//2
            x[b,:2*pairs:2],x[b,1:2*pairs:2] = keys,values
            q = 2*pairs+2*torch.multinomial(weights,pairs,generator=g)
            x[b,q],y[b,q] = keys,values
            dist[b,q] = q-torch.arange(1,2*pairs,2)
    elif task in ("copy","reverse"):
        n = (L-1)//2
        data = rand(vocab-8,B,n)+8
        answer = data if task=="copy" else data.flip([1])
        x[:,:n],x[:,n],x[:,n+1:2*n+1] = data,5,answer
        y[:,n:2*n] = answer
        src = torch.arange(n) if task=="copy" else torch.arange(n-1,-1,-1)
        dist[:,n:2*n] = torch.arange(n,2*n)-src
    else:
        raise ValueError(task)
    return x,y,dist
