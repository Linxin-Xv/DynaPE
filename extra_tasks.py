"""Fixed-complexity symbolic probes, with independent background and operation tokens."""
import torch


def generate(task,length,batch,g,vocab):
    if length<16 or vocab<64:
        raise ValueError("extension tasks require length >= 16 and vocab >= 64")
    x=torch.randint(48,64,(batch,length),generator=g)
    y=torch.full_like(x,-100)
    distance=torch.full_like(x,-1)
    rows=torch.arange(batch)
    query=length-1
    if task=="position":
        # Four distinct markers precede four random values. The last token requests a marker.
        slots=(torch.rand(batch,(length-1)//2,generator=g).argsort(dim=1)[:,:4])*2
        values=torch.randint(16,33,(batch,4),generator=g)
        x[rows[:,None],slots]=torch.arange(4)+2
        x[rows[:,None],slots+1]=values
        target=torch.randint(4,(batch,),generator=g)
        x[:,query]=8+target
        y[:,query]=values[rows,target]
        distance[:,query]=query-slots[rows,target]-1
    elif task in ("state","goal"):
        # Four informative transitions at random sorted positions, independent of length.
        slots=torch.rand(batch,length-3,generator=g).argsort(dim=1)[:,:4].sort(dim=1).values+2
        if task=="state":
            state=torch.randint(17,(batch,),generator=g)
            x[:,0]=16+state
            ops=torch.randint(6,(batch,4),generator=g)
            x[rows[:,None],slots]=2+ops
            for j in range(4):
                op=ops[:,j]
                state=((1+op//3)*state+op%3)%17
            x[:,query]=9
            y[:,query]=16+state
        else:
            limit=torch.randint(5,12,(batch,),generator=g)
            state=torch.randint(4,13,(batch,),generator=g)
            x[:,0]=16+limit
            x[:,1]=32+state
            ops=torch.randint(2,(batch,4),generator=g)
            x[rows[:,None],slots]=2+ops
            state=state+(2*ops-1).sum(1)
            final=torch.randint(2,(batch,),generator=g)
            x[:,query]=8+final
            y[:,query]=(state+2*final-1>=limit).long()
        distance[:,query]=query
    else:
        raise ValueError(task)
    return x,y,distance
