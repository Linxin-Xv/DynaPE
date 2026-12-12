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
    raise ValueError(task)
