"""Round 3 generators. Distances point to the source or last relevant event."""
import torch


def generate(task, length, batch_size, rng, vocab, pairs):
    x = torch.zeros(batch_size, length, dtype=torch.long)
    y = torch.full_like(x, -100)
    dist = torch.full_like(x, -1)

    def draw(n):
        return torch.randint(n, (), generator=rng).item()

    if task == "variable_copy":
        # Shared shape per batch permits batched autoregressive evaluation.
        n = 1 + draw((length - 2) // 3)
        gap = draw((length - 2) // 3 + 1)
        query = n + gap + 1
        data = torch.randint(4, vocab, (batch_size, n), generator=rng)
        x[:, :n] = data
        x[:, n] = 1
        x[:, n+1:query] = 2
        x[:, query] = 3
        x[:, query+1:query+1+n] = data
        y[:, query:query+n] = data
        dist[:, query:query+n] = query
        return x, y, dist

    # 0 filler, 1 write, 2 erase, 3 read, 4 null, then keys and values.
    start = 5 + pairs
    if pairs < 2 or vocab - start < pairs + 1 or length < 5*pairs + 3:
        raise ValueError("need >=2 pairs, vocab >= 2*pairs+6, length >= 5*pairs+3")
    for row in range(batch_size):
        keys = torch.randperm(pairs, generator=rng) + 5
        values = torch.randperm(vocab - start, generator=rng)[:pairs+1] + start
        latest = {}
        for j, key in enumerate(keys.tolist()):
            pos = 3*j
            x[row, pos:pos+3] = torch.tensor([1, key, values[j]])
            latest[key] = (values[j], pos+2)
        read = length - 2*pairs
        if task == "selective_forget":
            key = 5 + draw(pairs)
            pos = 3*pairs + draw(read - 3*pairs - 2)
            erase = draw(2)
            value = 4 if erase else values[-1].item()
            x[row, pos:pos+3] = torch.tensor([1+erase, key, value])
            latest[key] = (value, pos+2)
        for j, key in enumerate((torch.randperm(pairs, generator=rng)+5).tolist()):
            pos = read + 2*j
            x[row, pos:pos+2] = torch.tensor([3, key])
            y[row, pos+1], source = latest[key]
            dist[row, pos+1] = pos+1-source
    return x, y, dist


def memory_masks(x, pairs):
    """Split read positions by the single update following the initial writes."""
    rows = torch.arange(len(x))
    event = 3*pairs + x[:, 3*pairs:].ne(0).long().argmax(1)
    erased = x[rows, event, None] == 2
    changed = x == x[rows, event+1, None]
    reads = torch.zeros_like(changed)
    reads[:, -2*pairs+1::2] = True
    return dict(erase=reads & changed & erased,
                rewrite=reads & changed & ~erased, retained=reads & ~changed)
