import pytest
import torch

from benchmarks import batch
from model import Decoder
from round3_tasks import memory_masks

CFG = dict(vocab=64, width=32, mlp=64, heads=2, layers=2)


@pytest.mark.parametrize("kind", ["low_protect", "selective_decay", "dual_clock"])
def test_clocks(kind):
    tokens = torch.randint(64, (2, 31))
    torch.manual_seed(7)
    model = Decoder(CFG, kind)
    if kind == "low_protect":
        rates = model.blocks[0].pe.rates()
        assert (rates[:, :4] > 0).all() and (rates[:, 4:] == 0).all()
    else:
        torch.manual_seed(7)
        torch.testing.assert_close(model(tokens), Decoder(CFG, "multiscale")(tokens))
        model(tokens).square().mean().backward()
        for block in model.blocks:
            assert (block.step_gates.grad.abs().sum((1, 2)) > 0).all()
            with torch.no_grad():
                block.step_gates.normal_(std=.1)
    with torch.no_grad():
        full = model(tokens)
        prefix, cache = model(tokens[:, :11], return_cache=True)
        torch.testing.assert_close(prefix, full[:, :11])
        torch.testing.assert_close(model(tokens[:, 11:], cache=cache), full[:, 11:])
        long = torch.randint(64, (1, 768))
        assert torch.isfinite(model(long)).all()


@pytest.mark.parametrize("task", ["variable_copy", "controlled_mqar", "selective_forget"])
def test_data(task):
    x, y, d = batch(task, 64, 32, 42, "test", 0)
    assert torch.equal(d >= 0, y != -100)
    for row in range(len(x)):
        for t in (d[row] >= 0).nonzero().flatten():
            source = t - d[row, t]
            assert x[row, source] == y[row, t]
            if task == "variable_copy":
                assert x[row, t+1] == y[row, t]
            else:
                assert x[row, source-1] == x[row, t]
                assert source-1 == (x[row, :-6] == x[row, t]).nonzero().max()
    if task == "selective_forget":
        masks = memory_masks(x, 3)
        assert torch.equal(sum(masks.values()), (d >= 0).long())
        assert torch.equal(masks["erase"], y == 4)
        assert masks["rewrite"].any() and masks["erase"].any()
        assert (masks["retained"].sum(1) == 2).all()
