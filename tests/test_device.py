import json
from pathlib import Path

import pytest
import torch

from train import resolve_device, run


@pytest.mark.parametrize("available", [False, True])
def test_auto(monkeypatch, available):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert resolve_device().type == ("cuda" if available else "cpu")
    assert resolve_device("cpu").type == "cpu"
    if not available:
        with pytest.raises(RuntimeError):
            resolve_device("cuda")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_training(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware required")
    cfg = json.loads(Path("configs/round3_full.json").read_text())
    cfg.update(steps=1, eval_batches=1, eval_lengths=[32])
    for task in cfg["tasks"]:
        run(cfg, "dual_clock", task, 42, tmp_path, False, device)
        path = tmp_path / f"{task}-dual_clock-42"
        assert json.loads((path/"manifest.json").read_text())["device"] == device
        run(cfg, "dual_clock", task, 42, tmp_path, True, "cpu")
        assert (path/"metrics.json").exists()
