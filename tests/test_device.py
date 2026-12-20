"""hp.utils.device.make_current: only a CUDA device with an index becomes the current device of the process."""
import pytest
import torch

from hp.utils.device import make_current


@pytest.mark.parametrize("device, index", [("cuda:1", 1), ("cuda:0", 0), (torch.device("cuda", 2), 2),
                                           ("cuda", None), ("cpu", None), ("mps", None)])
def test_make_current(monkeypatch, device, index):
    calls = []
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    make_current(device)
    assert calls == ([] if index is None else [index])
