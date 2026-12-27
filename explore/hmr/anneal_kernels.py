"""Where the anneal's GPU time goes, counted on the CPU: the kernels and the host syncs of one fit (the EHF setting:
SMC 32 -> 8, T = 0.5; one image of the 3DPW validation set, seed 0), by part of the step. A TorchDispatchMode counts
every aten op that launches a kernel (views and metadata checks left out) and every .item() (on a GPU a sync with the
host, which stops the CPU from queueing ahead); the numbers are per step of 100, the camera stage and the final log p
(once per fit) spread over them. On the RTX 4090 the step of one image took 123 ms and that of 25 images 160 ms
(explore/hmr/speed.py), so the launches and the syncs, not the arithmetic, set the time.

    PYTHONPATH=src python explore/hmr/anneal_kernels.py
"""
import collections
import functools
import sys
import time
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

import hp.hmr.anneal as A  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from hp.hmr.anneal import AnnealFitter  # noqa: E402
from hp.hmr.body import SMPLX, KeypointBody  # noqa: E402
from hp.hmr.ehf import load_valid  # noqa: E402
from hp.models.rsgm import RSGM  # noqa: E402
from speed import Row  # noqa: E402

NO_KERNEL = {"aten.view.default", "aten._unsafe_view.default", "aten.t.default", "aten.transpose.int",
             "aten.expand.default", "aten.unsqueeze.default", "aten.squeeze.dim", "aten.permute.default",
             "aten.select.int", "aten.slice.Tensor", "aten.detach.default", "aten.alias.default",
             "aten.as_strided.default", "aten._reshape_alias.default", "aten.lift_fresh.default", "aten.split.Tensor",
             "aten.unbind.int", "aten.diagonal.default", "aten.is_same_size.default",
             "aten._has_same_storage_numel.default", "aten._efficientzerotensor.default", "aten.empty.memory_format",
             "aten.empty_like.default", "aten.empty_strided.default"}
STEP = "Gauss-Newton and the rest of the step"
OUTSIDE = "camera stage (once per fit)"
stack, kernels, syncs = [OUTSIDE], collections.Counter(), collections.Counter()


class Count(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if name == "aten._local_scalar_dense.default":
            syncs[stack[-1]] += 1
        elif name not in NO_KERNEL:
            kernels[stack[-1]] += 1
        return func(*args, **(kwargs or {}))


def label(name, fn):
    """fn counted under `name`, unless it runs inside another labelled part (the step itself excepted)."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        outer = stack[-1] in (OUTSIDE, STEP)
        if outer:
            stack.append(name)
        try:
            return fn(*a, **k)
        finally:
            if outer:
                stack.pop()
    return wrapped


def main():
    A.score_jacobian = label("network: score and its Jacobian", A.score_jacobian)
    A.exp_frame = label("exp map", A.exp_frame)
    if hasattr(A, "rodrigues"):
        A.rodrigues = label("exp map", A.rodrigues)
    KeypointBody.__call__ = label("body model (SMPL-X keypoints)", KeypointBody.__call__)
    for name in ("project", "tweedie_precision", "systematic", "_igso3_noise"):
        setattr(A, name, label("projection, eigh, SMC, noise", getattr(A, name)))
    AnnealFitter._body_stage = label(STEP, AnnealFitter._body_stage)
    RSGM.log_prob = label("final log p (once per fit)", RSGM.log_prob)
    data = load_valid(VALID).take(1)
    row = Row("anneal_k8", SMPLX(device="cpu"), "cpu", False)
    torch.manual_seed(0)
    tic = time.perf_counter()
    with Count():
        row.fit(data)
    steps = row.settings.steps
    print(f"one image, {steps} steps, {time.perf_counter() - tic:.0f} s on the CPU while counting; per step:")
    for name, count in kernels.most_common():
        print(f"  {name:40s} {count / steps:7.0f} kernels  {syncs.get(name, 0) / steps:7.1f} syncs")
    print(f"  {'all':40s} {sum(kernels.values()) / steps:7.0f} kernels  {sum(syncs.values()) / steps:7.1f} syncs")


if __name__ == "__main__":
    main()
