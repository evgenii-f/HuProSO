"""Cost of the denoising rows on one machine: wall time and network calls per batch of chunks (60 frames each), for a
few batch sizes and one chunk at a time. Speed only: the outputs are not evaluated (the test rows are in
test_rows.py and adaptive.py).

Rows, as in the test (2026-12-23):
  dposer        DPoser: their full, DPoser method (their settings)
  posedflow     PoseD-Flow: their checkpoint (D-Flow, their settings: 300 / 400 steps x 100 ODE steps)
  ours          RSGM 1536x6: their c10, DPoser method (SDS, settings of 11-21)
  smc           SMC anneal on kx123, (E, K) = (1, 1), acceleration term, scale 1
  smc_adaptive  the same with the weight per chunk by the residual (adaptive.py), done sequentially: scale 1 on the
                batch, then 0.25 on the chunks whose fit residual is above 1 sigma^2, then 0.1 on those still above.
                The choice is the one adaptive.py makes from three full runs (each run is independent of the others
                but for the random stream), at the cost of only the reruns.

Per row, noise level and batch size B: the chunks 0 ... B-1 of validation with their noise; B = 1 is repeated on
chunks 0, 1, 2 and averaged. One batch of one chunk per row first, untimed (warm-up). The clock is synchronized with
the device. Network calls: forward hooks on every module named `net` (the score or flow network; for the cascade the
base and each expert); a call is counted once per batched invocation, so it is the number of sequential calls per
batch, whatever B is. Kind of call: "fwd" (no gradient through the network), "fwd+bwd" (backpropagated through, as
D-Flow), "jac" (under torch.func: SMC's score with its Jacobian by jacfwd, 57 tangents).

Run from the root (workstation1, one GPU, nothing else on it):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python \
        explore/evaluation/denoising_smc/benchmark.py --device cuda:0 --out ~/data/experiments/denoising/benchmark_ws1.json
Smoke (Mac): --device mps --levels 100 --batches 1 2 --repeats 1 --methods smc smc_adaptive ours
"""
import argparse
import dataclasses
import json
import platform
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "scripts"))
from anneal_denoise import CHOSEN, anneal_chunks, to_body, velocity_precision  # noqa: E402
from evaluate_denoising import MODELS  # noqa: E402

from hp.evaluation.denoising import Body, build, gt_joints, noisy_joints, run, sequences, settings_of  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

KX123 = Path("~/data/experiments/noise_expert/band/kx123").expanduser()
PUBLISHED = {"dposer": "DPoser: their full, DPoser method", "posedflow": "PoseD-Flow: their checkpoint",
             "ours": "RSGM 1536x6: their c10, DPoser method"}
SCALES = (1.0, 0.25, 0.1)
LIMIT = 1.0  # sigma^2 per coordinate, as adaptive.py


class Calls:
    """Counts the invocations of the modules named `net` (the outermost only), by kind."""

    def __init__(self, model):
        self.counts = {"fwd": 0, "fwd+bwd": 0, "jac": 0}
        root = model if isinstance(model, torch.nn.Module) else model.model
        names = [n for n, _ in root.named_modules() if n.split(".")[-1] == "net"]
        names = [n for n in names if not any(n.startswith(o + ".") for o in names if o != n)]
        modules = dict(root.named_modules())
        self.handles = [modules[n].register_forward_hook(self.hook) for n in names]
        if not self.handles:
            raise SystemExit(f"no module named net in {type(root).__name__}")

    def hook(self, module, inputs, output):
        tensors = [x for x in inputs if isinstance(x, torch.Tensor)]
        if any(torch._C._functorch.is_functorch_wrapped_tensor(x) for x in tensors):
            self.counts["jac"] += 1
        elif torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
            self.counts["fwd+bwd"] += 1
        else:
            self.counts["fwd"] += 1

    def reset(self):
        self.counts = dict.fromkeys(self.counts, 0)


def sync(device: str) -> None:
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=["dposer", "posedflow", "ours", "smc", "smc_adaptive"],
                        choices=["dposer", "posedflow", "ours", "smc", "smc_adaptive"])
    parser.add_argument("--levels", type=int, nargs="+", default=[40, 100])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 10, 30], help="chunks per batch")
    parser.add_argument("--repeats", type=int, default=3, help="batches of one chunk to average")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = args.device
    gt_all, _ = sequences("valid", n_valid=200)
    need = max(max(args.batches), args.repeats)
    gt = gt_all[:need]
    body = Body(device=device)
    cpu_body = Body(device="cpu")
    report = dict(device=torch.cuda.get_device_name(torch.device(device)) if "cuda" in device else device,
                  torch=torch.__version__, host=platform.node(), frames=int(gt.shape[1]), rows={})
    inv_var = velocity_precision(gt_joints(gt_all, cpu_body), order=2)  # W from the 200 validation chunks
    for method in args.methods:
        if method in PUBLISHED:
            spec = MODELS[PUBLISHED[method]]
            model = build(spec, device)

            def call(y_gt, noisy, sigma):
                return run(model, y_gt, noisy, sigma, body, spec.get("method", "dflow"), batch=len(y_gt),
                           progress=False, prior=spec.get("prior"), **settings_of(spec, sigma))
        else:
            model = load_model(KX123, device=device)
            own = joints_of(model)
            skeleton = body.skeleton.to(device)
            settings = dataclasses.replace(CHOSEN, particles=1, explore_particles=1)

            def anneal(noisy, sigma, scale):
                x = anneal_chunks(model, skeleton, noisy.to(device), sigma, inv_var * scale, s=settings, stats={},
                                  order=2)
                return x[0]  # [G T, J, 3, 3]

            def call(y_gt, noisy, sigma):
                x = anneal(noisy, sigma, 1.0)
                if method == "smc":
                    return x
                todo = torch.arange(len(noisy))
                for scale in SCALES[1:]:  # rerun the chunks whose residual is above the limit
                    poses = to_body(x.detach().cpu().double(), own).float().to(device)
                    joints = skeleton(poses).view(*noisy.shape).cpu()
                    residual = ((joints - noisy) ** 2)[:, :, 4:].mean((1, 2, 3)) / sigma ** 2
                    todo = todo[residual[todo] > LIMIT]
                    if len(todo) == 0:
                        break
                    redo = anneal(noisy[todo], sigma, scale).view(len(todo), noisy.shape[1], *x.shape[1:])
                    x = x.view(len(noisy), noisy.shape[1], *x.shape[1:]).clone()
                    x[todo] = redo.to(x.device, x.dtype)
                    x = x.flatten(0, 1)
                return x
        calls = Calls(model)
        warm = noisy_joints(gt_joints(gt[:1], cpu_body), 0.1)
        torch.manual_seed(0)
        call(gt[:1], warm, 0.1)  # warm-up, untimed
        for mm in args.levels:
            sigma = mm / 1000
            noisy = noisy_joints(gt_joints(gt, cpu_body), sigma)
            for b in args.batches:
                firsts = range(args.repeats) if b == 1 else [0]
                seconds, counts, peak = [], [], 0.0
                try:
                    for first in firsts:
                        torch.manual_seed(first)
                        calls.reset()
                        if "cuda" in device:
                            torch.cuda.reset_peak_memory_stats()
                        sync(device)
                        t0 = time.perf_counter()
                        call(gt[first:first + b], noisy[first:first + b], sigma)
                        sync(device)
                        seconds.append(time.perf_counter() - t0)
                        counts.append(dict(calls.counts))
                        if "cuda" in device:
                            peak = max(peak, torch.cuda.max_memory_allocated() / 2 ** 30)
                except torch.OutOfMemoryError:
                    report["rows"][f"{method} {mm}mm B{b}"] = dict(method=method, mm=mm, batch=b, oom=True)
                    print(f"{method:13s} {mm:3d} mm  B {b:3d}: out of memory", flush=True)
                    torch.cuda.empty_cache()
                    continue
                mean = sum(seconds) / len(seconds)
                kinds = {k: sum(c[k] for c in counts) / len(counts) for k in counts[0]}
                row = dict(method=method, mm=mm, batch=b, seconds_per_batch=mean, seconds=seconds,
                           seconds_per_chunk=mean / b, ms_per_frame=1000 * mean / (b * gt.shape[1]),
                           calls_per_batch=kinds, peak_gib=peak)
                report["rows"][f"{method} {mm}mm B{b}"] = row
                text = ", ".join(f"{k} {v:g}" for k, v in kinds.items() if v)
                print(f"{method:13s} {mm:3d} mm  B {b:3d}: {mean:8.2f} s/batch  {mean / b:7.2f} s/chunk  "
                      f"{row['ms_per_frame']:7.2f} ms/frame  calls/batch: {text}  peak {peak:.2f} GiB", flush=True)
                args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
                args.out.expanduser().write_text(json.dumps(report, indent=1))
        for h in calls.handles:
            h.remove()
        del model
        if "cuda" in device:
            torch.cuda.empty_cache()
    print("written", args.out.expanduser())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
