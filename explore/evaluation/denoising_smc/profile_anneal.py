"""Where the time of the SMC denoising anneal goes: anneal_chunks with its `profile` timers, the setting of the test
row (kx123, (E, K) = (1, 1), acceleration term, scale 1), on the first validation chunks with their noise. Speed
only, nothing is evaluated and nothing is chosen from it.

Parts per anneal step (each timed between device synchronizations, which add a little time of their own):
  score + jacobian    the network's score and its Jacobian (jacfwd, 57 tangents)
  tweedie precision   the eigendecomposition of the 57 x 57 Jacobian per frame (float64)
  gn kinematics       per Gauss-Newton pass: the kinematics Jacobian 66 x 57 and the residual
  gn assemble         the normal equations and the blocks of the temporal term (float64)
  gn solve            block Thomas over the 30 pairs of frames (float64)
  gn line search      the cuts of the step through the kinematics and the objective
  resample + noise    the rest of a step: the answers, SMC weights, noise for the next level
The total is the wall time of the whole call; "other" is what the parts do not cover (outside the loop).

Per block solver (--solvers, block_solve.py), noise level and batch size B: chunks 0 ... B-1; one untimed warm-up
batch of one chunk first.

Run from the root (workstation1, one free GPU):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python \\
        explore/evaluation/denoising_smc/profile_anneal.py --device cuda:0 \\
        --out ~/data/experiments/denoising/profile_ws1.json
Smoke (Mac): --device mps --levels 100 --batches 1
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
from anneal_denoise import CHOSEN, anneal_chunks, velocity_precision  # noqa: E402
from benchmark import KX123, sync  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, noisy_joints, sequences  # noqa: E402
from hp.models.io import load_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, nargs="+", default=[40, 100])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 10, 30], help="chunks per batch")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--solvers", nargs="+", default=["thomas"], choices=["thomas", "thomas32", "cr64", "cr32"],
                        help="block solves of the Gauss-Newton step to time (block_solve.py)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    device = args.device
    gt_all, _ = sequences("valid", n_valid=200)
    gt = gt_all[:max(args.batches)]
    cpu_body = Body(device="cpu")
    body = Body(device=device)
    skeleton = body.skeleton.to(device)
    inv_var = velocity_precision(gt_joints(gt_all, cpu_body), order=2)
    model = load_model(KX123, device=device)
    settings = dataclasses.replace(CHOSEN, particles=1, explore_particles=1)
    report = dict(device=torch.cuda.get_device_name(torch.device(device)) if "cuda" in device else device,
                  torch=torch.__version__, host=platform.node(), rows={})
    warm = noisy_joints(gt_joints(gt[:1], cpu_body), 0.1)
    torch.manual_seed(0)
    anneal_chunks(model, skeleton, warm.to(device), 0.1, inv_var, s=settings, order=2)
    for solver in args.solvers:
        for mm in args.levels:
            sigma = mm / 1000
            noisy = noisy_joints(gt_joints(gt, cpu_body), sigma)
            for b in args.batches:
                profile = {}
                torch.manual_seed(0)
                sync(device)
                t0 = time.perf_counter()
                anneal_chunks(model, skeleton, noisy[:b].to(device), sigma, inv_var, s=settings, order=2,
                              profile=profile, solver=solver)
                sync(device)
                total = time.perf_counter() - t0
                profile["other"] = total - sum(profile.values())
                key = f"{mm}mm B{b}" if solver == "thomas" else f"{solver} {mm}mm B{b}"
                report["rows"][key] = dict(solver=solver, mm=mm, batch=b, total=total, parts=profile)
                print(f"== {solver}, {mm} mm, B {b}: {total:.2f} s per batch, {total / b:.3f} s per chunk ==",
                      flush=True)
                for name, sec in sorted(profile.items(), key=lambda kv: -kv[1]):
                    print(f"  {name:20s} {sec:8.3f} s  {100 * sec / total:5.1f} %", flush=True)
                if args.out:
                    args.out.expanduser().parent.mkdir(parents=True, exist_ok=True)
                    args.out.expanduser().write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
