"""Other priors judge the same particles: how well does each prior's exact log p rank poses that fit the keypoints
alike? The particles are those of explore/hmr/anneal_oracle.py (kx123 at t050, K = 8 per image, seeds 0, 1, 2, on
the 3DPW validation set or the synthetic set); every judge scores all of them and the ground truth pose of each image
with RSGM.log_prob. A diagnostic; it chooses nothing.

Per judge: the rank correlation of -log p with PA-MPJPE over the K of an image; the error of the particle with the
highest log p against one fit (the mean of the K) and against their Karcher mean; how often the ground truth has a
higher log p than all K particles, and log p(ground truth) - the mean log p of the K. Read together:
    the ranking is good on the synthetic set (AMASS poses) and poor on 3DPW: the prior does not know 3DPW's poses;
    poor on both: the K differ where the training poses hold both alternatives, an ambiguity no prior settles;
    the ground truth below the particles: the prior (with the anneal) prefers poses more typical than the truth.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -u explore/hmr/anneal_judges.py --data 3dpw --device cuda:0
    PYTHONPATH=src python explore/hmr/anneal_judges.py --data 3dpw --summary
Reads ~/data/experiments/hmr/select/oracle_<data>.pt, writes judges_<data>.pt next to it (after each judge; a rerun
skips the judges in it).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import MODEL, interval  # noqa: E402
from anneal_study import KX123  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

SELECT = Path("~/data/experiments/hmr/select").expanduser()
BAND = "~/data/experiments/noise_expert/band"
JUDGES = {"kx123": KX123, "s10": MODEL, "kx12": f"{BAND}/kx12", "kx1234": f"{BAND}/kx1234"}


def log_p(model, body_pose: torch.Tensor, batch: int, device: str) -> torch.Tensor:
    """log p [M] (float64, cpu) of body poses [M, 63] (rotation vectors) under the model's joints."""
    own = joints_of(model)
    rot = roma.rotvec_to_rotmat(body_pose.reshape(-1, 21, 3).double())[:, own].to(model.dtype)
    out = []
    with torch.no_grad():
        for lo in range(0, len(rot), batch):
            out.append(model.log_prob(rot[lo:lo + batch].to(device)).float().cpu().double())
    return torch.cat(out)


def summary(oracle: dict, judges: dict):
    err = oracle["pa_mpjpe"]  # [seeds, K, N]
    s, k, n = err.shape
    one, karcher = err.mean(1), oracle["karcher"]
    rank = lambda x: x.argsort(1).argsort(1).double()
    print(f"{oracle.get('data', '3dpw')}: {n} images, seeds {oracle['seeds']}, K = {k} particles of kx123 at t050; "
          "PA-MPJPE, mm")
    print(f"one fit {one.mean():.2f}, Karcher {karcher.mean():.2f}, oracle best {err.min(1).values.mean():.2f}\n")
    print(f"{'judge':8s} {'rho':>5s} {'chosen':>7s}  {'chosen - one fit':>22s}  {'chosen - Karcher':>22s}  "
          f"{'GT top':>6s}  {'GT - mean, nats':>16s}  {'min':>4s}")
    for name, j in judges.items():
        lp = j["particles"]  # [seeds, K, N]
        rho = ((rank(-lp) - (k - 1) / 2) * (rank(err) - (k - 1) / 2)).sum(1) / (k * (k * k - 1) / 12)
        chosen = err.gather(1, lp.argmax(1)[:, None]).squeeze(1)
        top = (j["gt"][None] > lp.max(1).values).double().mean()
        gap = (j["gt"][None] - lp.mean(1)).mean(0).numpy()
        print(f"{name:8s} {rho.mean():5.2f} {chosen.mean():7.2f}  {interval((chosen - one).mean(0).numpy()):>22s}  "
              f"{interval((chosen - karcher).mean(0).numpy()):>22s}  {top:6.2f}  {interval(gap):>16s}  "
              f"{j['seconds'] / 60:4.1f}")
    if "kx123" in judges:
        same = (judges["kx123"]["particles"] - oracle["log_p"]).abs().max()
        print(f"\ncheck: kx123 as judge against the log p of the anneal, largest difference {same:.2e} nats")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", default="3dpw")
    parser.add_argument("--judges", nargs="+", default=list(JUDGES), choices=list(JUDGES))
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--limit", type=int, help="first n poses of each kind (timing and smoke tests only)")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dir", default=str(SELECT), help="where oracle_<data>.pt is and judges_<data>.pt goes")
    args = parser.parse_args()
    folder = Path(args.dir).expanduser()
    oracle = torch.load(folder / f"oracle_{args.data}.pt", weights_only=True)
    path = folder / f"judges_{args.data}.pt"
    judges = torch.load(path, weights_only=True) if path.is_file() else {}
    if args.summary:
        return summary(oracle, judges)
    poses = oracle["body_pose"]  # [seeds, K, N, 63]
    for name in args.judges:
        if name in judges:
            print(f"skip {name} (in {path})", flush=True)
            continue
        model = load_model(Path(JUDGES[name]).expanduser(), device=args.device, weights="weights_ema")
        tic = time.time()
        flat = poses.reshape(-1, 63)[:args.limit]
        particles = log_p(model, flat, args.batch, args.device)
        gt = log_p(model, oracle["gt_body_pose"][:args.limit], args.batch, args.device)
        seconds = time.time() - tic
        print(f"{name}: {len(flat) + len(gt)} poses, {seconds:.1f} s", flush=True)
        if args.limit:
            continue  # timing only: nothing is written
        judges[name] = {"particles": particles.reshape(poses.shape[:3]), "gt": gt, "seconds": seconds}
        torch.save(judges, path)
    if not args.limit:
        summary(oracle, judges)


if __name__ == "__main__":
    main()
