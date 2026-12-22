"""Why does the acceleration anneal (anneal_denoise.py --temporal acceleration) fail on some chunks? A diagnosis on
VALIDATION chunks only, nothing is chosen from it.

The failed chunks of the ws2 run (first 26 chunks at 100 mm, 2026-12-21; the anneal 15-18 mm of MPJPE worse than RSGM
"ours" 1536x6 without filter, elbows and wrists or ankles wrong on 8-18 of 60 frames): each is annealed again with
other seeds and a trace. Per exploring step: the MPJPE of each of the 32 particles against the truth (all frames, and
on the frames that failed in the ws2 run), its objective (the data step's minimum, the SMC potential), and which
particles survive the resampling. Questions: does the failure repeat with other seeds; were there good trajectories
among the 32 that the SMC dropped; does the objective rank the trajectories as the truth does.

Answer (2026-12-21, chunks 2, 1 and 0, seeds 1 and 2): the failure repeats with both seeds within 0.1 mm; the 32
particles agree within 2-3 mm from the 10th exploring step, so the SMC had nothing better to keep. The failed chunks
are the fast ones: the truth's acceleration term is 4000-10600 (median of the 200 chunks 537), the fit's 12-80 times
smaller, so the term oversmooths them; their fit residual is 1.09-1.24 sigma^2 per coordinate against 0.92-1.04 on
the other 21 chunks.

--scales multiplies the weights W of the acceleration term (1 = the run on ws2): does a weaker term repair the fast
chunks without spoiling the slow ones? Per scale, chunk and seed the particles are saved (particles_<scale>_<chunk>_
<seed>.pt, evaluated on the Mac) and the report gets the Karcher MPJPE and the fit residual / sigma^2 per coordinate
on the moving joints (4-21).

Run from the root (Mac, MPS, about 3 minutes per chunk and seed):
    PYTHONPATH=src python explore/evaluation/denoising_smc/failures.py --chunks 2 1 --seeds 1 2 \\
        --out ~/data/experiments/denoising/smc_failures
Weaker term (workstation1, CUDA):
    PYTHONPATH=src python explore/evaluation/denoising_smc/failures.py --chunks 1 2 10 12 18 0 8 14 19 25 \
        --seeds 1 --scales 0.25 0.1 --no-trace --device cuda:0 --out ~/data/experiments/denoising/smc_scale
"""
import argparse
import copy
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import PRIOR, anneal_chunks, karcher, to_body, velocity_precision  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, noisy_joints, sequences  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunks", type=int, nargs="+", required=True, help="indices among the 200 validation chunks")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--mm", type=int, default=100)
    parser.add_argument("--scales", type=float, nargs="+", default=[1.0], help="factors on the weights W")
    parser.add_argument("--no-trace", action="store_true", help="skip the per-step trace")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    gt, names = sequences("valid", n_valid=200)
    body = Body(device="cpu")
    model = load_model(PRIOR, device=args.device)
    own = joints_of(model)
    skeleton = copy.deepcopy(body.skeleton).to(args.device)  # Module.to works in place
    cpu_skeleton = body.skeleton.double()
    inv_var = velocity_precision(gt_joints(gt, body), order=2)
    noisy_all = noisy_joints(gt_joints(gt, body), args.mm / 1000)  # the seeds of the noise are the chunk indices
    true_joints = gt_joints(gt, body).double()
    report = json.loads((out / "report.json").read_text()) if (out / "report.json").is_file() else {}
    sigma = args.mm / 1000
    for scale, c, seed in itertools.product(args.scales, args.chunks, args.seeds):
        y = noisy_all[c:c + 1]
        key = f"{c} seed {seed}" if scale == 1.0 else f"{c} seed {seed} scale {scale:g}"
        if key in report:
            continue
        torch.manual_seed(seed)
        trace = None if args.no_trace else []
        particles = anneal_chunks(model, skeleton, y, sigma, inv_var * scale, order=2, trace=trace).cpu()
        torch.save(particles, out / f"particles_{scale:g}_{c}_{seed}.pt")

        def mpjpe(x):  # rows [P * 60, J, 3, 3] -> per particle and frame [P, 60] (mm)
            pose = to_body(x.cpu().double(), own)
            j = cpu_skeleton(pose.reshape(-1, 21, 3, 3)).reshape(-1, 60, 22, 3)
            return (j - true_joints[c]).norm(dim=-1).mean(-1) * 1000

        steps = []
        for i, t in enumerate(trace or []):
            e = mpjpe(t["x0"])
            entry = dict(step=i, sqrt_s=t["sqrt_s"], refine=t["refine"],
                         mpjpe=e.mean(1).tolist(), objective=t["objective"][:, 0].tolist())
            if "picked" in t:
                entry["picked"] = t["picked"][:, 0].tolist()
            steps.append(entry)
        final = mpjpe(particles.reshape(-1, len(own), 3, 3)).mean(1)
        mean = to_body(karcher(particles.double()), own)
        j = cpu_skeleton(mean)
        e_mean = float((j - true_joints[c]).norm(dim=-1).mean() * 1000)
        residual = float(((j - y[0].double()) ** 2)[:, 4:].mean() / sigma ** 2)
        report[key] = dict(name=names[c], scale=scale, final_particles=final.tolist(), karcher=e_mean,
                           residual=residual, steps=steps)
        line = (f"scale {scale:g} chunk {c} {names[c].split('/')[-1][:32]} seed {seed}: Karcher {e_mean:.1f} mm, "
                f"residual {residual:.3f} sigma^2")
        explore = [st for st in steps if not st["refine"]]
        if explore:
            first, last = explore[0], explore[-1]
            line += (f"; 32 particles at the first exploring step: best {min(first['mpjpe']):.1f}, median "
                     f"{sorted(first['mpjpe'])[16]:.1f}; at the last exploring step: best "
                     f"{min(last['mpjpe']):.1f}, median {sorted(last['mpjpe'])[16]:.1f}, ancestors kept "
                     f"{len(set(last.get('picked', [])))}")
        print(line, flush=True)
        (out / "report.json").write_text(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
