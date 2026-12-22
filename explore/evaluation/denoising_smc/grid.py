"""The particle grid of anneal_denoise.py on VALIDATION: each setting (E, K) against (32, 8), paired per chunk, raw
anneal (Karcher mean of the K kept particles) without any filter. Rule (in anneal_denoise.py, fixed before the grid):
the cheapest setting whose paired MPJPE is within 0.3 mm of (32, 8) at both levels is taken.

Run from the root (Mac; the runs' particles copied from where they ran):
    PYTHONPATH=src python explore/evaluation/denoising_smc/grid.py ~/data/experiments/denoising/smc_p1_e1 \\
        ~/data/experiments/denoising/smc_p1_e8 ~/data/experiments/denoising/smc_p1_e16
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anneal_denoise import karcher, to_body  # noqa: E402

from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences  # noqa: E402
from hp.evaluation.denoising_results import paired  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

BASE = Path("~/data/experiments/denoising/smc_accel").expanduser()  # (E, K) = (32, 8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path, help="output folders of anneal_denoise.py")
    parser.add_argument("--levels", type=int, nargs="+", default=[40, 100])
    args = parser.parse_args()
    from anneal_denoise import PRIOR
    own = joints_of(load_model(PRIOR, device="cpu"))
    gt, _ = sequences("valid", n_valid=200)
    body = Body(device="cpu")
    for mm in args.levels:
        noisy = noisy_joints(gt_joints(gt, body), mm / 1000)
        errors, cost = {}, {}
        for run in [BASE, *args.runs]:
            file = run.expanduser() / f"valid_{mm}mm.pt"
            if not file.is_file():
                print(f"  {file} is missing")
                continue
            saved = torch.load(file, weights_only=True)
            label = f"({saved.get('n_explore', 32)}, {saved.get('n_particles', 8)})"
            pred = to_body(karcher(saved["particles"].double()), own).view(*gt.shape[:2], 21, 3, 3)
            m = metrics(pred.float(), gt, noisy, body)
            errors[label] = {key: m[key].mean(1) for key in ("mpjpe", "mpvpe")}
            cost[label] = saved["seconds"] / len(gt)
        print(f"== validation, 200 chunks, {mm} mm, raw anneal; MPJPE / MPVPE (mm), paired - (32, 8) [95% CI] ==")
        for label, e in errors.items():
            line = f"  {label:9s} {e['mpjpe'].mean():6.2f} / {e['mpvpe'].mean():6.2f}  {cost[label]:6.1f} s/chunk"
            if label != "(32, 8)" and "(32, 8)" in errors:
                for key in ("mpjpe", "mpvpe"):
                    p = paired(e[key], errors["(32, 8)"][key])
                    line += f"  {key} {float(p['mean']):+.2f} [{float(p['lo']):+.2f}, {float(p['hi']):+.2f}]"
            print(line, flush=True)


if __name__ == "__main__":
    main()
