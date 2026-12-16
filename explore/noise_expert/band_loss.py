"""The paired denoising loss of the experts of small noise and their base, by band of the Brownian time s (step 1 of
docs/noise_expert_plan.md; reported, not used for any choice). Validation poses, t uniform on [0.002, 0.15] (the
experts' training range); the same draws of x_t and target for every model, so the differences are paired and the
noise of the target cancels. From the root:

    python explore/noise_expert/band_loss.py --draws 40000 --device cpu
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hp.evaluation.data import load_reference  # noqa: E402
from hp.models import igso3  # noqa: E402
from hp.models.io import load_model  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402

EXP = Path("~/data/experiments").expanduser()
BASE = EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
EXPERTS = {name: EXP / f"noise_expert/rsgm_posedflow_{name}_s10/run_0001" for name in ("expert", "expert_ip", "expert_ft")}
BANDS = [0.0, 0.001, 0.004, 0.01, 0.04, 1.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=40_000)
    parser.add_argument("--batch", type=int, default=4000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    base = load_model(BASE, device=args.device, weights="weights_ema")
    models = {"fact_RDW s10": base} | {k: load_model(v, device=args.device, weights="weights_ema") for k, v in EXPERTS.items()}
    valid = load_reference("valid", "~/data/AMASS_rotations_posedflow_c10", "posedflow").double()
    g = torch.Generator().manual_seed(0)
    losses = {k: [] for k in models}
    s_all = []
    for start in range(0, args.draws, args.batch):
        n = min(args.batch, args.draws - start)
        x0 = valid[torch.randint(len(valid), (n,), generator=g)]
        t = 0.002 + (0.15 - 0.002) * torch.rand(n, dtype=torch.float64, generator=g)
        s = base.joint_s(t)
        omega = base.angles.sample(s, g)
        axis = igso3.random_axes((n, base.num_joints), g)
        xt = exp_frame(x0, omega[..., None] * axis)
        std = base.std(t)
        target = std[:, None, None] * igso3.d_log_density(omega, s)[..., None] * axis
        s_all.append(s[:, 0])
        for name, model in models.items():
            with torch.no_grad():
                out = model.score(xt.to(args.device, model.dtype), t.to(args.device, model.dtype)).double().cpu()
            losses[name].append(((out * std[:, None, None] - target) ** 2).sum(dim=(1, 2)))
    s_all = torch.cat(s_all)
    losses = {k: torch.cat(v) for k, v in losses.items()}
    ref = losses["fact_RDW s10"]
    names = list(EXPERTS)
    print(f"validation, {args.draws} draws, t uniform on [0.002, 0.15]; loss of the base, and expert - base with a 95% "
          f"interval (paired)\n")
    print("| s band | draws | fact_RDW s10 | " + " | ".join(f"{n} - base" for n in names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (s_all >= lo) & (s_all < hi)
        if not m.any():
            continue
        cells = []
        for n in names:
            d = losses[n][m] - ref[m]
            half = 1.96 * d.std() / m.sum() ** 0.5
            cells.append(f"{d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}]")
        print(f"| [{lo}, {hi}) | {int(m.sum())} | {ref[m].mean():.2f} | " + " | ".join(cells) + " |")
    cells = []
    for n in names:
        d = losses[n] - ref
        half = 1.96 * d.std() / len(d) ** 0.5
        cells.append(f"{d.mean():+.3f} [{d.mean() - half:+.3f}, {d.mean() + half:+.3f}]")
    print(f"| all | {len(ref)} | {ref.mean():.3f} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
