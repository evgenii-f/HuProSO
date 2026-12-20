"""How the denoising loss behaves at small noise, on a log grid of t (a question for the bands of the k-expert plan,
docs/noise_expert_plan.md). t log-uniform on [0.002, 0.3]; per bin of log t:

- the loss of fact_RDW s10 on training poses (c10; also ft - s10 there, paired) and on validation poses, and their gap (valid - train: the part of
  the loss that does not generalize);
- the paired difference expert - s10 on validation poses (the same x_t and target for both, so the noise of the
  target cancels), for the fine-tuned expert (ft) and the scratch expert, and for ft on the far and the near quarter
  of the 1000 validation poses of the completion protocol (whole-pose distance to the c10 training poses, from
  explore/evaluation/data_coverage/coverage.py).

No test poses. From the root:

    PYTHONPATH=src python explore/noise_expert/loss_by_log_t.py --draws 8000
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from hp.evaluation.completion import KEEP, valid_poses
from hp.evaluation.data import load_reference
from hp.models import igso3
from hp.models.io import load_model
from hp.models.rsgm import exp_frame

EXP = Path("~/data/experiments").expanduser()
BASE = EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001"
EXPERTS = {"ft": EXP / "noise_expert/rsgm_posedflow_expert_ft_s10/run_0001",
           "scratch": EXP / "noise_expert/rsgm_posedflow_expert_s10/run_0001"}
COVERAGE = EXP / "data_coverage/coverage.pt"
T_LO, T_HI, BINS = 0.002, 0.3, 12


def losses(models, x0, t, g):
    """Per draw the loss of every model at the same x_t and target."""
    base = models["s10"]
    s = base.joint_s(t)
    omega = base.angles.sample(s, g)
    axis = igso3.random_axes((len(t), base.num_joints), g)
    xt = exp_frame(x0, omega[..., None] * axis)
    std = base.std(t)
    target = std[:, None, None] * igso3.d_log_density(omega, s)[..., None] * axis
    out = {}
    with torch.no_grad():
        for name, m in models.items():
            score = m.score(xt.to(m.dtype), t.to(m.dtype)).double()
            out[name] = ((score * std[:, None, None] - target) ** 2).sum(dim=(1, 2))
    return out


def draw(models, poses, n, g, batch=4000):
    """n draws with t log-uniform; returns t and the losses per model."""
    ts, ls = [], {k: [] for k in models}
    for start in range(0, n, batch):
        k = min(batch, n - start)
        idx = torch.randint(len(poses), (k,), generator=g)
        t = torch.exp(np.log(T_LO) + (np.log(T_HI) - np.log(T_LO)) * torch.rand(k, dtype=torch.float64, generator=g))
        out = losses(models, poses[idx].double(), t, g)
        ts.append(t)
        for name in models:
            ls[name].append(out[name])
        if start == 0:
            ls.setdefault("_idx", []).append(idx)
        else:
            ls["_idx"].append(idx)
    return torch.cat(ts), {k: torch.cat(v) for k, v in ls.items()}


def ci(d):
    h = 1.96 * d.std() / len(d) ** 0.5
    return f"{d.mean():+.3f} ±{h:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=8000, help="draws per bin and split")
    args = parser.parse_args()
    models = {"s10": load_model(BASE, device="cpu", weights="weights_ema").eval()}
    models |= {k: load_model(v, device="cpu", weights="weights_ema").eval() for k, v in EXPERTS.items()}
    g = torch.Generator().manual_seed(0)
    train = load_reference("train", "~/data/AMASS_rotations_posedflow_c10", "posedflow")
    valid = valid_poses(n=1000, seed=0)[:, KEEP]  # the 19 joints of the model
    print(f"train {tuple(train.shape)}, valid {tuple(valid.shape)}", flush=True)
    if valid.shape[1] != train.shape[1]:
        raise SystemExit(f"joint layouts differ: valid {valid.shape}, train {train.shape}")
    dist = torch.load(COVERAGE, weights_only=False)["angle"][("valid", "pose", "c10")].numpy()
    q = np.searchsorted(np.quantile(dist, [0.25, 0.75]), dist)  # 0 near quarter, 2 far quarter

    n = args.draws * BINS
    t_tr, l_tr = draw(models, train, n, g)
    t_va, l_va = draw(models, valid, n, g)
    edges = np.exp(np.linspace(np.log(T_LO), np.log(T_HI), BINS + 1))
    far = torch.as_tensor(q[l_va["_idx"].numpy()] == 2)
    near = torch.as_tensor(q[l_va["_idx"].numpy()] == 0)
    print(f"\nloss of s10 (std weighting, sum over 19 joints x 3), and expert - s10 paired on validation poses with a 95% "
          f"interval; {args.draws} draws per bin and split\n")
    print("| t bin | s | s10 train | s10 valid | valid - train | ft - s10 | ft - s10, far quarter | ft - s10, near quarter "
          "| scratch - s10 | ft - s10, train |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for lo, hi in zip(edges[:-1], edges[1:]):
        mt = (t_tr >= lo) & (t_tr < hi)
        mv = (t_va >= lo) & (t_va < hi)
        s_mid = float(models["s10"].s(torch.tensor(np.sqrt(lo * hi), dtype=torch.float64)))
        d_ft = l_va["ft"] - l_va["s10"]
        d_sc = l_va["scratch"] - l_va["s10"]
        cells = [f"[{lo:.4f}, {hi:.4f})", f"{s_mid:.5f}", f"{l_tr['s10'][mt].mean():.3f}", f"{l_va['s10'][mv].mean():.3f}",
                 f"{l_va['s10'][mv].mean() - l_tr['s10'][mt].mean():+.3f}", ci(d_ft[mv]), ci(d_ft[mv & far]),
                 ci(d_ft[mv & near]), ci(d_sc[mv]), ci((l_tr["ft"] - l_tr["s10"])[mt])]
        if hi > 0.15:
            cells[5] += " (beyond training)"
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
