"""Gate 1 (2026-11-29, validation only): RSGM's own SDS (rsgm_complete) with the settings of the hybrid, one setting
per model, no search. Question: does own SDS carry the per-axis gain of the hybrid when its settings are aligned?

Settings: start="noise" (DPoser's start), scale="std", lr 0.1, 2 x 100 steps, data / prior weights 100 / 0.1, the
t window = the RSGM times the hybrid maps DPoser's t 0.15 and 0.05 to (rsgm_hat: s = mean_j s_dp_j / c_j), linear in
RSGM time in between (the hybrid's map is not linear: an approximation). 500 validation poses (valid_poses), K = 10,
the four occlusions, together=True.

References (hybrid, same 500 poses, seed 10): fact_NA_x 81.1 / 4.36 / 53.1, fact_NA 86.2 / 4.74 / 55.1,
fact_RDW 92.9 / 5.66.
Rule, written before the run: fact_NA_x mean <= 83 mm at APD >= 4.2 cm -> own SDS carries the gain, the problem was
the setup; mean >= 90 mm -> the chart (or something else in the procedure) matters, gate 2; in between, open.
fact_RDW must be near its hybrid (92.9, within ~2 mm) or the gate is not working.

Run from the root (about 1.5 minutes on the Mac, MPS); its output of 2026-11-29 is
~/data/experiments/factorial/own_sds_gate_s10.txt:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/own_sds_gate.py [fact_NA_x fact_NA fact_RDW]
"""
import sys, time, torch
from hp.evaluation.completion import Body, build, metrics, run, summary, valid_poses, OCCLUSIONS

DEVICE = "mps"
N, K = 500, 10
RUNS = {m: f"~/data/experiments/factorial/rsgm_posedflow_{m}_s10/run_0001" for m in ("fact_NA_x", "fact_NA", "fact_RDW")}
dp = build(dict(run="~/data/experiments/full/dposer_posedflow_s10/run_0001"), "cpu")
std = dp.data_std.view(19, 3).double().cpu()


def mapped_t(rs, td):
    a, sd = dp.marginal(torch.tensor([td]))
    s_dp = ((sd / a).double().cpu() * std).pow(2).mean(1)
    c = torch.ones(19, dtype=torch.float64) if rs.joint_scale is None else rs.joint_scale.double().cpu()
    return rs.t_of_s((s_dp / c).mean().reshape(1)).item()


gt, body = valid_poses(n=N), Body()
for name in sys.argv[1:] or RUNS:
    rs = build(dict(run=RUNS[name]), DEVICE)
    rs_cpu = build(dict(run=RUNS[name]), "cpu")
    t_max, t_min = mapped_t(rs_cpu, 0.15), mapped_t(rs_cpu, 0.05)
    opts = dict(start="noise", scale="std", lr=0.1, iterations=2, steps_per_iter=100, t_max=t_max, t_min=t_min)
    t0, row, means, apds, mins = time.time(), [], [], [], []
    for occ in OCCLUSIONS:
        pred = run(rs, gt, occ, k=K, together=True, progress=False, prior=opts, method="dposer")
        s = summary(metrics(pred, gt, occ, body))
        means.append(s["mpvpe_mean"]); apds.append(s["apd"]); mins.append(s["mpvpe_min"])
        row.append(f"{occ} {s['mpvpe_mean']:.1f}/{s['apd']:.2f}/{s['mpvpe_min']:.1f}")
    avg = lambda v: sum(v) / len(v)
    print(f"{name} t {t_max:.4f}->{t_min:.4f} ({time.time() - t0:.0f}s): " + " | ".join(row)
          + f" || mean {avg(means):.1f} / {avg(apds):.2f} / {avg(mins):.1f}", flush=True)
