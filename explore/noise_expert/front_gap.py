"""The validation metric of the noise-expert line: the gap of a row to s10's own front at the same APD
(docs/noise_expert_plan.md, "Validation metric: the gap to s10's front"). It is computed for every validation row
that has a per-pose cache, and its ranking is checked against the test (Kendall tau). From the root:

    PYTHONPATH=src python explore/noise_expert/front_gap.py [--rows kx123:t14 ...]

Rows are cache labels without the split tag and point (e.g. `kx123` for `valid/kx123_S1_t91r5`).
"""
import argparse
from pathlib import Path

import numpy as np
import optuna
import torch
from scipy.stats import kendalltau

CACHE = Path("~/data/experiments/completion/cache").expanduser()
OPTUNA = Path("~/data/experiments/completion/optuna").expanduser()
STUDIES = ["rsgm_inpaint_mean_apd_rdw_b0", "rsgm_inpaint_mean_apd_rdw_b0_wide"]
OCC = ["left_leg", "legs", "arms", "trunk"]
ANCHOR = {"t91r5": ("rsgm_inpaint_mean_apd_rdw_b0", 91), "t14": ("rsgm_inpaint_mean_apd_rdw_b0_wide", 14)}
ROWS = ["s10", "ft_t0.03", "kx12", "kx123", "kx123b", "kx1234", "kxp"]
SPARSE = 0.25  # cm between front points


def trials():
    """(study, number) -> (mean, APD, best of 10) of every finished s10 trial."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = {}
    for name in STUDIES:
        study = optuna.load_study(study_name=name, storage=f"sqlite:///{OPTUNA / name}.db")
        for t in study.trials:
            if t.values:
                best = np.mean([t.user_attrs[f"{o}_mpvpe_min"] for o in OCC])
                out[name, t.number] = (t.values[0], t.values[1], best)
    return out


def front(points, k):
    """The front of (metric k ↓, APD ↑) as (APD, value) sorted by APD."""
    rows, low = [], np.inf
    for p in sorted(points, key=lambda p: -p[1]):
        if p[k] < low:
            rows.append((p[1], p[k]))
            low = p[k]
    return np.array(sorted(rows))


def at(fr, a):
    """Linear between front points, constant below the lowest APD (np.interp also holds the top value)."""
    return np.interp(a, fr[:, 0], fr[:, 1])


def sparse(fr, a0, a1):
    lo, hi = min(a0, a1), max(a0, a1)
    inside = fr[(fr[:, 0] >= lo) & (fr[:, 0] <= hi), 0]
    knots = np.concatenate([[fr[fr[:, 0] <= lo, 0].max(initial=lo)], inside, [fr[fr[:, 0] >= hi, 0].min(initial=hi)]])
    return np.diff(knots).max(initial=0) > SPARSE


def per_pose(row):
    """[poses] mean over hypotheses and occlusions, best of 10, APD (cm)."""
    m, b, a = [], [], []
    for o in OCC:
        v = torch.load(CACHE / row / f"{o}_metrics.pt", weights_only=True)["plain"]
        e = v["mpvpe"].double()
        e = e * 1000 if e.mean() < 10 else e
        apd = v["apd"].double()
        m.append(e.mean(1))
        b.append(e.min(1).values)
        a.append(apd * 100 if apd.mean() < 1 else apd)
    return [torch.stack(x).mean(0).numpy() for x in (m, b, a)]


def score(row, base, F, G, a0, n_boot=2000, seed=0):
    d = [r - s for r, s in zip(row, base)]

    def s_of(idx):
        dm, db, da = (x[idx].mean() for x in d)
        gm = dm - (at(F, a0 + da) - at(F, a0))
        gb = db - (at(G, a0 + da) - at(G, a0))
        return gm, gb, (gm + gb) / 2

    n = len(d[0])
    gm, gb, s = s_of(np.arange(n))
    rng = np.random.default_rng(seed)
    boot = np.array([s_of(rng.integers(0, n, n))[2] for _ in range(n_boot)])
    da = d[2].mean()
    return dict(dm=d[0].mean(), db=d[1].mean(), da=da, gm=gm, gb=gb, s=s, lo=np.quantile(boot, 0.025),
                hi=np.quantile(boot, 0.975), sparse=sparse(F, a0, a0 + da) or sparse(G, a0, a0 + da))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="*", default=[], help="extra rows as label:point, e.g. kx123:t14")
    args = p.parse_args()
    tr = trials()
    F, G = front(tr.values(), 0), front(tr.values(), 2)
    wanted = [(r, "t91r5") for r in ROWS] + [("ft_t0.03", "t14")] + [tuple(x.split(":")) for x in args.rows]
    print("validation (1000 poses); Δ against s10 at the same point; gaps against s10's front at the same APD; mm, cm")
    print("| row | point | Δ mean | Δ best10 | Δ APD | gap mean | gap best10 | S [95%] | test mean | test best10 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    res = {}
    for row, point in wanted:
        valid = CACHE / "valid" / f"{row}_S1_{point}"
        if not valid.exists():
            print(f"| {row} | {point} | not on the Mac |")
            continue
        a0 = tr[ANCHOR[point]][1]
        r = score(per_pose(f"valid/{row}_S1_{point}"), per_pose(f"valid/s10_S1_{point}"), F, G, a0)
        test = CACHE / f"{row}_T_{point}"
        tm = tb = None
        if test.exists():
            m, b, _ = per_pose(f"{row}_T_{point}")
            tm, tb = m.mean(), b.mean()
        res[row, point] = (r, tm, tb)
        flag = " (sparse front)" if r["sparse"] else ""
        print(f"| {row} | {point} | {r['dm']:+.2f} | {r['db']:+.2f} | {r['da']:+.3f} | {r['gm']:+.2f} | {r['gb']:+.2f} | "
              f"{r['s']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]{flag} | "
              f"{'' if tm is None else f'{tm:.2f}'} | {'' if tb is None else f'{tb:.2f}'} |")
    rows = [k for k in res if k[1] == "t91r5" and res[k][1] is not None]
    raw = {k: per_pose(f"valid/{k[0]}_S1_{k[1]}")[0].mean() for k in rows}
    for name, key in (("S", lambda k: res[k][0]["s"]), ("gap mean", lambda k: res[k][0]["gm"]),
                      ("raw validation mean", lambda k: raw[k])):
        tm = kendalltau([key(k) for k in rows], [res[k][1] for k in rows])[0]
        tb = kendalltau([key(k) for k in rows], [res[k][2] for k in rows])[0]
        print(f"Kendall tau at t91r5 over {len(rows)} rows, {name} against test mean {tm:+.2f}, test best10 {tb:+.2f}")


if __name__ == "__main__":
    main()
