"""Does the average of the scores of several cascades fit held-out poses better than kx123? Level 0 of the ensemble
pilot (agreed with the user on 2026-12-27): the DSM loss per band, minutes on the Mac, before any procedure.

The average acts only below t 0.06: every cascade here has kx123's bands (experts on t below 0.006 / 0.02 / 0.06)
and the base s10 above. For an average of K members the loss splits exactly into

    loss(average) = mean of the members' losses - spread,   spread = mean_i |s_i - s_mean|^2 (scaled as the loss),

so an ensemble gains over its average member by the spread alone; the spread is printed as "members - ensemble".

Metric: the DSM loss per band, as dsm_bands.py (the same draws for every row, 4 log-spaced times per band, paired per
pose, 2000 bootstrap draws). Sets: 3000 training poses (reported only), V4 (1000 validation poses), 3DPW validation
(1000). The AMASS test is not used.

Round 1 (--round 1; ran 2026-12-27): seed copies of kx123's recipe, g3_1024x2_d01_s10 and _s11 of the expert grid;
ens2 = kx123 + g3_s11, ens3 = kx123 + g3_s10 + g3_s11. Rule: 3DPW at least 2% lower than kx123 with the interval
below 0 in 2 of 3 bands, V4 no band with the interval above 0. Result: both fail; every change is under 0.4%, as the
copies differ by under 0.3% of the loss.

Round 2 (default; written 2026-12-27 before the members were trained): members that differ more, trained by
scripts/train_rsgm_posedflow.py into ~/data/experiments/noise_expert/ensemble and joined with s10 by
scripts/make_band_model.py (ensemble_chain.sh): scr_s20 / scr_s21 (experts from scratch, seeds 20 / 21) and bag_s20 /
bag_s21 (kx123's recipe on a random half of the training poses). Ensembles: scr2 = scr_s20 + scr_s21, bag2 = bag_s20 +
bag_s21, scr2k = scr2 + kx123, bag2k = bag2 + kx123, all5 = the four + kx123.
Rule: an ensemble passes to level 1 if, on 3DPW validation, its loss is lower than kx123's by at least 1% with the
95% interval below zero in at least 2 of the 3 bands, and on V4 no band is worse than kx123's by more than 0.5% (the
upper end of the interval). Among those that pass, the largest mean gain on 3DPW over the three bands goes on; within
0.5% of it, the one with fewer members (cheaper). 1% is about a tenth of kx123's excess over s10 on 3DPW (8-10% in the
two upper bands) and over three times the difference between seed copies; on V4 the DSM loss says little about
completion (kx123 and s10 differ by under 1% there and by 1.5 mm in completion), so V4 only guards against a clear loss.
Result (2026-12-27): every ensemble fails; scr2k and all5 pass 1 of 3 bands. Bagged members barely differ from kx123
(spread about 0.1%); scratch members differ (spread 1-2%) but each fits 3DPW worse.

Level 1 (written 2026-12-27 before the run): all5 alone goes through the real procedures, outside the level-0 rule, by
the user's decision (the DSM loss on 3DPW may not tell how the procedures go). Run by band_valid.sh with PART=l1:
completion on V4 at s10's points t14 and t91r5, generation with the own sampler and ode_sde. all5 goes to level 2
(PART=l2: denoising and HMR, judged by the loose rule used for kx123_b1536) if
  - completion h = (dmean + dbest)/2 is at most -0.5 mm against kx123 at t14 or at t91r5, with the interval below 0, or
  - FID_val is lower than kx123's by at least 0.0025 (own sampler against kx123 on ws1, 0.0359; ode_sde against
    kx123 on the Mac, 0.0339);
and nothing is clearly worse: h at most +0.5 mm at both points, W at most +0.10 degrees in both samplers.
Result (validation): completion h -1.45 +- 0.23 mm at t14 and -0.65 +- 0.14 at t91r5, generation unchanged; passes.
Level 2 (after the fix 050d0b7 of the anneal's band split): denoising and HMR unchanged (|d| <= 0.05 mm).

Level 1b (written 2026-12-28 before the runs): which members carry all5's gain in completion. scr2k and bag2k (each
three members per band) on completion only (band_valid.sh PART=completion), V4 at t14 and t91r5. The row for the test:
of scr2k and bag2k, the one with fewer members that has h <= -1.0 mm at t14 with the interval below 0 and h <= 0 at
t91r5 (both have three members: the lower h at t14 then); if neither, all5. The test is run once, of that row only.
Result: scr2k h -1.37 +- 0.33 (t14), -0.60 +- 0.21 (t91r5); bag2k 0.00, -0.03; scr2k is the row. The scratch
members carry the gain.

Level 1c (written 2026-12-28 before the runs; ensemble_night.sh, workstation1, both GPUs):
  - TEST of scr2k, once (picked by the user, option A), all four tasks (band_test.sh), with its validation on
    generation, denoising and HMR alongside; the test is reported with that validation, by the loose rule.
  - Which part of the gain is the averaging, on completion (V4, t14 and t91r5), descriptive: scr_s20 alone (one
    member, kx123's cost), scr2 (scr_s20 + scr_s21, no kx123), scr4k (four scratch cascades, seeds 20-23, + kx123:
    as many members as all5). Every row runs whatever the rules say; they only mark candidates for a later test,
    and the user decides on the table. The margins are about the noise of a difference of two rows (+-0.3 mm at
    t14), so a row is not lost by a hair: scr_s20 (cheaper) is a candidate in place of scr2k if its h at t14 is at
    most 0.5 mm above scr2k's and at most 0 at t91r5, with the interval below 0 at t14. scr4k (costlier) is a
    candidate if its h at t14 is at least 0.3 mm below scr2k's.
  - scr2k_b1536: scr2k's experts over RSGM 1536x6, whose base gave kx123_b1536 the lower FID_val; validation on the
    four tasks by the loose rule against kx123. A candidate for its own test if its completion h at t14 is at most
    0.5 mm above scr2k's and FID_val is lower than kx123's by 0.0025 or more in at least one sampler and not higher in
    the other (kx123_b1536 had -0.0031 and -0.0028), with nothing worse by the loose rule.

    PYTHONPATH=src python explore/noise_expert/ensemble_bands.py [--round 1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsm_bands import BANDS, DEV, EXP, PER_BAND, band_times, draws, per_pose_loss  # noqa: E402

from hp.evaluation import pareto as P  # noqa: E402
from hp.evaluation.completion import KEEP, test_poses, valid_poses  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from hp.models.io import load_model  # noqa: E402

GRID = EXP / "noise_expert/grid/composites"
ENS = EXP / "noise_expert/ensemble/composites"
BASE = {"s10": EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001", "kx123": EXP / "noise_expert/band/kx123"}
ROUNDS = {
    1: ({"g3_s10": GRID / "g3_1024x2_d01_s10", "g3_s11": GRID / "g3_1024x2_d01_s11"},
        {"ens2": ("kx123", "g3_s11"), "ens3": ("kx123", "g3_s10", "g3_s11")},
        dict(gain=0.02, v4=lambda lo, hi: lo <= 0, v4_text="no band with the interval above 0")),
    2: ({m: ENS / m for m in ("scr_s20", "scr_s21", "bag_s20", "bag_s21")},
        {"scr2": ("scr_s20", "scr_s21"), "bag2": ("bag_s20", "bag_s21"),
         "scr2k": ("scr_s20", "scr_s21", "kx123"), "bag2k": ("bag_s20", "bag_s21", "kx123"),
         "all5": ("scr_s20", "scr_s21", "bag_s20", "bag_s21", "kx123")},
        dict(gain=0.01, v4=lambda lo, hi: hi <= 0.005, v4_text="no band's upper end above +0.5%")),
}
NEED, TIE = 2, 0.005
PDW, V4 = "3DPW valid (1000)", "V4 (1000)"


class Average:
    """The mean of the members' scores (the only method per_pose_loss calls)."""

    def __init__(self, members):
        self.members = members

    def score(self, x, t):
        return sum(m.score(x, t) for m in self.members) / len(self.members)


def pose_sets():
    rng = np.random.default_rng(0)
    train = load_reference("train", P.ROTATIONS, "posedflow")
    sets = {"train (3000)": train[rng.choice(len(train), 3000, replace=False)]}
    del train
    sets[V4] = torch.as_tensor(valid_poses("~/data/AMASS_rotations_v4", 1000)).float()[:, KEEP]
    sets[PDW] = torch.as_tensor(test_poses("~/data/AMASS_rotations_3dpw_valid", None)).float()[:, KEEP]
    return {k: v.contiguous().double() for k, v in sets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--round", type=int, choices=sorted(ROUNDS), default=2)
    args = parser.parse_args()
    singles, ensembles, rule = ROUNDS[args.round]
    models = {k: load_model(p, DEV, "weights_ema") for k, p in {**BASE, **singles}.items()}
    models.update({k: Average([models[m] for m in v]) for k, v in ensembles.items()})
    sets = pose_sets()
    boot = np.random.default_rng(1)
    verdict = {}
    for name, x0 in sets.items():
        loss = {m: np.zeros((len(BANDS), len(x0))) for m in models}
        for b, (lo, hi) in enumerate(BANDS):
            for k, t in enumerate(band_times(lo, hi)):
                xt, target, std = draws(models["s10"], x0, t, seed=1000 * b + k)
                for m, model in models.items():
                    loss[m][b] += per_pose_loss(model, xt, target, std, t) / PER_BAND
        idx = boot.integers(0, len(x0), (2000, len(x0)))
        ref = loss["kx123"]
        print(f"\n{name}: DSM loss per band; rows minus kx123 (mean [95%], % of kx123's loss); s10 for reference\n")
        print("| row | " + " | ".join(f"[{lo}, {hi})" for lo, hi in BANDS) + " |")
        print("|---|" + "---|" * len(BANDS))
        print("| kx123 (loss) | " + " | ".join(f"{ref[b].mean():.3f}" for b in range(len(BANDS))) + " |")
        for m in models:
            if m == "kx123":
                continue
            cells = []
            for b in range(len(BANDS)):
                d = loss[m][b] - ref[b]
                lo_, hi_ = np.quantile(d[idx].mean(1), [0.025, 0.975])
                rel = d.mean() / ref[b].mean()
                cells.append(f"{d.mean():+.3f} [{lo_:+.3f}, {hi_:+.3f}] ({100 * rel:+.1f}%)")
                if m in ensembles:
                    verdict.setdefault(m, {}).setdefault(name, []).append(
                        (rel, lo_ / ref[b].mean(), hi_ / ref[b].mean()))
            print(f"| {m} | " + " | ".join(cells) + " |")
        print("\nspread (mean of the members' losses minus the ensemble's, % of kx123's loss):")
        for m, members in ensembles.items():
            spread = [(np.mean([loss[i][b].mean() for i in members]) - loss[m][b].mean()) / ref[b].mean()
                      for b in range(len(BANDS))]
            print(f"  {m:6s} " + "  ".join(f"{100 * s:.2f}%" for s in spread))
    print(f"\nRule (3DPW: at least {NEED} of 3 bands >= {100 * rule['gain']:g}% lower with the interval below 0; "
          f"V4: {rule['v4_text']}):")
    passed = {}
    for m, by_set in verdict.items():
        wins = sum(rel <= -rule["gain"] and hi < 0 for rel, lo, hi in by_set[PDW])
        v4_ok = all(rule["v4"](lo, hi) for rel, lo, hi in by_set[V4])
        ok = wins >= NEED and v4_ok
        print(f"  {m}: 3DPW bands passing {wins} of 3, V4 {'ok' if v4_ok else 'worse in a band'} -> "
              f"{'passes' if ok else 'fails'}")
        if ok:
            passed[m] = -np.mean([rel for rel, _, _ in by_set[PDW]])
    if passed:
        best = max(passed.values())
        near = [m for m in passed if passed[m] >= best - TIE]
        print("  goes on:", min(near, key=lambda m: len(ensembles[m])))
    else:
        print("  goes on: none")


if __name__ == "__main__":
    main()
