"""The tables of the report docs/experiments/2026-12-01_attention_score_network.md, read from the runs, the logs and the
reports of scripts/evaluate.py (validation only). From the root:

    python explore/attention/summary.py

It prints:
- the trainings: validation loss (EMA weights) at 5k and 10k steps, its minimum and the final value, the mean training
  loss of the last 1000 steps, the time and the validation log-likelihood of the check at the end of training;
- stage 1: the seven metrics of the rule in docs/attention_score_plan.md for every variant, with d = (variant - mean of
  the three seeds of fact_RDW) / band;
- the low-APD point (r 15) of ~/data/experiments/attention/low_apd.log.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

EXP = Path("~/data/experiments").expanduser()
ATT = EXP / "attention"
RUNS = [  # (label, run folder, log with the check at the end of training, lr)
    ("fact_RDW s10", EXP / "factorial/rsgm_posedflow_fact_RDW_s10/run_0001", None, "2e-3"),
    ("attn s10", ATT / "rsgm_posedflow_attn_lr00003_s10/run_0001", ATT / "lr_check.log", "3e-4"),
    ("attn s10", ATT / "rsgm_posedflow_attn_lr0001_s10/run_0001", ATT / "lr_check.log", "1e-3"),
    ("attn s10", ATT / "rsgm_posedflow_attn_lr0002_s10/run_0001", ATT / "lr_check.log", "2e-3"),
    ("attn_G s10", ATT / "rsgm_posedflow_attn_G_s10/run_0001", ATT / "attn_G.log", "1e-3"),
]
SEEDS = [EXP / "seeds_rdw/valid" / f for f in ("fact_RDW_s10_valid.md", "fact_RDW_s11_valid.md", "rdw_s12_valid.md")]
VARIANTS = {
    "attn s10 (lr 1e-3, final)": ATT / "valid/attn_s10_valid.md",
    "attn s10 best (lr 2e-3, 10k)": ATT / "valid/attn_s10_best_valid.md",
    "attn_G s10 (final)": ATT / "valid/attn_G_s10_valid.md",
    "attn_G s10 best (15k)": ATT / "valid/attn_G_s10_best_valid.md",
}
# metric: (section, column in the bold row, band); the rule of docs/attention_score_plan.md
RULE = {
    "inpainting mean": ("completion", 0, 1.0), "best of 10": ("completion", 1, 1.0),
    "W": ("generation", 4, 0.2), "recall": ("generation", 5, 0.2), "precision": ("generation", 6, 0.2),
    "MPJPE 40": ("denoising", 0, 0.2), "MPJPE 100": ("denoising", 2, 0.2),
}
EXTRA = {"APD": ("completion", 2), "to the front": ("completion", 3), "log-lik.": ("generation", 7)}


def bold_rows(report: Path) -> dict:
    """The bold row (the model) of each section of a report of evaluate.py."""
    rows, section = {}, None
    for line in report.read_text().splitlines():
        if line.startswith("## "):
            section = line[3:].split(":")[0].split()[0]
        elif line.startswith("| **") and section:
            rows[section] = [float(c.strip(" *")) for c in line.strip("|").split("|")[1:]]
    return rows


def trainings() -> None:
    print("| run | lr | valid 5k | valid 10k | valid min (step) | valid final | train last 1000 | hours | valid LL |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, run, log, lr in RUNS:
        h = json.loads((run / "history.json").read_text())
        it, v = np.array(h["valid_iteration"]), np.array(h["valid_loss"])
        at = {s: v[it == s][0] for s in (5000, 10000)}
        hours = json.loads((run / "train_time.json").read_text())["seconds"] / 3600
        ll = "-"
        if log is not None:
            text = log.read_text(errors="replace")
            # the check printed after "<run name>: finished"
            name = run.parent.name
            m = re.search(re.escape(name) + r": finished.*?valid log-likelihood ([\d.]+) \+- ([\d.]+)", text, re.S)
            ll = f"{float(m.group(1)):.2f} ± {float(m.group(2)):.2f}" if m else "-"
        print(f"| {label} | {lr} | {at[5000]:.3f} | {at[10000]:.3f} | {v.min():.3f} ({it[v.argmin()] // 1000}k) "
              f"| {v[-1]:.3f} | {np.mean(h['loss'][-1000:]):.2f} | {hours:.2f} | {ll} |")


def stage1() -> None:
    seeds = [bold_rows(r) for r in SEEDS]
    ref = {m: np.mean([s[sec][col] for s in seeds]) for m, (sec, col, _) in RULE.items()}
    ref |= {m: np.mean([s[sec][col] for s in seeds]) for m, (sec, col) in EXTRA.items()}
    names = list(RULE) + list(EXTRA)
    print("\n| model | " + " | ".join(names) + " | passes |")
    print("|---|" + "---|" * (len(names) + 1))
    print("| fact_RDW (mean of s10, s11, s12) | " + " | ".join(f"{ref[m]:.2f}" for m in names) + " | |")
    for label, report in VARIANTS.items():
        rows = bold_rows(report)
        cells, d = [], {}
        for m, (sec, col, band) in RULE.items():
            value = rows[sec][col]
            d[m] = (value - ref[m]) / band
            cells.append(f"{value:.2f} ({d[m]:+.1f})")
        cells += [f"{rows[sec][col]:.2f}" for sec, col in EXTRA.values()]
        apd_ok = rows["completion"][2] >= 5.0
        better = [m for m in RULE if d[m] < -1 and (m != "inpainting mean" or apd_ok)]
        worse = [m for m in RULE if d[m] > 1]
        soft = all(d[m] <= 1.5 for m in RULE)
        verdict = f"{'yes' if better and not worse else 'no'}; soft gate {'yes' if soft else 'no'}"
        print(f"| {label} | " + " | ".join(cells) + f" | {verdict} |")
    print("\nd in bands (positive: worse); bands 1.0 mm (completion), 0.2 deg (generation), 0.2 mm (denoising).")


def low_apd() -> None:
    log = ATT / "low_apd.log"
    rows = [line for line in log.read_text().splitlines() if re.match(r"\| (fact_RDW|attn)", line)]
    print("\n| model | left_leg | legs | arms | trunk | mean | best of 10 | APD |\n|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    trainings()
    stage1()
    low_apd()


if __name__ == "__main__":
    main()
