"""The tables of the time-per-joint line (docs/experiments/2026-12-14_time_per_joint.md, steps 0 to 4 of
docs/attention_joint_time_plan.md) from the stored completions and bounds. VALIDATION, 1000 poses, K = 10.

The completions were made by joint_time_check.py (--parts completion) and the bounds by joint_time_gate.py; this
script only reads them, except `bands --recompute`, `run2` and `run4`, which run models. It replaces the scripts that
were kept next to the results (step0/pairs.py, step1/{rule,pairs,dial,bands}.py, step2/{gate_rule,pairs,bands}.py,
step4/pairs.py, run_step2.py and run_step4_dps.py in ~/data/experiments/attn_joint_time), and prints what they printed.

Recipes of the MLP: A = fact_RDW_jt (time per joint), B = fact_RDW_jtl (log s per joint at the input), C =
fact_RDW_jtl_tree (B, and half of the masks hide connected parts); attn = attn_jt (the joint transformer, a level per
token). DPS = the cached row of fact_RDW with DPS guidance 0.0493 and 5 repeats.

  step0    clean visible joints with 1 and with 5 repeats on A s10, against DPS: ES and spread / centre per occlusion,
           paired differences of ES and of the rms centre
  rule1    the best checkpoint of each MLP by the bound on the gate poses, then B - A and C - B (the rule of step 1)
  pairs1   completion (clean, 5 repeats) of A, B, C, two seeds each, and their paired differences
  dial1    A contracted to the APD of B (the 10 completions moved towards their mean rotation by one factor for all
           poses and masks; no model is run), then A - B and A - DPS at equal APD
  bands    the bound split by bands of t (final EMA weights of the MLPs, attn_jt at 20000 steps; gate poses, the four
           protocol masks, the same noise for all models): B - A, C - B and attn - A. Read from step1/bands.pt and
           step2/bands.pt; --recompute runs the models again (--device) and writes those files
  gate2    the checkpoints of attn_jt s10 by the bound, against the mean of the two seeds of A
  pairs2   completion of attn_jt s10 against A and against DPS, and the same at the APD of DPS
  run2     what ran on the server for step 2: the bound of every checkpoint of attn_jt s10, then the completion
           (clean, 5 repeats) of the one with the highest bound, into step2/attn_jt_s10/clean_r5 (--device, --out)
  run4     what ran on the server for step 4 (one item): attn_jt s10 at 20000 steps as a prior under the protocol's
           inpainting at equal times (DPS guidance 0.0493, 5 repeats: the setting of the cached row of fact_RDW, not
           tuned for this network), into step4/attn_jt_s10/dps_r5 (--device, --out, --batch). An occlusion whose
           file is there is skipped; files are written to a temporary name and renamed
  pairs4   that row against DPS, against A s10 under the same sampler (joint_time/checks/dps_r5) and against the
           clean rows of both networks, then contracted to the APD of DPS and of A s10 under DPS

Step 1's completions, on the Mac (R=~/data/experiments/attn_joint_time):
    for m in fact_RDW_jt_s11 fact_RDW_jtl_s10 fact_RDW_jtl_s11 fact_RDW_jtl_tree_s10 fact_RDW_jtl_tree_s11; do
        PYTHONPATH=src python explore/evaluation/completion_diagnostics/joint_time_check.py --parts completion \\
            --settings clean_r5 --run $R/rsgm_posedflow_$m/run_0001 --out $R/step1/$m; done

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/joint_time_tables.py step0 pairs1 dial1
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

from joint_time_check import CACHED, OCC, values
from hp.evaluation.completion import KEEP, OCCLUSIONS, Body, valid_poses

EXP = Path("~/data/experiments").expanduser()
D = EXP / "attn_joint_time"
KEYS = ("es", "mpvpe", "mpvpe_best", "apd", "centre2", "spread2")
EDGES = (0, 0.002, 0.01, 0.05, 0.2, 1.01)  # bands of t; 0.002 is the first training time
MASKS = ["left_leg", "legs", "arms", "trunk", "right_arm", "left_arm_right_leg", "head_neck_spine", "scattered"]
FOLDERS = {"A s10": D / "step0/clean_r5", "A s11": D / "step1/fact_RDW_jt_s11/clean_r5",
           "B s10": D / "step1/fact_RDW_jtl_s10/clean_r5", "B s11": D / "step1/fact_RDW_jtl_s11/clean_r5",
           "C s10": D / "step1/fact_RDW_jtl_tree_s10/clean_r5", "C s11": D / "step1/fact_RDW_jtl_tree_s11/clean_r5"}
ATTN = D / "step2/attn_jt_s10/clean_r5"
ATTN_DPS = D / "step4/attn_jt_s10/dps_r5"  # attn_jt under the protocol's sampler
A_DPS = EXP / "joint_time/checks/dps_r5"  # A s10 under the protocol's sampler (joint_time_check.py, dps_r5)
RUNS = {"A s10": EXP / "joint_time/rsgm_posedflow_fact_RDW_jt_s10", "A s11": D / "rsgm_posedflow_fact_RDW_jt_s11",
        "B s10": D / "rsgm_posedflow_fact_RDW_jtl_s10", "B s11": D / "rsgm_posedflow_fact_RDW_jtl_s11",
        "C s10": D / "rsgm_posedflow_fact_RDW_jtl_tree_s10", "C s11": D / "rsgm_posedflow_fact_RDW_jtl_tree_s11"}
SLICES = {"all": slice(None), **{o: slice(i, i + 1) for i, o in enumerate(OCC)}}
HEAD = ("| model | ES (mm) | rms centre (mm) | spread / centre | MPVPE mean (mm) | best of 10 (mm) | APD (cm) |\n"
        "|---|---|---|---|---|---|---|")


def rms(v) -> float:
    return float(np.sqrt(max(v.mean(), 0)))


def boot(d: np.ndarray, idx: np.ndarray) -> str:
    """mean [95% bootstrap over the poses] of d [N]."""
    lo, hi = np.quantile(d[idx].mean(1), [.025, .975])
    return f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def contract(pred: torch.Tensor, lam: float) -> torch.Tensor:
    """The K completions [N, K, J, 3, 3] moved per joint towards their mean rotation: the rotation vector from the
    mean scaled by lam."""
    from scipy.spatial.transform import Rotation

    r = pred.double()
    u, _, vh = torch.linalg.svd(r.mean(1))
    det = torch.det(u @ vh)
    mean = u @ torch.diag_embed(torch.stack([torch.ones_like(det), torch.ones_like(det), det], -1)) @ vh
    rel = mean[:, None].transpose(-1, -2) @ r
    v = Rotation.from_matrix(rel.reshape(-1, 3, 3).numpy()).as_rotvec() * lam
    return (mean[:, None] @ torch.from_numpy(Rotation.from_rotvec(v).as_matrix()).reshape(rel.shape)).float()


class Tables:
    """The per-pose metrics of the stored completions [4 occlusions, N] and their paired tables."""

    def __init__(self):
        self.gt, self.body = valid_poses(), Body()
        self.rest = self.body(torch.eye(3).expand(1, 21, 3, 3))[1][0]
        self.parents = [int(p) for p in self.body.model.kintree_table[0][:22]]
        self.idx = np.random.default_rng(0).integers(0, len(self.gt), (2000, len(self.gt)))
        self.rows = {}

    def row(self, folder, lam: float = None) -> dict:
        per = []
        for o in OCC:
            pred = torch.load(Path(folder) / f"{o}.pt", weights_only=True)["pred"]
            pred = pred if lam is None else contract(pred, lam)
            per.append(values(pred, self.gt, o, self.body, self.rest, self.parents))
        return {k: np.stack([v[k].numpy() for v in per]) for k in KEYS}

    def recipes(self) -> None:
        """A, B, C (two seeds each and their mean) and DPS into self.rows."""
        if "DPS" in self.rows:
            return
        self.rows.update({name: self.row(folder) for name, folder in FOLDERS.items()})
        for letter in "ABC":
            self.rows[letter] = {k: (self.rows[f"{letter} s10"][k] + self.rows[f"{letter} s11"][k]) / 2 for k in KEYS}
        self.rows["DPS"] = self.row(CACHED)

    def dialled(self, folder, target: float):
        """(factor, row) of the completions of `folder` contracted to the APD `target` (two steps of the factor)."""
        lam = target / self.row(folder)["apd"].mean()
        lam *= target / self.row(folder, lam)["apd"].mean()
        return lam, self.row(folder, lam)

    def show(self, name: str, ratio: bool = True) -> None:
        v = self.rows[name]
        middle = f" {rms(v['spread2']) / rms(v['centre2']):.2f} |" if ratio else ""
        print(f"| {name} | {v['es'].mean():.2f} | {rms(v['centre2']):.1f} |{middle} {v['mpvpe'].mean():.2f} | "
              f"{v['mpvpe_best'].mean():.2f} | {v['apd'].mean():.2f} |", flush=True)

    def pair(self, a: str, b: str, k: str, s: slice) -> str:
        return boot((self.rows[a][k] - self.rows[b][k])[s].mean(0), self.idx)

    def table(self, a: str, b: str) -> None:
        print(f"\n{a} - {b}\n| masks | ES (mm) | MPVPE mean (mm) | best of 10 (mm) | APD (cm) |\n|---|---|---|---|---|")
        for o, s in SLICES.items():
            print(f"| {o} | " + " | ".join(self.pair(a, b, k, s) for k in ("es", "mpvpe", "mpvpe_best", "apd")) + " |")

    # ---- the steps ----

    def step0(self) -> None:
        rows = {name: self.row(folder) for name, folder in
                {"clean_r1": D / "step0/clean_r1", "clean_r5": D / "step0/clean_r5", "DPS r5": CACHED}.items()}

        def centre(v, s, pick):
            return np.sqrt(max(v["centre2"][s][:, pick].mean(), 0))

        for name, v in rows.items():
            print(name, {o: f"ES {v['es'][s].mean():.2f} ratio "
                            f"{np.sqrt(v['spread2'][s].mean() / v['centre2'][s].mean()):.2f}" for o, s in SLICES.items()})
        everyone = np.arange(len(self.gt))
        for a, b in (("clean_r5", "clean_r1"), ("clean_r5", "DPS r5"), ("clean_r1", "DPS r5")):
            for o, s in SLICES.items():
                es = (rows[a]["es"] - rows[b]["es"])[s].mean(0)
                d = np.array([centre(rows[a], s, i) - centre(rows[b], s, i) for i in self.idx])
                lo, hi = np.quantile(d, [.025, .975])
                print(f"{a} - {b}  {o:9s} ES {boot(es, self.idx)}  rms centre "
                      f"{centre(rows[a], s, everyone) - centre(rows[b], s, everyone):+.2f} [{lo:+.2f}, {hi:+.2f}]")

    def pairs1(self) -> None:
        self.recipes()
        print(HEAD)
        for name in self.rows:
            self.show(name)
        for a, b in (("B", "A"), ("C", "B"), ("C", "A"), ("A s11", "A s10"), ("B s11", "B s10"), ("C s11", "C s10"),
                     ("A", "DPS"), ("B", "DPS"), ("C", "DPS")):
            self.table(a, b)

    def dial1(self) -> None:
        self.recipes()
        print("| model | ES | rms centre | MPVPE mean | best of 10 | APD |\n|---|---|---|---|---|---|")
        for name in ("A", "B", "C", "DPS"):
            self.show(name, ratio=False)
        target, new = self.rows["B"]["apd"].mean(), {}
        for seed in (10, 11):
            lam, new[seed] = self.dialled(FOLDERS[f"A s{seed}"], target)
            self.rows[f"A s{seed} x {lam:.3f}"] = new[seed]
            self.show(f"A s{seed} x {lam:.3f}", ratio=False)
        self.rows["A dial"] = {k: (new[10][k] + new[11][k]) / 2 for k in KEYS}
        self.show("A dial", ratio=False)
        for b in ("B", "DPS"):
            self.table("A dial", b)

    def pairs2(self) -> None:
        self.recipes()
        self.rows["attn"] = self.row(ATTN)
        print(HEAD)
        for name in ("attn", "A s10", "A s11", "A", "DPS"):
            self.show(name)
        print("\nMPVPE mean / APD per occlusion")
        for name in ("attn", "A", "DPS"):
            print(name, [f"{o} {self.rows[name]['mpvpe'][i].mean():.2f} / {self.rows[name]['apd'][i].mean():.2f}"
                         for i, o in enumerate(OCC)])
        for a, b in (("attn", "A"), ("attn", "A s10"), ("attn", "A s11"), ("attn", "DPS"), ("A", "DPS")):
            self.table(a, b)
        print("\nAt equal APD\n" + HEAD)
        target = self.rows["DPS"]["apd"].mean()
        lam, self.rows["attn at DPS"] = self.dialled(ATTN, target)
        self.rows[f"attn x {lam:.3f}"] = self.rows["attn at DPS"]
        self.show(f"attn x {lam:.3f}")
        v = {seed: self.dialled(FOLDERS[f"A s{seed}"], target) for seed in (10, 11)}
        self.rows["A at DPS"] = {k: (v[10][1][k] + v[11][1][k]) / 2 for k in KEYS}
        self.rows[f"A x {v[10][0]:.3f}, {v[11][0]:.3f}"] = self.rows["A at DPS"]
        self.show(f"A x {v[10][0]:.3f}, {v[11][0]:.3f}")
        for a, b in (("attn at DPS", "A at DPS"), ("attn at DPS", "DPS"), ("A at DPS", "DPS")):
            self.table(a, b)


    def pairs4(self) -> None:
        folders = {"attn dps": ATTN_DPS, "attn clean": ATTN, "A s10 dps": A_DPS, "A s10 clean": FOLDERS["A s10"],
                   "DPS": CACHED}
        self.rows.update({name: self.row(folder) for name, folder in folders.items()})
        print(HEAD)
        for name in folders:
            self.show(name)
        print("\nES / MPVPE mean / APD per occlusion")
        for name in folders:
            v = self.rows[name]
            print(name, [f"{o} {v['es'][i].mean():.2f} / {v['mpvpe'][i].mean():.2f} / {v['apd'][i].mean():.2f}"
                         for i, o in enumerate(OCC)])
        for a, b in (("attn dps", "DPS"), ("attn dps", "A s10 dps"), ("A s10 dps", "DPS"), ("attn dps", "attn clean"),
                     ("A s10 dps", "A s10 clean")):
            self.table(a, b)
        print("\nAt equal APD: the wider row contracted\n" + HEAD)
        for a, b in (("attn dps", "DPS"), ("attn dps", "A s10 dps")):
            wide, narrow = (a, b) if self.rows[a]["apd"].mean() > self.rows[b]["apd"].mean() else (b, a)
            lam, self.rows[f"{wide} at {narrow}"] = self.dialled(folders[wide], self.rows[narrow]["apd"].mean())
            self.rows[f"{wide} x {lam:.3f}"] = self.rows[f"{wide} at {narrow}"]
            self.show(f"{wide} x {lam:.3f}")
            self.table(*((f"{a} at {b}", b) if wide == a else (a, f"{b} at {a}")))


def gate_gains(pattern: str) -> dict:
    """{(config, seed): {steps: gain [8 masks, N]}} of the bounds stored by joint_time_gate.py in gate/."""
    out = {}
    for p in sorted((D / "gate").glob("*.pt")):
        match = re.fullmatch(rf"({pattern})_s(\d+)_0001_(\d+)", p.stem)
        if match:
            config, seed, steps = match.groups()
            out.setdefault((config, int(seed)), {})[int(steps)] = torch.load(p, weights_only=True)["gain"].numpy()
    return out


def best_checkpoints(gains: dict) -> dict:
    best = {}
    for key, v in gains.items():
        steps = max(v, key=lambda t: v[t][:4].mean())
        best[key] = v[steps]
        print(key, "best", steps, f"{v[steps][:4].mean():.2f}", " control", f"{v[steps][4:].mean():.2f}")
    return best


def rule1() -> None:
    best = best_checkpoints(gate_gains("fact_RDW_jt|fact_RDW_jtl|fact_RDW_jtl_tree"))
    idx = np.random.default_rng(0).integers(0, 1000, (2000, 1000))
    mean = {c: (best[f"fact_RDW_{c}", 10] + best[f"fact_RDW_{c}", 11]) / 2 for c in ("jt", "jtl", "jtl_tree")}
    for c in mean:
        print(c, "seeds differ (11 - 10)", boot((best[f"fact_RDW_{c}", 11] - best[f"fact_RDW_{c}", 10])[:4].mean(0), idx))
    for a, b in (("jtl", "jt"), ("jtl_tree", "jtl"), ("jtl_tree", "jt")):
        d = mean[a] - mean[b]
        print(f"{a} - {b}: protocol {boot(d[:4].mean(0), idx)}  control {boot(d[4:].mean(0), idx)}  per mask",
              [boot(x, idx) for x in d])
        print("   by seed", [boot((best[f"fact_RDW_{a}", s] - best[f"fact_RDW_{b}", s])[:4].mean(0), idx)
                             for s in (10, 11)])


def gate2() -> None:
    gains = gate_gains("fact_RDW_jt|attn_jt")
    best = best_checkpoints(gains)
    idx = np.random.default_rng(0).integers(0, 1000, (2000, 1000))
    a = (best["fact_RDW_jt", 10] + best["fact_RDW_jt", 11]) / 2
    print("\n| steps | protocol | " + " | ".join(MASKS) + " | control |\n|---|" + "---|" * 10)
    for steps, v in sorted(gains["attn_jt", 10].items()):
        d = v - a
        print(f"| {steps} | {boot(d[:4].mean(0), idx)} | " + " | ".join(boot(x, idx) for x in d)
              + f" | {boot(d[4:].mean(0), idx)} |")


@torch.no_grad()
def band_gains(model, x0: torch.Tensor, visible: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """The gain of the bound of joint_time_check.path_gain per band of t [bands, N] (the noise of seed 0)."""
    from hp.models import igso3
    from hp.models.rsgm import exp_frame

    g = torch.Generator().manual_seed(0)
    n, joints = x0.shape[:2]
    s, x = model.s(times), x0.double()
    out = torch.zeros(len(EDGES) - 1, n, dtype=torch.float64)
    for before, after in zip(s[:-1], s[1:]):
        moving = ~visible & (before > after)
        if not bool(moving.any()):
            continue
        level = torch.where(before > after, (before * after).sqrt(), before)
        draw = torch.where(visible, level[~visible].max(), level)
        omega = model.angles.sample(draw.expand(n, joints).contiguous(), g) * ~visible
        axis = igso3.random_axes((n, joints), g)
        kernel = torch.where(~visible[None, :, None], igso3.d_log_density(omega, draw)[..., None] * axis, 0.0)
        t = torch.where(visible, 0.0, model.t_of_s(level)).float()
        score = model.score(exp_frame(x, omega[..., None] * axis).float().to(model.device),
                            t.expand(n, joints).to(model.device)).cpu().double()
        gain = (kernel ** 2).sum(-1) - ((score - kernel) ** 2).sum(-1)
        band = int(np.searchsorted(EDGES, float(t[~visible].max()), side="right")) - 1
        out[band] += 0.5 * (gain[:, moving] * (before - after)[moving]).sum(1)
    return out


def model_bands(folder: Path, device: str) -> np.ndarray:
    """[4 protocol masks, bands, N] of the model in `folder` on the gate poses."""
    from joint_time_gate import STEPS, gate_poses
    from hp.models.inpainting import staggered_times
    from hp.models.io import load_model

    model, x0, per = load_model(folder, device=device, weights="weights_ema").eval(), gate_poses(), []
    for hidden in OCCLUSIONS.values():
        visible = torch.tensor([j not in hidden for j in KEEP])
        per.append(band_gains(model, x0, visible, staggered_times(model, STEPS, "edm", visible, "near", 0)))
    return torch.stack(per).numpy()


def bands(recompute: bool, device: str) -> None:
    if recompute:
        rows = {}
        for name, run in RUNS.items():
            rows[name] = model_bands(run / "run_0001", device)
            print(name, "sum", round(rows[name].sum(1).mean(), 2), flush=True)
        torch.save({k: torch.from_numpy(v) for k, v in rows.items()}, D / "step1/bands.pt")
        attn = model_bands(D / "rsgm_posedflow_attn_jt_s10/run_0001/checkpoint_020000", device)
        torch.save(torch.from_numpy(attn), D / "step2/bands.pt")
    rows = {k: v.numpy() for k, v in torch.load(D / "step1/bands.pt", weights_only=True).items()}
    attn = torch.load(D / "step2/bands.pt", weights_only=True).numpy()
    idx = np.random.default_rng(0).integers(0, 1000, (2000, 1000))
    m = {letter: (rows[f"{letter} s10"] + rows[f"{letter} s11"]) / 2 for letter in "ABC"}
    print("sums: " + ", ".join(f"{k} {v.sum(1).mean():.2f}" for k, v in rows.items())
          + f", attn {attn.sum(1).mean():.2f}, A {m['A'].sum(1).mean():.2f}")
    print("\n| t | A (nats) | B - A | C - B | A s11 - s10 | B s11 - s10 |\n|---|---|---|---|---|---|")
    for b in range(len(EDGES) - 1):
        def f(v):
            return v[:, b].mean(0)

        print(f"| {EDGES[b]} to {min(EDGES[b + 1], 1)} | {f(m['A']).mean():.2f} | {boot(f(m['B']) - f(m['A']), idx)} | "
              f"{boot(f(m['C']) - f(m['B']), idx)} | {boot(f(rows['A s11']) - f(rows['A s10']), idx)} | "
              f"{boot(f(rows['B s11']) - f(rows['B s10']), idx)} |")
    occ = list(OCCLUSIONS)
    print("\n| t | A (nats) | attn - A | " + " | ".join(occ) + " |\n|---|---|---|" + "---|" * len(occ))
    for b in range(len(EDGES) - 1):
        d = attn[:, b] - m["A"][:, b]
        print(f"| {EDGES[b]} to {min(EDGES[b + 1], 1)} | {m['A'][:, b].mean():.2f} | {boot(d.mean(0), idx)} | "
              + " | ".join(boot(x, idx) for x in d) + " |")


def run2(device: str, out: Path) -> None:
    import joint_time_gate as gate
    from joint_time_check import SETTINGS, load_model, run

    argv, sys.argv = sys.argv, ["gate", "--checkpoints", "--device", device, "--out", str(out / "gate"), "--runs",
                                str(out / "rsgm_posedflow_attn_jt_s10/run_0001")]
    gate.main()
    sys.argv = argv
    saved = {p: torch.load(p, weights_only=True) for p in (out / "gate").glob("attn_jt_s10_0001_*.pt")}
    best = max(saved, key=lambda p: saved[p]["gain"][:len(OCC)].mean())
    print(f"\nchosen: {best.stem}", flush=True)
    model = load_model(Path(saved[best]["folder"]), device=device, weights="weights_ema").eval()
    gt, folder = valid_poses(), out / "step2/attn_jt_s10/clean_r5"
    folder.mkdir(parents=True, exist_ok=True)
    for o in OCC:
        start = time.time()
        if not (folder / f"{o}.pt").is_file():
            pred = run(model, gt, o, 10, batch=500, together=True, progress=False, prior=SETTINGS["clean_r5"],
                       method="inpaint")
            torch.save({"pred": pred.half(), "settings": str(SETTINGS["clean_r5"]), "checkpoint": best.stem},
                       folder / f"{o}.pt")
        print(f"clean_r5 / {o}: {time.time() - start:.0f} s", flush=True)


def run4(device: str, out: Path, batch: int) -> None:
    import json
    import os

    from joint_time_check import SETTINGS, load_model, run

    checkpoint = out / "rsgm_posedflow_attn_jt_s10/run_0001/checkpoint_020000"
    model = load_model(checkpoint, device=device, weights="weights_ema").eval()
    gt, folder = valid_poses(), out / "step4/attn_jt_s10/dps_r5"
    folder.mkdir(parents=True, exist_ok=True)
    for o in OCC:
        path = folder / f"{o}.pt"
        if path.is_file():
            print(f"dps_r5 / {o}: there", flush=True)
            continue
        start = time.time()
        pred = run(model, gt, o, 10, batch=batch, together=True, progress=False, prior=SETTINGS["dps_r5"],
                   method="inpaint")
        settings = json.dumps(SETTINGS["dps_r5"] | {"poses": len(gt), "batch": batch})
        torch.save({"pred": pred.half(), "settings": settings, "checkpoint": checkpoint.name}, path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)
        print(f"dps_r5 / {o}: {time.time() - start:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("commands", nargs="+", choices=["step0", "rule1", "pairs1", "dial1", "bands", "gate2", "pairs2",
                                                        "run2", "run4", "pairs4"])
    parser.add_argument("--recompute", action="store_true", help="bands: run the models again")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", default=str(D), help="run2, run4: the folder of the line on that machine")
    parser.add_argument("--batch", type=int, default=500, help="run4: poses per batch (K = 10 hypotheses each)")
    args = parser.parse_args()
    tables = None
    for command in args.commands:
        print(f"\n## {command}\n")
        if command in ("step0", "pairs1", "dial1", "pairs2", "pairs4"):
            tables = tables or Tables()
            getattr(tables, command)()
        elif command == "bands":
            bands(args.recompute, args.device)
        elif command == "run2":
            run2(args.device, Path(args.out).expanduser())
        elif command == "run4":
            run4(args.device, Path(args.out).expanduser(), args.batch)
        else:
            {"rule1": rule1, "gate2": gate2}[command]()


if __name__ == "__main__":
    sys.exit(main())
