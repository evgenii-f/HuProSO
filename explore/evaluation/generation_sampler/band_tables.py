"""Every number of the report section on the base capacity and the band experts (2026-12-27): the calls per band of
the generation grid, the VALIDATION of kx123_b1536, kx123_b1536_e4 and kx123_b1536_e45 against kx123 on the four
tasks, and the TEST of kx123_b1536 against kx123. Reads the outputs of band_valid.sh and band_test.sh (copied to the
Mac) and kx123's rows of the same procedures; computes nothing new except the adaptive denoising pick (adaptive.py's
rule) and the paired differences. Run from the root with the paths configured (config/paths.yaml or HUPROSO_*):

    PYTHONPATH=src python explore/evaluation/generation_sampler/band_tables.py [calls] [valid] [test]
"""
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "explore/evaluation/denoising_smc"))
sys.path.insert(0, str(ROOT / "explore/hmr"))

E = Path("~/data/experiments").expanduser()
ROWS = ["kx123", "kx123_b1536", "kx123_b1536_e4", "kx123_b1536_e45"]
OCCLUSIONS = ["legs", "left_leg", "arms", "trunk"]


def calls():
    """Network calls per band on the 100-step uniform grid of the generation protocol (one call per step at its
    start time)."""
    from hp.models.io import load_model
    model = load_model(E / "noise_expert/band/kx123")  # the grid is the same for every cascade of this line
    times = model.sample_times(model.sample_steps, "uniform")[:-1]
    for row, edges in (("kx123", [0.006, 0.02, 0.06]), ("kx1234", [0.006, 0.02, 0.06, 0.2]),
                       ("kx123_b1536_e4", [0.006, 0.02, 0.06, 0.26]),
                       ("kx123_b1536_e45", [0.006, 0.02, 0.06, 0.125, 0.26])):
        ends = [0.0] + edges + [1.01]
        counts = [int(((times >= lo) & (times < hi)).sum()) for lo, hi in zip(ends[:-1], ends[1:])]
        print(f"{row:16s} edges {edges}: calls per band (small t first) {counts}")


def completion(folder: str, suffix: str):
    def agg(tag):
        out = [[], [], []]
        for occ in OCCLUSIONS:
            d = torch.load(E / "completion/cache" / folder / f"{tag}_{suffix}" / f"{occ}_metrics.pt",
                           weights_only=False)["plain"]
            for i, x in enumerate((d["mpvpe"].mean(1), d["mpvpe"].min(1).values, d["apd"])):
                out[i].append(x)
        return [torch.cat(x) for x in out]

    def h(a, b):
        d = ((a[0] - b[0]) + (a[1] - b[1])) / 2
        return f"{d.mean():+.2f} ± {1.96 * d.std() / math.sqrt(len(d)):.2f}"
    return agg, h


def print_completion(split: str, rows):
    folder, tag = ("valid", "V4") if split == "valid" else ("", "T")
    for point in ("t14", "t91r5"):
        agg, h = completion(folder, f"{tag}_{point}")
        ref = agg("kx123")
        print(f"\ncompletion {split} {point}: MPVPE mean / best of 10 (mm), APD (cm); h = (d mean + d best) / 2 against "
              "kx123, 95% interval")
        for row in rows:
            x = agg(row)
            print(f"  {row:16s} {x[0].mean():6.2f} / {x[1].mean():6.2f} / {x[2].mean():4.2f}   h {h(x, ref)}")
        if split == "test":
            x = agg(rows[1])
            for occ in OCCLUSIONS:  # per occlusion
                a = torch.load(E / f"completion/cache/{rows[1]}_T_{point}/{occ}_metrics.pt", weights_only=False)["plain"]
                b = torch.load(E / f"completion/cache/kx123_T_{point}/{occ}_metrics.pt", weights_only=False)["plain"]
                d = ((a["mpvpe"].mean(1) - b["mpvpe"].mean(1)) + (a["mpvpe"].min(1).values - b["mpvpe"].min(1).values)) / 2
                print(f"    {occ:9s} h {d.mean():+.2f} ± {1.96 * d.std() / math.sqrt(len(d)):.2f}")


def print_generation_valid():
    from hp.evaluation import generation as G
    cache = E / "generation_sampler/valid"
    rows = [("kx123 own (Mac)", "lam1"), ("kx123 ode_sde (Mac)", "ode_sde")]
    for row in ROWS[1:]:
        rows += [(f"{row} own", f"{row}_lam1"), (f"{row} ode_sde", f"{row}_ode_sde")]
    table = []
    for label, folder in rows:
        results = {s: json.loads((cache / folder / f"{s}.json").read_text())["result"] for s in ("generation", "harness")}
        table.append({"label": label, **G.numbers(results)})
    print("\ngeneration valid (8601 poses, 100 steps, one seed; kx123 rows on the Mac, the others on workstation1)")
    print(G.table(table, "valid"))
    print("\nworkstation1 control (scripts/evaluate.py generation --like own, generation_b1536/valid/results.jsonl):")
    for line in (E / "generation_b1536/valid/results.jsonl").read_text().splitlines():
        r = json.loads(line)
        print(f"  {r['label']:12s} FID_val {r['FID_val']:.4f}  APD {r['APD']:.2f}  dNN {r['dNN']:.4f}  "
              f"W {r['wasserstein']:.2f}  log-lik. {r['log_likelihood']:.2f}")


def print_generation_test():
    from hp.evaluation import generation as G
    table = []
    for label, folder in (("kx123_b1536 own", E / "posedflow_comparison/cache/kx123_b1536"),
                          ("kx123 ode_sde", E / "generation_sampler/test/ode_sde"),
                          ("kx123_b1536 ode_sde", E / "generation_sampler/test/kx123_b1536_ode_sde")):
        results = {s: json.loads((folder / f"{s}.json").read_text())["result"] for s in ("paper", "harness")}
        table.append({"label": label, **G.numbers(results)})
    print("\ngeneration test (54200 poses; FID against the training poses as in PoseD-Flow's protocol). kx123 own: "
          "noise_expert/generation_test_kx.log (FID 0.0121, APD 14.94, dNN 0.0720, W 16.33, log-lik. 146.75)")
    print(G.table(table, "test"))


def print_denoising(split: str, rows):
    from anneal_denoise import to_body
    from hp.evaluation.denoising import Body, gt_joints, metrics, noisy_joints, sequences
    from hp.evaluation.denoising_results import paired
    from hp.hmr.priors import joints_of
    from hp.models.io import load_model
    own = joints_of(load_model(E / "noise_expert/band/kx123"))
    gt, _ = sequences(split, n_valid=200)
    body = Body(device="cpu")
    tail = "" if split == "valid" else "_test"
    for mm in (40, 100):
        sigma = mm / 1000
        noisy = noisy_joints(gt_joints(gt, body), sigma)

        def adaptive(row):  # adaptive.py's rule: per chunk the largest scale whose residual is at most sigma^2
            preds, residual = {}, {}
            for scale, suf in ((1.0, ""), (0.25, "_s025"), (0.1, "_s010")):
                file = E / "denoising" / f"smc_{row}_p1_e1{suf}{tail}" / f"{split}_{mm}mm.pt"
                p = torch.load(file, weights_only=True)["particles"]
                pred = to_body(p[0].double(), own).view(-1, gt.shape[1], 21, 3, 3)[:len(gt)]
                preds[scale] = pred
                residual[scale] = ((gt_joints(pred.float(), body) - noisy) ** 2)[:, :, 4:].mean((1, 2, 3)) / sigma ** 2
            scales = sorted(preds)
            pick = torch.zeros(len(gt), dtype=torch.long)
            for i, s in enumerate(scales):
                pick = torch.where(residual[s] <= 1.0, i, pick)
            pred = torch.stack([preds[scales[k]][i] for i, k in enumerate(pick.tolist())])
            m = metrics(pred.float(), gt, noisy, body)
            return {k: m[k].mean(1) for k in ("mpjpe", "mpvpe")}, {s: int((pick == i).sum()) for i, s in enumerate(scales)}

        ref, counts = adaptive("kx123")
        print(f"\ndenoising {split}, {len(gt)} chunks, {mm} mm, adaptive SMC (1, 1): MPJPE / MPVPE (mm); "
              "minus kx123, paired, 95% interval")
        print(f"  {'kx123':16s} {ref['mpjpe'].mean():6.2f} / {ref['mpvpe'].mean():6.2f}  chunks per scale {counts}")
        for row in rows:
            x, counts = adaptive(row)
            text = "  ".join(f"{k} {p['mean']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}]"
                             for k in ("mpjpe", "mpvpe") for p in [paired(x[k], ref[k])])
            print(f"  {row:16s} {x['mpjpe'].mean():6.2f} / {x['mpvpe'].mean():6.2f}  chunks per scale {counts}  {text}")


def print_hmr(split: str, rows):
    from anneal_ehf import compare
    name = "kx123_330_14_w50_toes_s{}.pt"
    if split == "valid":
        print("\nmesh recovery, 3DPW validation (330 images), anneal kx123_330_14_w50_toes, seeds 0 1; rows in order:",
              ", ".join(rows[1:]))
        files = [str(E / "hmr/valid3dpw/anneal_330_14" / name)] + \
                [str(E / f"hmr/valid3dpw/anneal_330_14_{r}" / name) for r in rows[1:]]
        compare(Namespace(first=files[0], others=files[1:], ehf=False, seeds=[0, 1],
                          valid="~/data/hmr_valid/3dpw_valid_330.pt"))
    else:
        print("\nmesh recovery, EHF test (100 images), anneal kx123_330_14_w50_toes, seeds 0 1 2: kx123_b1536")
        compare(Namespace(first=str(E / "hmr/anneal_ehf" / name), others=[str(E / "hmr/anneal_ehf_kx123_b1536" / name)],
                          ehf=True, seeds=None, valid=None))


def main():
    parts = sys.argv[1:] or ["calls", "valid", "test"]
    if "calls" in parts:
        calls()
    if "valid" in parts:
        print("\n==== VALIDATION, one seed ====")
        print_completion("valid", ROWS)
        print_generation_valid()
        print_denoising("valid", ROWS[1:])
        print_hmr("valid", ROWS)
    if "test" in parts:
        print("\n==== TEST of kx123_b1536, once ====")
        print_completion("test", ["kx123", "kx123_b1536"])
        print_generation_test()
        print_denoising("test", ["kx123_b1536"])
        print_hmr("test", ["kx123", "kx123_b1536"])


if __name__ == "__main__":
    main()
