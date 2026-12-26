"""How much noise the sampler injects, and where: generation of the cascade kx123 along the family between the
reverse SDE and the probability flow ODE. VALIDATION (PoseD-Flow's validation draw, 8601 poses).

The own sampler (geodesic Euler-Maruyama) narrows the samples (APD 14.9 cm at 100 steps, 14.4 at 1000), the ODE widens
them (15.9 on the validation), the real training poses have 15.56. With an exact score every member of

    x <- x exp( (1 + lam^2) / 2 * beta(t) * score(x, t) * dt + lam * sqrt(beta(t) dt) * z )

has the same marginals (lam = 1: the own sampler, lam = 0: the ODE by Euler on the same time grid); with the learned
score they differ, and lam sets the spread. The switches put lam = 1 on one side of sqrt(s(t)) = 0.5 rad (sigma_data,
where the anneal of hp.hmr.anneal stops exploring) and lam = 0 on the other, to see where the spread is lost.

Rows (kx123, 100 steps on the model's own time grid, one seed; 7 settings of one model, a grid announced to and agreed
by the user on 2026-12-23):
    lam1          lam = 1, the own sampler (control; reproduces model.sample)
    lam0.75, lam0.5, lam0.25
    lam0          the ODE by Euler
    sde_ode       lam = 1 while sqrt(s(t)) > 0.5 rad, 0 below
    ode_sde       lam = 0 while sqrt(s(t)) > 0.5 rad, 1 below
and one row of another model, kx1234 (an expert E4 on [0.06, 0.2), trained on [0.04, 0.3]) with lam = 1: the
experts of large noise were never run in generation.

Stages: those of the validation of scripts/evaluate.py generation (hp.evaluation.generation): FID_val, FID own, APD,
dNN over 20 sets of 500 samples, and the harness (Wasserstein, recall, precision against the validation poses).

Rule, written before the runs: among the 7 settings, the one with the lowest FID_val among those whose Wasserstein is
at most 0.10 deg above lam1's; between settings whose FID_val differ by less than 0.0010 (0.0025 by the amendment
below) the higher APD. lam1 stays unless the chosen setting has an FID_val lower than lam1's by more than that tie.
APD, dNN and FID own do not look at the validation poses, so they are the numbers of the test as well: they are reported
and choose nothing. The chosen setting, if any, then gets the test once (their FID, APD, dNN and the harness of the
test). kx1234 is read next to lam1 and chooses nothing.

Amended 2026-12-23 11:19, when only lam1's generation stage existed (no other row computed): the tie of FID_val is
0.0025, not 0.0010. lam1's FID_val has a 95% half-width of 0.0024 over its 20 sets (0.0377 +- 0.0024), so 0.0010 was
below the noise of one row; 0.0010 was the spread of their FID between runs, not of FID_val.

    python explore/evaluation/generation_sampler/lambda_sampler.py check      # lam1 against model.sample, bit for bit
    python explore/evaluation/generation_sampler/lambda_sampler.py run        # all rows (cached per row and stage)
    python explore/evaluation/generation_sampler/lambda_sampler.py summary    # the table and the rule
    python explore/evaluation/generation_sampler/lambda_sampler.py test       # the chosen row on the test, once
    python explore/evaluation/generation_sampler/lambda_sampler.py run --model "kx123 b1536=<folder>" --device cuda:0
Output: ~/data/experiments/generation_sampler/{valid,test}/<row>/<stage>.json.

The rule chose ode_sde (FID_val 0.0339 against lam1's 0.0377). Its test is the protocol of the main table (their FID,
FID own, APD, dNN over 20 sets of 500; the harness against the 54200 test poses), with one difference: the harness
has no log-likelihood, since the sampler does not change the density (kx123's test log-likelihood, 146.75, holds).
lam1 is not run on the test: it is kx123's test row (docs/experiments/2026-12-02_small_noise_expert.md).
"""
import argparse
import sys
from pathlib import Path
from typing import Callable, Optional

import roma
import torch

from hp.evaluation import generation as G
from hp.evaluation import pareto as P
from hp.models.rsgm import exp_frame

OUT = Path("~/data/experiments/generation_sampler").expanduser()
KX123 = "~/data/experiments/noise_expert/band/kx123"
KX1234 = "~/data/experiments/noise_expert/band/kx1234"
SWITCH = 0.5  # rad of sqrt(s(t)): sigma_data of hp.hmr.anneal
W_GUARD, FID_TIE = 0.10, 0.0025

# row -> (model, lam above the switch, lam below the switch)
ROWS = {
    "lam1": (KX123, 1.0, 1.0),
    "lam0.75": (KX123, 0.75, 0.75),
    "lam0.5": (KX123, 0.5, 0.5),
    "lam0.25": (KX123, 0.25, 0.25),
    "lam0": (KX123, 0.0, 0.0),
    "sde_ode": (KX123, 1.0, 0.0),
    "ode_sde": (KX123, 0.0, 1.0),
    "kx1234 lam1": (KX1234, 1.0, 1.0),
}
GRID = [r for r in ROWS if not r.startswith("kx1234")]


@torch.no_grad()
def sample_lam(model, n: int, lam_above: float, lam_below: float, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
    """n poses by the lam family on the model's own time grid (RSGM.sample's Euler-Maruyama for lam = 1, the same
    random numbers in the same order for every lam)."""
    model.check_cond(cond, n)
    dtype = model.dtype
    f = model.cond_features(cond, n)
    x = roma.random_rotmat(n * model.num_joints, device=model.device, dtype=dtype).reshape(n, model.num_joints, 3, 3)
    times = model.sample_times(model.sample_steps).to(model.device, dtype)
    for t, t_next in zip(times[:-1], times[1:]):
        lam = lam_above if model.s(t).sqrt() > SWITCH else lam_below
        dt, beta = t - t_next, model.joint_beta(t.expand(n))[..., None]
        s_j = model.joint_s(t.expand(n))
        noise = model.shape_apply(torch.randn(n, model.num_joints, 3, device=model.device, dtype=dtype), s_j, 0.5)
        drift = (1 + lam * lam) / 2 * beta * model.shape_apply(model.score(x, t.expand(n), f), s_j) * dt
        x = exp_frame(x, drift + lam * torch.sqrt(beta * dt) * noise)
    return x


def builder(row: str, device: str) -> Callable:
    path, above, below = ROWS[row]

    def build():
        model = P.load_model(P.run_folder(path), device=device, weights="weights_ema")
        model.sample = lambda n, cond=None: sample_lam(model, n, above, below, cond)
        return model
    return build


def identity(row: str) -> dict:
    path, above, below = ROWS[row]
    run = P.run_folder(path)
    file = run / "weights_ema.pt"
    return {"kind": "run", "run": str(run), "weights": "weights_ema", "size": file.stat().st_size,
            "sampler": {"family": "lam", "above": above, "below": below, "switch_rad": SWITCH}}


CHOSEN = "ode_sde"


def cmd_check(args):
    model = P.load_model(P.run_folder(KX123), device=args.device, weights="weights_ema").eval()
    torch.manual_seed(0)
    a = model.sample(64)
    torch.manual_seed(0)
    b = sample_lam(model, 64, 1.0, 1.0)
    print(f"lam1 against model.sample: max |difference| {(a - b).abs().max().item():.3g}")
    print(f"the switch at sqrt(s) = {SWITCH} rad is t = {float(model.t_of_s(torch.tensor(SWITCH ** 2))):.3f}")


def add_model(spec: str) -> list:
    """--model LABEL=PATH: rows "<LABEL> lam1" and "<LABEL> ode_sde" of another model (the chosen sampler and the
    own one, validation; they choose nothing in this grid)."""
    label, path = spec.split("=", 1)
    ROWS.update({f"{label} lam1": (path, 1.0, 1.0), f"{label} ode_sde": (path, 0.0, 1.0)})
    return [f"{label} lam1", f"{label} ode_sde"]


def cmd_run(args):
    arena = G.Arena("valid", args.device)
    cache = OUT / "valid"
    rows = add_model(args.model) if args.model else args.rows or ROWS
    for row in rows:
        for stage in ("generation", "harness"):
            print(f"{row} / {stage}", flush=True)
            G.run_stage(arena, row, stage, builder(row, args.device), identity(row), cache)


def cmd_test(args):
    """The chosen row on the test, without the log-likelihood (see the docstring); --model LABEL=PATH: the chosen
    sampler of that model instead (row "<LABEL> ode_sde")."""
    arena = G.Arena("test", args.device)
    cache = OUT / "test"
    row = add_model(args.model)[1] if args.model else CHOSEN
    build = builder(row, args.device)

    def build_no_density():
        model = build()
        model.has_log_prob = False
        return model
    results = {}
    for stage in ("paper", "harness"):
        print(f"{row} / {stage}", flush=True)
        results[stage] = G.run_stage(arena, row, stage, build_no_density, {**identity(row), "likelihood": False},
                                     cache)
    print(f"\nTest ({len(arena.poses)} poses), 100 steps, one seed; the harness without log-likelihood.\n")
    print(G.table([{"label": row, **G.numbers(results)}], "test"))


def cmd_summary(args):
    import json
    cache = OUT / "valid"
    rows = []
    for row in ROWS:
        results = {}
        for stage in ("generation", "harness"):
            path = cache / P.slug(row) / f"{stage}.json"
            if path.is_file():
                results[stage] = json.loads(path.read_text())["result"]
        if results:
            rows.append({"label": row, **G.numbers(results)})
    print("Validation (8601 poses), kx123 unless the row says otherwise; 100 steps; one seed.\n")
    print(G.table(rows, "valid"))
    got = {r["label"]: r for r in rows}
    if not all(r in got and "wasserstein" in got[r] and "FID_val" in got[r] for r in GRID):
        print("\nnot all rows of the grid are there: no reading of the rule")
        return
    base = got["lam1"]
    allowed = [got[r] for r in GRID if got[r]["wasserstein"] <= base["wasserstein"] + W_GUARD]
    best = min(r["FID_val"] for r in allowed)
    tied = [r for r in allowed if r["FID_val"] < best + FID_TIE]
    pick = max(tied, key=lambda r: r["APD"])
    print(f"\nRule: W at most {base['wasserstein'] + W_GUARD:.2f} (lam1 + {W_GUARD}): "
          f"{', '.join(r['label'] for r in allowed)}")
    print(f"lowest FID_val there {best:.4f}; within {FID_TIE}: {', '.join(r['label'] for r in tied)}; "
          f"the higher APD: {pick['label']}")
    if pick["label"] != "lam1" and pick["FID_val"] < base["FID_val"] - FID_TIE:
        print(f"chosen: {pick['label']} (FID_val {pick['FID_val']:.4f} against {base['FID_val']:.4f})")
    else:
        print("chosen: lam1 stays (no setting lowers FID_val by more than the tie)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "run", "summary", "test"])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--rows", nargs="*", help="a subset of the rows (default: all)")
    parser.add_argument("--model", help="LABEL=PATH, another model: run its own sampler and ode_sde, test its ode_sde")
    args = parser.parse_args()
    {"check": cmd_check, "run": cmd_run, "summary": cmd_summary, "test": cmd_test}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
