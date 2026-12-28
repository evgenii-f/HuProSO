"""The experts of a cascade (rsgm_multiband) over another base: the same experts, edges and blend, the new base above
the last edge. No training; the folder is a run for evaluate.py and every protocol.

kx123 over RSGM 1536x6 c10 (rsgm_posedflow_s10, the MLP of the main table; the same data, c10 of their split, as
kx123's experts and its base s10):

    python explore/evaluation/generation_sampler/rebase_cascade.py \\
        --cascade ~/data/experiments/noise_expert/band/kx123 --base ~/data/experiments/rsgm_posedflow_s10/run_0001 \\
        --out ~/data/experiments/noise_expert/band/kx123_b1536

Generation of kx123_b1536 (written 2026-12-25 before any run): VALIDATION on workstation1, own sampler 100 steps, the
stages generation, harness and likelihood, rows kx123 (control on the same machine), RSGM 1536x6 alone and kx123_b1536
(scripts/evaluate.py generation --like own --split valid --out ~/data/experiments/generation_b1536). Rule, as for the
sampler (lambda_sampler.py): kx123_b1536 replaces kx123 as the generation row if its FID_val is lower than kx123's by
more than 0.0025 and its W at most 0.10 deg above kx123's; then it gets the test once. Otherwise no test. 1536x6 alone
and the log-likelihood are reported and choose nothing.

Result of that rule (2026-12-25, workstation1): FID_val 0.0328 against kx123's 0.0359, W 14.55 against 14.51, so it
passes; RSGM 1536x6 alone gives the same (0.0328, 14.57), so the gain is the base's. No test was run for it: the
validation below came first.

Validation on the four tasks (written 2026-12-25 before any run; agreed with the user). Rows: kx123_b1536,
kx123_b1536_e4 (+ an expert b1536_e4 on [0.06, 0.26)), kx123_b1536_e45 (+ b1536_e4a on [0.06, 0.125) and b1536_e4b
on [0.125, 0.26)); the experts are configs of scripts/train_rsgm_posedflow.py, fine-tuned from 1536x6, and the
composites are made by scripts/make_band_model.py. kx123 is the control, with its existing rows of the same
procedures: completion V4 at t14 and t91r5 (scripts/expert_grid.py's recipe), generation by the own sampler and
ode_sde (lambda_sampler.py --model), denoising by the adaptive SMC (anneal_denoise.py at scales 1, 0.25, 0.1, then
adaptive.py --runs), mesh recovery by the anneal kx123_330_14_w50_toes on 3DPW validation, seeds 0-1 (anneal_ehf.py
--model). Rule, loose by the user's wish (the validation is not reliable enough for a hard one): a change counts when
it is beyond the noise of its procedure (completion h = (d mean + d best of 10) / 2 by 1 mm at either point;
denoising MPJPE by 0.3 mm at either level; mesh recovery PA-MPJPE by 2 mm; generation FID_val by 0.0025 or W by 0.10
deg). A row is a candidate if it improves one procedure and worsens none, or if its gains clearly outweigh its losses,
judged with the user on the table (J as a summary, not a gate). No row is dropped by the rule alone; the candidates
the user picks get the test once.

The check after the build: on random poses the score of the new folder equals the new base's above the last edge and
the cascade's below it (both bit for bit in float32 on the CPU).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

from hp.models.io import MANIFEST, load_model, save_model
from hp.models.registry import build_model


def state(folder: Path) -> dict:
    file = folder / "weights_ema.pt" if (folder / "weights_ema.pt").is_file() else folder / "weights.pt"
    return torch.load(file, map_location="cpu", weights_only=True)


def rebase(cascade: Path, base: Path):
    old = json.loads((cascade / MANIFEST).read_text())["build_args"]
    new = json.loads((base / MANIFEST).read_text())["build_args"]
    if old.get("name") != "rsgm_multiband" or new.get("name") != "rsgm":
        raise ValueError(f"need an rsgm_multiband cascade and an rsgm base, got {old.get('name')}, {new.get('name')}")
    for key in ("beta_0", "beta_f", "eps", "num_joints"):
        if old.get(key) != new.get(key):
            raise ValueError(f"{key}: cascade {old.get(key)} against base {new.get(key)}")
    model = build_model("rsgm_multiband", new["num_joints"], experts=old["experts"], edges=old["edges"],
                        blend=old.get("blend", 1.0), members=old.get("members", 1),
                        **{k: v for k, v in new.items() if k not in ("name", "num_joints")})
    experts = {k: v for k, v in state(cascade).items() if k.startswith("experts.")}
    model.load_state_dict(state(base) | experts)
    return model.eval()


@torch.no_grad()
def check(out: Path, cascade: Path, base: Path) -> None:
    new, old, b = (load_model(p, weights="weights_ema").eval() for p in (out, cascade, base))
    torch.manual_seed(0)
    x = load_model(base, weights="weights_ema").sample(64)
    edge = new.edges[-1]
    for t, ref, name in ((0.3, b, "base"), (edge * 1.5, b, "base"), (edge * 0.9, old, "cascade"),
                         (0.01, old, "cascade"), (0.003, old, "cascade")):
        tt = torch.full((64,), t)
        diff = (new.score(x, tt) - ref.score(x, tt)).abs().max().item()
        print(f"t {t:.4f}: against the {name}, max |difference| {diff:.3g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cascade", required=True, type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cascade, base, out = (p.expanduser() for p in (args.cascade, args.base, args.out))
    if out.exists():
        sys.exit(f"{out} exists; not replaced")
    model = rebase(cascade, base)
    for name in ("weights", "weights_ema"):
        save_model(model, out, weights=name)
    print(f"{out}: experts and edges {model.edges} of {cascade}, base {base}")
    check(out, cascade, base)


if __name__ == "__main__":
    main()
