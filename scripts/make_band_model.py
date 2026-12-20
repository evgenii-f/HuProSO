"""Join a base RSGM and experts of small noise into one model folder (hp.models.band, docs/noise_expert_plan.md).

One expert and no blend: `rsgm_band`, the expert below t_s, the base above. Several experts (the lowest band first)
or a blend: `rsgm_multiband`, expert i on [t_s[i-1], t_s[i]) (from 0 for the first), the base above the last t_s;
--blend b > 1 moves the weight across each edge e linearly in log t over [e/b, e*b]. The folder has model.json,
weights.pt and weights_ema.pt (both from the runs' EMA weights, else their plain ones), so evaluate.py and every
protocol take it as a run. From the root:

    python scripts/make_band_model.py --base ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 \\
        --expert ~/data/experiments/noise_expert/rsgm_posedflow_expert_s10/run_0001 --t-s 0.05 \\
        --out ~/data/experiments/noise_expert/band/expert_s10_t0.05
    N=~/data/experiments/noise_expert
    python scripts/make_band_model.py --base ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 \\
        --expert $N/rsgm_posedflow_kx_e1_s10/run_0001 $N/rsgm_posedflow_kx_e2_s10/run_0001 --t-s 0.006 0.02 \\
        --blend 1.5 --out $N/band/kx_e12_blend

One folder per setting; it takes seconds.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hp.models.io import MANIFEST, save_model  # noqa: E402
from hp.models.registry import build_model  # noqa: E402


def weights(folder: Path) -> dict:
    """The EMA weights of a run or checkpoint folder, else its plain ones."""
    file = folder / "weights_ema.pt" if (folder / "weights_ema.pt").is_file() else folder / "weights.pt"
    return torch.load(file, map_location="cpu", weights_only=True)


def build_args(folder: Path) -> dict:
    args = json.loads((folder / MANIFEST).read_text())["build_args"]
    if args.get("name") != "rsgm":
        raise ValueError(f"{folder} is not an RSGM ({args.get('name')!r}).")
    return args


def make(base: Path, expert: Path, t_s: float):
    """rsgm_band: one expert below t_s."""
    args = build_args(base)
    model = build_model("rsgm_band", args["num_joints"], expert=build_args(expert), t_s=t_s,
                        **{k: v for k, v in args.items() if k not in ("name", "num_joints")})
    state = weights(base) | {f"expert.{k}": v for k, v in weights(expert).items()}
    model.load_state_dict(state)
    return model.eval()


def make_multi(base: Path, experts: list, edges: list, blend: float = 1.0):
    """rsgm_multiband: experts (lowest band first) with their upper edges, the base above."""
    args = build_args(base)
    model = build_model("rsgm_multiband", args["num_joints"], experts=[build_args(e) for e in experts], edges=edges,
                        blend=blend, **{k: v for k, v in args.items() if k not in ("name", "num_joints")})
    state = weights(base)
    for i, e in enumerate(experts):
        state |= {f"experts.{i}.{k}": v for k, v in weights(e).items()}
    model.load_state_dict(state)
    return model.eval()


def make_with_base(composite: Path, base: Path):
    """The rsgm_multiband of `composite` with its base network replaced by that of `base`: the same experts, edges
    and blend. Below the last edge only the experts answer, so nothing of the old base is used."""
    spec = json.loads((composite / MANIFEST).read_text())["build_args"]
    if spec.get("name") != "rsgm_multiband":
        raise ValueError(f"{composite} is not an rsgm_multiband ({spec.get('name')!r}).")
    args = build_args(base)
    model = build_model("rsgm_multiband", args["num_joints"], experts=spec["experts"], edges=spec["edges"],
                        blend=spec["blend"], **{k: v for k, v in args.items() if k not in ("name", "num_joints")})
    state = weights(base) | {k: v for k, v in weights(composite).items() if k.startswith("experts.")}
    model.load_state_dict(state)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path, help="run folder of the base RSGM (all t)")
    parser.add_argument("--expert", required=True, type=Path, nargs="+", help="run folders of the experts, lowest first")
    parser.add_argument("--t-s", required=True, type=float, nargs="+", help="the upper edge of each expert's band")
    parser.add_argument("--blend", type=float, default=1.0, help="1: hard switches; b > 1: log-linear over [e/b, e*b]")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    experts = [e.expanduser() for e in args.expert]
    if len(experts) != len(args.t_s):
        parser.error(f"one --t-s per expert: {len(experts)} experts, {len(args.t_s)} edges")
    if len(experts) == 1 and args.blend == 1.0:
        model = make(args.base.expanduser(), experts[0], args.t_s[0])
    else:
        model = make_multi(args.base.expanduser(), experts, args.t_s, args.blend)
    out = args.out.expanduser()
    for name in ("weights", "weights_ema"):
        save_model(model, out, weights=name)
    print(f"{out}: base {args.base}, experts {[str(e) for e in args.expert]}, t_s {args.t_s}, blend {args.blend}")


if __name__ == "__main__":
    main()
