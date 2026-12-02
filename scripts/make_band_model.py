"""Join a base RSGM and an expert of small noise into one model folder (hp.models.band, docs/noise_expert_plan.md):
the expert gives the score below t_s, the base above. The folder has model.json, weights.pt and weights_ema.pt (both
from the runs' EMA weights, else their plain ones), so evaluate.py and every protocol take it as a run. From the root:

    python scripts/make_band_model.py --base ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001 \\
        --expert ~/data/experiments/noise_expert/rsgm_posedflow_expert_s10/run_0001 --t-s 0.05 \\
        --out ~/data/experiments/noise_expert/band/expert_s10_t0.05

One folder per t_s; it takes seconds.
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
    args = build_args(base)
    model = build_model("rsgm_band", args["num_joints"], expert=build_args(expert), t_s=t_s,
                        **{k: v for k, v in args.items() if k not in ("name", "num_joints")})
    state = weights(base) | {f"expert.{k}": v for k, v in weights(expert).items()}
    model.load_state_dict(state)
    return model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, type=Path, help="run folder of the base RSGM (all t)")
    parser.add_argument("--expert", required=True, type=Path, help="run folder of the expert")
    parser.add_argument("--t-s", required=True, type=float, help="the expert gives the score below this time")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    model = make(args.base.expanduser(), args.expert.expanduser(), args.t_s)
    out = args.out.expanduser()
    for name in ("weights", "weights_ema"):
        save_model(model, out, weights=name)
    print(f"{out}: base {args.base}, expert {args.expert}, t_s {args.t_s}")


if __name__ == "__main__":
    main()
