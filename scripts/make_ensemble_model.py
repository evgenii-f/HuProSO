"""Join K cascades (rsgm_multiband) with the same base, edges and blend into one whose score in each band is the mean
of the K experts there (rsgm_multiband with members = K; hp.models.band). No training; the folder is a run for
evaluate.py and every protocol. From the root:

    E=~/data/experiments/noise_expert
    python scripts/make_ensemble_model.py --cascades $E/band/kx123 $E/ensemble/composites/{scr_s20,scr_s21,bag_s20,bag_s21} \\
        --out $E/ensemble/composites/all5

The check after the build: on random poses the new score equals the mean of the cascades' scores below the last edge
and the base's above it (float32 on the CPU).
"""
import argparse
import json
import sys
from pathlib import Path

import roma
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hp.models.io import MANIFEST, load_model, save_model  # noqa: E402
from hp.models.registry import build_model  # noqa: E402

BASE_KEYS = ("experts.",)


def state(folder: Path) -> dict:
    file = folder / "weights_ema.pt" if (folder / "weights_ema.pt").is_file() else folder / "weights.pt"
    return torch.load(file, map_location="cpu", weights_only=True)


def make(cascades):
    args = [json.loads((Path(c) / MANIFEST).read_text())["build_args"] for c in cascades]
    first = args[0]
    if any(a.get("name") != "rsgm_multiband" or a.get("members", 1) != 1 for a in args):
        raise ValueError("every input must be an rsgm_multiband cascade with one expert per band")
    for a, c in zip(args[1:], cascades[1:]):
        if a["edges"] != first["edges"] or a.get("blend", 1.0) != first.get("blend", 1.0):
            raise ValueError(f"{c}: other edges or blend than {cascades[0]}")
        if {k: v for k, v in a.items() if k != "experts"} != {k: v for k, v in first.items() if k != "experts"}:
            raise ValueError(f"{c}: another base than {cascades[0]}")
    states = [state(Path(c)) for c in cascades]
    base = {k: v for k, v in states[0].items() if not k.startswith(BASE_KEYS)}
    for s, c in zip(states[1:], cascades[1:]):
        if any(not torch.equal(s[k], v) for k, v in base.items()):
            raise ValueError(f"{c}: its base weights differ from {cascades[0]}'s")
    k, bands = len(cascades), len(first["edges"])
    experts, new = [], dict(base)
    for j in range(bands):
        for m, (a, s) in enumerate(zip(args, states)):
            experts.append(a["experts"][j])
            prefix = f"experts.{j}."
            new |= {f"experts.{j * k + m}.{key[len(prefix):]}": v for key, v in s.items() if key.startswith(prefix)}
    build = {kk: v for kk, v in first.items() if kk not in ("name", "num_joints", "experts")}
    model = build_model("rsgm_multiband", first["num_joints"], experts=experts, members=k, **build)
    model.load_state_dict(new)
    return model.eval()


@torch.no_grad()
def check(model, cascades, n: int = 64):
    members = [load_model(Path(c), "cpu", "weights_ema") for c in cascades]
    x = roma.random_rotmat(n * model.num_joints, generator=torch.Generator().manual_seed(0)).reshape(
        n, model.num_joints, 3, 3)
    edge = model.edges[-1]
    for t in (0.003, 0.01, 0.03, edge * 0.99, edge, 0.3):
        tt = torch.full((n,), t)
        want = sum(m.score(x, tt) for m in members) / len(members) if t < edge else members[0].score(x, tt)
        err = (model.score(x, tt) - want).abs().max().item()
        print(f"  t {t:.4f}: max |score - expected| {err:.2e}")
        if err > 1e-4:
            raise SystemExit("the check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cascades", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.expanduser()
    if (out / MANIFEST).exists():
        raise SystemExit(f"{out} exists; not overwritten")
    cascades = [c.expanduser() for c in args.cascades]
    model = make(cascades)
    check(model, cascades)
    save_model(model, out)
    save_model(model, out, weights="weights_ema")
    print(f"written {out}: {len(cascades)} members per band, edges {model.edges}")


if __name__ == "__main__":
    main()
