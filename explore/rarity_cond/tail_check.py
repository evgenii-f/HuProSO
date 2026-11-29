"""The tail of the generation of RSGM conditioned on rarity against its unconditional twin, read off the Fisher energy
(hp.models.fisher_energy, the fit the model holds). For each model, n samples of its own sampler (EMA weights; the
conditional model draws its conditions from its bank of training conditions), and the same number of training poses:

- the energy: mean, std, q90, q99 (nats);
- the coherence of rarity across the body: var(E) / sum over joints of var(per-joint energy);
- the angle of each joint from its mean over the training poses (chordal mean): q99, as a share of the training q99;
- for the conditional model, whether the condition is obeyed: the correlation of the requested and the achieved
  z-scored group energies, and samples at fixed conditions (all groups at -1, 0, +2, +3 sd).

From the root (writes nothing; the samples are kept in --cache to be read again):

    python explore/rarity_cond/tail_check.py --device mps \\
        --run ~/data/experiments/rarity_cond/rsgm_posedflow_rdw_rarity_s10/run_0001 \\
        --base ~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hp.data.amass_cfg import AmassJoints4Learning  # noqa: E402
from hp.evaluation.data import load_reference  # noqa: E402
from hp.models.io import load_model  # noqa: E402

ROTATIONS, SPLIT = "~/data/AMASS_rotations_posedflow_c10", "posedflow"
NAMES = [j.name for j in AmassJoints4Learning]
SHOWN = ["Spine2", "Spine1", "Spine0", "Neck", "Head", "LeftArm", "RightArm", "LeftElbow", "LeftUpLeg", "LeftLeg"]


@torch.no_grad()
def draw(model, n: int, cond=None, chunk: int = 2500) -> torch.Tensor:
    out = []
    for i in range(0, n, chunk):
        c = None if cond is None else cond[i:i + chunk].to(model.device)
        out.append(model.sample(min(chunk, n - i), c).cpu().double())
    return torch.cat(out)


def angles(x: torch.Tensor, mean: torch.Tensor) -> torch.Tensor:
    r = mean.transpose(-1, -2) @ x
    return torch.rad2deg(torch.acos(((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", default="~/data/experiments/rarity_cond/tail_check_samples.pt")
    args = parser.parse_args()
    torch.manual_seed(0)
    model = load_model(Path(args.run).expanduser(), weights="weights_ema").to(args.device).eval()
    base = load_model(Path(args.base).expanduser(), weights="weights_ema").to(args.device).eval()
    energy = model.rarity_energy.cpu().double()
    cache = Path(args.cache).expanduser()
    if cache.is_file():
        samples = torch.load(cache, weights_only=True)
    else:
        bank = model.draw_conditions(args.n).cpu()
        samples = {"rarity (bank)": draw(model, args.n, bank), "bank": bank, "base": draw(base, args.n),
                   "rarity (null)": draw(model, args.n, torch.full((args.n, 3), float("nan")))}
        for level in (-1.0, 0.0, 2.0, 3.0):
            samples[f"rarity (all {level:+.0f} sd)"] = draw(model, 2000, torch.full((2000, 3), level))
        torch.save(samples, cache)
    train = load_reference("train", ROTATIONS, SPLIT)
    train = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(0))[:args.n]].double()
    u, _, vt = torch.linalg.svd(train.mean(0))
    mean = u @ vt
    sets = {"train": train, **{k: v for k, v in samples.items() if k != "bank"}}
    mu, sd = model.rarity_mean.cpu().double(), model.rarity_std.cpu().double()

    print("| poses | n | E mean | E std | q90 | q99 | var(E) / sum var(joints) | z legs / spine / arms (mean) "
          "| q99 angle / train: " + " / ".join(SHOWN) + " |")
    print("|---|---|---|---|---|---|---|---|---|")
    a_train = torch.quantile(angles(train, mean), 0.99, dim=0)
    for name, x in sets.items():
        un, p = energy.terms(x)
        per_joint = un + 0.5 * (p + p.transpose(1, 2)).sum(-1)
        e = per_joint.sum(-1)
        q = torch.quantile(e, torch.tensor([0.9, 0.99], dtype=e.dtype))
        z = ((energy.groups(x) - mu) / sd).mean(0)
        ratio = torch.quantile(angles(x, mean), 0.99, dim=0) / a_train
        print(f"| {name} | {len(x)} | {e.mean():.1f} | {e.std():.1f} | {q[0]:.1f} | {q[1]:.1f} | "
              f"{e.var() / per_joint.var(0).sum():.2f} | {' / '.join(f'{v:+.2f}' for v in z)} | "
              + " / ".join(f"{ratio[NAMES.index(j)]:.2f}" for j in SHOWN) + " |")

    got = (energy.groups(samples["rarity (bank)"]) - mu) / sd
    want = samples["bank"].double()
    corr = [float(torch.corrcoef(torch.stack([want[:, g], got[:, g]]))[0, 1]) for g in range(3)]
    print(f"\nthe condition obeyed (bank draws): correlation of requested and achieved z, legs / spine / arms: "
          + " / ".join(f"{c:.2f}" for c in corr)
          + f"; mean |achieved - requested| {float((got - want).abs().mean()):.2f} sd")


if __name__ == "__main__":
    main()
