"""Check for a constant field and inspect 20-call validation results at earlier EMAs.

    PYTHONPATH=src python -m explore.evaluation.joint_fm_diagnostics --device mps

Add --zero-motion after motion evaluation to check the identity flow on the same sequences.
A fresh run keeps all EMAs together. Only the original split run needs the
5k EMA from the Mac handoff. The primary endpoint remains the final EMA.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from explore.evaluation.joint_fm_score import generation, motion
from explore.training.joint_fm_full import FULL, SEED, STEPS, TRACE_KEYS, make_batch, pair
from explore.training.joint_fm_score import ROOT, SEEDS
from hp.evaluation.data import load_reference
from hp.evaluation.pareto import ROTATIONS
from hp.models.poserfm import PoseRFM
from hp.models.rsgm import RSGM


def stats(z):
    return dict(
        rms=z.double().square().mean().sqrt().item(),
        max_range=(z.amax(dim=0) - z.amin(dim=0)).max().item(),
    )


@torch.no_grad()
def fields(nets, x, t):
    joint = nets["joint"]
    h = torch.cat((x.flatten(1), t[:, None]), 1)
    for layer in list(joint.trunk.children())[:-1]:
        h = layer(h)
    v, q = joint(x, t)
    return dict(
        sfm_v=stats(nets["sfm"].velocity(x, t)),
        joint_v=stats(v),
        joint_q=stats(q),
        joint_last_preactivation_max=h.max().item(),
        joint_last_activation_abs_max=joint.trunk[-1](h).abs().max().item(),
    )


def trace_summary(path, checkpoint):
    """Validate the logged updates and summarize the previous collapse window."""
    rows = []
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "resume_from" in row:
                del rows[row["resume_from"] :]
                continue
            assert row["step"] == len(rows) + 1
            assert row["batch_seed"] == checkpoint["seed"] * 100000 + len(rows)
            rows.append(row)
    assert len(rows) == checkpoint["step"]
    schedule = checkpoint["scheduler"]
    initial_lr = schedule["base_lrs"][0]
    for i, row in enumerate(rows):
        assert row["lr"] == initial_lr * schedule["gamma"] ** (i // schedule["step_size"])
    values = np.array([[row[k] for k in TRACE_KEYS] for row in rows], dtype=float)
    assert np.isfinite(values).all()
    for entry in checkpoint["history"]:
        end = entry["step"]
        start = (end - 1) // 1000 * 1000
        np.testing.assert_allclose(values[start:end, :3].mean(axis=0), entry["train"], rtol=1e-5)
    result = dict(initial_lr=initial_lr, final_lr=rows[-1]["lr"], updates=len(rows), metrics={})
    for key, column in zip(TRACE_KEYS, values.T):
        stats = dict(
            median=float(np.median(column)),
            maximum=float(column.max()),
            max_step=int(column.argmax()) + 1,
            max_14001_16000=float(column[14000:16000].max()),
        )
        if key.endswith("_norm"):
            stats["clipped_steps"] = int((column > 1).sum())
        result["metrics"][key] = stats
    return result


def diagnose(root, handoff, device, early_steps=(5000, 10000, 15000)):
    checkpoint = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
    assert checkpoint["step"] == checkpoint["scheduler"]["last_epoch"] == STEPS
    assert checkpoint["seed"] == SEED
    assert checkpoint["history"] == json.loads((root / "history.json").read_text())
    if handoff is None:
        handoff = root if (root / "ema_5000.pt").is_file() else FULL
    if handoff != root:
        prefix = json.loads((handoff / "history.json").read_text())
        assert prefix[-1]["step"] == 5000 and checkpoint["history"][: len(prefix)] == prefix
    valid = load_reference("valid", ROTATIONS, "posedflow")
    diffusion = RSGM(19, hidden=(8,), beta_f=7.5, loss_t_min=0.002)
    t, x, v, q = make_batch(valid, diffusion, 2526, "cpu")
    out = dict(
        valid_poses=len(t),
        zero_loss=[target.square().sum((1, 2)).mean().item() for target in (v, q)],
        fields={},
        generation_20={},
    )
    if (root / "steps.jsonl").exists():
        out["trace"] = trace_summary(root / "steps.jsonl", checkpoint)
        print(out["trace"], flush=True)
    nets = pair("cpu").requires_grad_(False).eval()
    for step in range(5000, STEPS + 1, 5000):
        folder = handoff if step == 5000 else root
        state = torch.load(folder / f"ema_{step}.pt", map_location="cpu", weights_only=True)
        if step == STEPS:
            assert all(torch.equal(w, checkpoint["ema"][k]) for k, w in state.items())
        nets.load_state_dict(state)
        out["fields"][str(step)] = fields(nets, x, t)
        print(step, out["fields"][str(step)], flush=True)
    nets.load_state_dict(checkpoint["nets"])
    out["fields"]["live_30000"] = fields(nets, x, t)
    del checkpoint
    nets.to(device)
    for step in early_steps:
        folder = handoff if step == 5000 else root
        nets.load_state_dict(torch.load(folder / f"ema_{step}.pt", map_location="cpu", weights_only=True))
        rows = ("sfm", "joint", "joint_sde")
        repeats = [generation(nets, seed, valid, budgets=(20,), rows=rows)[20] for seed in SEEDS]
        out["generation_20"][str(step)] = {
            label: {k: [float(np.mean(r[label][k])) for r in repeats] for k in repeats[0][label]} for label in rows
        }
    return out


def zero_motion(root, device):
    """The identical D-Flow objective and random draws with a zero velocity at every step."""
    identity = PoseRFM(19, hidden=(1,)).requires_grad_(False).eval().to(device)
    for p in identity.parameters():
        p.zero_()
    repeats = []
    for seed in SEEDS:
        reference = json.loads((root / f"motion_{seed}.json").read_text())
        control = motion({"zero": identity}, seed)
        assert control["sequences"] == reference["sequences"]
        repeats.append(control["mpjpe_mm"]["zero"])
    return dict(seeds=SEEDS, mpjpe_mm=repeats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "ws2_s10_5000/full_s10")
    parser.add_argument("--handoff", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--early-steps", type=int, nargs="+", choices=range(5000, STEPS, 5000), default=(5000, 10000, 15000)
    )
    parser.add_argument("--zero-motion", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.zero_motion:
        result = zero_motion(args.root, args.device)
        name = "zero_motion.json"
    else:
        result = diagnose(args.root, args.handoff, args.device, args.early_steps)
        name = "diagnostics.json"
    with (args.root / name).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
