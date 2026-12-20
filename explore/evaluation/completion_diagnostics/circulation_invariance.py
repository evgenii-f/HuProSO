"""Does a circulation term in the reverse SDE keep the distribution of the samples?

The reverse SDE of RSGM moves a pose by beta score dt + sqrt(beta dt) noise. With an exact score and continuous time,

    beta (score + alpha A score) dt + sqrt(beta dt) noise,    A = B (x) I_3,  B = -B^T constant, between the joints,

has the same marginals at every time: the extra field is divergence free with respect to p_t, since the left-invariant
fields of different factors of SO(3)^J commute (non-reversible Langevin dynamics). That is a statement about the exact
score. Here it is tested with our network and our integrator, without any conditioning: samples with alpha > 0 are
compared with samples with alpha = 0, against the difference between seeds of alpha = 0.

Distance between two sets of poses: the energy distance 2 E|X - Y| - E|X - X'| - E|Y - Y'| (unbiased, so about 0 and
of either sign for equal distributions), on two representations of the whole pose, so that the dependence between
joints counts:

    positions   the 21 joint positions of the body from the rotations (the two toes at rest), |.| the Euclidean norm
                of the 63 numbers / sqrt(21): mm per joint (rms);
    rotations   the 19 rotation matrices of the model, |.| the Frobenius norm of the 171 numbers / sqrt(19).

Also printed: the energy distance to real poses (training and test: the test poses are other datasets, so far from
both), the spread of a set (E|X - X'|) and the shift of its mean pose from that of alpha = 0.
B is a random dense skew-symmetric matrix of spectral norm 1 (fixed seed). Run from the root:

    PYTHONPATH=src python explore/evaluation/completion_diagnostics/circulation_invariance.py
"""
import argparse
import json
import time
from pathlib import Path

import roma
import torch

from center_error import forward_kinematics
from hp.evaluation.completion import KEEP, Body, test_poses
from hp.models.io import load_model
from hp.models.rsgm import exp_frame

RUN = "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001"


def skew(joints: int, seed: int = 0, symmetric: bool = False) -> torch.Tensor:
    """A random skew-symmetric matrix [J, J] of spectral norm 1; symmetric=True: the symmetric one of the same draw
    with a zero diagonal (the control: such a coupling does change the distribution)."""
    m = torch.randn(joints, joints, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    b = m + m.T if symmetric else m - m.T
    b = b - torch.diag(torch.diag(b))
    return b / torch.linalg.matrix_norm(b, ord=2)


@torch.no_grad()
def sample(model, n: int, alpha: float, coupling: torch.Tensor, steps: int, schedule, seed: int) -> torch.Tensor:
    """RSGM.sample with the Euler-Maruyama step (the same calls of the random generator), the score in the drift
    replaced by score + alpha * coupling score; [n, J, 3, 3]."""
    torch.manual_seed(seed)
    dtype, device, joints = model.dtype, model.device, model.num_joints
    f = model.cond_features(None, n)
    coupling = coupling.to(device, dtype)
    x = roma.random_rotmat(n * joints, device=device, dtype=dtype).reshape(n, joints, 3, 3)
    times = model.sample_times(steps, schedule).to(device, dtype)
    for t, t_next in zip(times[:-1], times[1:]):
        dt, beta = -(t_next - t), model.joint_beta(t.expand(n))[..., None]
        s_j = model.joint_s(t.expand(n))
        noise = model.shape_apply(torch.randn(n, joints, 3, device=device, dtype=dtype), s_j, 0.5)
        score = model.shape_apply(model.score(x, t.expand(n), f), s_j)
        if alpha:
            score = score + alpha * torch.einsum("ij,bjk->bik", coupling, score)
        x = exp_frame(x, beta * score * dt + torch.sqrt(beta * dt) * noise)
    return x


def train_poses(n: int, rotations: str = "~/data/AMASS_rotations_posedflow_c10", seed: int = 0) -> torch.Tensor:
    """n random training poses [n, 21, 3, 3] (as pose_statistics of hp.evaluation.completion reads them)."""
    q = torch.as_tensor(torch.load(Path(rotations).expanduser() / "PoseDFlow_train.pt", weights_only=True))
    pick = torch.randperm(len(q), generator=torch.Generator().manual_seed(seed))[:n]
    return roma.unitquat_to_rotmat(q[pick, 1:22].double())


def features(x19: torch.Tensor, rest: torch.Tensor, parents) -> dict:
    """The two representations of poses [n, 19, 3, 3] (double, cpu)."""
    x19 = roma.special_procrustes(x19.cpu().double())
    poses = torch.eye(3, dtype=torch.float64).expand(len(x19), 21, 3, 3).clone()
    poses[:, KEEP] = x19
    positions = forward_kinematics(poses, rest, parents)[:, 1:] * 1000
    return {"positions": positions.reshape(len(x19), -1) / 21 ** 0.5, "rotations": x19.reshape(len(x19), -1) / 19 ** 0.5}


def within(a: torch.Tensor) -> float:
    n = len(a)
    return float(torch.cdist(a, a).sum() / (n * (n - 1)))


def energy(a: torch.Tensor, b: torch.Tensor, within_a: float, within_b: float) -> float:
    return 2 * float(torch.cdist(a, b).mean()) - within_a - within_b


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default=RUN)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--schedule", default="edm")
    parser.add_argument("--alphas", default="0.25,0.5,1,2")
    parser.add_argument("--baselines", type=int, default=5, help="seeds of alpha = 0: the floor of the distance")
    parser.add_argument("--coupling", default="skew", choices=["skew", "symmetric"],
                        help="symmetric: the positive control of the test (not a circulation)")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out", default="~/data/experiments/completion/center_error/circulation_invariance.json")
    args = parser.parse_args()

    model = load_model(Path(args.run).expanduser(), device=args.device, weights="weights_ema").eval()
    coupling = skew(model.num_joints, symmetric=args.coupling == "symmetric")
    print(f"model: {model.num_joints} joints, sampler {model.sampler}, {model.sample_steps} steps, schedule "
          f"{model.schedule}; joint_axes {model.joint_axes is not None}, joint_scale {model.joint_scale is not None}; "
          f"device {args.device}", flush=True)
    if model.sampler == "euler_maruyama":
        torch.manual_seed(123)
        own = model.sample(256)
        mine = sample(model, 256, 0.0, coupling, model.sample_steps, None, 123)
        print(f"alpha = 0 against RSGM.sample (same seed): the largest difference of an entry {(own - mine).abs().max():.2e}",
              flush=True)

    body = Body()
    rest = body(torch.eye(3).expand(1, 21, 3, 3))[1][0]
    parents = [int(p) for p in body.model.kintree_table[0][:22]]
    real = test_poses()
    pick = torch.randperm(len(real), generator=torch.Generator().manual_seed(0))[: args.n]
    sets = {"test": features(real[pick][:, KEEP], rest, parents),
            "train": features(train_poses(args.n)[:, KEEP], rest, parents)}
    runs = [(f"alpha 0, seed {i}", 0.0, i) for i in range(args.baselines)]
    runs += [(f"alpha {a}", float(a), 100 + i) for i, a in enumerate(args.alphas.split(","))]
    for name, alpha, seed in runs:
        start = time.time()
        sets[name] = features(sample(model, args.n, alpha, coupling, args.steps, args.schedule, seed), rest, parents)
        print(f"{name}: sampled in {time.time() - start:.0f} s", flush=True)

    base = [name for name, alpha, _ in runs if alpha == 0]
    table = {}
    for kind in ("positions", "rotations"):
        w = {name: within(s[kind]) for name, s in sets.items()}
        floor = [energy(sets[a][kind], sets[b][kind], w[a], w[b]) for i, a in enumerate(base) for b in base[i + 1:]]
        floor = torch.tensor(floor)
        unit = "mm" if kind == "positions" else "Frobenius / sqrt(19)"
        print(f"\n{kind} ({unit}); floor: the energy distance between two seeds of alpha = 0, {len(floor)} pairs: "
              f"mean {floor.mean():+.4f}, min {floor.min():+.4f}, max {floor.max():+.4f}")
        print("\n| samples | energy distance to alpha = 0 (mean over its seeds) | min ... max | to training poses "
              "| to test poses | spread | shift of the mean pose |\n|---|---|---|---|---|---|---|")
        mean0 = torch.stack([sets[b][kind].mean(0) for b in base]).mean(0)
        for name, alpha, _ in runs:
            others = [b for b in base if b != name]
            d = torch.tensor([energy(sets[name][kind], sets[b][kind], w[name], w[b]) for b in others])
            to_train = energy(sets[name][kind], sets["train"][kind], w[name], w["train"])
            to_test = energy(sets[name][kind], sets["test"][kind], w[name], w["test"])
            shift = float((sets[name][kind].mean(0) - mean0).norm())
            table[f"{kind}/{name}"] = {"to_baseline": float(d.mean()), "min": float(d.min()), "max": float(d.max()),
                                       "to_train": to_train, "to_test": to_test, "spread": w[name], "shift": shift}
            print(f"| {name} | {d.mean():+.4f} | {d.min():+.4f} ... {d.max():+.4f} | {to_train:.4f} | {to_test:.4f} | {w[name]:.2f} | "
                  f"{shift:.3f} |")
        for real_set in ("train", "test"):
            print(f"| {real_set} poses | | | | | {w[real_set]:.2f} | "
                  f"{float((sets[real_set][kind].mean(0) - mean0).norm()):.3f} |")
        table[f"{kind}/floor"] = {"mean": float(floor.mean()), "min": float(floor.min()), "max": float(floor.max())}
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": args.run, "n": args.n, "steps": args.steps, "schedule": args.schedule,
                               "coupling": args.coupling, "table": table}, indent=1))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
