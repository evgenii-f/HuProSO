"""Band diagnostic of the generation (README.md of this folder): the sampler of lambda_sampler.py started at the first
grid time t_g <= t_k of its 100-step grid from training poses noised to s(t_g) (part B of noise_check.py), scored as
the validation stages of the generation: FID_val, FID own, APD, dNN (20 sets of 500) and the harness (Wasserstein,
recall, precision against the 8601 validation poses). VALIDATION; chooses nothing.

Rows per start: "<model> <t> lam1" (the own sampler below t_g); at starts above the switch sqrt(s) = 0.5 rad also
"<model> <t> ode_sde" (ODE down to the switch, SDE below; below the switch it is the own sampler). The starts are
training poses, so FID own and dNN (both against the training poses) are biased low as t_k -> 0; FID_val, APD and the
harness are not. The starts from t = 1 are the stored rows of lambda_sampler.py (generation_sampler/valid/).

    PYTHONPATH=src python explore/evaluation/band_oracle/generation.py --model kx123 --device cuda:0

Output (new): <out>/generation/valid/<row>/{generation,harness}.json (a finished stage is read, not run again).
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generation_sampler"))
from common import OUT, T_STARTS, first_below, model_path, tag  # noqa: E402
from lambda_sampler import SWITCH  # noqa: E402

from hp.evaluation import generation as G  # noqa: E402
from hp.evaluation import pareto as P  # noqa: E402
from hp.models.rsgm import exp_frame  # noqa: E402

SEED = 0


def oracle_sampler(model, train: torch.Tensor, t: float, lam_above: float, lam_below: float, seed: int = SEED):
    """model.sample(n) for the stages: n training poses (uniform draws with replacement, their own generator) noised
    by IGSO(3) of s(t_g) on the CPU in float64, then the lam family of lambda_sampler.sample_lam from t_g down."""
    times = model.sample_times(model.sample_steps)
    k = first_below(times, t)
    tail = times[k:].to(model.device, model.dtype)
    gen = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def sample(n: int, cond=None) -> torch.Tensor:
        model.check_cond(cond, n)
        dtype = model.dtype
        f = model.cond_features(cond, n)
        x0 = train[torch.randint(len(train), (n,), generator=gen)].double().cpu()
        s = model.s(times[k]).expand(n, model.num_joints).clone()
        x = exp_frame(x0, model.tangent_noise(s, gen)).to(model.device, dtype)
        for u, u_next in zip(tail[:-1], tail[1:]):
            lam = lam_above if model.s(u).sqrt() > SWITCH else lam_below
            dt, beta = u - u_next, model.joint_beta(u.expand(n))[..., None]
            s_j = model.joint_s(u.expand(n))
            noise = model.shape_apply(torch.randn(n, model.num_joints, 3, device=model.device, dtype=dtype), s_j, 0.5)
            drift = (1 + lam * lam) / 2 * beta * model.shape_apply(model.score(x, u.expand(n), f), s_j) * dt
            x = exp_frame(x, drift + lam * torch.sqrt(beta * dt) * noise)
        return x
    return sample, float(times[k])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="kx123", help="a name of common.MODELS or a folder")
    parser.add_argument("--name", default=None, help="the model's name in the rows (default --model)")
    parser.add_argument("--times", type=float, nargs="+", default=list(T_STARTS))
    parser.add_argument("--stages", nargs="+", default=["generation", "harness"], choices=["generation", "harness"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    name = args.name or args.model
    path = model_path(args.model)
    run = P.run_folder(path)
    arena = G.Arena("valid", args.device)
    cache = args.out.expanduser() / "generation" / "valid"
    probe = P.load_model(run, device="cpu", weights="weights_ema")
    switch_t = float(probe.t_of_s(torch.tensor(SWITCH ** 2, dtype=torch.float64)))
    rows = []
    for t in args.times:
        rows.append((t, "lam1", 1.0, 1.0))
        if first_below(probe.sample_times(probe.sample_steps), t) < first_below(probe.sample_times(probe.sample_steps),
                                                                                switch_t):
            rows.append((t, "ode_sde", 0.0, 1.0))  # differs from lam1 only above the switch
    for t, sampler, above, below in rows:
        label = f"{name} {tag(t)} {sampler}"

        def build(t=t, above=above, below=below):
            model = P.load_model(run, device=args.device, weights="weights_ema")
            model.sample, _ = oracle_sampler(model, arena.train, t, above, below)
            return model
        t_g = float(probe.sample_times(probe.sample_steps)[first_below(probe.sample_times(probe.sample_steps), t)])
        identity = {"kind": "run", "run": str(run), "weights": "weights_ema",
                    "size": (run / "weights_ema.pt").stat().st_size,
                    "sampler": {"family": "lam", "above": above, "below": below, "switch_rad": SWITCH},
                    "oracle": {"t": t, "t_grid": t_g, "start": "training poses noised by IGSO(3)", "seed": SEED}}
        for stage in args.stages:
            print(f"{label} / {stage}", flush=True)
            G.run_stage(arena, label, stage, build, identity, cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
