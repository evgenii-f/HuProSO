"""Post-hoc EMA of EDM2 (Karras et al. 2024, "Analyzing and Improving the Training Dynamics of Diffusion Models";
NVlabs/edm2, training/phema.py), for hp.training.trainer.

During training a few power-function EMAs of the weights are kept (PowerFunctionEMA), each with the profile
w(tau) ~ tau^gamma over the steps tau <= t (gamma from the relative width std of the profile, exp_to_std), and their
snapshots are saved every so many steps. After training the EMA of any other std is reconstructed as a linear
combination of the snapshots (reconstruct): the coefficients make the combined profile closest, in L2 over the
steps, to the profile wanted at the last step. So the length of the EMA is chosen after training, on validation.

Times are counted in optimizer steps (EDM2 counts images; only their ratios matter). The correlation of two profiles
is integrated in closed form over continuous time (EDM2 sums over discrete steps), which is the same up to O(1/t).

    python scripts/reconstruct_phema.py --run <run folder> --stds 0.03 0.05 0.08 0.1 0.13 0.16
"""
import copy
import json
import math
import re
import shutil
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

SNAPSHOTS = "phema"  # <run folder>/phema/<step:06d>-<std:.3f>.pt
SNAPSHOT = re.compile(r"(\d{6})-(\d+\.\d{3})\.pt")


def exp_to_std(gamma: float) -> float:
    """The relative std of the profile tau^gamma on [0, 1]."""
    return math.sqrt((gamma + 1) / ((gamma + 2) ** 2 * (gamma + 3)))


def std_to_exp(std: float) -> float:
    """The exponent gamma of the profile with relative std `std` (the largest real root of EDM2's cubic)."""
    t = std ** -2
    roots = np.roots([1, 7, 16 - t, 12 - t])
    return float(roots.real[np.abs(roots.imag) < 1e-9].max())


class PowerFunctionEMA:
    """EMAs of the weights with the profiles of `stds`: after update number t, p_ema <- lerp(p_ema, p, 1 - beta_t)
    with beta_t = (1 - 1 / t)^(gamma + 1), so the EMA after t steps weighs step tau by (gamma + 1) tau^gamma / t^(gamma+1)."""

    def __init__(self, model: torch.nn.Module, stds: Sequence[float]):
        self.stds = [float(s) for s in stds]
        self.exps = [std_to_exp(s) for s in self.stds]
        self.models = []
        for _ in self.stds:
            m = copy.deepcopy(model).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            self.models.append(m)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        for gamma, ema in zip(self.exps, self.models):
            beta = (1 - 1 / self.updates) ** (gamma + 1)
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.lerp_(p.detach(), 1 - beta)
            for b_ema, b in zip(ema.buffers(), model.buffers()):
                b_ema.copy_(b)

    def state_dict(self) -> dict:
        return {"updates": self.updates, "stds": self.stds, "models": [m.state_dict() for m in self.models]}

    def load_state_dict(self, state: dict) -> None:
        if [float(s) for s in state["stds"]] != self.stds:
            raise ValueError(f"The saved post-hoc EMA has stds {state['stds']}, the run {self.stds}.")
        self.updates = int(state["updates"])
        for m, sd in zip(self.models, state["models"]):
            m.load_state_dict(sd)

    def save_snapshots(self, run_dir, step: int) -> None:
        """<run_dir>/phema/<step>-<std>.pt: the state of every profile, in float16 as EDM2 keeps them."""
        folder = Path(run_dir) / SNAPSHOTS
        folder.mkdir(parents=True, exist_ok=True)
        for std, m in zip(self.stds, self.models):
            state = {k: v.detach().to("cpu", torch.float16) if v.is_floating_point() else v.detach().cpu()
                     for k, v in m.state_dict().items()}
            torch.save(state, folder / f"{step:06d}-{std:.3f}.pt")


def _log_correlation(t_a, g_a, t_b, g_b):
    """log of the integral over tau of p_a(tau) p_b(tau), with p(tau) = (g + 1) tau^g / t^(g + 1) on [0, t]."""
    m = np.minimum(t_a, t_b)
    return (np.log(g_a + 1) + np.log(g_b + 1) + (g_a + g_b + 1) * np.log(m) - np.log(g_a + g_b + 1)
            - (g_a + 1) * np.log(t_a) - (g_b + 1) * np.log(t_b))


def coefficients(steps: Sequence[int], stds: Sequence[float], t_end: int, std: float) -> np.ndarray:
    """The weights of the snapshots (taken at `steps` with profiles `stds`) whose combination is closest to the profile
    of `std` at step t_end; they sum to 1, as EDM2's."""
    t = np.asarray(steps, dtype=np.float64) / t_end
    g = np.asarray([std_to_exp(s) for s in stds])
    a = np.exp(_log_correlation(t[:, None], g[:, None], t[None, :], g[None, :]))
    b = np.exp(_log_correlation(t, g, 1.0, std_to_exp(std)))
    x = np.linalg.lstsq(a, b, rcond=1e-12)[0]
    return x / x.sum()


def snapshots(run_dir) -> List[tuple]:
    """(step, std, path) of the saved snapshots, by step."""
    found = []
    for path in (Path(run_dir) / SNAPSHOTS).glob("*.pt"):
        match = SNAPSHOT.fullmatch(path.name)
        if match:
            found.append((int(match.group(1)), float(match.group(2)), path))
    return sorted(found)


def reconstruct(run_dir, std: float, t_end: int = None) -> Dict[str, torch.Tensor]:
    """The weights of the post-hoc EMA of `std` at t_end (default: the last snapshot), in float32."""
    found = snapshots(run_dir)
    if not found:
        raise FileNotFoundError(f"No post-hoc EMA snapshots in {Path(run_dir) / SNAPSHOTS}.")
    if t_end is not None:
        found = [f for f in found if f[0] <= t_end]
    t_end = t_end or found[-1][0]
    x = coefficients([f[0] for f in found], [f[1] for f in found], t_end, std)
    out = None
    for (_, _, path), c in zip(found, x):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if out is None:
            out = {k: torch.zeros_like(v, dtype=torch.float32) if v.is_floating_point() else v.clone()
                   for k, v in state.items()}
        for k, v in state.items():
            if v.is_floating_point():
                out[k] += float(c) * v.float()
    return out


def write_model(run_dir, std: float, t_end: int = None) -> Path:
    """<run_dir>/phema_<std>: model.json of the run and the reconstructed weights as weights.pt and weights_ema.pt,
    a model folder that the evaluation tools load like a run."""
    run_dir = Path(run_dir)
    folder = run_dir / f"phema_{std:.3f}"
    folder.mkdir(exist_ok=True)
    shutil.copy(run_dir / "model.json", folder / "model.json")
    weights = reconstruct(run_dir, std, t_end)
    for name in ("weights.pt", "weights_ema.pt"):
        torch.save(weights, folder / name)
    (folder / "phema.json").write_text(json.dumps({"std": std, "t_end": t_end or snapshots(run_dir)[-1][0]}))
    return folder
