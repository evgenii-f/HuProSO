"""Shared parts of the band diagnostic (README.md of this folder): the start times and the tail of a procedure's grid.

A procedure is started at the first time t_g <= t_k of its own time grid, from the true pose noised by IGSO(3) of
s(t_g), and runs the steps of that grid below t_g as it would from t = 1. The anneal of hp.hmr.anneal lays its EDM grid
uniformly in s^(1 / (2 rho)) between its start and eps, so the tail of the full grid from index k is the grid of
steps - k steps that starts at sqrt(s(t_g)) (checked by tail_settings).
"""
import dataclasses
from pathlib import Path

import torch

from hp.hmr.anneal import AnnealSettings, anneal_times

T_STARTS = (0.6, 0.26, 0.12, 0.06, 0.02, 0.006)  # 0.26: sqrt(s) = 0.5 rad; 0.06, 0.02, 0.006: kx123's edges
OUT = Path("~/data/experiments/band_oracle").expanduser()
MODELS = {"kx123": "~/data/experiments/noise_expert/band/kx123",
          "s10": "~/data/experiments/factorial/rsgm_posedflow_fact_RDW_s10/run_0001",
          "1536x6": "~/data/experiments/rsgm_posedflow_s10/run_0001"}


def tag(t: float) -> str:
    """The name of a start in folders and labels: t0.26."""
    return f"t{t:g}"


def model_path(name: str) -> Path:
    """The folder of a model: a name of MODELS or a path."""
    return Path(MODELS.get(name, name)).expanduser()


def first_below(times: torch.Tensor, t: float) -> int:
    """The index of the first grid time <= t among the step times (rsgm_inpaint's resume)."""
    return int((times[:-1] > t).sum())


def tail_settings(model, settings: AnnealSettings, t: float) -> tuple:
    """(settings, t_g): the anneal from the first grid time t_g <= t of its full grid (start_at = sqrt(s(t_g)), the
    steps below t_g), the same times as the full anneal's from t_g on. Without an exploring step below t_g, smc has
    nothing to do: the K particles then start apart and only refine (smc off, explore_particles None, weight_power 1)."""
    full = anneal_times(model, settings.steps, settings.schedule, None)
    k = first_below(full, t)
    t_g = float(full[k])
    start_at = float(model.s(full[k])) ** 0.5
    tail = dataclasses.replace(settings, start_at=start_at, steps=settings.steps - k)
    times = anneal_times(model, tail.steps, tail.schedule, tail.start_at)
    if not torch.allclose(times, full[k:], rtol=1e-6, atol=1e-9):
        raise AssertionError(f"the tail from {t_g} is not the full grid's: {(times - full[k:]).abs().max():.3g}")
    until = settings.explore_until if settings.explore_until is not None else settings.sigma_data
    if settings.smc and not any(float(model.s(u)) ** 0.5 > until for u in times[:-1]):
        tail = dataclasses.replace(tail, smc=False, explore_particles=None, weight_power=1.0)
    return tail, t_g
