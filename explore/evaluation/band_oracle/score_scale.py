"""A tempered prior at small noise: the procedures use a(t) score(x, t) instead of score(x, t).

a(t) is the slope of the DSM regression on held-out poses (calibration.py): sum <target, score> / sum |score|^2 on
2000 poses of the c10 validation split (seed 0, so they overlap V4), kx123's EMA weights, 2026-12-27. Below 1 the
score pulls held-out poses harder than the data support (on training poses the slope is above 1). Between the
measured times a is interpolated linearly in log t; below the first it stays at its value there, from t = 0.18 on it
is 1. Equivalently the prior at time t is p_t^a(t): the Tweedie mean s a score and covariance s (I + s a H) of the
anneal change consistently, since a does not depend on x.

The procedures reach the score by two paths, both scaled by apply():
    model.score(x, t)                      completion (rsgm_inpaint), the exploring steps of the anneal
    score_jacobian(model, x, t)            the Tweedie data step of hp.hmr.anneal and of anneal_denoise.py; for a
                                           cascade it calls the members directly, not model.score
"""
import math

import torch

CURVES = {  # (t, a): kx123, held-out c10 validation, calibration.py (2026-12-27)
    "kx123": ((0.003, 0.428), (0.006, 0.516), (0.01, 0.611), (0.02, 0.729), (0.035, 0.819), (0.06, 0.921),
              (0.09, 0.961), (0.12, 0.981), (0.18, 1.0)),
}


def factor(curve: str, t: torch.Tensor) -> torch.Tensor:
    """a(t) [B] for times t [B] (the dtype and device of t)."""
    points = CURVES[curve]
    log_t = torch.tensor([math.log(p[0]) for p in points], dtype=torch.float64)
    a = torch.tensor([p[1] for p in points], dtype=torch.float64)
    u = torch.log(t.detach().cpu().double().clamp_min(1e-12)).clamp(log_t[0], log_t[-1])
    i = torch.searchsorted(log_t, u, right=True).clamp(1, len(log_t) - 1)
    w = (u - log_t[i - 1]) / (log_t[i] - log_t[i - 1])
    return (a[i - 1] + w * (a[i] - a[i - 1])).to(t.device, t.dtype)


def apply(model, curve: str, *modules) -> None:
    """Scale the score of `model` by a(t) on both paths: model.score (an attribute of the instance) and the name
    score_jacobian in hp.hmr.anneal and in each of `modules` that imported it."""
    import hp.hmr.anneal as anneal

    if getattr(model, "score_curve", None) is not None:
        raise ValueError(f"the score is scaled already ({model.score_curve})")
    model.score_curve = curve
    plain = model.score

    def score(x, t, f=None):
        out = plain(x, t) if f is None else plain(x, t, f)
        return out * factor(curve, t).to(out.dtype).reshape(-1, *([1] * (out.dim() - 1)))

    model.score = score
    original = getattr(anneal.score_jacobian, "unscaled", anneal.score_jacobian)

    def score_jacobian(m, x, t):
        if m is not model:
            return original(m, x, t)
        model.score = plain  # a single network goes through model.score: not scaled twice
        try:
            field, jac = original(m, x, t)
        finally:
            model.score = score
        a = factor(curve, t)
        return (field * a.to(field.dtype).reshape(-1, 1, 1),
                jac * a.to(jac.dtype).reshape(-1, *([1] * (jac.dim() - 1))))

    score_jacobian.unscaled = original
    for module in (anneal, *modules):
        module.score_jacobian = score_jacobian
