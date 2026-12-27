"""Does a classifier of the radius bin, used as guidance in the sampler, put the radial mass back? VALIDATION; the
prior is not trained.

tail_mass.py: the samplers leave the far poses short (above the 99% edge of the training radius: -30% to -51%), and
samples drawn with the training shares of the seven radius bins (the quotas: a rejection, about twice the calls)
lower the FID_val of 50k samples of kx123 from 0.0306 to 0.0274. Here the same reweighting goes into the sampler, so
that it also exists where the prior is used inside a solver. With a weight w_b on the poses x_0 of bin b, the
reweighted distribution p'(x_0) ~ w(x_0) p(x_0) has at every noise level the score

    grad log p'_t(x) = grad log p_t(x) + grad log sum_b w_b c_b(x, t),     c_b(x, t) = P(bin of x_0 is b | x_t = x)

because p'_t = p_t E[w | x_t] / Z. c is a classifier of noised training poses (the noise of the model's loss: IGSO(3)
of Brownian time s(t)). Equal weights are the model itself (the c sum to one).

Radius and bins: those of tail_mass.py (the mean over the 22 SMPL joints of the distance, cm, to the mean position
of the joint over 100k training poses; edges at the 25, 50, 75, 90, 95, 99% quantiles).

Classifier: an MLP (4 x 1024, SiLU) on the rotations of x_t, its joint positions and its own radius, and the level
log s(t) / 4; cross-entropy without class weights (the formula needs the posterior under the true shares); 20000
steps of 4096 training poses, t half uniform and half log-uniform on [0.005, 1] (the sampler asks from 0.0102 up);
100k training poses are held out and report the cross-entropy and the calibration of the far bin. The validation
poses are not seen by the classifier, nor by the weights.

Weights, without a search: w_b = (training share of bin b) / (share of bin b among 100k samples of the row without
guidance). One correction is allowed, w_b <- w_b * (training share) / (share with guidance), only if rule 1 fails
with the first weights; its row is then judged by the same rules and reported as corrected.

Rows (100 steps, EMA weights):
    kx123 sde100               the cascade with its own sampler: the row of the quotas of tail_mass.py
    kx123_b1536 ode_sde        the row with the smallest deficit (-2% above the 95% edge, -30% above the 99% edge)
each without guidance (pool of 240k), with guidance (100k), with the quotas (from the pool without guidance: the
ceiling of a correction of the radial mass), and, only if rule 1 fails, with the corrected guidance (100k).

Numbers: those of tail_mass.py (mass above the edges with Wilson intervals; generation: FID_val, FID own, APD, dNN
over 20 sets of 500; harness: Wasserstein, recall, precision; far recall, paired by pose; FID_val of 50k samples),
and the real training poses as the yardstick.

Rules, written 2026-12-27 before the run (agreed with the user in the chat); for each row, guidance against the same
row without it:
    1. Mass.   The share above the 99% edge is within 10% of the training share (0.90% to 1.10%).
    2. Spread. Wasserstein at most 0.10 deg above the real training poses (the contrast of the harness).
    3. FID.    FID_val (20 sets of 500) at most 0.0025 above the row without guidance (the tie of this line).
The quotas are the ceiling and enter no rule; the 50k FID, the far recall and the other bins are reported.

    python explore/evaluation/generation_sampler/tail_guidance.py check      # the gradient and the wrapper (cpu)
    python explore/evaluation/generation_sampler/tail_guidance.py run --device cuda:0    # every step, cached
    python explore/evaluation/generation_sampler/tail_guidance.py summary
    python explore/evaluation/generation_sampler/tail_guidance.py run --smoke            # small sizes, own folder
Output: ~/data/experiments/generation_sampler/tail_guidance/ (new): classifier.pt, classifier.json, weights.json,
pools/*.npy, mass.json, valid/<row>/<stage>.json, far_recall.json, fid50k.json, summary.md.
"""
import argparse
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import roma
import torch
from torch import nn

from hp.data.amass_cfg import AmassJoints4Learning
from hp.evaluation import generation as G
from hp.evaluation import pareto as P
from hp.evaluation.neighbours import nearest_distances
from hp.evaluation.posedflow_protocol import fid
from hp.models import igso3
from hp.models.rsgm import exp_frame, log_rotations

from lambda_sampler import sample_lam
from tail_mass import (B1536, BATCH, FID_TIE, KX123, SHARES, W_GUARD, Radius, log, quota_stream, stage_numbers, wilson,
                       write_json)

BASE = Path("~/data/experiments/generation_sampler").expanduser()
OUT = BASE / "tail_guidance"
T_LO, MASS_BAND = 0.005, 0.10
FREQS = (1.0, 2.0, 3.0)
LEVELS = (0.0102, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)  # times of the held-out report
GUIDED, GUIDED2, QUOTAS = " + guidance", " + guidance 2", " + quotas"

# row -> (run, lam above the switch, lam below, seed of the pool, of the guided pool, of the corrected one)
ROWS = {
    "kx123 sde100": (KX123, 1.0, 1.0, 11, 21, 31),
    "kx123_b1536 ode_sde": (B1536, 0.0, 1.0, 15, 25, 35),
}
# pool: the quotas take 900 far samples; 200k gave 989 of them on the Mac, 240k leaves room
CFG = {"steps": 20_000, "batch": 4096, "hold": 100_000, "pool": 240_000, "guided": 100_000, "mass": 100_000,
       "slices": {"generation": (0, 10_000), "harness": (10_000, 30_000), "far": (40_000, 100_000)},
       "quota_slices": {"generation": (0, 10_000), "harness": (10_000, 30_000), "far": (30_000, 90_000)},
       "far_set": 20_000, "fid": 50_000, "sets": P.SETS, "quotas": True, "real": True}


class BinClassifier(nn.Module):
    """Logits [B, 7] of the radius bin of x_0 from the noised pose x [B, 19, 3, 3] and the level log s(t) / 4 [B]."""

    def __init__(self, rest: torch.Tensor, parents: list, mu: torch.Tensor, edges: torch.Tensor, width: int = 1024,
                 depth: int = 4):
        super().__init__()
        self.parents = [int(p) for p in parents]
        self.slots = [j.value - 1 for j in AmassJoints4Learning]
        offsets = rest.clone()
        offsets[1:] = rest[1:] - rest[self.parents[1:]]
        self.register_buffer("offsets", offsets.float())  # [22, 3] m: the root's position, then bone vectors
        self.register_buffer("mu", mu.float())  # [22, 3] cm
        self.register_buffer("edges", edges.float())  # [6] cm
        joints = len(self.slots)
        n_in, layers = 9 * joints + 4 * 21 + 1 + len(edges) + 1 + 2 * len(FREQS), []
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.SiLU()]
            n_in = width
        self.net = nn.Sequential(*layers, nn.Linear(width, len(SHARES)))

    def positions(self, x: torch.Tensor) -> torch.Tensor:
        """Joint positions [B, 22, 3] (m): SmplSkeleton.joints on the device of x, differentiable."""
        b = x.shape[0]
        eye = torch.eye(3, dtype=x.dtype, device=x.device).expand(b, 3, 3)
        rot = [eye] * 21  # the toes stay at rest
        for k, slot in enumerate(self.slots):
            rot[slot] = x[:, k]
        offsets = self.offsets.to(x.dtype)
        glob, pos = [eye], [offsets[0].expand(b, 3)]
        for j in range(1, 22):
            p = self.parents[j]
            pos.append(pos[p] + glob[p] @ offsets[j])
            glob.append(glob[p] @ rot[j - 1])
        return torch.stack(pos, dim=1)

    def radius(self, x: torch.Tensor) -> torch.Tensor:
        return self._distances(x)[1].sum(1) / 22

    def _distances(self, x: torch.Tensor):
        d = self.positions(x)[:, 1:] * 100 - self.mu[1:].to(x.dtype)  # the root sits on its mean
        return d, torch.sqrt((d * d).sum(-1) + 1e-8)

    def forward(self, x: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
        d, dist = self._distances(x)
        radius = dist.sum(1, keepdim=True) / 22
        level = level[:, None].to(x.dtype)
        waves = level * (math.pi * torch.tensor(FREQS, dtype=x.dtype, device=x.device))
        inputs = [x.reshape(x.shape[0], -1), d.reshape(x.shape[0], -1) / 10, dist / 10, radius / 10,
                  (radius - self.edges.to(x.dtype)) / 5, level, torch.sin(waves), torch.cos(waves)]
        return self.net(torch.cat(inputs, dim=1))


def make_classifier(radius: Radius) -> BinClassifier:
    return BinClassifier(radius.skeleton.rest, radius.skeleton.parents, radius.mu, radius.edges)


def noised(model, x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """x_t = x_0 exp(omega axis) at the times t [B]: the noise of the model's loss (isotropic), in the dtype and on
    the device of x0."""
    s = model.s(t)[:, None].expand(-1, x0.shape[1])
    omega = model.angles.sample(s, dtype=x0.dtype)
    return exp_frame(x0, omega[..., None] * igso3.random_axes(s.shape, device=s.device, dtype=x0.dtype))


def level_of(model, t: torch.Tensor) -> torch.Tensor:
    return torch.log(model.s(t)) / 4


def work_device(device: str):
    """Where the noise is drawn: float64 on the device, on the CPU for mps (which has no float64)."""
    return torch.device("cpu" if str(device).startswith("mps") else device)


@torch.no_grad()
def held_out(net, model, poses: torch.Tensor, labels: torch.Tensor, device: str) -> dict:
    """Cross-entropy, accuracy and the calibration of the far bin on held-out training poses, at the times LEVELS."""
    work, out = work_device(device), {}
    torch.manual_seed(5)
    for level in LEVELS:
        probs = []
        for x0 in poses.split(20_000):
            t = torch.full((len(x0),), level, dtype=torch.float64, device=work)
            xt = noised(model, x0.to(work, torch.float64), t).to(device, torch.float32)
            probs.append(torch.softmax(net(xt, level_of(model, t).to(device, torch.float32)), -1).cpu())
        probs = torch.cat(probs).double()
        far, said = (labels == len(SHARES) - 1).double(), probs[:, -1]
        out[str(level)] = {
            "cross_entropy": float(-torch.log(probs.gather(1, labels[:, None]).clamp_min(1e-12)).mean()),
            "accuracy": float((probs.argmax(1) == labels).double().mean()),
            "far_said": float(said.mean()), "far_real": float(far.mean()),
            "far_reliability": [[float(said[m].mean()), float(far[m].mean()), int(m.sum())]
                                for lo, hi in ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 1.01))
                                for m in [(said >= lo) & (said < hi)] if bool(m.any())]}
    return out


def train_classifier(arena: G.Arena, radius: Radius, device: str) -> BinClassifier:
    path = OUT / "classifier.pt"
    net = make_classifier(radius).to(device)
    if path.exists():
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        return net.eval().requires_grad_(False)
    model = P.load_model(P.run_folder(KX123), device=device, weights="weights_ema").eval()
    labels = radius.bins(arena.train)
    torch.manual_seed(99)
    order = torch.randperm(len(arena.train))
    hold, fit = order[:CFG["hold"]], order[CFG["hold"]:]
    shares = labels[fit].bincount(minlength=len(SHARES)).double() / len(fit)
    log(f"classifier: {len(fit)} training poses, shares of the bins {[round(v, 4) for v in shares.tolist()]}; "
        f"{len(hold)} held out")
    work, steps, batch = work_device(device), CFG["steps"], CFG["batch"]
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=steps, pct_start=0.03)
    start, running = time.perf_counter(), 0.0
    for step in range(1, steps + 1):
        index = fit[torch.randint(len(fit), (batch,))]
        u = torch.rand(batch, dtype=torch.float64, device=work)
        t = torch.where(torch.rand(batch, device=work) < 0.5, T_LO + (1 - T_LO) * u, T_LO ** (1 - u))
        xt = noised(model, arena.train[index].to(work, torch.float64), t).to(device, torch.float32)
        logits = net(xt, level_of(model, t).to(device, torch.float32))
        loss = nn.functional.cross_entropy(logits, labels[index].to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        running += loss.item()
        if step % 1000 == 0 or step == steps:
            log(f"  classifier step {step}/{steps}: loss {running / (1000 if step % 1000 == 0 else step % 1000):.4f}, "
                f"{time.perf_counter() - start:.0f} s")
            running = 0.0
    net.eval().requires_grad_(False)
    report = held_out(net, model, arena.train[hold], labels[hold], device)
    prior = -sum(s * math.log(s) for s in SHARES)
    for level, r in report.items():
        log(f"  held out t = {level}: cross-entropy {r['cross_entropy']:.4f} (shares alone {prior:.4f}), accuracy "
            f"{r['accuracy']:.3f}, far bin said {r['far_said'] * 100:.2f}% real {r['far_real'] * 100:.2f}%")
    lowest = report[str(LEVELS[0])]["cross_entropy"]  # at the smallest noise x_t almost is x_0: the bin is nearly known
    if not lowest < prior / 2:
        raise RuntimeError(f"the classifier did not learn the bins (cross-entropy {lowest:.4f} at t = {LEVELS[0]})")
    write_json(OUT / "classifier.json", {"steps": steps, "batch": batch, "t_lo": T_LO, "prior_entropy": prior,
                                         "held_out": report})
    tmp = path.with_name(path.name + ".tmp")
    torch.save(net.state_dict(), tmp)
    os.replace(tmp, path)
    return net


class Guidance:
    """grad log sum_b w_b c_b(x, t), coordinates [B, J, 3] in the frame of x (the convention of RSGM.score)."""

    def __init__(self, net: BinClassifier, model, weights):
        self.net, self.model = net, model
        self.log_w = torch.log(torch.as_tensor(weights, dtype=torch.float64))

    def value(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        logits = self.net(x, level_of(self.model, t).to(x.dtype))
        return torch.logsumexp(torch.log_softmax(logits, -1) + self.log_w.to(x.device, x.dtype), -1)

    def __call__(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Where x carries a graph (the guidance of rsgm_inpaint differentiates the score), so does the result."""
        through = x.requires_grad
        with torch.enable_grad():
            point = x if through else x.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(self.value(point, t).sum(), point, create_graph=through)
            m = point.transpose(-1, -2) @ g  # d/d eps of value(x exp(hat(eps))) at 0 is <x^T g, hat(e_i)>
            out = torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0],
                               m[..., 1, 0] - m[..., 0, 1]], -1)
        return out if through else out.detach()


@contextmanager
def guided(model, guidance):
    """Inside: model.score is the score of the reweighted distribution (nothing changes with guidance None)."""
    if guidance is None:
        yield
        return
    base = model.score
    model.score = lambda x, t, f=None: base(x, t, f) + guidance(x, t)
    try:
        yield
    finally:
        del model.score


def bin_weights(counts, before=None):
    """w_b = training share / share in the samples (times the weights `before`, for the correction)."""
    share = np.maximum(np.asarray(counts, dtype=np.float64), 1.0) / np.sum(counts)
    w = np.asarray(SHARES) / share * (1.0 if before is None else np.asarray(before))
    return (w / w.max()).tolist()


def pool_path(name: str) -> Path:
    return OUT / "pools" / f"{P.slug(name)}.npy"


def make_pool(name: str, model, lam, n: int, seed: int, guidance=None) -> torch.Tensor:
    path = pool_path(name)
    if path.exists():
        return torch.from_numpy(np.load(path))
    torch.manual_seed(seed)
    start, parts = time.perf_counter(), []
    with guided(model, guidance):
        for i in range(n // BATCH):
            parts.append(sample_lam(model, BATCH, *lam).float().cpu())
            if (i + 1) % 10 == 0:
                log(f"  {name}: {(i + 1) * BATCH}/{n} samples, {time.perf_counter() - start:.0f} s")
    x = torch.cat(parts).numpy()
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: non-finite samples")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, x)
    os.replace(tmp, path)
    return torch.from_numpy(x)


def mass_of(poses: torch.Tensor, radius: Radius) -> dict:
    counts = radius.bins(poses).bincount(minlength=len(SHARES)).tolist()
    n, k95, k99 = len(poses), counts[5] + counts[6], counts[6]
    return {"n": n, "counts": counts, "above95": k95 / n, "above95_ci": wilson(k95, n), "above99": k99 / n,
            "above99_ci": wilson(k99, n)}


def mass_ok(mass: dict) -> bool:
    return abs(mass["above99"] / SHARES[-1] - 1) <= MASS_BAND


def variants(row: str, weights: dict) -> list:
    out = [row, row + GUIDED] + ([row + GUIDED2] if weights[row].get("corrected") else [])
    return out + ([row + QUOTAS] if CFG["quotas"] else [])


def cmd_run(args):
    arena = G.Arena("valid", args.device)
    radius, cache = Radius(arena), OUT / "valid"
    net = train_classifier(arena, radius, args.device)
    mass_path, weights_path = OUT / "mass.json", OUT / "weights.json"
    mass = json.loads(mass_path.read_text()) if mass_path.exists() else {"edges_cm": radius.edges.tolist(), "rows": {}}
    weights = json.loads(weights_path.read_text()) if weights_path.exists() else {}
    pools, schedules = {}, []

    def measure(name: str, poses: torch.Tensor) -> dict:
        if name not in mass["rows"]:
            mass["rows"][name] = mass_of(poses, radius)
            write_json(mass_path, mass)
        m = mass["rows"][name]
        log(f"mass {name}: above 95% {m['above95']:.4f}, above 99% {m['above99']:.4f}, counts {m['counts']}")
        return m

    for row, (run, above, below, seed, seed_g, seed_c) in ROWS.items():
        model = P.load_model(P.run_folder(run), device=args.device, weights="weights_ema").eval()
        model.sample_steps = 100
        schedules.append((model.beta_0, model.beta_f, model.eps))
        log(f"pool {row}")
        pools[row] = make_pool(row, model, (above, below), CFG["pool"], seed)
        plain = measure(row, pools[row][:CFG["mass"]])
        entry = weights.setdefault(row, {"weights": bin_weights(plain["counts"]), "corrected": None})
        log(f"weights {row}: {[round(w, 3) for w in entry['weights']]}")
        pools[row + GUIDED] = make_pool(row + GUIDED, model, (above, below), CFG["guided"], seed_g,
                                        Guidance(net, model, entry["weights"]))
        first = measure(row + GUIDED, pools[row + GUIDED][:CFG["mass"]])
        if not mass_ok(first):  # the one correction of the rules
            if entry["corrected"] is None:
                entry["corrected"] = bin_weights(first["counts"], entry["weights"])
            log(f"corrected weights {row}: {[round(w, 3) for w in entry['corrected']]}")
            pools[row + GUIDED2] = make_pool(row + GUIDED2, model, (above, below), CFG["guided"], seed_c,
                                             Guidance(net, model, entry["corrected"]))
            measure(row + GUIDED2, pools[row + GUIDED2][:CFG["mass"]])
        write_json(weights_path, weights)
        del model
    if len(set(schedules)) != 1:
        raise RuntimeError(f"the rows have different noise schedules {schedules}: one classifier does not fit both")
    measure("real train", radius.control)

    streams = {}

    def samples(name: str, part: str) -> torch.Tensor:
        if name.endswith(QUOTAS):
            if name not in streams:
                pool = pools[name[:-len(QUOTAS)]]
                streams[name] = quota_stream(pool, radius.bins(pool))
            lo, hi = CFG["quota_slices"][part]
            return streams[name][lo:hi]
        lo, hi = CFG["slices"][part]
        return pools[name][lo:hi]

    def identity(name: str) -> dict:
        row = next(r for r in ROWS if name.startswith(r))
        run, above, below, seed, seed_g, seed_c = ROWS[row]
        kind = name[len(row):]
        return {"kind": "pool", "run": str(P.run_folder(run)), "weights": "weights_ema", "steps": 100,
                "sampler": {"family": "lam", "above": above, "below": below},
                "seed": {GUIDED: seed_g, GUIDED2: seed_c}.get(kind, seed),
                "guidance": {GUIDED: weights[row]["weights"], GUIDED2: weights[row]["corrected"]}.get(kind),
                "quotas": kind == QUOTAS, "slices": CFG["quota_slices"] if kind == QUOTAS else CFG["slices"]}

    arena.protocol.sets = CFG["sets"]
    if CFG["real"]:
        arena.real(cache, log=log)
    names = [name for row in ROWS for name in variants(row, weights)]
    for name in names:
        settings = {"model": identity(name), **arena.settings("generation"), "sets": CFG["sets"]}
        sets = samples(name, "generation")
        P.cached(name, "generation", settings,
                 lambda: arena.protocol(lambda k: sets[k * P.SET_SIZE:(k + 1) * P.SET_SIZE]), cache=cache, log=log)

        def build(name=name):
            carrier = P.load_model(P.run_folder(KX123), device="cpu", weights="weights_ema")
            it = iter(samples(name, "harness").split(BATCH))
            carrier.sample = lambda n, cond=None: next(it)
            return carrier
        G.run_stage(arena, name, "harness", build, identity(name), cache, log=log)

    far = arena.poses[radius(arena.poses) > radius.edges[4]]
    rows = {"real train": arena.contrast()[:CFG["slices"]["far"][1] - CFG["slices"]["far"][0]]}
    rows.update({name: samples(name, "far") for name in names})
    far_path, fid_path = OUT / "far_recall.json", OUT / "fid50k.json"
    out = json.loads(far_path.read_text()) if far_path.exists() else {"queries": len(far), "candidates": CFG["far_set"],
                                                                     "rows": {}}
    for name, poses in rows.items():
        if name not in out["rows"]:
            d = [np.rad2deg(nearest_distances(far, part, chunk=5000).numpy()) for part in poses.split(CFG["far_set"])]
            out["rows"][name] = {"by_pose_deg": np.mean(d, axis=0).tolist(), "by_set_deg": [float(v.mean()) for v in d]}
            write_json(far_path, out)
        log(f"far recall {name}: {np.mean(out['rows'][name]['by_set_deg']):.3f} deg")
    skeleton, mu, cov = arena.protocol.data()[:3]
    rows["real train"] = radius.control[:CFG["fid"]]
    big = json.loads(fid_path.read_text()) if fid_path.exists() else {}
    for name, poses in rows.items():
        if name not in big:
            big[name] = fid(skeleton.joints(poses[:CFG["fid"]]), mu, cov)
            write_json(fid_path, big)
        log(f"FID_val {CFG['fid'] // 1000}k {name}: {big[name]:.4f}")
    cmd_summary(args)


def cmd_summary(args):
    mass = json.loads((OUT / "mass.json").read_text())["rows"]
    weights = json.loads((OUT / "weights.json").read_text())
    far = json.loads((OUT / "far_recall.json").read_text())
    big = json.loads((OUT / "fid50k.json").read_text())
    report = json.loads((OUT / "classifier.json").read_text()) if (OUT / "classifier.json").exists() else None
    lines = []

    def say(text=""):
        lines.append(text)

    names = {row: variants(row, weights) for row in weights}
    numbers = {name: stage_numbers(OUT / "valid" / P.slug(name)) for row in names for name in names[row]}
    real = stage_numbers(OUT / "valid" / P.slug("real train poses"))
    first = numbers[next(iter(numbers))]
    real.update({k: first[k + "_contrast"] for k in ("wasserstein", "recall", "precision") if k + "_contrast" in first})

    if report:
        say(f"## Classifier on {CFG['hold']} held-out training poses (cross-entropy of the shares alone "
            f"{report['prior_entropy']:.3f})\n")
        say("| t | cross-entropy | accuracy | far bin said | far bin real |")
        say("|---|---|---|---|---|")
        for level, r in report["held_out"].items():
            say(f"| {level} | {r['cross_entropy']:.3f} | {r['accuracy'] * 100:.1f}% | {r['far_said'] * 100:.2f}% | "
                f"{r['far_real'] * 100:.2f}% |")

    say("\n## Weights of the bins (largest = 1)\n")
    say("| row | " + " | ".join(f"bin {b}" for b in range(len(SHARES))) + " |")
    say("|---|" + "---|" * len(SHARES))
    for row, entry in weights.items():
        say(f"| {row} | " + " | ".join(f"{w:.3f}" for w in entry["weights"]) + " |")
        if entry.get("corrected"):
            say(f"| {row}, corrected | " + " | ".join(f"{w:.3f}" for w in entry["corrected"]) + " |")

    say("\n## Mass by radius bin, relative to the training shares; above the edges with Wilson 95%\n")
    say("| row | " + " | ".join(f"bin {b}" for b in range(len(SHARES)))
        + " | above 95% | deficit | above 99% | deficit |")
    say("|---|" + "---|" * (len(SHARES) + 4))
    for name in ["real train"] + [n for row in names for n in names[row] if not n.endswith(QUOTAS)]:
        m = mass[name]
        bins = " | ".join(f"{c / m['n'] / s - 1:+.0%}" for c, s in zip(m["counts"], SHARES))
        say(f"| {name} | {bins} | {m['above95'] * 100:.2f}% [{m['above95_ci'][0] * 100:.2f}, "
            f"{m['above95_ci'][1] * 100:.2f}] | {(m['above95'] / 0.05 - 1) * 100:+.1f}% | {m['above99'] * 100:.2f}% "
            f"[{m['above99_ci'][0] * 100:.2f}, {m['above99_ci'][1] * 100:.2f}] | "
            f"{(m['above99'] / 0.01 - 1) * 100:+.1f}% |")

    say("\n## Metrics on the validation\n")
    say(f"| row | FID_val | FID_val {CFG['fid'] // 1000}k | APD | dNN | W | recall | precision | far recall |")
    say("|---|---|---|---|---|---|---|---|---|")

    def line(name, n):
        fr = far["rows"].get(name)
        cells = [f"{n['FID_val']:.4f} ± {n['FID_val_ci']:.4f}" if "FID_val" in n else "-",
                 f"{big[name]:.4f}" if name in big else "-", f"{n['APD']:.2f}" if "APD" in n else "-",
                 f"{n['dNN']:.4f}" if "dNN" in n else "-",
                 *[f"{n[k]:.2f}" if k in n else "-" for k in ("wasserstein", "recall", "precision")],
                 f"{np.mean(fr['by_set_deg']):.2f}" if fr else "-"]
        say(f"| {name} | " + " | ".join(cells) + " |")

    line("real train", real)
    for name, n in numbers.items():
        line(name, n)

    def paired(a: str, b: str):
        d = np.array(far["rows"][a]["by_pose_deg"]) - np.array(far["rows"][b]["by_pose_deg"])
        boot = d[np.random.default_rng(0).integers(0, len(d), (10_000, len(d)))].mean(1)
        return float(d.mean()), [float(v) for v in np.percentile(boot, [2.5, 97.5])]

    say(f"\n## Far recall, paired by pose ({far['queries']} validation poses above the 95% edge; deg per joint)\n")
    say("| difference | mean | 95% interval |")
    say("|---|---|---|")
    for row in names:
        for a, b in [(n, row) for n in names[row][1:]] + [(row + GUIDED, row + QUOTAS)]:
            if a in far["rows"] and b in far["rows"]:
                mean, ci = paired(a, b)
                say(f"| {a} - {b} | {mean:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] |")

    say("\n## Rules\n")
    for row in names:
        for name in [n for n in names[row][1:] if not n.endswith(QUOTAS)]:
            m, n, plain = mass[name], numbers[name], numbers[row]
            one = mass_ok(m)
            two = "wasserstein" in real and n["wasserstein"] <= real["wasserstein"] + W_GUARD
            three = n["FID_val"] <= plain["FID_val"] + FID_TIE
            say(f"- {name}: 1. mass above the 99% edge {m['above99'] * 100:.2f}% ({m['above99'] / 0.01 - 1:+.0%}; "
                f"without guidance {mass[row]['above99'] / 0.01 - 1:+.0%}): {'met' if one else 'not met'}. "
                f"2. W {n['wasserstein']:.2f} against the real training poses "
                f"{real.get('wasserstein', float('nan')):.2f} + {W_GUARD}: {'met' if two else 'not met'}. "
                f"3. FID_val {n['FID_val']:.4f} against {plain['FID_val']:.4f} + {FID_TIE}: "
                f"{'met' if three else 'not met'}. All three: {'met' if one and two and three else 'not met'}.")
            if row + QUOTAS in big:
                gain, ceiling = big[row] - big[name], big[row] - big[row + QUOTAS]
                say(f"  FID_val {CFG['fid'] // 1000}k: {big[row]:.4f} -> {big[name]:.4f} with guidance, "
                    f"{big[row + QUOTAS]:.4f} with the quotas (gain {gain:+.4f} of {ceiling:+.4f}).")
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n")
    print(text)


def cmd_check(args):
    """The gradient, its convention and the wrapper, on the CPU in float64 (no data of the validation)."""
    torch.manual_seed(0)
    arena = G.Arena("valid", "cpu")
    radius = Radius(arena)
    net = make_classifier(radius).double().eval().requires_grad_(False)
    model = P.load_model(P.run_folder(KX123), device="cpu", weights="weights_ema").eval()
    x = arena.train[:256].double()
    hat = lambda e: torch.stack([torch.stack([torch.zeros_like(e[..., 0]), -e[..., 2], e[..., 1]], -1),
                                 torch.stack([e[..., 2], torch.zeros_like(e[..., 0]), -e[..., 0]], -1),
                                 torch.stack([-e[..., 1], e[..., 0], torch.zeros_like(e[..., 0])], -1)], -2)

    gap = (net.positions(x) - radius.skeleton.joints(x)).abs().max().item()
    print(f"1. joint positions against SmplSkeleton.joints: max |difference| {gap:.2e} m")
    gap = (net.radius(x) - radius(x)).abs().max().item()
    print(f"   radius against tail_mass.Radius: max |difference| {gap:.2e} cm")

    # 2. the frame: the gradient of the log kernel by this module's rule against the target of RSGM.loss
    s = torch.full((256, 19), 0.05, dtype=torch.float64)
    omega, axis = model.angles.sample(s), igso3.random_axes(s.shape)
    xt = exp_frame(x, omega[..., None] * axis)
    point = xt.clone().requires_grad_(True)
    angle = log_rotations(x.transpose(-1, -2) @ point).norm(dim=-1)
    (g,) = torch.autograd.grad(igso3.log_density(angle, s).sum(), point)
    m = xt.transpose(-1, -2) @ g
    mine = torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]], -1)
    target = igso3.d_log_density(omega, s)[..., None] * axis
    print(f"2. kernel score, this module's frame against RSGM.loss's target: max |difference| "
          f"{(mine - target).abs().max().item():.2e} (largest target {target.abs().max().item():.1f})")

    # 3. Guidance against the derivative along x (1 + hat(eps)) at eps = 0
    guidance = Guidance(net, model, [0.9, 1.0, 1.1, 1.2, 1.4, 1.7, 2.5])
    t = torch.rand(256, dtype=torch.float64) * 0.9 + 0.05
    xt = noised(model, x, t)
    eps = torch.zeros(256, 19, 3, dtype=torch.float64, requires_grad=True)
    (direct,) = torch.autograd.grad(guidance.value(xt @ (torch.eye(3, dtype=torch.float64) + hat(eps)), t).sum(), eps)
    got = guidance(xt, t)
    print(f"3. guidance against the derivative along the frame: max |difference| "
          f"{(got - direct).abs().max().item():.2e} (largest {direct.abs().max().item():.2e})")
    flat = Guidance(net, model, [3.0] * len(SHARES))(xt, t).abs().max().item()
    print(f"4. equal weights: largest guidance {flat:.2e}")

    # 5. the wrapper keeps the sampler: equal weights give the samples of the model, and the score is restored
    model32 = P.load_model(P.run_folder(KX123), device="cpu", weights="weights_ema").eval()
    net32 = make_classifier(radius).eval().requires_grad_(False)
    torch.manual_seed(1)
    a = sample_lam(model32, 32, 1.0, 1.0)
    torch.manual_seed(1)
    with guided(model32, Guidance(net32, model32, [1.0] * len(SHARES))):
        b = sample_lam(model32, 32, 1.0, 1.0)
    print(f"5. sampler with equal weights against the sampler: max |difference| {(a - b).abs().max().item():.2e}; "
          f"score restored: {'score' not in vars(model32)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "run", "summary"])
    parser.add_argument("--device", default="mps")
    parser.add_argument("--smoke", action="store_true",
                        help="small sizes, one row, no quotas, folder tail_guidance_smoke")
    args = parser.parse_args()
    if args.smoke:
        global OUT
        OUT = BASE / "tail_guidance_smoke"
        del ROWS["kx123_b1536 ode_sde"]
        CFG.update({"steps": 300, "batch": 1024, "hold": 4000, "pool": 36_000, "guided": 36_000, "mass": 36_000,
                    "slices": {"generation": (0, 1000), "harness": (10_000, 30_000), "far": (30_000, 36_000)},
                    "far_set": 2000, "fid": 6000, "sets": 2, "quotas": False, "real": False})
    {"check": cmd_check, "run": cmd_run, "summary": cmd_summary}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
