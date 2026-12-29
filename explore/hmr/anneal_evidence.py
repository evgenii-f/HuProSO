"""The mass of a mode instead of its height: does a Laplace evidence rank the anneal's particles better than S?

Why (2026-12-29): the anneal's own posterior score
    S = L / (2 sigma_y^2) + |beta|^2 / 2 - log p(pose)
hardly tells its particles apart. On 3DPW validation the oracle of the 8 is 8.6 mm better than one fit and the
particle of lowest S 2.2 mm (rank correlation of S with the error 0.14; explore/hmr/anneal_oracle.py), the same on the
synthetic set, and the true pose has a lower log p than the particles (55 and 21 nats; anneal_judges.py). S is the
height of the posterior density at a fit; a narrow mode at a typical pose can be higher and still hold less mass
than a broad one. Laplace's approximation of the mass of the mode around a fit:
    -log mass = S + 1/2 log det H - (d / 2) log 2 pi,    H the Hessian of S at the fit.

A diagnostic of stored particles, VALIDATION only (kx123 at t050, K = 8, seeds 0, 1, 2, sigma_y 0.1, shape N(0, I):
~/data/experiments/hmr/select/oracle_{3dpw,synthetic}.pt of anneal_oracle.py; 330 3DPW images and 200 synthetic ones).
Nothing is fitted and no setting is chosen.

H, as the first iteration of anneal_polish.polish builds it: the data term's Gauss-Newton Hessian (GMoF by
reweighting) over the offsets of the pose (the 19 joints of the prior, 57), the root (3) and the shape (10), with the
camera of the camera stage; plus, on the pose block, the curvature of -log p at the noise level sqrt(s) = level
(minus the symmetric part of the score's Jacobian there, its eigenvalues clipped below at FLOOR); plus the identity
on the shape. The joints the prior lacks are held.

Fixed on 2026-12-29, before the first run:
  variants   level 0.1 and 0.05 rad (the two of the polish) x block "full" (pose, root, shape; d = 70) and "pose"
             (d = 57). FLOOR = 1 rad^-2 (the unit damping of the polish). Primary: level 0.1, full.
  scores     S (the reference, as stored); E = S + 1/2 log det H; half the log determinant alone; and, for the
             primary variant only, E_N = E - 1/2 g^T H^-1 g (S at the minimum of its quadratic model: the anneal's
             fits are not at a minimum of S, the polish lowers it by 19 nats on these 3DPW fits).
  read       per set, over the K of an image: the rank correlation of each score with PA-MPJPE; PA-MPJPE of the
             particle with the lowest score minus one fit (the mean of the K) and minus the particle of lowest S,
             paired over the images (each image: the mean of the seeds), 95% bootstrap intervals.
  rule       the evidence is worth carrying into the procedure (the final choice, the weights of the Karcher mean,
             the SMC weights) if, for the primary variant, the particle of lowest E minus the particle of lowest S is
             below 0 with the interval below 0 on both sets. The other variants and E_N are sensitivity rows: they
             choose nothing. If the rule fails the line is reported as measured.

    PYTHONPATH=src python explore/hmr/anneal_evidence.py --data 3dpw
    PYTHONPATH=src python explore/hmr/anneal_evidence.py --data synthetic
    PYTHONPATH=src python explore/hmr/anneal_evidence.py --data 3dpw --summary
Writes ~/data/experiments/hmr/select/evidence_<data>.pt (per variant: log det and the Newton decrement, [seeds, K,
N]); a rerun says "there" and prints the summary (--force recomputes). The Mac CPU, minutes.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch
import torch.autograd.forward_ad as fwAD

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import KX123, interval  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from anneal_polish import camera, time_of  # noqa: E402

from hp.hmr.anneal import exp_frame, rodrigues, score_jacobian  # noqa: E402
from hp.hmr.body import IGNORED, SMPLX, KeypointBody  # noqa: E402
from hp.hmr.camera import project  # noqa: E402
from hp.hmr.ehf import load_valid  # noqa: E402
from hp.hmr.fit import gmof  # noqa: E402
from hp.hmr.posterior import UNIT  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

SELECT = Path("~/data/experiments/hmr/select").expanduser()
DATA = {"3dpw": VALID, "synthetic": "~/data/hmr_valid/synthetic_200.pt"}
LEVELS = (0.1, 0.05)  # rad of sqrt(s); the first is the primary
FLOOR = 1.0  # rad^-2, the lowest curvature of -log p
SIGMA_Y = 0.1  # of the stored fits (t050)
JACOBIAN_ROWS = 1 << 17
torch.set_num_threads(8)


def curvature(model, kbody, keypoints, fit, cam, level) -> dict:
    """The quadratic model of S at the fits: H [n, d, d] and gradient g [n, d] (float64) over the offsets of the pose
    (the prior's joints, in the frame of each joint), the root and the shape, d = 3 J + 13, and the data term [n]
    (nats). keypoints [n, 25, 3]; fit root [n, 3], body_pose [n, 63], betas [n, 10]; cam transl [n, 3], focal [n],
    center [n, 2]."""
    own = joints_of(model)
    rest = [j for j in range(21) if j not in own]
    place = torch.tensor([(own + rest).index(j) for j in range(21)])
    n, dtype, dp = len(keypoints), model.dtype, 3 * len(own)
    at = dict(pose=slice(0, dp), root=slice(dp, dp + 3), betas=slice(dp + 3, dp + 13))
    d = dp + 13
    k2d, conf = keypoints[..., :2].to(dtype), keypoints[..., 2].to(dtype).clone()
    conf[:, IGNORED] = 0.0
    weight = conf ** 2
    tau, focal, center = (cam[k].to(dtype) for k in ("transl", "focal", "center"))
    depth = (tau[:, 2] / focal / UNIT) ** 2
    pose = roma.rotvec_to_rotmat(fit["body_pose"].reshape(n, 21, 3).to(dtype))
    base = [pose[:, own], roma.rotvec_to_rotmat(fit["root"].to(dtype)), fit["betas"].to(dtype), pose[:, rest]]
    rep = lambda v, c: v.repeat(c, *[1] * (v.dim() - 1)) if c > 1 else v

    def residual(p, b, c=1):
        own_pose = exp_frame(b[0], p[:, at["pose"]].reshape(len(p), -1, 3))
        joints = kbody(b[1] @ rodrigues(p[:, at["root"]]), torch.cat([own_pose, b[3]], 1)[:, place],
                       b[2] + p[:, at["betas"]])
        return project(joints + rep(tau, c)[:, None], rep(focal, c), rep(center, c)) - rep(k2d, c)

    chunk, blocks = max(1, min(d, JACOBIAN_ROWS // n)), []
    with torch.no_grad():
        for lo in range(0, d, chunk):
            c = min(chunk, d - lo)
            tangent = torch.zeros(c, n, d, dtype=dtype)
            index = torch.arange(c)
            tangent[index, :, lo + index] = 1.0
            with fwAD.dual_level():
                dual = fwAD.make_dual(torch.zeros(c * n, d, dtype=dtype), tangent.reshape(c * n, d))
                e = fwAD.unpack_dual(residual(dual, [rep(v, c) for v in base], c))
                blocks.append(e.tangent.reshape(c, n, 50))
                if not lo:
                    e0 = e.primal[:n]
        jac_e = torch.cat(blocks).permute(1, 2, 0).double()
        data = ((weight * gmof(e0, 100.0).sum(-1)).sum(-1) * depth).double() / (2 * SIGMA_Y ** 2)
        e = e0.reshape(n, 50).double()
        w = (weight[..., None] * depth[:, None, None]).expand(n, 25, 2).reshape(n, 50).double()
        w = w * 100.0 ** 4 / (100.0 ** 2 + e ** 2) ** 2  # GMoF by reweighting
        hess = torch.einsum("nkd,nk,nke->nde", jac_e, w, jac_e) / SIGMA_Y ** 2
        grad = torch.einsum("nkd,nk->nd", jac_e, w * e) / SIGMA_Y ** 2
        t = torch.full((n,), time_of(model, level), dtype=dtype)
        field, jac = score_jacobian(model, base[0], t)
        values, vectors = torch.linalg.eigh(-0.5 * (jac + jac.transpose(-1, -2)).double())
        hess[:, at["pose"], at["pose"]] += (vectors * values.clamp_min(FLOOR)[..., None, :]) @ vectors.transpose(-1, -2)
        grad[:, at["pose"]] -= field.reshape(n, dp).double()
        hess[:, at["betas"], at["betas"]] += torch.eye(10, dtype=torch.float64)
        grad[:, at["betas"]] += base[2].double()
    return dict(hess=hess, grad=grad, data=data, pose=at["pose"], clipped=(values < FLOOR).double().mean(1))


def log_det(h: torch.Tensor) -> tuple:
    """log det [n] of symmetric h [n, d, d] and the number of eigenvalues below 1e-6 [n] (clamped there)."""
    values = torch.linalg.eigvalsh(h)
    return values.clamp_min(1e-6).log().sum(-1), (values < 1e-6).sum(-1)


def compute(args, out: Path):
    stored = torch.load(SELECT / f"oracle_{args.data}.pt", map_location="cpu", weights_only=True)
    data = load_valid(DATA[args.data])
    assert stored["images"] == list(range(len(data.names)))
    seeds, k, n = stored["pa_mpjpe"].shape
    images = list(range(n))[:args.limit]
    n = len(images)
    body = SMPLX(device="cpu")
    kbody = KeypointBody(body)
    model = load_model(Path(KX123).expanduser(), device="cpu", weights="weights_ema")
    cam = camera(body, data, None)
    cam = {key: v[images].repeat(k, *[1] * (v.dim() - 1)) for key, v in cam.items()}
    keypoints = data.keypoints[images].repeat(k, 1, 1)
    result = dict(images=images, seeds=stored["seeds"], levels=list(LEVELS), floor=FLOOR, sigma_y=SIGMA_Y)
    print(f"{args.data}: {n} images x {k} particles x {seeds} seeds, levels {LEVELS}, floor {FLOOR} rad^-2", flush=True)
    for level in LEVELS:
        tic = time.time()
        rows = {key: [] for key in ("full", "pose", "newton", "clipped", "low")}
        for seed in range(seeds):
            fit = {key: stored[key][seed][:, images].reshape(k * n, -1).float() for key in ("root", "body_pose", "betas")}
            q = curvature(model, kbody, keypoints, fit, cam, level)
            if level == LEVELS[0]:  # the stored loss must come back with this camera: the same data term as the anneal
                gap = (q["data"] - stored["loss"][seed][:, images].reshape(-1).double() / (2 * SIGMA_Y ** 2)).abs().max()
                print(f"  seed {seed}: the stored data term comes back within {gap:.2e} nats "
                      f"(mean {q['data'].mean():.2f})", flush=True)
            full, low = log_det(q["hess"])
            pose, _ = log_det(q["hess"][:, q["pose"], q["pose"]])
            step = torch.linalg.solve(q["hess"], q["grad"][..., None])[..., 0]
            rows["full"].append(full.reshape(k, n))
            rows["pose"].append(pose.reshape(k, n))
            rows["newton"].append(0.5 * (q["grad"] * step).sum(-1).reshape(k, n))
            rows["clipped"].append(q["clipped"].reshape(k, n))
            rows["low"].append(low.reshape(k, n))
        result[str(level)] = {key: torch.stack(v) for key, v in rows.items()}
        print(f"  level {level}: {(time.time() - tic) / 60:.1f} min; share of the prior's curvatures at the floor "
              f"{result[str(level)]['clipped'].mean():.3f}; eigenvalues of H below 1e-6: {int(result[str(level)]['low'].sum())}",
              flush=True)
    if args.limit:
        return result
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".part")
    torch.save(result, partial)
    partial.rename(out)
    print("written", out)
    return result


def ranks(x: torch.Tensor) -> torch.Tensor:
    return x.argsort(1).argsort(1).double()


def summary(args, result):
    stored = torch.load(SELECT / f"oracle_{args.data}.pt", map_location="cpu", weights_only=True)
    images = result["images"]
    err, s = stored["pa_mpjpe"][:, :, images].double(), stored["score"][:, :, images].double()  # [seeds, K, N]
    k = err.shape[1]
    one = err.mean(1)
    pick = lambda score: err.gather(1, score.argmin(1)[:, None]).squeeze(1)  # [seeds, N]
    rho = lambda score: (((ranks(score) - (k - 1) / 2) * (ranks(err) - (k - 1) / 2)).sum(1) / (k * (k * k - 1) / 12))
    by_s = pick(s)
    print(f"\n{args.data}, {len(images)} images, seeds {result['seeds']}, K = {k}, kx123 at t050; PA-MPJPE in mm, VALIDATION")
    print(f"one fit {one.mean():.2f} | lowest S {by_s.mean():.2f} | oracle {err.min(1).values.mean():.2f} | "
          f"spread of S over the K of an image, std {s.std(1).mean():.2f} nats")
    print(f"\n{'score':38s} {'rho':>6s} {'chosen':>7s}   {'chosen - one fit':24s} {'chosen - lowest S':24s} spread (nats)")
    rows = [("S (reference)", s, None)]
    for level in result["levels"]:
        r = result[str(level)]
        for block, d in (("full", 70), ("pose", 57)):
            half = 0.5 * r[block].double()
            name = f"level {level}, {block}"
            rows.append((f"E = S + 1/2 log det H, {name}", s + half, half))
            rows.append((f"    1/2 log det H alone, {name}", half, None))
        if level == result["levels"][0]:
            half = 0.5 * r["full"].double()
            rows.append((f"E_N = E - Newton, level {level}, full", s + half - r["newton"].double(), r["newton"].double()))
    for name, score, term in rows:
        chosen = pick(score)
        spread = "" if term is None else f"{term.std(1).mean():.2f}"
        print(f"{name:38s} {rho(score).mean():6.2f} {chosen.mean():7.2f}   {interval((chosen - one).mean(0).numpy()):24s} "
              f"{'' if score is s else interval((chosen - by_s).mean(0).numpy()):24s} {spread}")
    primary = s + 0.5 * result[str(result["levels"][0])]["full"].double()
    d = (pick(primary) - by_s).mean(0).numpy()
    draws = np.random.default_rng(0).integers(0, len(d), (10000, len(d)))
    high = np.percentile(d[draws].mean(1), 97.5)
    print(f"\nrule on this set (primary: lowest E minus lowest S below 0, interval below 0): "
          f"{'holds' if d.mean() < 0 and high < 0 else 'fails'}")
    half = 0.5 * result[str(result["levels"][0])]["full"].double()
    nlp = -stored["log_p"][:, :, images].double()
    corr = lambda a, b: float(((ranks(a) - (k - 1) / 2) * (ranks(b) - (k - 1) / 2)).sum(1).mean() / (k * (k * k - 1) / 12))
    print(f"rank correlation over the K of an image, primary 1/2 log det H with: -log p {corr(half, nlp):+.2f}, "
          f"S {corr(half, s):+.2f}, PA-MPJPE {corr(half, err):+.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", choices=sorted(DATA), default="3dpw")
    parser.add_argument("--summary", action="store_true", help="print the tables of a finished run")
    parser.add_argument("--force", action="store_true", help="recompute although the output is there")
    parser.add_argument("--limit", type=int, help="first n images (smoke tests only; nothing is written)")
    args = parser.parse_args()
    out = SELECT / f"evidence_{args.data}.pt"
    if (out.exists() and not args.force and not args.limit) or args.summary:
        if not out.exists():
            raise SystemExit(f"no {out}")
        print("there:", out)
        return summary(args, torch.load(out, map_location="cpu", weights_only=True))
    summary(args, compute(args, out))


if __name__ == "__main__":
    main()
