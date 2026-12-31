"""Polish the anneal's fits by gradient descent on its own posterior score, pose, root and shape together.

Why (2026-12-23): on the EHF test and on 3DPW validation the anneal's body leans too little (pitch error about -6 deg on
3DPW, as the fit with no prior; D-Flow and SDS -1 to -2). Its own score
    S = L / (2 sigma_y^2) + |beta|^2 / 2 - log p(pose)
is lower at the D-Flow fits (3DPW: -28.6 nats in 60 of 66 images, with PA-MPJPE -7.2 mm), and on the straight path
from the anneal's fit to D-Flow's it falls with no barrier in 86 of 100 EHF images, while root and shape alone, or the
pose alone, climb (diagnostics of the session "hmr improvement", ~/data/experiments/hmr/diagnostics/anneal_tilt/).
The anneal's data step is local (Gauss-Newton around the prior's guess), so the joint move is not taken. The last SDS
stage after the anneal fixes the pitch but raises S by 31.6 nats and PA-MPJPE by 3.4 mm: it is not this objective.

The polish: Gauss-Newton on S over the offsets of the pose (the joints of the prior, in the frame of each joint), the
root, the joints the prior lacks and the shape, all in one step (see polish); -log p by its quadratic model from the
score and its Jacobian at the noise level sqrt(s) = level. The camera translation stays as the camera stage left it.
Fixed before the run: max turn 0.1 rad per iteration, sigma_y of the fits (0.1 for t050), checkpoints after 1, 2, 4,
8, 16 iterations; level 0.05 or 0.1 rad (two settings, chosen with the checkpoint by the rule below).
Smoke tests on 3 of the 66 images (debugging, chose nothing):
  - Adam on S with the score at the last time eps: the gradient of -log p there is about 600 times that of the data
    term per joint (585 against 0.9), so Adam, which scales each coordinate alike, follows the prior (data term
    13.8 -> 34.3 nats, PA-MPJPE +7 mm).
  - Gauss-Newton at eps: the score's Jacobian there is not positive where it matters (sqrt(s(eps)) = 0.0006 rad),
    the quadratic model promises 60-90 nats per iteration and the exact S falls by 5 in 4 iterations, PA-MPJPE +5.6.
  - Gauss-Newton at level 0.05 or 0.1: the model converges in about 10 iterations, the exact S (log p at eps) falls by
    26-40 nats in 4, the data term stays (13.8 -> 14.3-14.7). Those 3 images only.

Rule, fixed before the run (3DPW validation, kx123 at t050, seed 0, all 8 particles; the stored fits of
explore/hmr/anneal_oracle.py in ~/data/experiments/hmr/select/oracle_3dpw.pt):
  - on the 66 choice images (every 5th of 330) the level and checkpoint with the lowest one fit (PA-MPJPE,
    particles averaged) are taken;
  - it passes if there |pitch error| falls (paired over the images, 95% interval below 0) and neither one fit nor
    the Karcher mean of the 8 gets worse (mean change <= 0);
  - if it passes, that checkpoint is confirmed on the other 264 images with the same rule; only then an EHF row.
EHF (kx123_330_14, seeds 0-2) is a diagnostic here: it chooses nothing.
Outcome on the 66 (2026-12-23): level 0.1, 8 iterations (one fit 72.60 against 80.27): one fit -7.66 [-10.34, -4.97],
Karcher -7.36 [-10.12, -4.62], MPJPE -6.08 [-9.69, -2.55] mm, |pitch| +0.46 [-0.20, +1.13] deg: fails on the pitch.
Amended by the user after seeing it (the polish does not fix the pitch but gains in accuracy), fixed before the 264
are run: the pitch is recorded only; the setting (level 0.1, 8 iterations) passes on the other 264 images if one fit
and the Karcher mean both fall, 95% intervals below 0.
Outcome on the 264: one fit -9.14 [-10.66, -7.67], Karcher -8.82 [-10.38, -7.30] mm: passes. EHF diagnostic (seeds 0-2):
one fit +3.87 [+1.84, +5.94] mm, the exact S of particle 0 higher in 78 of 100 images.
Gate (2026-12-23, made after that EHF diagnostic, so an EHF row of it is not a clean test): the polish of a particle is
kept only if it lowers that particle's exact S (against the S the anneal stored), else its anneal fit; no setting.
Rule, fixed before the run: on the other 264 images it passes if one fit and the Karcher mean both fall against the
stored fits (95% intervals below 0); then one EHF row (level 0.1, 8 iterations).
Outcome: 264 images, polish kept for 92% of the particles, one fit -8.93 [-10.41, -7.52], Karcher -8.74 [-10.24,
-7.27] mm: passes (gated minus polished +0.21 [-0.07, +0.51]). EHF (run once, seeds 0-2): kept for 25-28%, one fit
+0.41 [-0.46, +1.37], Karcher +0.14 [-0.69, +1.06], MPJPE +1.02 [-0.51, +2.57] mm against the stored fits.

    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images choice --level 0.05   # and 0.1
    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images other --level <chosen> --steps <chosen>
    PYTHONPATH=src python explore/hmr/anneal_polish.py ehf --level <chosen> --steps <chosen>
    PYTHONPATH=src python explore/hmr/anneal_polish.py parts --level 0.1 --steps 8   # what it changes (all 330)
    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images other --level 0.1 --steps 8 --gate
    PYTHONPATH=src python explore/hmr/anneal_polish.py ehf --level 0.1 --steps 8 --gate
    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images other --level 0.1 --steps 8 --ranks  # and ehf
    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images other --level 0.1 --steps 8 --baselines
Other stored fits of the 330 (explore/hmr/anneal_ehf.py run --valid, e.g. the EHF setting kx123_330_14 on 3DPW, a
diagnostic of 2026-12-23: is the EHF loss the data or the anneal setting?) with --fits <file>; outputs carry its stem:
    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images other --level 0.1 --steps 8 --fits <file>
    PYTHONPATH=src python explore/hmr/anneal_polish.py valid --images other --level 0.1 --steps 8 --gate --fits <file>
On EHF --fits is a pattern with {} for the seed. t050's EHF row (smc_t050) was fit with fact_RDW s10, not kx123: the
polish and the gate use kx123, the model of the tests, so --rescore recomputes the stored S with kx123's log p (the data
and shape terms are the same). An EHF row of 2026-12-23, asked by the user after the 3DPW comparison (t050 polished
77.15 against #14 82.33 on the 264), not by a rule fixed before; run once:
    PYTHONPATH=src python explore/hmr/anneal_polish.py ehf --level 0.1 --steps 8 --gate --rescore --fits ~/data/experiments/hmr/anneal_ehf/smc_t050_s{}.pt
    PYTHONPATH=src python explore/hmr/anneal_polish.py ehf --level 0.1 --steps 8 --baselines --fits ~/data/experiments/hmr/anneal_ehf/smc_t050_s{}.pt
Writes ~/data/experiments/hmr/polish/{valid_choice,valid_other,ehf}_<level>.pt (the metrics per checkpoint) and
..._gate_<level>_<steps>.pt (stored, polished, gated); refuses to overwrite. --out: another folder for polish/ (its
files are also read from there). --stored (default ~/data/experiments/hmr): where the stored fits and rows are read
(select/, anneal_ehf/, valid3dpw/).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import FIT, KX123, interval, mean_fit, take  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from evaluate_hmr import BEND_POSE, IMAGES, KEYPOINTS, MEAN_PARAMS  # noqa: E402
import torch.autograd.forward_ad as fwAD  # noqa: E402

from hp.hmr.anneal import exp_frame, rodrigues, score_jacobian  # noqa: E402
from hp.hmr.body import IGNORED, SMPLX, KeypointBody  # noqa: E402
from hp.hmr.camera import project  # noqa: E402
from hp.hmr.ehf import EHF_ROTATION, initial, load_ehf, load_valid, procrustes, score  # noqa: E402
from hp.hmr.fit import FitSettings, Fitter, gmof  # noqa: E402
from hp.hmr.posterior import UNIT  # noqa: E402
from hp.hmr.priors import joints_of  # noqa: E402
from hp.models.io import load_model  # noqa: E402

HMR = Path("~/data/experiments/hmr").expanduser()  # --out: polish/ is written here (and read again)
STORED = HMR  # --stored: the stored fits and rows read
ORACLE = "select/oracle_3dpw.pt"  # under STORED; kx123 at t050, 330 images, seeds 0-2, 8 particles
EHF_RUN = "anneal_ehf/kx123_330_14_s{}.pt"  # under STORED
CHECKPOINTS = (0, 1, 2, 4, 8, 16)  # Gauss-Newton iterations
MAX_TURN = 0.1  # rad, the largest turn of a joint, the root or a toe in one iteration
CUTS = (1.0, 0.5, 0.25, 0.125)  # the cuts of a step that its line search tries (none if all are worse)
JACOBIAN_ROWS = 1 << 17
K = 8
torch.set_num_threads(8)


class CameraOnly(Fitter):
    """Fitter's camera stage alone: the body stage hands its input back."""

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        return dict(root=root, body_pose=body_pose, betas=betas, transl=transl,
                    reprojection=torch.zeros(len(root), device=root.device))


def camera(body, data, bend) -> dict:
    """transl, focal, center of the camera stage (FitSettings(camera_lr=0.1), as the anneal's runs)."""
    start = initial(data, body, "theirs", MEAN_PARAMS, bend)
    out = CameraOnly(body, None, FitSettings(camera_lr=0.1)).fit(
        data.keypoints, *(start[k] for k in ("root", "body_pose", "betas", "transl", "focal", "center")))
    return dict(transl=out["transl"].detach(), focal=start["focal"], center=start["center"])


def time_of(model, level):
    """The time (float) where sqrt(s(t)) = level; None: the model's last time eps."""
    if level is None:
        return float(model.eps)
    times = torch.linspace(float(model.eps), 1.0, 200001, dtype=torch.float64)
    return float(times[(model.s(times).sqrt() - level).abs().argmin()])


def polish(model, kbody, keypoints, fit, cam, sigma_y, level=None, iterations=max(CHECKPOINTS)) -> dict:
    """{iteration: fit} at the CHECKPOINTS of the Gauss-Newton descent on S; keypoints [B, 25, 3], fit root [B, 3],
    body_pose [B, 63], betas [B, 10]; cam transl [B, 3], focal [B], center [B, 2]. Each iteration: the data term
    linearized (GMoF by reweighting, as the anneal), -log p by its quadratic model at x (gradient -score(x, eps),
    Hessian minus the symmetric part of the score's Jacobian, eigenvalues clipped at 0), the shape term exactly, a
    unit damping on root and the joints the prior lacks; the step cut to MAX_TURN rad and the best of CUTS (or none)
    on that model with the true data term. Also the mean decrease of the model per iteration."""
    own = joints_of(model)
    rest = [j for j in range(21) if j not in own]
    place = torch.tensor([(own + rest).index(j) for j in range(21)])
    n, dtype, dp, nr = len(keypoints), model.dtype, 3 * len(own), len(rest)
    at = dict(pose=slice(0, dp), root=slice(dp, dp + 3), betas=slice(dp + 3, dp + 13),
              toes=slice(dp + 13, dp + 13 + 3 * nr))
    d = dp + 13 + 3 * nr
    k2d, conf = keypoints[..., :2].to(dtype), keypoints[..., 2].to(dtype).clone()
    conf[:, IGNORED] = 0.0
    weight = conf ** 2
    tau, focal, center = (cam[k].to(dtype) for k in ("transl", "focal", "center"))
    depth = (tau[:, 2] / focal / UNIT) ** 2
    pose = roma.rotvec_to_rotmat(fit["body_pose"].reshape(n, 21, 3).to(dtype))
    base = [pose[:, own].clone(), roma.rotvec_to_rotmat(fit["root"].to(dtype)), fit["betas"].to(dtype).clone(),
            pose[:, rest].clone()]
    t = torch.full((n,), time_of(model, level), dtype=dtype)
    rep = lambda v, c: v.repeat(c, *[1] * (v.dim() - 1)) if c > 1 else v

    def residual(p, b, c=1):
        own_pose = exp_frame(b[0], p[:, at["pose"]].reshape(len(p), -1, 3))
        toes = b[3] @ rodrigues(p[:, at["toes"]].reshape(len(p), nr, 3))
        joints = kbody(b[1] @ rodrigues(p[:, at["root"]]), torch.cat([own_pose, toes], 1)[:, place],
                       b[2] + p[:, at["betas"]])
        return project(joints + rep(tau, c)[:, None], rep(focal, c), rep(center, c)) - rep(k2d, c)

    def data(e, c=1):
        return ((rep(weight, c) * gmof(e, 100.0).sum(-1)).sum(-1) * rep(depth, c)).double() / (2 * sigma_y ** 2)

    def linearize(b):
        chunk, blocks = max(1, min(d, JACOBIAN_ROWS // n)), []
        for lo in range(0, d, chunk):
            c = min(chunk, d - lo)
            tangent = torch.zeros(c, n, d, dtype=dtype)
            index = torch.arange(c)
            tangent[index, :, lo + index] = 1.0
            with fwAD.dual_level():
                dual = fwAD.make_dual(torch.zeros(c * n, d, dtype=dtype), tangent.reshape(c * n, d))
                e = fwAD.unpack_dual(residual(dual, [rep(v, c) for v in b], c))
                blocks.append(e.tangent.reshape(c, n, 50))
                if not lo:
                    at_0 = e.primal[:n]
        return at_0, torch.cat(blocks).permute(1, 2, 0)

    def snapshot(b):
        full = torch.cat([b[0], b[3]], 1)[:, place]
        return dict(root=roma.rotmat_to_rotvec(b[1]).float(), body_pose=roma.rotmat_to_rotvec(full).reshape(n, 63).float(),
                    betas=b[2].float().clone())

    out, gains = {0: snapshot(base)}, []
    with torch.no_grad():
        for it in range(1, iterations + 1):
            field, jac = score_jacobian(model, base[0], t)
            values, vectors = torch.linalg.eigh(-0.5 * (jac + jac.transpose(-1, -2)).double())
            hp = (vectors * values.clamp_min(0.0)[..., None, :]) @ vectors.transpose(-1, -2)
            gp = -field.reshape(n, dp).double()
            e0, jac_e = linearize(base)
            e, jac_e = e0.reshape(n, 50).double(), jac_e.double()
            w = (weight[..., None] * depth[:, None, None]).expand(n, 25, 2).reshape(n, 50).double()
            w = w * 100.0 ** 4 / (100.0 ** 2 + e ** 2) ** 2
            hess = torch.einsum("nkd,nk,nke->nde", jac_e, w, jac_e) / sigma_y ** 2
            grad = torch.einsum("nkd,nk->nd", jac_e, w * e) / sigma_y ** 2
            hess[:, at["pose"], at["pose"]] += hp
            grad[:, at["pose"]] += gp
            hess[:, at["betas"], at["betas"]] += torch.eye(10, dtype=torch.float64)
            grad[:, at["betas"]] += base[2].double()
            for key in ("root", "toes"):
                hess[:, at[key], at[key]] += torch.eye(at[key].stop - at[key].start, dtype=torch.float64)
            step = -torch.linalg.solve(hess, grad[..., None])[..., 0]
            turns = torch.cat([step[:, at[k]].reshape(n, -1, 3).norm(dim=-1) for k in ("pose", "root", "toes")], 1)
            step = (step * (MAX_TURN / turns.max(1).values.clamp_min(1e-12)).clamp(max=1.0)[:, None]).to(dtype)

            def model_value(q, c=1):
                """The quadratic model of S at the points q [c * n, d], minus -log p(x)."""
                qp = q[:, at["pose"]].double()
                prior = (rep(gp, c) * qp).sum(-1) + 0.5 * (qp[:, None] @ rep(hp, c) @ qp[..., None]).reshape(-1)
                shape = 0.5 * (rep(base[2], c) + q[:, at["betas"]]).double().pow(2).sum(-1)
                return data(residual(q, [rep(v, c) for v in base], c), c) + shape + prior

            tries = torch.cat([a * step for a in CUTS])
            now = model_value(torch.zeros(n, d, dtype=dtype))
            best, take_ = now.clone(), torch.zeros(n, dtype=dtype)
            for a, f in zip(CUTS, model_value(tries, len(CUTS)).view(len(CUTS), n)):
                take_ = torch.where(f < best, torch.tensor(a, dtype=dtype), take_)
                best = torch.minimum(f, best)
            gains.append(float((now - best).mean()))
            q = step * take_[:, None]
            base = [exp_frame(base[0], q[:, at["pose"]].reshape(n, -1, 3)), base[1] @ rodrigues(q[:, at["root"]]),
                    base[2] + q[:, at["betas"]], base[3] @ rodrigues(q[:, at["toes"]].reshape(n, nr, 3))]
            if it in CHECKPOINTS:
                out[it] = snapshot(base)
    out["gains"] = gains
    return out


def exact_score(model, kbody, keypoints, fit, cam, sigma_y) -> dict:
    """S and its terms (nats) with the exact log p of the model (its probability flow ODE)."""
    own, n, dtype = joints_of(model), len(keypoints), model.dtype
    k2d, conf = keypoints[..., :2].to(dtype), keypoints[..., 2].to(dtype).clone()
    conf[:, IGNORED] = 0.0
    tau, focal, center = (cam[k].to(dtype) for k in ("transl", "focal", "center"))
    with torch.no_grad():
        pose = roma.rotvec_to_rotmat(fit["body_pose"].reshape(n, 21, 3).to(dtype))
        e = project(kbody(roma.rotvec_to_rotmat(fit["root"].to(dtype)), pose, fit["betas"].to(dtype)) + tau[:, None],
                    focal, center) - k2d
        data = ((conf ** 2 * gmof(e, 100.0).sum(-1)).sum(-1) * (tau[:, 2] / focal / UNIT) ** 2 / (2 * sigma_y ** 2))
        log_p = model.log_prob(pose[:, own])
    out = dict(data=data.double().numpy(), shape=0.5 * fit["betas"].double().pow(2).sum(-1).numpy(),
               nlp=-log_p.double().numpy())
    out["S"] = out["data"] + out["shape"] + out["nlp"]
    return out


def lean(j):
    """Torso and legs lean (deg) of joints [N, 22, 3] in the camera frame; pitch = (torso - legs) / 2."""
    a = 0.5 * (j[:, 7] + j[:, 8])
    torso = np.degrees(np.arctan2(-j[:, 12, 2].numpy(), -j[:, 12, 1].numpy()))
    legs = np.degrees(np.arctan2(-a[:, 2].numpy(), a[:, 1].numpy()))
    return 0.5 * (torso - legs)


def pitch_error(body, fit, gt, regress) -> np.ndarray:
    """Pitch of the fit minus that of the ground truth joints [N, 22, 3] (root-relative, camera frame), deg: the
    SMPL-X skeleton's first 22 joints (3DPW), or the joints regressed from the mesh (regress, EHF), as the
    diagnostics of the session "hmr improvement"."""
    with torch.no_grad():
        verts, sk, _ = body(fit["root"], fit["body_pose"], fit["betas"], torch.zeros(len(fit["root"]), 3))
        j = (body.body_joints(verts) if regress else sk[:, :22]).double()
    return lean(j - j[:, :1]) - lean(gt - gt[:, :1])


def metrics(body, data, fits, gt, rotation, regress) -> dict:
    """fits {key: [K, N, ...]} -> one fit (particles averaged) PA-MPJPE, MPJPE and pitch error, and the Karcher
    mean's PA-MPJPE, per image."""
    k, n = fits["root"].shape[:2]
    flat = {key: v.reshape(k * n, *v.shape[2:]) for key, v in fits.items()}
    rows = take(data, [i for _ in range(k) for i in range(n)])
    m = score(body, flat, rows, rotation=rotation)
    gt_rows = gt.repeat(k, 1, 1)
    return dict(one=m["pa_mpjpe"].double().reshape(k, n).mean(0).numpy(),
                mpjpe=m["mpjpe"].double().reshape(k, n).mean(0).numpy(),
                pitch=pitch_error(body, flat, gt_rows, regress).reshape(k, n).mean(0),
                karcher=score(body, mean_fit(fits), data, rotation=rotation)["pa_mpjpe"].double().numpy())


def tag(args) -> str:
    """The suffix of the outputs of other stored fits (--fits)."""
    return f"_{Path(args.fits).stem.replace('_s{}', '')}" if getattr(args, "fits", None) else ""


def output(args) -> Path:
    name = f"valid_{args.images}" if args.what == "valid" else "ehf"
    return HMR / "polish" / f"{name}_{args.level if args.level is not None else 'eps'}{tag(args)}.pt"


def load(args, body) -> tuple:
    """data, ground truth joints, rotation, bend, sigma_y, the stored fits [{key: [K, N, ...]}] per run and the S the
    anneal stored for each particle [runs][K, N]: 3DPW validation (seed 0 of ORACLE, the choice or other images) or
    EHF (seeds 0-2 of EHF_RUN)."""
    runs, scores = [], []
    if args.what == "valid":
        full = load_valid(VALID)
        choice = list(range(0, len(full.names), 5))
        images = choice if args.images == "choice" else [i for i in range(len(full.names)) if i not in set(choice)]
        images = images[:args.limit]
        data = take(full, images)
        gt, rotation, bend, sigma_y = data.joints[:, :22].double(), [0.0, 0.0, 0.0], None, 0.1
        if args.fits:  # a run of explore/hmr/anneal_ehf.py on the 330
            r = torch.load(Path(args.fits).expanduser(), map_location="cpu", weights_only=True)
            assert r["names"] == full.names
            sigma_y = r["settings"]["sigma_y"]
            runs.append({key: r["fits"][key][:, images].float() for key in FIT})
            scores.append(r["fits"]["score"][:, images].double().numpy())
        else:
            stored = torch.load(STORED / ORACLE, map_location="cpu", weights_only=True)
            assert stored["images"] == list(range(len(full.names)))
            runs.append({key: stored[key][0][:, images].float() for key in FIT})  # seed 0, [K, N, ...]
            scores.append(stored["score"][0][:, images].double().numpy())
    else:
        data = load_ehf(KEYPOINTS, IMAGES)
        with torch.no_grad():
            verts = data.vertices @ roma.rotvec_to_rotmat(torch.tensor(EHF_ROTATION, dtype=torch.float32)).T
            gt = body.body_joints(verts).double()
        rotation, bend = EHF_ROTATION, BEND_POSE
        for seed in (0, 1, 2):
            pattern = str(Path(args.fits).expanduser()) if args.fits else str(STORED / EHF_RUN)
            r = torch.load(pattern.format(seed), map_location="cpu", weights_only=True)
            assert r["names"] == data.names
            sigma_y = r["settings"]["sigma_y"]
            runs.append({key: r["fits"][key][:, :args.limit].float() for key in FIT})
            scores.append(r["fits"]["score"][:, :args.limit].double().numpy())
        data, gt = take(data, list(range(len(runs[0]["root"][0])))), gt[:len(runs[0]["root"][0])]
    return data, gt, rotation, bend, sigma_y, runs, scores


def run(args):
    out = output(args)
    if out.exists() and not args.limit:
        raise SystemExit(f"exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    body = SMPLX(device="cpu")
    kbody = KeypointBody(body)
    model = load_model(Path(KX123).expanduser(), device="cpu", weights="weights_ema")
    data, gt, rotation, bend, sigma_y, runs, scores = load(args, body)
    stored_S = scores[0][0]
    n = len(data.names)
    cam = camera(body, data, bend)
    rep = {key: v.repeat(K, *[1] * (v.dim() - 1)) for key, v in cam.items()}
    keypoints = data.keypoints.repeat(K, 1, 1)
    print(f"{args.what} {args.images if args.what == 'valid' else ''}: {n} images x {K} particles x {len(runs)} "
          f"run(s), sigma_y {sigma_y:.4f}; max turn {MAX_TURN} rad; checkpoints {CHECKPOINTS}", flush=True)
    result = dict(checkpoints=CHECKPOINTS, images=data.names, runs=[])
    for r, fits in enumerate(runs):
        tic = time.time()
        flat = {key: v.reshape(K * n, *v.shape[2:]) for key, v in fits.items()}
        # the stored loss must come back with this camera: the same data term as the anneal
        if r == 0:
            check = exact_score(model, kbody, data.keypoints, {k: v[0] for k, v in fits.items()}, cam, sigma_y)
            print(f"  particle 0 as stored: S recomputed {check['S'].mean():.3f}, by the anneal {stored_S.mean():.3f} "
                  f"(largest gap {np.abs(check['S'] - stored_S).max():.3f}); data term {check['data'].mean():.2f}",
                  flush=True)
        traced = polish(model, kbody, keypoints, flat, rep, sigma_y, args.level)
        print(f"  run {r}: {(time.time() - tic) / 60:.1f} min; decrease of the model of S per iteration "
              + " ".join(f"{g:.2f}" for g in traced["gains"]), flush=True)
        per = {}
        for step in CHECKPOINTS:
            f = {key: v.reshape(K, n, *v.shape[1:]) for key, v in traced[step].items()}
            per[step] = metrics(body, data, f, gt, rotation, args.what == "ehf")
            if step in (0, CHECKPOINTS[-1]) or step == args.score_at:
                per[step]["S"] = exact_score(model, kbody, data.keypoints, {k: v[0] for k, v in f.items()}, cam, sigma_y)
        result["runs"].append(per)
    tensors = lambda d: {k: tensors(v) if isinstance(v, dict) else torch.from_numpy(np.asarray(v)) for k, v in d.items()}
    if args.limit:
        return report(result, args)
    torch.save(dict(result, runs=[{step: tensors(m) for step, m in per.items()} for per in result["runs"]]), out)
    print("written", out)
    report(result, args)


def report(result, args):
    runs = result["runs"]
    mean = lambda step, key: np.mean([np.asarray(r[step][key]) for r in runs], 0)
    print(f"\n{'iter':>5s} {'one fit':>8s} {'Karcher':>8s} {'MPJPE':>8s} {'pitch':>7s} {'|pitch|':>8s}   "
          "(PA-MPJPE, MPJPE mm; pitch error deg; mean over images" + (", seeds)" if len(runs) > 1 else ")"))
    for step in result["checkpoints"]:
        print(f"{step:5d} {mean(step, 'one').mean():8.2f} {mean(step, 'karcher').mean():8.2f} "
              f"{mean(step, 'mpjpe').mean():8.2f} {mean(step, 'pitch').mean():+7.2f} "
              f"{np.abs(mean(step, 'pitch')).mean():8.2f}")
    for step in result["checkpoints"]:
        if "S" in runs[0][step]:
            s = {k: np.asarray(v) for k, v in runs[0][step]["S"].items()}
            print(f"exact S of particle 0 (run 0) after {step}: S {s['S'].mean():.2f} (data {s['data'].mean():.2f}, "
                  f"shape {s['shape'].mean():.2f}, -log p {s['nlp'].mean():.2f})")
    best = min(result["checkpoints"][1:], key=lambda st: mean(st, "one").mean())
    step = args.steps or best
    print(f"\nafter {step} iterations ({'given' if args.steps else 'lowest one fit'}), minus the stored fits, paired over "
          "the images:")
    d = {key: mean(step, key) - mean(0, key) for key in ("one", "karcher", "mpjpe")}
    d["|pitch|"] = np.abs(mean(step, "pitch")) - np.abs(mean(0, "pitch"))
    for key, v in d.items():
        print(f"  {key:8s} {interval(v)}")
    if args.what == "valid":
        rng = np.random.default_rng(0)
        v = d["|pitch|"]
        hi = np.percentile(v[rng.integers(0, len(v), (10000, len(v)))].mean(1), 97.5)
        passes = hi < 0 and d["one"].mean() <= 0 and d["karcher"].mean() <= 0
        print(f"rule: |pitch| interval below 0, one fit and Karcher not worse -> {'passes' if passes else 'fails'}")
    if "S" in runs[0].get(step, {}):
        s0 = {k: np.asarray(v) for k, v in runs[0][0]["S"].items()}
        s1 = {k: np.asarray(v) for k, v in runs[0][step]["S"].items()}
        print(f"exact S, particle 0: {interval(s1['S'] - s0['S'])} nats, lower in {int((s1['S'] < s0['S']).sum())} "
              f"of {len(s0['S'])}")

NAMES = ["pelvis", "L hip", "R hip", "spine1", "L knee", "R knee", "spine2", "L ankle", "R ankle", "spine3", "L foot",
         "R foot", "neck", "L collar", "R collar", "head", "L shoulder", "R shoulder", "L elbow", "R elbow", "L wrist",
         "R wrist"]
GROUPS = {"legs (knees, ankles, feet)": [4, 5, 7, 8, 10, 11], "arms (elbows, wrists)": [18, 19, 20, 21],
          "shoulders, collars": [13, 14, 16, 17], "spine, neck, head": [3, 6, 9, 12, 15], "hips, pelvis": [0, 1, 2]}
OPENPOSE = {1: 12, 2: 9, 4: 13, 5: 10, 7: 14, 8: 11, 16: 5, 17: 2, 18: 6, 19: 3, 20: 7, 21: 4}  # SMPL joint -> BODY_25


def joint_errors(body, fit, gt) -> np.ndarray:
    """PA error per joint [N, 22] (mm), as metrics_joints (one similarity Procrustes over the 22 joints)."""
    with torch.no_grad():
        _, sk, _ = body(fit["root"], fit["body_pose"], fit["betas"], torch.zeros(len(fit["root"]), 3))
    j = sk[:, :22]
    return ((procrustes(j, gt) - gt.double()).norm(dim=-1) * 1000).numpy()


def parts(args):
    """What the polish changes, on all 330 images of 3DPW validation (seed 0, 8 particles; diagnostic): the PA error
    per joint and joint group, which of pose and shape carries the gain, visible against occluded joints, the turn of
    each joint, and the gain against the anneal's own error and the change of log p."""
    body = SMPLX(device="cpu")
    kbody = KeypointBody(body)
    model = load_model(Path(KX123).expanduser(), device="cpu", weights="weights_ema")
    data = load_valid(VALID)
    n = len(data.names)
    gt = data.joints[:, :22]
    stored = torch.load(STORED / ORACLE, map_location="cpu", weights_only=True)
    fits = {key: stored[key][0].float() for key in FIT}  # [K, N, ...]
    flat = {key: v.reshape(K * n, *v.shape[2:]) for key, v in fits.items()}
    cam = camera(body, data, None)
    rep = {key: v.repeat(K, *[1] * (v.dim() - 1)) for key, v in cam.items()}
    tic = time.time()
    done = polish(model, kbody, data.keypoints.repeat(K, 1, 1), flat, rep, 0.1, args.level, args.steps)[args.steps]
    print(f"3DPW validation, all {n} images x {K} particles, seed 0; polish level {args.level}, {args.steps} "
          f"iterations ({(time.time() - tic) / 60:.1f} min). Diagnostic: chooses nothing.", flush=True)
    gt_rows = gt.repeat(K, 1, 1)
    err = lambda f: joint_errors(body, f, gt_rows).reshape(K, n, 22)
    before, after = err(flat), err(done)
    swap = lambda **use: err({key: (done if use.get(key) else flat)[key] for key in FIT})
    pose_only, shape_only = swap(body_pose=True, root=True), swap(betas=True)
    one = lambda e: e.mean((0, 2))  # one fit per image
    print(f"\none fit, PA-MPJPE over the 22 joints: {one(before).mean():.2f} -> {one(after).mean():.2f}; change "
          f"{interval(one(after) - one(before))}")
    print(f"  pose (and root) polished, shape as stored: {interval(one(pose_only) - one(before))}")
    print(f"  shape polished, pose as stored:            {interval(one(shape_only) - one(before))}")
    print("\nper joint group, mean PA error per joint (mm): stored -> polished, change [95%]")
    for label, js in GROUPS.items():
        b, a = before[..., js].mean((0, 2)), after[..., js].mean((0, 2))
        print(f"  {label:28s} {b.mean():6.1f} -> {a.mean():6.1f}  {interval(a - b)}")
    turn = lambda f: roma.rotmat_to_rotvec(
        roma.rotvec_to_rotmat(flat[f].reshape(K * n, -1, 3)).transpose(-1, -2)
        @ roma.rotvec_to_rotmat(done[f].reshape(K * n, -1, 3))).norm(dim=-1).numpy() * 180 / np.pi
    turns, root_turn = turn("body_pose"), turn("root")[:, 0]
    print("\nper joint: PA error stored -> polished (mm), and the mean turn of its local rotation by the polish (deg)")
    for j in np.argsort(after.mean((0, 1)) - before.mean((0, 1))):
        local = f"{turns[:, j - 1].mean():5.1f}" if j else f"{root_turn.mean():5.1f} (root)"
        print(f"  {NAMES[j]:11s} {before[..., j].mean():6.1f} -> {after[..., j].mean():6.1f}  "
              f"{after[..., j].mean() - before[..., j].mean():+6.1f}   turn {local}")
    conf = data.keypoints[..., 2].numpy()
    print("\nlimb joints by the detector's confidence of their keypoint (per image and joint, particles averaged)")
    for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 1.01)):
        b, a, count = [], [], 0
        for j, op in OPENPOSE.items():
            pick = (conf[:, op] >= lo) & (conf[:, op] < hi)
            b.append(before[:, pick, j].mean(0))
            a.append(after[:, pick, j].mean(0))
            count += int(pick.sum())
        b, a = np.concatenate(b), np.concatenate(a)
        print(f"  confidence [{lo:.1f}, {min(hi, 1):.1f}): {count:5d} joint-images, {b.mean():6.1f} -> {a.mean():6.1f}, "
              f"change {interval(a - b)}")
    gain = one(after) - one(before)
    q = np.quantile(one(before), 0.75)
    print(f"\nby the anneal's own error: worst quarter (one fit > {q:.0f} mm) {interval(gain[one(before) > q])}; "
          f"the rest {interval(gain[one(before) <= q])}")
    first = lambda f: {key: v.reshape(K, n, *v.shape[1:])[0] for key, v in f.items()}
    s0 = exact_score(model, kbody, data.keypoints, first(flat), cam, 0.1)
    s1 = exact_score(model, kbody, data.keypoints, first(done), cam, 0.1)
    from scipy.stats import spearmanr
    d0 = after[0].mean(-1) - before[0].mean(-1)
    print(f"particle 0: log p {-s0['nlp'].mean():.1f} -> {-s1['nlp'].mean():.1f}, data term {s0['data'].mean():.2f} -> "
          f"{s1['data'].mean():.2f}, shape {s0['shape'].mean():.2f} -> {s1['shape'].mean():.2f} (nats); Spearman of its "
          f"gain with the rise of log p {spearmanr(d0, s0['nlp'] - s1['nlp'])[0]:+.2f}, with the anneal's log p "
          f"{spearmanr(d0, -s0['nlp'])[0]:+.2f}, with the rise of the data term {spearmanr(d0, s1['data'] - s0['data'])[0]:+.2f}")


def gate(args):
    """The polish of each particle kept only where it lowers that particle's exact S, else the anneal's fit (see the
    docstring); the stored, polished and gated fits side by side, paired over the images."""
    name = f"valid_{args.images}" if args.what == "valid" else "ehf"
    out = HMR / "polish" / f"{name}_gate_{args.level}_{args.steps}{tag(args)}.pt"
    if out.exists() and not args.limit:
        raise SystemExit(f"exists: {out}")
    body = SMPLX(device="cpu")
    kbody = KeypointBody(body)
    model = load_model(Path(KX123).expanduser(), device="cpu", weights="weights_ema")
    data, gt, rotation, bend, sigma_y, runs, scores = load(args, body)
    n = len(data.names)
    cam = camera(body, data, bend)
    rep = {key: v.repeat(K, *[1] * (v.dim() - 1)) for key, v in cam.items()}
    keypoints = data.keypoints.repeat(K, 1, 1)
    print(f"{name}: {n} images x {K} particles x {len(runs)} run(s), sigma_y {sigma_y:.4f}; polish level {args.level}, "
          f"{args.steps} iterations, kept where the exact S falls", flush=True)
    last = {key: v[K - 1, :16] for key, v in runs[0].items()}
    check = exact_score(model, kbody, data.keypoints[:16], last, {k: v[:16] for k, v in cam.items()}, sigma_y)["S"]
    print(f"  particle {K - 1} as stored, first 16 images: S recomputed minus stored, largest "
          f"{np.abs(check - scores[0][K - 1, :16]).max():.4f} nats", flush=True)
    if args.rescore:  # the stored fits' S with the polish's model (kx123)
        for r, fits in enumerate(runs):
            again = np.stack([exact_score(model, kbody, data.keypoints, {key: v[i] for key, v in fits.items()}, cam,
                                          sigma_y)["S"] for i in range(K)])
            print(f"  run {r}: S of the stored fits rescored with kx123 minus stored {np.mean(again - scores[r]):+.2f} "
                  "nats", flush=True)
            scores[r] = again
    fits_of = lambda f: {key: v.reshape(K, n, *v.shape[1:]) for key, v in f.items()}
    result = dict(images=data.names, level=args.level, steps=args.steps, rescored=bool(args.rescore), runs=[])
    for r, fits in enumerate(runs):
        tic = time.time()
        flat = {key: v.reshape(K * n, *v.shape[2:]) for key, v in fits.items()}
        done = polish(model, kbody, keypoints, flat, rep, sigma_y, args.level, args.steps)[args.steps]
        after = np.stack([exact_score(model, kbody, data.keypoints, {key: v[i * n:(i + 1) * n] for key, v in done.items()},
                                      cam, sigma_y)["S"] for i in range(K)])
        keep = after < scores[r]
        mask = torch.from_numpy(keep.reshape(-1))
        gated = {key: torch.where(mask.view(-1, *[1] * (v.dim() - 1)), v, flat[key]) for key, v in done.items()}
        per = {label: metrics(body, data, fits_of(f), gt, rotation, args.what == "ehf")
               for label, f in (("stored", flat), ("polished", done), ("gated", gated))}
        per.update(keep=keep, S_stored=scores[r], S_polished=after)
        result["runs"].append(per)
        print(f"  run {r}: {(time.time() - tic) / 60:.1f} min; polish kept for {keep.mean():.1%} of the particles",
              flush=True)
    tensors = lambda d: {k: tensors(v) if isinstance(v, dict) else torch.from_numpy(np.asarray(v)) for k, v in d.items()}
    if not args.limit:
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(result, runs=[tensors(per) for per in result["runs"]]), out)
        print("written", out)
    runs = result["runs"]
    mean = lambda label, key: np.mean([np.asarray(r[label][key]) for r in runs], 0)
    print(f"\n{'':9s} {'one fit':>8s} {'Karcher':>8s} {'MPJPE':>8s} {'|pitch|':>8s}   (PA-MPJPE, MPJPE mm; pitch "
          "error deg; mean over images" + (", seeds)" if len(runs) > 1 else ")"))
    for label in ("stored", "polished", "gated"):
        print(f"{label:9s} {mean(label, 'one').mean():8.2f} {mean(label, 'karcher').mean():8.2f} "
              f"{mean(label, 'mpjpe').mean():8.2f} {np.abs(mean(label, 'pitch')).mean():8.2f}")
    for a, b in (("gated", "stored"), ("gated", "polished"), ("polished", "stored")):
        print(f"\n{a} minus {b}, paired over the images:")
        for key in ("one", "karcher", "mpjpe"):
            print(f"  {key:8s} {interval(mean(a, key) - mean(b, key))}")
        print(f"  |pitch|  {interval(np.abs(mean(a, 'pitch')) - np.abs(mean(b, 'pitch')))}")
    s_gated = np.mean([np.where(r["keep"], r["S_polished"], r["S_stored"]).mean(0) for r in runs], 0)
    s_polished = np.mean([np.asarray(r["S_polished"]).mean(0) for r in runs], 0)
    s_stored = np.mean([np.asarray(r["S_stored"]).mean(0) for r in runs], 0)
    print(f"\nexact S (particles averaged): polished minus stored {interval(s_polished - s_stored)}, gated minus stored "
          f"{interval(s_gated - s_stored)} nats")
    if args.what == "valid":
        rng = np.random.default_rng(0)
        upper = lambda v: np.percentile(v[rng.integers(0, len(v), (10000, len(v)))].mean(1), 97.5)
        passes = all(upper(mean("gated", key) - mean("stored", key)) < 0 for key in ("one", "karcher"))
        print(f"rule: gated one fit and Karcher both below the stored fits (95% intervals) -> "
              f"{'passes' if passes else 'fails'}")


def ranks(args):
    """Does S tell the particles apart, before and after the polish? Per image, the Spearman correlation over the K
    particles of their exact S with their PA-MPJPE, and the PA-MPJPE of the particle of lowest S minus the particles'
    mean (diagnostic, chooses nothing; the exact S from the gate's file of the same images and level)."""
    from scipy.stats import spearmanr
    name = f"valid_{args.images}" if args.what == "valid" else "ehf"
    g = torch.load(HMR / "polish" / f"{name}_gate_{args.level}_{args.steps}{tag(args)}.pt", map_location="cpu",
                   weights_only=True)
    body = SMPLX(device="cpu")
    kbody = KeypointBody(body)
    model = load_model(Path(KX123).expanduser(), device="cpu", weights="weights_ema")
    data, gt, rotation, bend, sigma_y, runs, scores = load(args, body)
    n = len(data.names)
    assert list(g["images"]) == data.names
    cam = camera(body, data, bend)
    rep = {key: v.repeat(K, *[1] * (v.dim() - 1)) for key, v in cam.items()}
    rows = take(data, [i for _ in range(K) for i in range(n)])
    pa = lambda f: score(body, f, rows, rotation=rotation)["pa_mpjpe"].double().reshape(K, n).numpy()
    out = {"stored": [], "polished": []}
    for r, fits in enumerate(runs):
        flat = {key: v.reshape(K * n, *v.shape[2:]) for key, v in fits.items()}
        done = polish(model, kbody, data.keypoints.repeat(K, 1, 1), flat, rep, sigma_y, args.level, args.steps)[args.steps]
        for label, f in (("stored", flat), ("polished", done)):
            e, s = pa(f), g["runs"][r][f"S_{label}"].numpy()
            assert np.abs(e.mean(0) - g["runs"][r][label]["one"].numpy()).max() < 1e-3  # the same fits as the gate's
            rho = np.array([spearmanr(s[:, i], e[:, i])[0] for i in range(n)])
            out[label].append((rho, e[s.argmin(0), np.arange(n)] - e.mean(0), e.min(0) - e.mean(0)))
    print(f"{name}: {n} images x {K} particles x {len(runs)} run(s); polish level {args.level}, {args.steps} iterations")
    for label, o in out.items():
        rho, pick, best = (np.mean([x[i] for x in o], 0) for i in range(3))
        print(f"  {label:8s} within-image Spearman of S with PA-MPJPE: mean {np.nanmean(rho):+.2f}, positive in "
              f"{(rho > 0).mean():.0%} of the images; lowest-S particle minus the mean {interval(pick)} mm "
              f"(best particle minus the mean {best.mean():+.2f})")


def baselines(args):
    """The stored, polished and gated fits of the 264 against fact_RDW D-Flow and PoseD-Flow on the same images (their
    stored 3DPW rows, starts at seeds 0-2): one fit against one start, the Karcher mean of 8 against that of the 3
    starts (from the gate's file; diagnostic)."""
    from hp.hmr.results import load_row
    if args.what == "ehf":
        return baselines_ehf(args)
    assert args.what == "valid" and args.images == "other"
    g = torch.load(HMR / "polish" / f"valid_other_gate_{args.level}_{args.steps}{tag(args)}.pt", map_location="cpu",
                   weights_only=True)
    full, body = load_valid(VALID), SMPLX(device="cpu")
    choice = set(range(0, len(full.names), 5))
    images = [i for i in range(len(full.names)) if i not in choice]
    data = take(full, images)
    assert list(g["images"]) == data.names
    ours = {label: {key: g["runs"][0][label][key].numpy() for key in ("one", "karcher")}
            for label in ("stored", "polished", "gated")}
    print(f"3DPW validation, the other {len(images)} images, PA-MPJPE mm; ours: seed 0, 8 particles")
    for label, names in (("fact_RDW D-Flow", ["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"]),
                         ("PoseD-Flow", ["v3_posedflow", "v3_posedflow_s12"])):
        row = load_row(STORED / "valid3dpw", names)
        fits = {key: torch.as_tensor(row.fits[key])[:, images].float() for key in FIT}
        one = np.mean([score(body, {key: v[i] for key, v in fits.items()}, data)["pa_mpjpe"].double().numpy()
                       for i in range(len(fits["root"]))], 0)
        three = score(body, mean_fit(fits), data)["pa_mpjpe"].double().numpy()
        print(f"{label} ({len(fits['root'])} starts): one start {one.mean():.2f}, Karcher of the starts {three.mean():.2f}")
        for name, o in ours.items():
            print(f"  {name:8s} one fit {o['one'].mean():6.2f}, minus one start {interval(o['one'] - one)}; Karcher "
                  f"{o['karcher'].mean():6.2f}, minus theirs {interval(o['karcher'] - three)}")


def baselines_ehf(args):
    """EHF: the stored, polished and gated fits of a gate's file against the stored rows of anneal_ehf.py (PoseD-Flow,
    fact_RDW D-Flow and SDS: one fit against one start, the Karcher mean of 8 against that of their 3 starts) and
    against the other anneal rows polished here (their stored and gated fits), paired over the images."""
    from anneal_ehf import REFERENCES
    from hp.hmr.results import load_row
    body = SMPLX(device="cpu")
    data = load_ehf(KEYPOINTS, IMAGES)
    files = {Path(f).stem: f for f in sorted((HMR / "polish").glob(f"ehf_gate_{args.level}_{args.steps}*.pt"))}
    mine = f"ehf_gate_{args.level}_{args.steps}{tag(args)}"
    rows = {}
    for stem, f in files.items():
        g = torch.load(f, map_location="cpu", weights_only=True)
        assert list(g["images"]) == data.names
        label = stem.replace(f"ehf_gate_{args.level}_{args.steps}", "") or "_kx123_330_14"
        for kind in ("stored", "polished", "gated"):
            rows[f"{label[1:]} {kind}"] = {key: np.mean([r[kind][key].numpy() for r in g["runs"]], 0)
                                            for key in ("one", "karcher", "mpjpe")}
    own = (tag(args) or "_kx123_330_14")[1:]
    print(f"EHF, 100 images, seeds 0-2; PA-MPJPE mm (MPJPE in the last column); the row of this run: {own}")
    for name, r in rows.items():
        print(f"  {name:24s} one fit {r['one'].mean():6.2f}  Karcher {r['karcher'].mean():6.2f}  MPJPE {r['mpjpe'].mean():6.2f}")
    for label, name in REFERENCES.items():
        row = load_row(STORED, [name])
        assert row.images == data.names
        one = np.asarray(row.metrics["pa_mpjpe"], dtype=float).mean(0)
        mp = np.asarray(row.metrics["mpjpe"], dtype=float).mean(0)
        three = score(body, mean_fit({key: row.fits[key] for key in FIT}), data)["pa_mpjpe"].double().numpy()
        rows[label] = dict(one=one, karcher=three, mpjpe=mp)
        print(f"  {label:24s} one start {one.mean():6.2f}  Karcher of 3 {three.mean():6.2f}  MPJPE {mp.mean():6.2f}")
    print(f"\n{own} gated minus (paired over the images):")
    for name, r in rows.items():
        if name == f"{own} gated":
            continue
        print(f"  {name:24s} one fit {interval(rows[own + ' gated']['one'] - r['one'])}; Karcher "
              f"{interval(rows[own + ' gated']['karcher'] - r['karcher'])}; MPJPE "
              f"{interval(rows[own + ' gated']['mpjpe'] - r['mpjpe'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("valid", "ehf", "parts"))
    parser.add_argument("--images", choices=("choice", "other"), default="choice")
    parser.add_argument("--steps", type=int, help="the checkpoint to compare (default: the lowest one fit)")
    parser.add_argument("--score-at", type=int, default=4, help="also the exact S at this checkpoint")
    parser.add_argument("--report", action="store_true", help="only print the stored result")
    parser.add_argument("--level", type=float, help="sqrt(s) of the prior's score and Jacobian (default: eps)")
    parser.add_argument("--limit", type=int, help="the first n images (smoke tests; writes nothing)")
    parser.add_argument("--gate", action="store_true", help="keep the polish only where the exact S falls")
    parser.add_argument("--ranks", action="store_true", help="does S rank the particles (needs the gate's file)")
    parser.add_argument("--baselines", action="store_true", help="against D-Flow on the 264 (needs the gate's file)")
    parser.add_argument("--fits", help="stored fits from anneal_ehf.py run: valid, a file of the 330 (default ORACLE); "
                        "ehf, a pattern with {} for the seed (default EHF_RUN)")
    parser.add_argument("--rescore", action="store_true", help="gate: the stored S recomputed with kx123")
    parser.add_argument("--out", default="~/data/experiments/hmr", help="the folder of polish/ (written)")
    parser.add_argument("--stored", default="~/data/experiments/hmr",
                        help="the folder of the stored fits and rows read (select/, anneal_ehf/, valid3dpw/)")
    args = parser.parse_args()
    global HMR, STORED
    HMR, STORED = Path(args.out).expanduser(), Path(args.stored).expanduser()
    if args.what == "parts":
        return parts(args)
    if args.baselines:
        return baselines(args)
    if args.ranks:
        return ranks(args)
    if args.gate:
        return gate(args)
    if args.report:
        return report(torch.load(output(args), map_location="cpu", weights_only=True), args)
    run(args)


if __name__ == "__main__":
    main()
