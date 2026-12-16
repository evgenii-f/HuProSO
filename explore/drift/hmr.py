"""Drift diagnostic of human mesh recovery: SDS, D-Flow or the annealed posterior with fact_RDW, the body pose
recorded against the truth, on the synthetic validation set (scripts/make_hmr_valid.py: 200 held-out AMASS poses of
PoseD-Flow's validation split seen by an EHF-like camera) or on 3DPW (66 images, explore/hmr/gt_3dpw.py). Validation
only.

    PYTHONPATH=src python explore/drift/hmr.py run --procedure sds --start usual --device cuda:0 \\
        --out ~/data/experiments/drift/hmr_sds_usual.pt                  # one run, see --help
    PYTHONPATH=src python explore/drift/common.py ~/data/experiments/drift        # tables
    PYTHONPATH=src python explore/drift/hmr.py prior3dpw                 # the prior at the 3DPW truth (Mac, minutes)

run: one procedure from the usual start (the mean pose) or from the truth (the true pose and root; the camera stage as
usual): sds (synthetic: the setting of the row valid_rsgm_rdw_s10, which it reproduces; 3DPW: the row
v3_rsgm_rdw_s10_cam01), dflow (the authors' setting, lr 0.1, 400 steps; from the truth: the truth's latent by the
inverted ODE) or anneal (the Tweedie setting, K particles; from the truth at sqrt(s) = --start-at). No flip test (the
stored rows flipped none of these images). metrics: the means of hp.hmr.ehf.score (mm).

prior3dpw: (a) log p of the 3DPW ground truth, of 2000 poses of PoseD-Flow's validation split (HumanEva, HDM05, SFU,
MoSh: held out from the model's training) and of the stored fits of the 66 images (SDS seed 0, D-Flow seed 0, the
annealed particle chosen by S); (b) one-step Tweedie denoising of the truth plus IGSO(3) noise, per band of sqrt(s),
3DPW against AMASS; (c) at the fits, the cosine between the expected denoising step (the direction SDS follows, 16
draws) and the direction to the truth, per band: does the prior pull the fits toward the truth, and at which noise.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import roma
import torch

from common import BANDS, GROUPS, MODEL, angle, by_group, header, load, own, row, save, target
from evaluate_hmr import MEAN_PARAMS, make_prior
from hp.hmr.anneal import AnnealFitter, AnnealSettings, anneal
from hp.hmr.body import SMPLX
from hp.hmr.ehf import EHF, initial, load_valid, score
from hp.hmr.fit import DFlowFitter, DFlowSettings, Fitter, FitSettings, angle_prior
from hp.models.inpainting import _igso3_noise
from hp.models.posedflow import KEEP
from hp.models.rsgm import exp_frame
from hp.models.score_completion import rsgm_denoise

DATA = {"synthetic": ("~/data/hmr_valid/synthetic_200.pt", None, 1),  # (set, ground truth, every n-th image)
        "3dpw": ("~/data/hmr_valid/3dpw_valid_330.pt", "~/data/hmr_valid/3dpw_valid_330_gt.pt", 5)}
STORED = Path("~/data/experiments/hmr/valid3dpw").expanduser()


def log_prob(model, x, chunk=200) -> np.ndarray:
    return torch.cat([model.log_prob(x[i:i + chunk].float()) for i in range(0, len(x), chunk)]).double().numpy()


def stored_fits(images) -> dict:
    """Rotations [66, 19, 3, 3] of the fits of the 66 3DPW images: SDS and D-Flow seed 0, the anneal's chosen
    particle."""
    from hp.hmr.results import load_row
    fits = {}
    for label, names in (("SDS, seed 0", ["v3_rsgm_rdw_s10_cam01"]), ("D-Flow, seed 0", ["v3_rsgm_rdw_s10_dflow"])):
        r = load_row(STORED, names)
        fits[label] = own(r.fits["body_pose"][r.seed_index(0), images])
    out = torch.load(STORED / "anneal_sub66_k8_tweedie.pt", map_location="cpu", weights_only=True)
    k, n = out["particles"], len(images)
    pick = torch.as_tensor(np.asarray(out["score"]).argmin(0))
    fits["anneal, chosen by S"] = own(out["fitted"]["body_pose"].reshape(k, n, 63)[pick, torch.arange(n)])
    return fits


def prior_3dpw(args):
    from hp.evaluation.data import load_reference
    torch.manual_seed(0)
    model = load()
    gt = torch.load(Path(DATA["3dpw"][1]).expanduser(), map_location="cpu", weights_only=True)
    truth = own(gt["body_pose"])
    images = list(range(0, len(truth), DATA["3dpw"][2]))
    amass = load_reference("valid", amass_split="original")  # HumanEva, HDM05, SFU, MoSh: PoseD-Flow's validation
    amass = amass[torch.randperm(len(amass), generator=torch.Generator().manual_seed(0))[:args.amass]].double()
    fits = stored_fits(images)

    print("(a) log p (nats) under fact_RDW, median [quartiles]")
    lp = {"3DPW ground truth, 330 images": log_prob(model, truth),
          f"AMASS (held-out valid), {len(amass)} poses": log_prob(model, amass)}
    lp["3DPW ground truth, the 66 images"] = lp["3DPW ground truth, 330 images"][images]
    for label, x in fits.items():
        lp[f"{label}, the 66 images"] = log_prob(model, x)
    for label, v in lp.items():
        q = np.percentile(v, [25, 50, 75])
        print(f"  {label:42s} {q[1]:7.1f} [{q[0]:6.1f}, {q[2]:6.1f}]")
    for label in fits:
        above = lp[f"{label}, the 66 images"] > lp["3DPW ground truth, the 66 images"]
        print(f"  {label}: log p above the truth's on {100 * above.mean():.0f}% of the 66 images")

    print(f"\n(b) one-step Tweedie denoising of the truth plus noise: error (deg) of x0_hat, {args.draws} draws")
    for label, x0 in (("3DPW ground truth", truth), ("AMASS valid", amass)):
        print(header(label))
        for r in BANDS:
            t = model.t_of_s(torch.tensor([r ** 2], dtype=torch.float64))
            before, after = [], []
            with torch.no_grad():
                for _ in range(args.draws):
                    xt = exp_frame(x0, _igso3_noise(model, r ** 2, x0.shape[:2]).double())
                    x0_hat = rsgm_denoise(model, xt.float(), t.float().expand(len(x0))).double()
                    before.append(angle(xt, x0)), after.append(angle(x0_hat, x0))
            print(row(f"  sqrt(s) {r:4.2f} (noise {torch.stack(before).mean():5.1f})", by_group(torch.stack(after))))

    print(f"\n(c) at the fits: cosine of the expected denoising step ({args.draws * 4} draws) with the direction to "
          "the truth, mean over the 66 images (positive: the prior pulls toward the truth)")
    target_poses = truth[images]
    for label, x in fits.items():
        to_truth = roma.rotmat_to_rotvec(x.transpose(-1, -2) @ target_poses)  # [66, 19, 3]
        print(header(label))
        print(row("  angle to the truth (deg)", by_group(to_truth.norm(dim=-1) * 180 / np.pi)))
        for r in BANDS:
            t = model.t_of_s(torch.tensor([r ** 2], dtype=torch.float64)).float().expand(len(x))
            step = torch.zeros_like(to_truth)
            with torch.no_grad():
                for _ in range(args.draws * 4):
                    xt = exp_frame(x, _igso3_noise(model, r ** 2, x.shape[:2]).double())
                    step += roma.rotmat_to_rotvec(x.transpose(-1, -2) @ rsgm_denoise(model, xt.float(), t).double())
            cos = []
            for idx in list(GROUPS.values()) + [list(range(19))]:
                a, b = step[:, idx].flatten(1), to_truth[:, idx].flatten(1)
                cos.append(float(((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)).mean()))
            print(row(f"  sqrt(s) {r:4.2f}", cos))


class RecordingSDS(Fitter):
    """Fitter's body stage (SDS) with the body pose kept every `every` steps."""

    def __init__(self, body, prior, settings, every):
        super().__init__(body, prior, settings)
        self.every, self.record = every, []

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        s = self.settings
        root = root.detach().clone().requires_grad_(True)
        body_pose = body_pose.detach().clone().requires_grad_(True)
        betas = betas.detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([body_pose, betas, root], lr=s.lr, betas=(0.9, 0.999))
        stages = len(s.pose_weights)
        total = stages * s.body_iters
        model = self.prior.model
        for stage in range(stages):
            pose_w, shape_w, angle_w = s.pose_weights[stage], s.shape_weights[stage], s.angle_weights[stage]
            for i in range(s.body_iters):
                step = stage * s.body_iters + i
                if step % self.every == 0:
                    t = self.prior.schedule(step, total)[0]
                    self.record.append((step, float(model.s(t)[0]) ** 0.5, body_pose.detach().cpu().clone()))
                _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
                data = self.reprojection(joints, transl, k2d, conf, focal, center)
                prior = self.prior.energy(body_pose, step, total)
                loss = (data + pose_w ** 2 * prior + angle_w ** 2 * angle_prior(body_pose)
                        + shape_w ** 2 * betas.pow(2).sum(-1)).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.record.append((total, float("nan"), body_pose.detach().cpu().clone()))
        with torch.no_grad():
            _, _, joints = self.body(root, body_pose, betas, torch.zeros_like(transl))
            reprojection = self.reprojection(joints, transl, k2d, conf, focal, center)
        return {"root": root.detach(), "body_pose": body_pose.detach(), "betas": betas.detach(),
                "transl": transl.detach(), "reprojection": reprojection}


class RecordingDFlow(DFlowFitter):
    """DFlowFitter with the body pose (the end of the ODE) kept every `every` steps; the loop is DFlowFitter's."""

    def __init__(self, body, prior, settings, dflow, seed, every):
        super().__init__(body, prior, settings, dflow, seed)
        self.every, self.record = every, []
        generate = prior.generate

        def recording(x):
            x1, running = generate(x)
            if self.calls % self.every == 0:
                self.record.append((self.calls, float("nan"), roma.rotmat_to_rotvec(x1.detach().double()).cpu()))
            self.calls += 1
            return x1, running

        self.calls = 0
        prior.generate = recording


class RecordingAnneal(AnnealFitter):
    """AnnealFitter with the anneal's trace (x0_tilde of every step)."""

    def __init__(self, body, settings, model, anneal_settings):
        super().__init__(body, settings, model, anneal_settings)
        self.trace = []

    def _body_stage(self, k2d, conf, root, body_pose, betas, transl, focal, center) -> dict:
        keypoints = torch.cat([k2d, conf[..., None]], -1)
        out = anneal(self.model, self.keypoint_body, keypoints, root, body_pose, betas, transl, focal, center,
                     self.anneal_settings, trace=self.trace)
        with torch.no_grad():
            _, _, joints = self.body(out["root"], out["body_pose"], out["betas"], torch.zeros_like(out["transl"]))
            out["reprojection"] = self.reprojection(joints, out["transl"], k2d, conf, focal, center)
        return out


def run(args):
    out = target(args.out)
    path, gt_path, every = DATA[args.data]
    full = load_valid(path)
    gt = torch.load(Path(gt_path or path).expanduser(), map_location="cpu", weights_only=True)
    keep = list(range(0, len(full), every))[:args.limit]
    k = args.particles if args.procedure == "anneal" else 1
    rep = [i for _ in range(k) for i in keep]  # particle-major: row p * n + i
    pick = lambda x: None if x is None else x[rep]  # noqa: E731
    data = EHF([full.names[i] for i in rep], full.keypoints[rep], full.height[rep], full.width[rep],
               vertices=pick(full.vertices), joints=pick(full.joints), boxes=pick(full.boxes))
    body = SMPLX(device=args.device)
    start = initial(data, body, "theirs", MEAN_PARAMS, None)
    if args.start == "truth":
        start["body_pose"] = gt["body_pose"][rep].to(start["body_pose"])
        start["root"] = gt["root"][rep].to(start["root"])
    torch.manual_seed(args.seed)
    camera_lr = 0.1 if args.data == "3dpw" else None  # the rows' (3DPW: cam01; synthetic: valid_rsgm_rdw_s10)
    if args.procedure == "sds":
        prior = make_prior("rsgm", MODEL, args.device)[0]
        fitter = RecordingSDS(body, prior, FitSettings(lr=1e-2, camera_lr=camera_lr, flip="none"), args.record)
        settings = {"lr": 1e-2, "camera_lr": camera_lr}
    elif args.procedure == "dflow":
        if args.start == "truth":  # the latent of the truth: the ODE inverted, start mix 1 (as rsgm-posterior)
            guess, prior = 1.0, make_prior("rsgm-posterior", MODEL, args.device)[0]
        else:
            guess = 0.75 if args.guess is None else args.guess
            prior = make_prior("rsgm-dflow", MODEL, args.device, guess_weight=guess)[0]
        fitter = RecordingDFlow(body, prior, FitSettings(lr=0.1, camera_lr=0.1, flip="none"),
                                DFlowSettings(iters=args.iters or 400), args.seed, args.record)
        settings = {"lr": 0.1, "camera_lr": 0.1, "guess_weight": guess, "invert": prior.invert, "running_weight": 50.0}
    else:
        start_at = args.start_at if args.start == "truth" else None
        model = load(args.device)
        anneal_settings = AnnealSettings(start_at=start_at, steps=args.iters or AnnealSettings.steps)
        fitter = RecordingAnneal(body, FitSettings(camera_lr=0.1, flip="none"), model, anneal_settings)
        settings = {"start_at": start_at, "data_step": anneal_settings.data_step, "particles": k}
    print(args.data, args.procedure, args.start, settings, f"{len(keep)} images", flush=True)
    tic = time.time()
    fitted = fitter.fit(data.keypoints.to(args.device), *(start[key] for key in ("root", "body_pose", "betas", "transl",
                                                                                 "focal", "center")))
    minutes = (time.time() - tic) / 60
    metrics = score(body, fitted, data, **({"rotation": [0.0, 0.0, 0.0]} if args.data == "synthetic" else {}))
    if args.procedure == "anneal":
        steps = list(range(len(fitter.trace)))
        sqrt_s = [e["sqrt_s"] for e in fitter.trace]
        poses = torch.stack([roma.rotmat_to_rotvec(e["pose"].double()).float() for e in fitter.trace])
    else:
        steps, sqrt_s, poses = zip(*fitter.record)
        poses = torch.stack([p.reshape(len(p), -1, 3)[:, KEEP].float() if p.shape[-1] == 63 or p.dim() == 2
                             else p.float() for p in poses])
    numbers = {key: float(v.float().mean()) for key, v in metrics.items()}
    print(f"{minutes:.1f} min; " + ", ".join(f"{key} {v:.2f}" for key, v in numbers.items()), flush=True)
    save(out, test=f"mesh recovery ({args.data})", procedure=args.procedure, start=args.start, settings=settings,
         minutes=minutes, metrics=numbers, steps=list(steps), sqrt_s=sqrt_s, poses=poses,  # [T, k * n, 19, 3]
         final=own(fitted["body_pose"].cpu()), truth=own(gt["body_pose"][rep]), mask=torch.ones(19, dtype=torch.bool),
         hypotheses=k, images=keep, seed=args.seed, fitted={key: v.detach().cpu() for key, v in fitted.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prior3dpw")
    p.add_argument("--amass", type=int, default=2000)
    p.add_argument("--draws", type=int, default=4)
    r = sub.add_parser("run")
    r.add_argument("--procedure", choices=["sds", "dflow", "anneal"], required=True)
    r.add_argument("--start", choices=["usual", "truth"], required=True)
    r.add_argument("--data", choices=list(DATA), default="synthetic")
    r.add_argument("--start-at", type=float, default=0.1, help="anneal from the truth: sqrt(s) of the start")
    r.add_argument("--guess", type=float, help="dflow from the usual start: start mix (default 0.75, the authors')")
    r.add_argument("--particles", type=int, default=8)
    r.add_argument("--iters", type=int, help="steps (smoke tests only)")
    r.add_argument("--record", type=int, default=10, help="sds, dflow: keep the pose every n steps")
    r.add_argument("--limit", type=int, help="the first n images (smoke tests only)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--device", default="cpu")
    r.add_argument("--out", required=True)
    args = parser.parse_args()
    {"prior3dpw": prior_3dpw, "run": run}[args.command](args)


if __name__ == "__main__":
    main()
