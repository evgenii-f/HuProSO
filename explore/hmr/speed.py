"""Speed of the HMR procedures on one GPU: the anneal with our prior (fact_RDW s10; SMC 32 -> K, T = 0.5, as
in the EHF test) for K = 8 and K = 1, against DPoser-X (their SDS), PoseD-Flow (their D-Flow), and our prior in both
of those procedures. Each row runs its procedure as in the EHF tests (explore/hmr/anneal_ehf.py,
scripts/evaluate_hmr.py), seed 0, after a short warm-up of the same code, on the first 100 images of the 3DPW
validation set (the cost of a procedure does not depend on the images; the test set is not touched):

  - batch: the 100 images batched as in the tests (the anneal 25 images at a time, i.e. 800 exploring rows; the
    others all at once): wall time, seconds per image, peak GPU memory, and PA-MPJPE as a check that the run is the
    real one;
  - single: the first --single images one at a time (batch 1): seconds per image.

The clock is read after torch.cuda.synchronize(). Nothing is chosen here; it measures cost only.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python explore/hmr/speed.py --device cuda:0 --out ~/data/experiments/hmr/speed/ws1_gpu0.json
The anneal again after its code was made faster (explore/hmr/anneal_equivalence.py), as in the tests (800 rows) and
with all 100 images in one batch (3200), run by explore/hmr/anneal_equivalence.sh:
    python explore/hmr/speed.py --rows anneal_k8 anneal_k1 --anneal-rows 3200 --device cuda:0 --out ~/data/experiments/hmr/speed/ws1_gpu0_fast_3200.json
    PYTHONPATH=src python explore/hmr/speed.py --device cpu --limit 2 --single 1 --quick --out /tmp/speed_smoke.json  # smoke
"""
import argparse
import dataclasses
import json
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "explore" / "hmr")]

from anneal_ehf import CHOSEN, MODEL, mean_fit, take  # noqa: E402
from anneal_fit import VALID  # noqa: E402
from evaluate_hmr import BEND_POSE, MEAN_PARAMS, make_prior  # noqa: E402
from hp.hmr.anneal import AnnealFitter, AnnealSettings  # noqa: E402
from hp.hmr.body import SMPLX  # noqa: E402
from hp.hmr.ehf import initial, load_valid, score  # noqa: E402
from hp.hmr.fit import DFlowFitter, DFlowSettings, Fitter, FitSettings  # noqa: E402
from hp.models.io import load_model  # noqa: E402

DPOSER_X = "~/data/pretrained/dposer/dposer_x_body"
ANNEAL_ROWS = 800  # exploring rows per batch, as in the EHF test (anneal_ehf.py --rows)
KEYS = ("root", "body_pose", "betas", "transl", "focal", "center")
ROWS = ("anneal_k8", "anneal_k1", "posedflow", "dposer_x", "fact_rdw_dflow", "fact_rdw_sds")


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


class Row:
    """One procedure: fit(data) -> (fitted rows, particles per image)."""

    def __init__(self, name, body, device, quick, anneal_rows=ANNEAL_ROWS):
        self.name, self.body, self.device, self.quick = name, body, device, quick
        self.anneal_rows = anneal_rows
        if name.startswith("anneal"):
            particles = 8 if name == "anneal_k8" else 1
            options = {**CHOSEN["smc_t050"][1], "particles": particles}
            self.k = particles
            self.settings = AnnealSettings(**options)
            self.model = load_model(Path(MODEL).expanduser(), device=device, weights="weights_ema")
        else:
            self.k = 1
            kind, folder = {"posedflow": ("posedflow", None), "dposer_x": ("dposer", DPOSER_X),
                            "fact_rdw_dflow": ("rsgm-dflow", MODEL), "fact_rdw_sds": ("rsgm", MODEL)}[name]
            self.prior, _ = make_prior(kind, folder, device)
            self.dflow = kind in ("posedflow", "rsgm-dflow")

    def fitter(self, warm: bool):
        """The fitter of the row; warm: the same code with a few iterations (warm-up, or --quick)."""
        few = warm or self.quick
        if self.name.startswith("anneal"):
            settings = dataclasses.replace(self.settings, steps=4) if few else self.settings
            return AnnealFitter(self.body, FitSettings(camera_lr=0.1, camera_iters=2 if few else 100), self.model,
                                settings)
        fit = FitSettings(lr=0.1 if self.dflow else 1e-2, camera_iters=2 if few else 100, body_iters=2 if few else 100)
        if self.dflow:
            return DFlowFitter(self.body, self.prior, fit, DFlowSettings(iters=2 if few else 400), 0)
        return Fitter(self.body, self.prior, fit)

    def fit(self, data, warm=False):
        """Fitted rows of data (particle-major for the anneal), batched as in the tests."""
        fitter = self.fitter(warm)
        size = max(1, self.anneal_rows // self.settings.explore_particles) if self.name.startswith("anneal") else len(data)
        parts = []
        for lo in range(0, len(data), size):
            images = list(range(lo, min(lo + size, len(data))))
            rows = take(data, images * self.k)
            start = initial(rows, self.body, "theirs", MEAN_PARAMS, None if rows.boxes is not None else BEND_POSE)
            fitted = fitter.fit(rows.keypoints.to(self.device), *(start[key] for key in KEYS))
            parts.append({key: v.detach().cpu().reshape(self.k, len(images), *v.shape[1:])
                          for key, v in fitted.items() if key in ("root", "body_pose", "betas")})
        return {key: torch.cat([p[key] for p in parts], 1) for key in parts[0]}  # [K, N, ...]


def timed(row, data, device):
    sync(device)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(0)
    tic = time.perf_counter()
    fits = row.fit(data)
    sync(device)
    seconds = time.perf_counter() - tic
    peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if str(device).startswith("cuda") else None
    return seconds, peak, fits


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--valid", default=VALID, help="the validation set (3DPW)")
    parser.add_argument("--limit", type=int, default=100, help="first n images in the batch run")
    parser.add_argument("--single", type=int, default=3, help="images timed one at a time")
    parser.add_argument("--quick", action="store_true", help="a few iterations only (smoke test of the code)")
    parser.add_argument("--anneal-rows", type=int, default=ANNEAL_ROWS,
                        help="exploring rows per batch of the anneal (800: 25 images, as the EHF test)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out).expanduser()
    if out.exists():
        raise SystemExit(f"exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    data = load_valid(args.valid).take(args.limit)
    body = SMPLX(device=args.device)
    gpu = torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else platform.processor()
    record = {"host": platform.node(), "gpu": gpu, "torch": torch.__version__, "images": len(data),
              "quick": args.quick, "anneal_rows": args.anneal_rows, "rows": {}}
    print(f"{record['host']}, {gpu}, torch {torch.__version__}, {len(data)} images", flush=True)
    for name in args.rows:
        row = Row(name, body, args.device, args.quick, args.anneal_rows)
        row.fit(take(data, [0]), warm=True)  # warm-up: kernels, caches
        seconds, peak, fits = timed(row, data, args.device)
        one = score(body, {key: v.reshape(-1, *v.shape[2:]) for key, v in fits.items()},
                    take(data, list(range(len(data))) * row.k))["pa_mpjpe"].mean().item()
        entry = {"batch_seconds": seconds, "per_image": seconds / len(data), "peak_gb": peak, "pa_mpjpe_one": one}
        if row.k > 1:
            entry["pa_mpjpe_karcher"] = score(body, mean_fit(fits), data)["pa_mpjpe"].mean().item()
        single = [timed(row, take(data, [i]), args.device)[0] for i in range(min(args.single, len(data)))]
        entry["single_seconds"] = single
        record["rows"][name] = entry
        print(f"{name:15s} batch {seconds / 60:6.2f} min = {seconds / len(data):6.2f} s/image | single "
              f"{sum(single) / max(len(single), 1):6.2f} s/image | peak "
              f"{'-' if peak is None else f'{peak:.2f} GB'} | PA-MPJPE {one:.2f}"
              + (f", Karcher {entry['pa_mpjpe_karcher']:.2f}" if row.k > 1 else ""), flush=True)
        out.write_text(json.dumps(record, indent=1))  # after every row: a crash keeps what was measured
        del row
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
    print("written", out)


if __name__ == "__main__":
    main()
