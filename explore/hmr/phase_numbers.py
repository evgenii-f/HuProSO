"""The numbers of the 2026-12-09 to 12-11 section of docs/experiments/2026-12-08_hmr_ehf.md (several starts, posterior
starts), read from the stored rows; nothing is fitted here.

    PYTHONPATH=src python explore/hmr/phase_numbers.py

PA-MPJPE in mm. 3DPW: validation (330 images; the 66 = every 5th, the 264 = the rest). EHF: test (100 images).
Paired intervals: 95% bootstrap over images (10000 draws, numpy seed 0).
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hp.hmr.results import FAILURE, best_of, load_row, summary  # noqa: E402

HMR = Path("~/data/experiments/hmr").expanduser()
V = HMR / "valid3dpw"
RNG = np.random.default_rng(0)


def ci(d):
    b = d[RNG.integers(0, len(d), (10000, len(d)))].mean(1)
    return f"{d.mean():+.2f} [{np.percentile(b, 2.5):+.2f}, {np.percentile(b, 97.5):+.2f}]"


def pick(error, reprojection):
    """Per image the fit of the smallest reprojection: error, reprojection [K, N] -> [N]."""
    return error[reprojection.argmin(0), np.arange(error.shape[1])]


def stats(name, error, reprojection, mpjpe=None):
    """error, reprojection [K, N] of K starts (here seeds 0 to K - 1)."""
    best = pick(error, reprojection)
    extra = f" MPJPE {mpjpe.mean():7.2f}" if mpjpe is not None else ""
    print(f"  {name:40s} mean {error.mean():7.2f}  best of {len(error)} {best.mean():7.2f}  oracle {error.min(0).mean():7.2f}"
          f"  fits > {FAILURE:.0f} {100 * (error > FAILURE).mean():5.1f}%  best > {FAILURE:.0f} {100 * (best > FAILURE).mean():4.1f}%"
          f"  reprojection median {np.median(reprojection):6.0f}{extra}")
    return best


def stored(names, seeds, images=None):
    row = load_row(V, names)
    index = [row.seed_index(s) for s in seeds]
    take = slice(None) if images is None else images
    return [row.metrics["pa_mpjpe"][index][:, take], row.reprojection[index][:, take], row.metrics["mpjpe"][index][:, take]]


def posterior(file, row):
    d = torch.load(V / file, map_location="cpu", weights_only=True)
    fits = d["rows"][row]
    return [torch.stack([f[k] for f in fits]).double().numpy() for k in ("pa_mpjpe", "reprojection", "mpjpe")], d


def main():
    print("3DPW validation, 330 images, seeds 0-2")
    rdw = stored(["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"], [0, 1, 2])
    pdf = stored(["v3_posedflow", "v3_posedflow_s12"], [0, 1, 2])
    b_rdw, b_pdf = stats("fact_RDW, D-Flow", *rdw), stats("PoseD-Flow", *pdf)
    print("  best of 3, fact_RDW D-Flow - PoseD-Flow", ci(b_rdw - b_pdf))
    for name, (e, r, _) in (("fact_RDW, D-Flow", rdw), ("PoseD-Flow", pdf)):
        rho = [np.corrcoef(np.argsort(np.argsort(r[:, i])), np.argsort(np.argsort(e[:, i])))[0, 1] for i in range(e.shape[1])]
        print(f"  {name}: per image Spearman(reprojection, error) over 3 seeds, median {np.nanmedian(rho):+.2f}")
    sds, dx = stored(["v3_rsgm_rdw_s10"], [0]), stored(["v3_dposer_x"], [0])
    pool6 = [np.concatenate([a[k], b[k]]) for a, b in ((rdw, pdf),) for k in range(3)]
    pool8 = [np.concatenate([rdw[k], pdf[k], sds[k], dx[k]]) for k in range(3)]
    print(f"  pool of 6 (3 D-Flow RDW + 3 PoseD-Flow), chosen by reprojection {pick(*pool6[:2]).mean():.2f},"
          f" oracle {pool6[0].min(0).mean():.2f}")
    print(f"  pool of 8 (+ SDS RDW, + DPoser-X), chosen by reprojection {pick(*pool8[:2]).mean():.2f},"
          f" oracle {pool8[0].min(0).mean():.2f}")
    for a, b in (("v3_no_prior", "v3_no_prior_cam01"), ("v3_rsgm_rdw_s10", "v3_rsgm_rdw_s10_cam01")):
        print(f"  camera lr 0.01 -> 0.1: {a} {summary(load_row(V, [a]))['pa_mpjpe'][0]:.2f} -> "
              f"{summary(load_row(V, [b]))['pa_mpjpe'][0]:.2f}")

    print("\nEHF test, 100 images, seeds 0-8, best of 3 over the groups (0,1,2), (3,4,5), (6,7,8)")
    rows = {"fact_RDW, SDS (seeds 0-2)": ["rsgm_rdw_s10"],
            "fact_RDW, D-Flow": ["rsgm_rdw_s10_dflow", "rsgm_rdw_s10_dflow_s3_8"],
            "PoseD-Flow": ["posedflow", "posedflow_s3_8"],
            "posterior sample + D-Flow": ["rsgm_rdw_s10_posterior"]}
    best = {}
    for name, names in rows.items():
        row = load_row(HMR, names)
        b = best_of(row)
        best[name] = b["metrics"]["pa_mpjpe"].mean(0)
        e = row.metrics["pa_mpjpe"]
        s, t = summary(row), b["summary"]
        print(f"  {name:28s} one start {s['pa_mpjpe'][0]:.2f} +- {s['pa_mpjpe'][1]:.2f} | best of 3 "
              + ", ".join(f"{k} {m:.2f} +- {sd:.2f}" for k, (m, sd, _) in t.items())
              + f" | oracle of {len(row.seeds)} {e.min(0).mean():.2f} | fits > {FAILURE:.0f}: {int((e > FAILURE).sum())}"
              f" of {e.size}, chosen fits > {FAILURE:.0f}: {int((b['metrics']['pa_mpjpe'] > FAILURE).sum())}"
              f" of {b['metrics']['pa_mpjpe'].size}, images with a failure {int(((e > FAILURE).sum(0) > 0).sum())}")
        best[name, "fails"] = (e > FAILURE).any(0)
    for a, b in (("fact_RDW, D-Flow", "PoseD-Flow"), ("posterior sample + D-Flow", "fact_RDW, D-Flow"),
                 ("posterior sample + D-Flow", "PoseD-Flow")):
        d, clean = best[a] - best[b], ~(best[a, "fails"] | best[b, "fails"])
        print(f"  best of 3 (mean over groups), {a} - {b}: all {ci(d)}; without the {int((~clean).sum())} images"
              f" with a failure in either {ci(d[clean])}")

    print("\nPosterior starts, 3DPW validation, 66 images (every 5th), 3 draws")
    for tag in ("stage", "g0.2", "g0.4", "g0.8", "g1.6", "g3.2", "y0.03", "y0.1", "y0.3"):
        d = torch.load(V / f"posterior_sub66_{tag}.pt", map_location="cpu", weights_only=True)
        print(f" {tag}: guidance {d['settings']['guidance']:.3f}, sigma_y {d['settings'].get('sigma_y')}")
        for name in ("posterior sample, raw", "posterior sample + SDS", "control: its camera, mean pose"):
            stats(name, *posterior(f"posterior_sub66_{tag}.pt", name)[0])
    keep = torch.load(V / "posterior_sub66_y0.1.pt", weights_only=True)["images"]
    flow = stats("fact_RDW, D-Flow (stored)", *stored(["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"], [0, 1, 2], keep))
    stats("PoseD-Flow (stored)", *stored(["v3_posedflow", "v3_posedflow_s12"], [0, 1, 2], keep))
    for tag in ("g0.2", "y0.1"):
        sds66 = pick(*posterior(f"posterior_sub66_{tag}.pt", "posterior sample + SDS")[0][:2])
        ctl = pick(*posterior(f"posterior_sub66_{tag}.pt", "control: its camera, mean pose")[0][:2])
        print(f"  {tag} best of 3, sample + SDS - control {ci(sds66 - ctl)}; - D-Flow {ci(sds66 - flow)}")
    (e, r, m), _ = posterior("posterior_sub66_y0.1_dflow.pt", "posterior sample + D-Flow")
    b = stats("y0.1 sample + D-Flow", e, r, m)
    print(f"  best of 3, sample + D-Flow - D-Flow {ci(b - flow)}")

    print("\nThe other 264 images, 3 draws, sigma_y 0.1")
    keep = torch.load(V / "posterior_rest264_y0.1.pt", weights_only=True)["images"]
    assert len(keep) == 264 and not any(i % 5 == 0 for i in keep)
    flow = stats("fact_RDW, D-Flow (stored)", *stored(["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"], [0, 1, 2], keep))
    pdf = stats("PoseD-Flow (stored)", *stored(["v3_posedflow", "v3_posedflow_s12"], [0, 1, 2], keep))
    (e, r, m), _ = posterior("posterior_rest264_y0.1_dflow.pt", "posterior sample + D-Flow")
    b = stats("sample + D-Flow", e, r, m)
    for name in ("posterior sample, raw", "posterior sample + SDS", "control: its camera, mean pose"):
        stats(name, *posterior("posterior_rest264_y0.1.pt", name)[0])
    print(f"  best of 3, sample + D-Flow - D-Flow {ci(b - flow)}; - PoseD-Flow {ci(b - pdf)}")
    e0 = stored(["v3_rsgm_rdw_s10_dflow", "v3_rsgm_rdw_s10_dflow_s12"], [0, 1, 2], keep)[0]
    print(f"  oracle - D-Flow {ci(e.min(0) - e0.min(0))}; mean over draws - D-Flow {ci(e.mean(0) - e0.mean(0))}")


if __name__ == "__main__":
    main()
