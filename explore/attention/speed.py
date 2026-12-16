"""Step 0 of docs/attention_score_plan.md: how much slower is net="attn" than fact_RDW? Both built fresh with the
settings of their configs (no weights needed: the cost does not depend on them). Measured on one device:

- a training step: the loss of 4096 poses, backward, AdamW (median of --repeats after a warm-up);
- a guided call of inpainting: the score and the DPS gradient through x0_hat, for 2000 hypotheses (the batch of 200
  poses x K = 10), as one step of rsgm_inpaint with guidance.

It prints the times, their ratio and what the ratio means for the plan: one training of 30k steps, and the inpainting
of the protocol (point t91: 400 steps, r 5, 2000 calls per hypothesis), which takes 3.3 minutes for fact_RDW
(config/references/posedflow.yaml). From the root:

    python explore/attention/speed.py --device cuda:0
"""
import argparse
import sys
import time
from pathlib import Path

import roma
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hp.models.inpainting import _guidance  # noqa: E402
from hp.models.registry import build_model  # noqa: E402

COMMON = dict(activation="silu", beta_f=7.5, loss_t_min=0.002, weighting="std", net_level="t", dropout=0.1)
MODELS = {
    "fact_RDW": dict(net="timeres", net_width=1024, net_blocks=2, net_time_in="input", net_time_embed="scalar",
                     net_residual=True, net_norm=False, net_zero_init=False),
    "attn": dict(net="attn", net_width=256, net_blocks=4, net_heads=4),
    "attn_G": dict(net="attn", net_width=256, net_blocks=4, net_heads=4, net_tokens="local+global"),
}
STEPS, INPAINT_MIN = 30_000, 3.3


def timed(fn, device: torch.device, repeats: int) -> float:
    """The median time of fn in seconds, after two warm-up calls."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    for _ in range(2):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(0)
    poses = roma.random_rotmat(4096 * 19, device=device).reshape(4096, 19, 3, 3)
    hyp = poses[:2000]
    t = torch.full((2000,), 0.1, device=device)
    vis = torch.arange(19, device=device) >= 6  # some joints hidden; the cost does not depend on which
    rows = {}
    for name, kwargs in MODELS.items():
        model = build_model("rsgm", num_joints=19, **COMMON, **kwargs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

        def train_step():
            opt.zero_grad(set_to_none=True)
            model.loss(poses.reshape(4096, -1)).backward()
            opt.step()

        model.train()
        step = timed(train_step, device, args.repeats)
        model.eval()
        call = timed(lambda: _guidance(model, hyp, t, hyp, vis), device, args.repeats)
        rows[name] = (model.num_parameters(), step, call)
        print(f"{name}: {model.num_parameters() / 1e6:.2f}M parameters, training step {step * 1e3:.1f} ms, "
              f"guided call {call * 1e3:.1f} ms", flush=True)
    _, step0, call0 = rows["fact_RDW"]
    print(f"\n| model | params (M) | training step (ms) | x fact_RDW | 30k steps (min) | guided call (ms) | x fact_RDW "
          f"| inpainting t91 (min, from {INPAINT_MIN} for fact_RDW) |\n|---|---|---|---|---|---|---|---|")
    for name, (params, step, call) in rows.items():
        print(f"| {name} | {params / 1e6:.2f} | {step * 1e3:.1f} | {step / step0:.1f} | {step * STEPS / 60:.0f} | "
              f"{call * 1e3:.1f} | {call / call0:.1f} | {INPAINT_MIN * call / call0:.0f} |")
    if device.type == "cuda":
        print(f"\npeak memory {torch.cuda.max_memory_allocated(device) / 2 ** 30:.1f} GiB on {torch.cuda.get_device_name(device)}")


if __name__ == "__main__":
    main()
