"""Paired 1536 x 6 continuation of the joint FM pilot on PoseDFlow c10.

    PYTHONPATH=src python -m explore.training.joint_fm_full --device mps
    PYTHONPATH=src python -m explore.training.joint_fm_full --device cuda:0 --seed 10 --lr 0.001

Final EMA at step 30,000 is the comparison. The last atomic state supports
--resume with the same seed and initial --lr. Training pairs initial weights,
pose order, geodesics and heat noise. steps.jsonl records losses and gradient
norms before clipping. A resume marker supersedes attempts past the saved step.
"""

import argparse
import copy
import json
import math
import os
import socket
import time
from pathlib import Path

import torch

from explore.training.joint_fm_score import ROOT, Joint, flow_examples
from hp.evaluation.data import load_reference
from hp.evaluation.pareto import ROTATIONS
from hp.models.poserfm import PoseRFM
from hp.models.rsgm import RSGM
from hp.training.trainer import EMA

FULL = ROOT / "full_s10"
STEPS, BATCH, SEED = 30000, 4096, 10
DEFAULT_LR = 0.002
SAVE_EVERY, DECAY_STEP = 1000, 21000
TRACE_KEYS = ("sfm_v", "joint_v", "joint_q", "sfm_grad_norm", "joint_grad_norm")


def pair(device, seed=SEED):
    torch.manual_seed(seed)
    sfm = PoseRFM(19, hidden=(1536,) * 6)
    joint = Joint(copy.deepcopy(sfm))
    return torch.nn.ModuleDict(dict(sfm=sfm, joint=joint)).to(device)


def make_batch(poses, diffusion, seed, device):
    _, t, _, _, x, v, q = flow_examples(poses, diffusion, torch.Generator().manual_seed(seed))
    return tuple(z.float().to(device) for z in (t, x, v, q))


def errors(nets, batch):
    t, x, v, q = batch
    jv, jq = nets["joint"](x, t)
    return torch.stack(
        [
            (pred - target).square().sum((1, 2)).mean()
            for pred, target in [(nets["sfm"].velocity(x, t), v), (jv, v), (jq, q)]
        ]
    )


def trace_step(trace, step, batch_seed, lr, loss, norms):
    values = torch.cat((loss.detach(), torch.stack(norms))).tolist()
    metrics = dict(zip(TRACE_KEYS, values))
    invalid = [key for key, value in metrics.items() if not math.isfinite(value)]
    for key in invalid:
        metrics[key] = str(metrics[key])
    row = dict(step=step, batch_seed=batch_seed, lr=lr, **metrics)
    print(json.dumps(row, allow_nan=False), file=trace, flush=True)
    if invalid:
        raise FloatingPointError(f"Nonfinite {invalid} at step {step}, batch seed {batch_seed}")


def fit(root, device, resume, seed=SEED, lr=DEFAULT_LR):
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Expected a finite positive learning rate")
    start = time.monotonic()
    if resume:
        state = torch.load(root / "latest.pt", weights_only=True, map_location="cpu")
        if state.get("seed", SEED) != seed:
            raise ValueError("The resume seed does not match the saved pair")
        if state["scheduler"]["base_lrs"] != [lr]:
            raise ValueError("The initial learning rate does not match the saved pair")
    else:
        root.mkdir(parents=True, exist_ok=False)
    print(f"host={socket.gethostname()} device={device} seed={seed} initial_lr={lr} root={root}", flush=True)
    if torch.device(device).type == "cuda":
        print(
            f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')} gpu={torch.cuda.get_device_name(device)}",
            flush=True,
        )
    nets = pair(device, seed)
    print({k: sum(p.numel() for p in m.parameters()) for k, m in nets.items()}, flush=True)
    ema = EMA(nets, 0.999)
    opt = torch.optim.AdamW(nets.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.StepLR(opt, DECAY_STEP, gamma=0.5)
    # Only the CPU IGSO(3) table and conditional score are needed.
    diffusion = RSGM(19, hidden=(8,), beta_f=7.5, loss_t_min=0.002)
    train = load_reference("train", ROTATIONS, "posedflow")
    valid = make_batch(load_reference("valid", ROTATIONS, "posedflow"), diffusion, 2526, device)
    completed, elapsed, history = 0, 0.0, []
    if resume:
        nets.load_state_dict(state["nets"])
        ema.model.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        completed = ema.updates = state["step"]
        elapsed, history = state["seconds"], state["history"]
        print(f"Resuming seed {seed} at {completed}/{STEPS} on {device}, lr={opt.param_groups[0]['lr']}", flush=True)
        del state
    epoch_steps = (len(train) + BATCH - 1) // BATCH
    train_loss = torch.zeros(3, device=device)
    with (root / "steps.jsonl").open("a" if resume else "x") as trace:
        if resume:
            print(json.dumps(dict(resume_from=completed)), file=trace, flush=True)
        for i in range(completed, STEPS):
            epoch, index = divmod(i, epoch_steps)
            if not index or i == completed:
                order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch))
            poses = train[order[index * BATCH : (index + 1) * BATCH]]
            batch_seed = 100000 * seed + i
            batch = make_batch(poses, diffusion, batch_seed, device)
            opt.zero_grad(set_to_none=True)
            loss = errors(nets, batch)
            loss.sum().backward()
            # clip_grad_norm_ returns the norm before clipping. Log even a failed
            # batch, then reject nonfinite values before the optimizer update.
            norms = [torch.nn.utils.clip_grad_norm_(nets[key].parameters(), 1.0) for key in ("sfm", "joint")]
            trace_step(trace, i + 1, batch_seed, opt.param_groups[0]["lr"], loss, norms)
            opt.step()
            sched.step()
            ema.update(nets)
            train_loss += loss.detach()
            step = i + 1
            if step in (1, 100) or step % SAVE_EVERY == 0:
                with torch.no_grad():
                    val = errors(ema.model, valid).tolist()
                mean = (train_loss / ((i % SAVE_EVERY) + 1)).tolist()
                seconds = elapsed + time.monotonic() - start
                row = dict(step=step, seconds=seconds, train=mean, valid=val)
                print(json.dumps(row, allow_nan=False), flush=True)
                history.append(row)
            if step % SAVE_EVERY == 0:
                train_loss.zero_()
                tmp = root / "next.pt"
                torch.save(
                    dict(
                        seed=seed,
                        step=step,
                        seconds=seconds,
                        history=history,
                        nets=nets.state_dict(),
                        ema=ema.model.state_dict(),
                        optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(),
                    ),
                    tmp,
                )
                tmp.replace(root / "latest.pt")
                (root / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
                if step % 5000 == 0:
                    torch.save(ema.model.state_dict(), root / f"ema_{step}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="Initial AdamW learning rate for both models")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    suffix = "" if args.lr == DEFAULT_LR else f"_lr{args.lr}"
    fit(args.root or ROOT / f"full_s{args.seed}{suffix}", args.device, args.resume, args.seed, args.lr)
