"""Is pose completion on 3DPW harder for every method, or only for the learned priors? A retrieval baseline.

For every test pose and occlusion, the K training poses nearest in the visible joints give the K hypotheses of the
hidden joints. Nearest means the chordal metric on SO(3) summed over the visible model joints (the largest inner
product of the flattened rotation matrices), over the c10 training poses (every 10th pose of PoseD-Flow's train split,
1.86M). The visible joints stay observed and hidden toes are put at rest, as for our 19-joint models. The metrics are
those of the completion protocol (hp.evaluation.completion.metrics), plus the energy score ES = MPJPE_mean - 5 * APD
(mm, APD in cm; see energy_score.py).

By default the matching uses the 19 model joints only, the information our 19-joint models see. With --match-toes the
visible toes count as well (all visible joints, as a 21-joint model such as PoseD-Flow sees them). AMASS stores the toes
mostly at rest and 3DPW never does (joint_statistics.py), so the toes then also pull the retrieval towards the training
poses whose toes move like those of the test pose; on 3DPW this changes mainly the arms.

Test poses of the protocol: AMASS test (5000) and 3DPW test (3500, every 10th pose of the 24 test sequences, built by
explore/noise_expert/fresh_3dpw.py on the branch experimental/noise-expert). Descriptive only, nothing is chosen on
them.

    python explore/evaluation/transfer_3dpw/knn_completion.py              # about 6 minutes on the Mac (MPS)
    python explore/evaluation/transfer_3dpw/knn_completion.py --sets 3DPW --match-toes
"""
import argparse
import time
from pathlib import Path

import numpy as np
import roma
import torch

from hp.evaluation.completion import OCCLUSIONS, TOES, Body, metrics, test_poses

TRAIN = Path("~/data/AMASS_rotations_posedflow_c10/PoseDFlow_train.pt").expanduser()
SETS = {"AMASS test": "~/data/AMASS_rotations_posedflow_c10", "3DPW": "~/data/AMASS_rotations_3dpw"}
MODEL_JOINTS = [j for j in range(21) if j not in TOES]  # the 19 joints of our models


def training_poses() -> torch.Tensor:
    """The c10 training poses [N, 21, 3, 3] (SMPL joints 1 ... 21), float32."""
    q = torch.as_tensor(torch.load(TRAIN, weights_only=True))
    return roma.unitquat_to_rotmat(q[:, 1:22].float())


def nearest(query: torch.Tensor, ref: torch.Tensor, k: int, chunk: int = 250, block: int = 2_000_000):
    """The k largest inner products of every row of query with the rows of ref: values and indices [n, k]."""
    values, indices = [], []
    for c in query.split(chunk):
        best = None
        for start in range(0, len(ref), block):
            v, i = (c @ ref[start:start + block].T).topk(k, dim=1)
            i = i + start
            if best is not None:
                v, i = torch.cat([best[0], v], 1), torch.cat([best[1], i], 1)
                order = v.topk(k, dim=1).indices
                v, i = v.gather(1, order), i.gather(1, order)
            best = (v, i)
        values.append(best[0].cpu())
        indices.append(best[1].cpu())
    return torch.cat(values), torch.cat(indices)


def flat(poses: torch.Tensor, joints: list, device: str) -> torch.Tensor:
    """The rotation matrices of the given joints, flattened per pose [n, 9 * len(joints)]."""
    return poses[:, joints].reshape(len(poses), -1).to(device)


def complete(gt: torch.Tensor, train: torch.Tensor, hidden: tuple, k: int, device: str,
             match_toes: bool = False) -> torch.Tensor:
    """K hypotheses [n, k, 21, 3, 3]: the observed joints of gt, the hidden model joints of the k training poses
    nearest in the visible model joints (with match_toes: in all visible joints), hidden toes at rest."""
    visible = [j for j in (range(21) if match_toes else MODEL_JOINTS) if j not in hidden]
    _, idx = nearest(flat(gt, visible, device), flat(train, visible, device), k)
    pred = gt[:, None].repeat(1, k, 1, 1, 1).clone()
    model_hidden = [j for j in hidden if j not in TOES]
    pred[:, :, model_hidden] = train[idx][:, :, model_hidden]
    for j in hidden:
        if j in TOES:
            pred[:, :, j] = torch.eye(3)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=10, help="hypotheses per pose")
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=list(SETS), help="test sets")
    parser.add_argument("--match-toes", action="store_true", help="match on the visible toes as well")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    train = training_poses()
    body = Body()
    print(f"kNN completion, K={args.k} of {len(train)} c10 training poses, matched on "
          f"{'all visible joints' if args.match_toes else 'the visible model joints (no toes)'}; "
          f"mean and best-of-K MPVPE, MPJPE, ES in mm, APD in cm", flush=True)
    for name in args.sets:
        gt = test_poses(SETS[name])
        rows = []
        for occlusion, hidden in OCCLUSIONS.items():
            t0 = time.time()
            m = metrics(complete(gt, train, hidden, args.k, args.device, args.match_toes), gt, occlusion, body)
            mean, best = m["mpvpe"].mean(1).mean(), m["mpvpe"].min(1).mean()
            mpjpe, apd = m["mpjpe"].mean(1).mean(), m["apd"].mean()
            rows.append((mean, best, mpjpe, apd, mpjpe - 5 * apd))
            print(f"  {name:10s} {occlusion:9s} mean {mean:7.2f} best{args.k} {best:7.2f} MPJPE {mpjpe:7.2f} "
                  f"APD {apd:5.2f} ES {mpjpe - 5 * apd:7.2f} ({time.time() - t0:.0f} s)", flush=True)
        a = np.mean(rows, 0)
        print(f"{name} ({len(gt)} poses): kNN K={args.k} average  mean {a[0]:.2f}  best{args.k} {a[1]:.2f}  "
              f"MPJPE {a[2]:.2f}  APD {a[3]:.2f}  ES {a[4]:.2f}", flush=True)


if __name__ == "__main__":
    main()
