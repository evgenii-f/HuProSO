"""How far is the visible part of a test pose from the training poses? AMASS test against 3DPW, per occlusion.

For every occlusion and test pose: the c10 training pose nearest in the visible model joints (chordal metric, as in
knn_completion.py), and the angle whose cosine is the mean cosine of the geodesic angles over those joints (from the
mean trace of R^T R' = 1 + 2 cos theta). Reported: median and 90th percentile in degrees. It tells whether the
retrieval of knn_completion.py works on 3DPW because 3DPW has closer neighbours (it has not). Descriptive only.

    python explore/evaluation/transfer_3dpw/knn_distance.py    # under 2 minutes on the Mac (MPS)
"""
import argparse

import torch

from hp.evaluation.completion import OCCLUSIONS, test_poses
from knn_completion import MODEL_JOINTS, SETS, flat, nearest, training_poses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args()

    train = training_poses()
    sets = {name: test_poses(folder) for name, folder in SETS.items()}
    print("angle of the visible model joints to the nearest c10 training pose (deg): median, 90th percentile")
    for occlusion, hidden in OCCLUSIONS.items():
        visible = [j for j in MODEL_JOINTS if j not in hidden]
        ref = flat(train, visible, args.device)
        cells = []
        for name, gt in sets.items():
            best, _ = nearest(flat(gt, visible, args.device), ref, 1)
            mean_trace = best[:, 0] / len(visible)
            angle = torch.rad2deg(torch.acos(((mean_trace - 1) / 2).clamp(-1, 1)))
            cells.append(f"{name} median {angle.median():5.2f} q90 {angle.quantile(0.9):5.2f}")
        print(f"{occlusion:9s} " + " | ".join(cells), flush=True)


if __name__ == "__main__":
    main()
