"""Were the test rows of study cascade run on the poses and the noise of kx123's test row? Per row: the correlation
within a pose, over the 10 hypotheses, of its errors with kx123's (near 1 if hypothesis k starts from the same noise,
near 0 if the draws are independent), per occlusion; and the paired differences in mean and best of 10 (95% bootstrap
over the poses). The same correlation on V4 for trial 18 against trial 0 and against kx123's V4 row.

    PYTHONPATH=src python explore/noise_expert/test_pairing.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from v4_consistency import CACHE, OCC, REG, interval  # noqa: E402


def errors(folder: Path) -> np.ndarray:
    """[pose, occlusion, hypothesis], mm."""
    return torch.stack([torch.load(folder / f"{o}_metrics.pt", weights_only=True)["plain"]["mpvpe"].double()
                        for o in OCC], 1).numpy()


def within(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation over the hypotheses after removing each pose's mean, pooled over the poses, per occlusion."""
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum((0, 2)) / np.sqrt((a ** 2).sum((0, 2)) * (b ** 2).sum((0, 2)))


def line(name: str, a: np.ndarray, b: np.ndarray) -> None:
    numbers = [interval((a.mean(-1) - b.mean(-1)).mean(1)), interval((a.min(-1) - b.min(-1)).mean(1)),
               interval((a.mean(-1) - b.mean(-1))[:, 3])]
    print(f"| {name} | " + " | ".join(f"{x:.2f}" for x in within(a, b)) + " | "
          + " | ".join(f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" for m, lo, hi in numbers) + " |")


if __name__ == "__main__":
    name, ws1, ws2 = "regularization_cascade_trial", REG / "eval_ws1/completion", REG / "eval_ws2/completion"
    print("| pair | " + " | ".join(OCC) + " | Δ mean | Δ best of 10 | Δ mean, trunk |\n" + "|---" * 8 + "|")
    ref = errors(CACHE / "kx123_T_t14")
    for n in (18, 17, 12, 11, 16):
        line(f"test: trial {n} - kx123", errors(ws2 / f"{name}_{n}_t14"), ref)
    t18, t0 = (errors(ws1 / "valid" / f"{name}_{n}_t14") for n in (18, 0))
    v4 = errors(CACHE / "valid" / "kx123_V4_t14")
    line("V4: trial 18 - trial 0", t18, t0)
    line("V4: trial 18 - kx123", t18, v4)
    line("V4: trial 0 - kx123", t0, v4)
