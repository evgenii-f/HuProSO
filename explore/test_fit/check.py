"""Is everything on this machine that the test-fit studies need? Prints one line per file and "ready" or "NOT READY".

    python explore/test_fit/check.py
"""
import importlib
from pathlib import Path

import completion
import hmr

import torch

ROTATIONS = "~/data/AMASS_rotations_posedflow_c10"
FILES = [f"{completion.MODEL}/model.json", f"{completion.MODEL}/weights_ema.pt", f"{ROTATIONS}/PoseDFlow_test.pt",
         f"{ROTATIONS}/PoseDFlow_train.pt", "~/Documents/PoseDFlow/examples/smplx_vert_segmentation.json",
         "~/data/body_models/smplx/SMPLX_NEUTRAL.npz", f"{hmr.S10}/model.json", f"{hmr.S10}/weights_ema.pt",
         f"{hmr.DPOSER}/model.json", f"{hmr.DPOSER}/weights_ema.pt", f"{completion.VALID}/PoseDFlow_valid.pt",
         "~/data/experiments/denoising/sequences.pt", "~/data/experiments/denoising/smpl_mean_params.npz",
         hmr.MEAN_PARAMS, hmr.BEND_POSE, hmr.DPOSER_NORMALIZER]


def main() -> int:
    good = True
    for file in FILES:
        there = Path(file).expanduser().is_file()
        good &= there
        print("ok     " if there else "MISSING", file)
    for what, path, pattern in (("keypoints", hmr.KEYPOINTS, "*_img.json"), ("images", hmr.IMAGES, "*_img.jpg"),
                                ("meshes", hmr.IMAGES, "*_align.ply")):
        n = len(list(Path(path).expanduser().glob(pattern)))
        good &= n == 100
        print("ok     " if n == 100 else "MISSING", f"EHF {what}: {n} of 100")
    for module in ("trimesh", "PIL", "optuna", "human_body_prior"):
        try:
            importlib.import_module(module)
            print("ok     ", "import", module)
        except ImportError as error:
            good = False
            print("MISSING", "import", module, error)
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        print(f"GPU {i}: {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    print("ready" if good else "NOT READY")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
