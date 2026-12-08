"""Convert the published DPoser-X body checkpoint into a model folder of ours (model.json + weights.pt).

    python scripts/convert_dposer_x.py \\
        --ckpt ~/data/pretrained/dposer/hf_body/last.ckpt \\
        --normalizer ~/data/pretrained/dposer/github/data/body_data/body_normalizer/axis_normalize2.pt \\
        --out ~/data/pretrained/dposer/dposer_x_body

The checkpoint (Hugging Face Moon-bow/DPoser-X, body/BaseMLP/last.ckpt) is a PyTorch Lightning file. Besides tensors
its pickle holds an ml_collections ConfigDict, numpy scalars and dtypes, so torch.load(weights_only=True) refuses it;
it is loaded here with weights_only=True all the same, with exactly those globals allowed and a plain-dict stand-in
for ConfigDict (nothing of theirs is imported or run). The EMA weights (model_ema.shadow_params, in the order of the
network's parameters, as their load_model(is_ema=True)) are taken; the normalizer is their Posenormalizer with
min_max=False (mean_poses, std_poses of the z-scoring). The model is our DPoser (hp/models/dposer.py), built with the
settings of their config (TimeFC 1024 x 2 blocks, embedding 512, sub-VP beta 0.1 ... 20, scale_by_sigma), 21 joints.
"""
import argparse
import codecs
from pathlib import Path

import numpy as np
import torch

from hp.models.io import load_model, save_model
from hp.models.registry import build_model


def load_lightning(path: Path) -> dict:
    """Their checkpoint as a dict, by torch.load(weights_only=True) with ConfigDict, numpy scalars and dtypes allowed."""
    allowed = [(_ConfigDict, "ml_collections.config_dict.config_dict.ConfigDict"), np.dtype,
               type(np.dtype("float64")), codecs.encode, (np._core.multiarray.scalar, "numpy.core.multiarray.scalar")]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)


class _ConfigDict(dict):
    """Stand-in for ml_collections' ConfigDict: the config of their checkpoint is kept as a plain dict."""

    def __setstate__(self, state):
        self.update(state if isinstance(state, dict) else {})


def convert(ckpt: Path, normalizer: Path, out: Path) -> Path:
    state = load_lightning(ckpt)
    norm = torch.load(normalizer, map_location="cpu", weights_only=True)
    model = build_model("dposer", num_joints=21, hidden=1024, embed=512, blocks=2, dropout=0.1, beta_min=0.1,
                        beta_max=20.0, num_scales=1000, sigma_min=0.01, sigma_max=50.0, scale_by_sigma=True,
                        mean=norm["mean_poses"].reshape(-1).tolist(), std=norm["std_poses"].reshape(-1).tolist())
    names = [k for k in state["state_dict"] if k.startswith("model.") and k != "model.sigmas"]
    shadow = state["model_ema"]["shadow_params"]
    if len(names) != len(shadow):
        raise ValueError(f"{len(names)} parameters of the network, {len(shadow)} EMA tensors.")
    weights = {}
    for key, value in zip(names, shadow):
        if value.shape != state["state_dict"][key].shape:
            raise ValueError(f"EMA tensor of shape {tuple(value.shape)} for {key} {tuple(state['state_dict'][key].shape)}")
        weights["net." + key[len("model."):]] = value.float()
    weights["sigmas"] = state["state_dict"]["model.sigmas"].float()
    own = model.state_dict()
    missing = set(own) - set(weights) - {"data_mean", "data_std"}
    if missing:
        raise ValueError(f"not in the checkpoint: {sorted(missing)}")
    if not torch.allclose(weights["sigmas"], own["sigmas"], rtol=1e-5):
        raise ValueError("their sigma table differs from ours.")
    weights.update(data_mean=own["data_mean"], data_std=own["data_std"])
    model.load_state_dict(weights)
    save_model(model, out)
    load_model(out)  # it loads back
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = convert(args.ckpt.expanduser(), args.normalizer.expanduser(), args.out.expanduser())
    print("written", out)


if __name__ == "__main__":
    main()
