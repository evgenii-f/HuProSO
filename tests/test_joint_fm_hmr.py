"""Test HMR pairing and metric aggregation without external solver files."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from explore.evaluation.joint_fm_hmr import METRICS, measure, reference, summarize


def test_hmr_reference_checks_image_order_and_seed(tmp_path):
    path = tmp_path / "s10.json"
    cache = dict(images=[0, 5], seeds=[1, 0], **{key: [[9, 10], [4, 8]] for key in METRICS})
    path.write_text(json.dumps(cache))
    np.testing.assert_array_equal(reference(path, [0, 5], 0)["one"], [4, 8])
    for images, seed in [([5, 0], 0), ([0, 5], 2)]:
        with pytest.raises(ValueError):
            reference(path, images, seed)
    cache["mpjpe"][1] = [0]
    path.write_text(json.dumps(cache))
    with pytest.raises(ValueError):
        reference(path, [0, 5], 0)


def test_hmr_measures_each_image_before_averaging():
    # Use a nonlinear score to distinguish averaging losses from scoring the mean fit.
    def score(body, fits, target):
        d = fits["root"].squeeze(-1) - target
        return {"pa_mpjpe": d.square(), "mpjpe": d.abs()}

    h = SimpleNamespace(
        take=lambda data, cols: data[cols], score=score, mean_fit=lambda fits: {"root": fits["root"].mean(0)}
    )
    truth = torch.tensor([3.0, 2.0, 10.0, 12.0])
    fits = {"root": torch.tensor([[[9.0], [5.0]], [[13.0], [1.0]]])}
    result, per_fit = measure(h, None, truth, [2, 0], fits)
    assert per_fit["pa_mpjpe"].tolist() == [[1.0, 4.0], [9.0, 4.0]]
    assert result["one"].tolist() == [5.0, 4.0]
    assert result["karcher"].tolist() == [1.0, 0.0]
    assert result["mpjpe"].tolist() == [2.0, 2.0]


def test_hmr_paired_contrast_direction():
    rows = {
        name: {key: np.array(values) for key in METRICS}
        for name, values in (("velocity", [4.0, 5.0, 7.0]), ("both", [3.0, 4.0, 6.0]), ("rsgm", [3.0, 6.0, 1.0]))
    }
    report = summarize(rows)
    assert report["paired"]["both_minus_velocity"]["one"] == dict(mean=-1.0, lo=-1.0, hi=-1.0, n=3, a_better=1.0)
    assert report["means"]["both"]["karcher"] == pytest.approx(13 / 3)
    assert report["per_image"]["rsgm"]["mpjpe"] == [3.0, 6.0, 1.0]
