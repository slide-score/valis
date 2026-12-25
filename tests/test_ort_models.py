"""Tests of the numpy parts of valis.ort_models (no ONNX models needed)"""
import importlib.util
import os

import numpy as np
import pytest

from valis import ort_models
from valis._optional import LazyModule


def _nms_reference(heatmap, window_size=5, cutoff=0.0):
    """Pixel kept iff max_pool2d(return_indices=True) picks it in its own window:
    the first maximum in raster order (padding never wins)."""
    r = window_size // 2
    h, w = heatmap.shape
    keep = np.zeros_like(heatmap, dtype=bool)
    for y in range(h):
        for x in range(w):
            best, best_yx = -np.inf, None
            for yy in range(max(0, y - r), min(h, y + r + 1)):
                for xx in range(max(0, x - r), min(w, x + r + 1)):
                    if heatmap[yy, xx] > best:
                        best, best_yx = heatmap[yy, xx], (yy, xx)
            keep[y, x] = best_yx == (y, x) and heatmap[y, x] > cutoff
    return keep


@pytest.mark.parametrize("seed", [0, 1])
def test_nms_matches_maxpool_semantics(seed):
    rng = np.random.default_rng(seed)
    heat = rng.normal(size=(23, 31)).astype(np.float32)
    # Plateaus and ties, as in uniform background
    heat[5:12, 4:15] = 0.7
    heat[15:20, 20:25] = np.round(heat[15:20, 20:25])
    assert np.array_equal(ort_models._nms(heat), _nms_reference(heat))


@pytest.mark.skipif(importlib.util.find_spec("kornia") is None, reason="kornia not installed")
def test_nms_matches_kornia():
    import torch
    from kornia.feature.disk.detector import nms

    rng = np.random.default_rng(2)
    heat = rng.normal(size=(40, 37)).astype(np.float32)
    heat[10:20, 10:20] = 1.0
    expected = nms(torch.from_numpy(heat)[None], window_size=5, cutoff=0.0)[0].numpy()
    assert np.array_equal(ort_models._nms(heat), expected)


def test_laf_from_center_scale_ori():
    xy = np.array([[[10.0, 20.0], [3.0, 4.0]]], dtype=np.float32)
    laf = ort_models.laf_from_center_scale_ori(xy)
    assert laf.shape == (1, 2, 2, 3)
    assert np.allclose(laf[0, :, :, :2], np.eye(2))
    assert np.allclose(laf[0, :, :, 2], xy[0])

    laf = ort_models.laf_from_center_scale_ori(xy, scale=np.full((1, 2, 1, 1), 2.0, np.float32),
                                               ori=np.full((1, 2, 1), 90.0, np.float32))
    assert np.allclose(laf[0, 0, :, :2], [[0, -2], [2, 0]], atol=1e-6)


def test_missing_model_error(tmp_path, monkeypatch):
    monkeypatch.setenv(ort_models.MODEL_DIR_ENV, str(tmp_path))
    with pytest.raises(ort_models.ModelNotFoundError, match="export_onnx.py"):
        ort_models.model_path(ort_models.DISK_MODEL)


def test_lazy_module_error_mentions_extra():
    mod = LazyModule("torch_does_not_exist_xyz", "SomeFeature")
    # Not one of the torch extra modules: plain ImportError
    with pytest.raises(ImportError):
        mod.anything


def test_default_pipeline_does_not_import_torch():
    """Importing valis and building the default matcher must not import torch."""
    import subprocess
    import sys

    code = ("import sys; import valis.registration as r; "
            "m = r.DEFAULT_MATCHER; m.lg_matcher; "
            "bad = [k for k in sys.modules if k.split('.')[0] in ('torch', 'kornia', 'torchvision', 'einops')]; "
            "assert not bad, bad")
    env = dict(os.environ)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
