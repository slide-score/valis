"""Compare valis.color_conv with colour-science (skipped if it is not installed)."""
import glob
import os
import warnings

import numpy as np
import pytest

from valis import color_conv

colour = pytest.importorskip("colour")

TOL = 1e-6
# Out-of-gamut inputs can give huge values (e.g. Jzazbz a, b ~1e12 for negative XYZ),
# where float rounding differences are larger than TOL in absolute terms.
REL_TOL = 1e-9
EPS = np.finfo("float").eps
SPACES = ["CAM16UCS", "JzAzBz", "Hunter Lab", "Hunter LAB", "Oklab", "IHLS", "CIE XYZ", "RGB"]
EXAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "example_datasets")


def _colour_convert(a, src, dst):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            return colour.convert(a, src, dst)


def _ours(a, src, dst):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            return color_conv.convert(a, src, dst)


def _max_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    finite = np.isfinite(a) & np.isfinite(b)
    assert np.array_equal(np.isfinite(a), np.isfinite(b))
    if not finite.any():
        return 0.0
    a, b = a[finite], b[finite]
    d = np.abs(a - b)
    # Report large values by their relative difference, scaled so it compares against TOL
    big = np.abs(b) > TOL / REL_TOL
    d[big] = d[big] / np.abs(b[big]) * (TOL / REL_TOL)
    return float(np.max(d))


def _rgb_samples():
    rng = np.random.default_rng(0)
    rand = rng.random((64, 64, 3))
    grid = np.stack(np.meshgrid(*[np.arange(0, 256, 15)] * 3, indexing="ij"), -1).reshape(-1, 3) / 255
    edges = np.array([[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
                      [1, 1, 0], [0, 1, 1], [1, 0, 1], [0.5, 0.5, 0.5],
                      [0.04045, 0.04045, 0.04045], [0.0031308, 0.2, 0.9]], dtype=float)
    out_of_gamut = rng.uniform(-0.2, 1.3, (500, 3))
    return {"random": rand, "grid": grid, "grid+eps": grid + EPS, "edges": edges, "edges+eps": edges + EPS,
            "out_of_gamut": out_of_gamut, "uint8/255+eps": rng.integers(0, 256, (32, 32, 3)).astype(np.uint8)/255 + EPS}


@pytest.mark.parametrize("cspace", SPACES)
def test_srgb_to_space_and_back(cspace):
    for label, rgb in _rgb_samples().items():
        fwd_ref = _colour_convert(rgb, "sRGB", cspace)
        fwd = _ours(rgb, "sRGB", cspace)
        d = _max_diff(fwd, fwd_ref)
        assert d <= TOL, f"sRGB->{cspace} {label}: {d}"

        # Inverse on colour's forward values, incl. the + eps callers add
        for extra in (0, EPS):
            back_ref = _colour_convert(fwd_ref + extra, cspace, "sRGB")
            back = _ours(fwd_ref + extra, cspace, "sRGB")
            d = _max_diff(back, back_ref)
            assert d <= TOL, f"{cspace}->sRGB {label} +{extra}: {d}"


def _random_jab(cspace, rng, n=4000):
    """Random points in each space's range, including ones that are out of the sRGB gamut"""
    ranges = {"cam16ucs": [(0, 1), (-0.5, 0.5), (-0.5, 0.5)],
              "jzazbz": [(0, 0.03), (-0.03, 0.03), (-0.03, 0.03)],
              "hunter lab": [(0, 1), (-1, 1), (-1, 1)],
              "oklab": [(0, 1), (-0.4, 0.4), (-0.4, 0.4)],
              "ihls": [(0, 2*np.pi), (0, 1), (0, 1)],
              "cie xyz": [(0, 1.1), (0, 1.1), (0, 1.1)],
              "rgb": [(-0.1, 1.1)] * 3}[cspace.lower()]
    return np.stack([rng.uniform(lo, hi, n) for lo, hi in ranges], -1)


@pytest.mark.parametrize("cspace", SPACES)
def test_space_to_srgb_random(cspace):
    rng = np.random.default_rng(1)
    jab = _random_jab(cspace, rng)
    for extra in (0, EPS):
        d = _max_diff(_ours(jab + extra, cspace, "sRGB"), _colour_convert(jab + extra, cspace, "sRGB"))
        assert d <= TOL, f"{cspace}->sRGB: {d}"


def test_callers_special_inputs():
    eps = EPS
    # viz.jzazbz_cmap / cam16ucs_cmap
    h = np.deg2rad(np.arange(0, 360))
    for cspace, j, c in (("JzAzBz", 0.012, 0.01), ("CAM16UCS", 0.8, 0.5)):
        jab = np.dstack([np.repeat(j, len(h)), c*np.cos(h) + eps, c*np.sin(h) + eps])
        assert _max_diff(_ours(jab, cspace, "sRGB"), _colour_convert(jab, cspace, "sRGB")) <= TOL
    # viz.color_dxdy grey background and constant colourfulness in preprocessing
    for jab in (np.dstack([0.004, 0, 0]), np.dstack([0.5, eps, eps]), np.zeros((1, 1, 3)), np.dstack([1.0, 0, 0])):
        for cspace in ("JzAzBz", "CAM16UCS", "Hunter Lab", "Oklab"):
            assert _max_diff(_ours(jab, cspace, "sRGB"), _colour_convert(jab, cspace, "sRGB")) <= TOL
    # Scalars / 1D input
    assert _max_diff(_ours([0.2, 0.4, 0.6], "sRGB", "CAM16UCS"), _colour_convert([0.2, 0.4, 0.6], "sRGB", "CAM16UCS")) <= TOL


def test_jab_to_jch_ihls_polar():
    rng = np.random.default_rng(2)
    jab = rng.uniform(-1, 1, (50, 50, 3))
    jab[0, 0] = 0
    assert _max_diff(color_conv.Jab_to_JCh(jab), colour.models.Jab_to_JCh(jab)) <= 1e-12
    rgb8 = rng.integers(0, 256, (50, 50, 3)).astype(np.uint8)
    rgb8[0, 0] = 128  # grey, zero chroma
    for rgb in (rgb8, rgb8 / 255, rng.uniform(-0.1, 1.1, (50, 3))):
        assert _max_diff(color_conv.RGB_to_IHLS(rgb), colour.models.RGB_to_IHLS(rgb)) <= 1e-12
    polar = np.dstack([rng.random((10, 10)), rng.uniform(-np.pi, np.pi, (10, 10))])
    assert _max_diff(color_conv.polar_to_cartesian(polar), colour.algebra.polar_to_cartesian(polar)) <= 1e-15


def _example_thumbnails(max_n=6, max_dim=512):
    pyvips = pytest.importorskip("pyvips")
    files = sorted(f for f in glob.glob(os.path.join(EXAMPLE_DIR, "**", "*.*"), recursive=True)
                   if f.lower().endswith((".ome.tiff", ".tif", ".tiff", ".svs", ".jpg", ".png")))
    thumbs = []
    for f in files:
        try:
            img = pyvips.Image.thumbnail(f, max_dim)
        except Exception:
            continue
        if img.bands not in (3, 4) or img.format != "uchar":
            continue
        thumbs.append((os.path.basename(f), img.numpy()[..., :3]))
        if len(thumbs) >= max_n:
            break
    return thumbs


def test_real_thumbnails():
    thumbs = _example_thumbnails()
    if not thumbs:
        pytest.skip("no RGB example images")
    for name, img in thumbs:
        rgb = img / 255 + EPS
        for cspace in ("CAM16UCS", "JzAzBz", "Hunter Lab", "Oklab"):
            ref = _colour_convert(rgb, "sRGB", cspace)
            d = _max_diff(_ours(rgb, "sRGB", cspace), ref)
            assert d <= TOL, f"{name} sRGB->{cspace}: {d}"
            d = _max_diff(_ours(ref + EPS, cspace, "sRGB"), _colour_convert(ref + EPS, cspace, "sRGB"))
            assert d <= TOL, f"{name} {cspace}->sRGB: {d}"
        d = _max_diff(color_conv.RGB_to_IHLS(img), colour.models.RGB_to_IHLS(img))
        assert d <= 1e-12


@pytest.mark.parametrize("cspace", ["CAM16UCS", "JzAzBz", "Hunter Lab", "Oklab", "IHLS"])
def test_bit_identical_on_8bit_colours(cspace):
    """On 8-bit sRGB colours (+ eps, as the callers pass) the results are bit-identical,
    so thresholds and clustering downstream make exactly the same decisions."""
    rgb = np.stack(np.meshgrid(*[np.arange(256)] * 3, indexing="ij"), -1).reshape(-1, 3)[::7] / 255 + EPS
    fwd = color_conv.convert(rgb, "sRGB", cspace)
    fwd_ref = _colour_convert(rgb, "sRGB", cspace)
    assert np.array_equal(fwd, fwd_ref)
    assert np.array_equal(color_conv.convert(fwd_ref + EPS, cspace, "sRGB"), _colour_convert(fwd_ref + EPS, cspace, "sRGB"))


def test_unsupported_space():
    with pytest.raises(ValueError):
        color_conv.convert(np.zeros(3), "sRGB", "CIE Luv")
