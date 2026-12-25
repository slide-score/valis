"""Compare the ONNX (onnxruntime) DISK + LightGlue against kornia (torch) on real images.

Dev-only: needs torch, kornia and onnxruntime, and models exported by tools/export_onnx.py.

    VALIS_MODEL_DIR=<models> python tools/check_onnx_parity.py <dir> [<dir> ...] [--json out.json]

Each <dir> holds the images of one case (e.g. the ``processed`` folder valis writes,
which contains the images that rigid registration detects features in). Features of every
image are compared, and LightGlue is run on consecutive pairs of images of a case:
  * dense DISK outputs (U-Net heatmap and descriptors) on the same input
  * DiskFD keypoints / descriptors (torch vs onnx backend)
  * LightGlue matches and confidences on the *same* (torch) features, which isolates the matcher
  * end to end: onnx features + onnx matcher vs torch features + torch matcher
"""
import argparse
import glob
import json
import os
import time

import numpy as np
from skimage import io

import torch
from valis import feature_detectors, feature_matcher, ort_models, preprocessing


def _kp_key(kp):
    return set(map(tuple, np.round(kp, 3).tolist()))


def compare_features(img, fd_t, fd_o):
    out = {}
    # Dense network outputs on the same padded input
    arr = preprocessing.img_to_array(img).astype(np.float32)
    h, w = arr.shape[2:]
    arr = np.pad(arr, ((0, 0), (0, 0), (0, (16 - h % 16) % 16), (0, (16 - w % 16) % 16)))
    with torch.inference_mode():
        heat_t, desc_t = fd_t.disk.heatmap_and_dense_descriptors(torch.from_numpy(arr))
    heat_o, desc_o = ort_models.get_session(ort_models.DISK_MODEL).run(None, {"image": arr})
    out["dense_heatmap_max_abs"] = float(np.abs(heat_t.numpy() - heat_o).max())
    out["dense_desc_max_abs"] = float(np.abs(desc_t.numpy() - desc_o).max())

    t0 = time.perf_counter()
    kp_t, d_t = fd_t.detect_and_compute(img)
    out["t_torch_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    kp_o, d_o = fd_o.detect_and_compute(img)
    out["t_onnx_s"] = time.perf_counter() - t0
    out["n_kp_torch"], out["n_kp_onnx"] = len(kp_t), len(kp_o)
    kt, ko = _kp_key(kp_t), _kp_key(kp_o)
    out["kp_jaccard"] = len(kt & ko) / max(1, len(kt | ko))
    out["kp_identical_order"] = bool(len(kp_t) == len(kp_o) and np.array_equal(kp_t, kp_o))
    if out["kp_identical_order"]:
        out["desc_max_abs"] = float(np.abs(d_t - d_o).max())
    return out, (kp_t, d_t), (kp_o, d_o)


def compare_matches(lg_t, lg_o, f1, f2, hw1, hw2):
    out = {}
    t0 = time.perf_counter()
    s_t, i_t = lg_t._match_features(f1[0], f1[1], hw1, f2[0], f2[1], hw2)
    out["t_torch_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    s_o, i_o = lg_o._match_features(f1[0], f1[1], hw1, f2[0], f2[1], hw2)
    out["t_onnx_s"] = time.perf_counter() - t0
    mt = {tuple(x): s for x, s in zip(i_t.tolist(), s_t.ravel().tolist())}
    mo = {tuple(x): s for x, s in zip(i_o.tolist(), s_o.ravel().tolist())}
    common = set(mt) & set(mo)
    out["n_matches_torch"], out["n_matches_onnx"] = len(mt), len(mo)
    out["match_jaccard"] = len(common) / max(1, len(set(mt) | set(mo)))
    out["score_max_abs"] = float(max([abs(mt[k] - mo[k]) for k in common], default=0.0))
    return out


def summarize(rows, key):
    v = np.array([r[key] for r in rows if key in r], dtype=float)
    if not len(v):
        return None
    return {"min": float(v.min()), "median": float(np.median(v)), "mean": float(v.mean()), "max": float(v.max())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="+")
    p.add_argument("--json", default=None)
    args = p.parse_args()

    torch.set_grad_enabled(False)
    fd_t = feature_detectors.DiskFD(backend="torch", device="cpu")
    fd_o = feature_detectors.DiskFD()
    lg_t = feature_matcher.LightGlueMatcher(fd_t, backend="torch", device="cpu")
    lg_o = feature_matcher.LightGlueMatcher(fd_o)
    assert isinstance(lg_o.lg_matcher, ort_models.LightGlueOrt)

    feat_rows, match_same_rows, match_e2e_rows = [], [], []
    for d in args.dirs:
        files = sorted(glob.glob(os.path.join(d, "*.png")))
        feats = []
        for f in files:
            img = io.imread(f)
            r, ft, fo = compare_features(img, fd_t, fd_o)
            r["image"] = f
            feat_rows.append(r)
            feats.append((img.shape[:2], ft, fo))
            print("features", os.path.relpath(f), {k: v for k, v in r.items() if k != "image"}, flush=True)
        for a, b in zip(feats[:-1], feats[1:]):
            r = compare_matches(lg_t, lg_o, a[1], b[1], a[0], b[0])
            r["case"] = d
            match_same_rows.append(r)
            print("matches(same torch features)", os.path.relpath(d), r, flush=True)
            # end to end: each backend with its own features
            s_t, i_t = lg_t._match_features(a[1][0], a[1][1], a[0], b[1][0], b[1][1], b[0])
            s_o, i_o = lg_o._match_features(a[2][0], a[2][1], a[0], b[2][0], b[2][1], b[0])
            e2e = {"case": d, "n_matches_torch": len(i_t), "n_matches_onnx": len(i_o)}
            match_e2e_rows.append(e2e)
            print("matches(end to end)", e2e, flush=True)

    summary = {
        "n_images": len(feat_rows),
        "n_pairs": len(match_same_rows),
        "dense_heatmap_max_abs": summarize(feat_rows, "dense_heatmap_max_abs"),
        "dense_desc_max_abs": summarize(feat_rows, "dense_desc_max_abs"),
        "kp_jaccard": summarize(feat_rows, "kp_jaccard"),
        "kp_identical_order_frac": float(np.mean([r["kp_identical_order"] for r in feat_rows])),
        "desc_max_abs": summarize(feat_rows, "desc_max_abs"),
        "n_kp_torch": summarize(feat_rows, "n_kp_torch"),
        "detect_t_torch_s": summarize(feat_rows, "t_torch_s"),
        "detect_t_onnx_s": summarize(feat_rows, "t_onnx_s"),
        "match_jaccard_same_features": summarize(match_same_rows, "match_jaccard"),
        "match_score_max_abs": summarize(match_same_rows, "score_max_abs"),
        "n_matches_torch": summarize(match_same_rows, "n_matches_torch"),
        "n_matches_onnx": summarize(match_same_rows, "n_matches_onnx"),
        "match_t_torch_s": summarize(match_same_rows, "t_torch_s"),
        "match_t_onnx_s": summarize(match_same_rows, "t_onnx_s"),
        "e2e_matches_rel_diff": summarize(
            [{"x": abs(r["n_matches_onnx"] - r["n_matches_torch"]) / max(1, r["n_matches_torch"])} for r in match_e2e_rows], "x"),
    }
    print(json.dumps(summary, indent=2))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"summary": summary, "features": feat_rows, "matches": match_same_rows, "e2e": match_e2e_rows}, f, indent=2)


if __name__ == "__main__":
    main()
