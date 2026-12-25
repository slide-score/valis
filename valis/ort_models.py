"""DISK and LightGlue on ONNX Runtime.

The models are kornia's DISK ('depth' weights) and LightGlue ('disk' weights), exported to ONNX
(by ``tools/export_onnx.py``, removed with PyTorch; see the git history). Only the networks run in onnxruntime; the small amount of
data-dependent logic around them (padding, non-maximum suppression, top-k, LightGlue's early
stopping and point pruning, mutual matching) is reimplemented in numpy following kornia, so
the results are the same as kornia's on CPU (up to floating point rounding).

Configuration (environment variables)
-------------------------------------
VALIS_MODEL_DIR
    Directory with the exported models (``disk_depth.onnx``, ``lightglue_disk/``,
    ``manifest.json``). Default: the models shipped in the package (``valis/models``), or
    ``$XDG_CACHE_HOME/valis/models`` (i.e. ``~/.cache/valis/models``) if those are absent.
VALIS_ORT_PROVIDERS
    Comma separated onnxruntime execution providers, e.g.
    ``CUDAExecutionProvider,CPUExecutionProvider``. Default: CUDA if onnxruntime has it
    (``onnxruntime-gpu``), then CPU.
VALIS_ORT_THREADS
    Intra-op threads per session. Default: the CPUs available to the process, divided
    between the jobs running concurrently (see `thread_budget`).
VALIS_ORT_SPINNING
    1 lets idle onnxruntime worker threads spin. Default 0: spinning made LightGlue several
    times slower when other work competed for the CPUs.
VALIS_ORT_ARENA
    "shared" (default): one memory arena shared by all sessions; "session": one arena per
    session (keeps much more memory); "off": no arena (slower).
VALIS_ORT_ARENA_SHRINK
    Default 1: give the arena's free memory back to the OS after each model run, so memory
    used while matching is not kept for the rest of the registration. 0 is slightly faster.

Sessions are created on first use and cached per process (and per thread count).
`InferenceSession.run` is thread safe, so worker threads share them.
"""
import json
import os
import threading
from contextlib import contextmanager

import numpy as np

MODEL_DIR_ENV = "VALIS_MODEL_DIR"
PROVIDERS_ENV = "VALIS_ORT_PROVIDERS"
THREADS_ENV = "VALIS_ORT_THREADS"
SPINNING_ENV = "VALIS_ORT_SPINNING"
ARENA_ENV = "VALIS_ORT_ARENA"
SHRINK_ENV = "VALIS_ORT_ARENA_SHRINK"

DISK_MODEL = "disk_depth.onnx"
LIGHTGLUE_DIR = "lightglue_{}"
MANIFEST = "manifest.json"

_LOCK = threading.RLock()
_SESSIONS = {}
_MANIFESTS = {}
_THREAD_BUDGET = [None]


class ModelNotFoundError(FileNotFoundError):
    pass


PACKAGED_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def get_model_dir():
    """$VALIS_MODEL_DIR if set, else the models shipped inside the package, else the user cache"""
    d = os.environ.get(MODEL_DIR_ENV)
    if d:
        return os.path.expanduser(d)

    if os.path.exists(os.path.join(PACKAGED_MODEL_DIR, MANIFEST)):
        return PACKAGED_MODEL_DIR

    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "valis", "models")


def _missing_model_msg(path):
    return (f"ONNX model '{path}' not found. valis runs DISK/LightGlue with onnxruntime and loads the "
            f"models from ${MODEL_DIR_ENV} (currently '{get_model_dir()}'). Copy the "
            f"exported model directory (valis/models in the valis source tree) there, and set "
            f"{MODEL_DIR_ENV}=<dir> if it is not the default.")


def model_path(rel_path):
    path = os.path.join(get_model_dir(), rel_path)
    if not os.path.exists(path):
        raise ModelNotFoundError(_missing_model_msg(path))

    return path


def get_manifest():
    """Contents of the models' manifest.json (model settings and the versions used to export them)"""
    path = model_path(MANIFEST)
    with _LOCK:
        if path not in _MANIFESTS:
            with open(path) as f:
                _MANIFESTS[path] = json.load(f)

    return _MANIFESTS[path]


def _ort():
    import onnxruntime
    return onnxruntime


def get_providers():
    env = os.environ.get(PROVIDERS_ENV)
    if env:
        return [p.strip() for p in env.split(",") if p.strip()]

    available = _ort().get_available_providers()
    return [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]


def _env_flag(name, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return v.strip().lower() not in ("0", "false", "no", "off")


CUDA_PROVIDER_OPTIONS = {
    # Image sizes change with every slide; an exhaustive cuDNN search would run for each new shape
    "cudnn_conv_algo_search": "HEURISTIC",
}


def _provider_list(providers):
    """Providers with options, for `InferenceSession`. The CUDA path is untested."""
    return [(p, dict(CUDA_PROVIDER_OPTIONS)) if p == "CUDAExecutionProvider" else p for p in providers]


def _n_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


@contextmanager
def thread_budget(n_jobs):
    """Use ``n_cpus // n_jobs`` intra-op threads per session while `n_jobs` jobs (threads)
    run models concurrently, to avoid oversubscribing the CPU. Sessions are cached per
    thread count, so this creates new sessions the first time a budget is used.
    """
    n_jobs = max(1, int(n_jobs))
    with _LOCK:
        prev = _THREAD_BUDGET[0]
        _THREAD_BUDGET[0] = max(1, _n_cpus() // n_jobs)
    try:
        yield _THREAD_BUDGET[0]
    finally:
        with _LOCK:
            _THREAD_BUDGET[0] = prev


def _intra_op_threads():
    env = os.environ.get(THREADS_ENV)
    if env:
        return max(1, int(env))
    budget = _THREAD_BUDGET[0]
    return budget if budget is not None else _n_cpus()


def get_session(rel_path):
    """Cached `onnxruntime.InferenceSession` for the model at `rel_path` in the model dir"""
    path = model_path(rel_path)
    providers = tuple(get_providers())
    n_threads = _intra_op_threads()
    key = (path, providers, n_threads)
    sess = _SESSIONS.get(key)
    if sess is None:
        with _LOCK:
            sess = _SESSIONS.get(key)
            if sess is None:
                ort = _ort()
                so = ort.SessionOptions()
                so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                so.intra_op_num_threads = n_threads
                so.inter_op_num_threads = 1
                # Shapes change with every image / keypoint count, so memory patterns don't help
                so.enable_mem_pattern = False
                arena = _arena_mode()
                if arena == "shared":
                    # One arena for all sessions (and threads) instead of one per session, which
                    # would each keep their peak allocation
                    _register_shared_arena(ort)
                    so.add_session_config_entry("session.use_env_allocators", "1")
                else:
                    so.enable_cpu_mem_arena = arena == "session"
                if not _env_flag(SPINNING_ENV, False):
                    # Spinning worker threads waste CPU when other work (or other sessions running
                    # concurrently in valis' worker threads) compete for the cores; that made
                    # LightGlue several times slower on a busy machine
                    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
                so.log_severity_level = 3
                sess = ort.InferenceSession(path, sess_options=so, providers=_provider_list(providers))
                _SESSIONS[key] = sess

    return sess


def _arena_mode():
    mode = os.environ.get(ARENA_ENV, "shared").strip().lower()
    if mode in ("0", "off", "false", "no", "none"):
        return "off"
    if mode not in ("shared", "session"):
        raise ValueError(f"{ARENA_ENV} must be 'shared', 'session' or 'off', not {mode!r}")
    return mode


_SHARED_ARENA = []


def _register_shared_arena(ort):
    with _LOCK:
        if not _SHARED_ARENA:
            mem_info = ort.OrtMemoryInfo("Cpu", ort.OrtAllocatorType.ORT_ARENA_ALLOCATOR, 0, ort.OrtMemType.DEFAULT)
            # max_mem=0: no limit; arena_extend_strategy=1: kSameAsRequested (grow by what is
            # needed, not by powers of 2); defaults for the initial chunk and dead bytes
            arena_cfg = ort.OrtArenaCfg(0, 1, -1, -1)
            ort.create_and_register_allocator(mem_info, arena_cfg)
            _SHARED_ARENA.append(arena_cfg)


_RUN_OPTIONS = []


def _run_options():
    if not _RUN_OPTIONS:
        ro = _ort().RunOptions()
        if _env_flag(SHRINK_ENV, True) and _arena_mode() != "off":
            # Return the arena's free memory to the OS after each run. Otherwise the memory used
            # by the largest LightGlue runs (attention matrices of several concurrent matches)
            # stays reserved for the rest of the registration
            ro.add_run_config_entry("memory.enable_memory_arena_shrinkage", "cpu:0")
        _RUN_OPTIONS.append(ro)

    return _RUN_OPTIONS[0]


def run(rel_path, feeds):
    """Run the model at `rel_path` (all outputs) with the cached session"""
    return get_session(rel_path).run(None, feeds, _run_options())


def clear_sessions():
    with _LOCK:
        _SESSIONS.clear()
        _MANIFESTS.clear()


# DISK #

def _nms(heatmap, window_size=5, cutoff=0.0):
    """Non-maximum suppression with the semantics of kornia's DISK `nms`
    (`max_pool2d(..., return_indices=True)` and `index == own index`): a pixel is kept
    if it is the first maximum of its window in raster order, and > `cutoff`.
    """
    r = window_size // 2
    h, w = heatmap.shape
    padded = np.pad(heatmap, r, mode="constant", constant_values=-np.inf)
    keep = heatmap > cutoff
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            nb = padded[r + dy:r + dy + h, r + dx:r + dx + w]
            if dy < 0 or (dy == 0 and dx < 0):
                keep &= heatmap > nb  # earlier in raster order: must be strictly smaller
            else:
                keep &= heatmap >= nb

    return keep


def disk_detect(image, n=None, window_size=5, score_threshold=0.0):
    """Detect and describe DISK features, like kornia's ``DISK.forward(image, n,
    pad_if_not_divisible=True)``.

    Parameters
    ----------
    image : ndarray
        (1, 3, H, W) float32 image

    n : int, optional
        Maximum number of keypoints

    Returns
    -------
    kp_xy : ndarray
        (N, 2) float32 keypoint positions (x, y)

    desc : ndarray
        (N, 128) float32 L2-normalized descriptors

    scores : ndarray
        (N,) detection log-probabilities
    """
    image = np.ascontiguousarray(image, dtype=np.float32)
    h, w = image.shape[2:]
    pd_h = (16 - h % 16) % 16
    pd_w = (16 - w % 16) % 16
    if pd_h or pd_w:
        image = np.pad(image, ((0, 0), (0, 0), (0, pd_h), (0, pd_w)))

    heatmap, descriptors = run(DISK_MODEL, {"image": image})
    heatmap = heatmap[0, 0, :h, :w]
    descriptors = descriptors[0, :, :h, :w]

    ys, xs = np.nonzero(_nms(heatmap, window_size=window_size, cutoff=score_threshold))
    logp = heatmap[ys, xs]
    if n is not None and len(logp) > 0:
        n_ = min(n + 1, len(logp))
        # kornia: torch.kthvalue(-logp, n_), keep logp > threshold, then the first n
        minus_threshold = np.partition(-logp, n_ - 1)[n_ - 1]
        mask = logp > -minus_threshold
        ys, xs, logp = ys[mask][:n], xs[mask][:n], logp[mask][:n]

    desc = descriptors[:, ys, xs].T
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(norm, 1e-12)
    kp_xy = np.stack([xs, ys], axis=1).astype(np.float32)

    return kp_xy, desc.astype(np.float32), logp


# LightGlue #

def laf_from_center_scale_ori(xy, scale=None, ori=None):
    """numpy version of `kornia.feature.laf_from_center_scale_ori`.

    Parameters
    ----------
    xy : ndarray
        (B, N, 2) centers

    scale : ndarray, optional
        (B, N, 1, 1) scales. Default 1

    ori : ndarray, optional
        (B, N, 1) orientations in degrees. Default 0

    Returns
    -------
    laf : ndarray
        (B, N, 2, 3) local affine frames
    """
    xy = np.asarray(xy)
    b, n = xy.shape[:2]
    dtype = xy.dtype if np.issubdtype(xy.dtype, np.floating) else np.float32
    if scale is None:
        scale = np.ones((b, n, 1, 1), dtype=dtype)
    if ori is None:
        ori = np.zeros((b, n, 1), dtype=dtype)
    a = np.deg2rad(ori[..., 0])
    cos_a, sin_a = np.cos(a), np.sin(a)
    rot = np.stack([np.stack([cos_a, -sin_a], -1), np.stack([sin_a, cos_a], -1)], -2)
    laf = np.concatenate([rot * scale, xy[..., None]], axis=-1)

    return laf.astype(dtype)


def _normalize_keypoints(kpts, hw):
    size = np.array([hw[1], hw[0]], dtype=np.float32)  # w, h
    shift = size / 2
    scale = size.max() / 2
    return ((kpts.astype(np.float32) - shift) / scale).astype(np.float32)


class LightGlueOrt(object):
    """LightGlue matcher on onnxruntime, called like `kornia.feature.LightGlueMatcher`
    but with numpy arrays.

    Reproduces kornia's CPU behaviour, including adaptive depth (early stopping) and
    adaptive width (point pruning, which kornia always applies on CPU). Stateless apart
    from the feature name, so it pickles; sessions come from the per-process cache.
    """

    def __init__(self, feature_name="disk"):
        self.feature_name = feature_name.lower()

    def _rel(self, name):
        return f"{LIGHTGLUE_DIR.format(self.feature_name)}/{name}"

    def _conf(self):
        key = f"lightglue_{self.feature_name}"
        manifest = get_manifest()
        if key not in manifest:
            raise ModelNotFoundError(_missing_model_msg(os.path.join(get_model_dir(), self._rel(""))))
        return manifest[key]

    def __call__(self, desc1, desc2, lafs1, lafs2, hw1=None, hw2=None):
        """Same arguments as `kornia.feature.LightGlueMatcher.forward`, as numpy arrays.

        Returns
        -------
        scores : ndarray
            (K, 1) match confidences (what kornia returns as "distances")

        idxs : ndarray
            (K, 2) int64 indices of the matched descriptors in desc1 and desc2
        """
        kp1 = np.asarray(lafs1)[0, :, :, 2]
        kp2 = np.asarray(lafs2)[0, :, :, 2]
        if hw1 is None:
            hw1 = kp1.max(axis=0)[::-1]
        if hw2 is None:
            hw2 = kp2.max(axis=0)[::-1]

        return self.match(kp1, desc1, hw1, kp2, desc2, hw2)

    def match(self, kp0, desc0, hw0, kp1, desc1, hw1):
        if len(desc0) < 2 or len(desc1) < 2:
            return np.empty((0, 1), dtype=np.float32), np.empty((0, 2), dtype=np.int64)

        conf = self._conf()
        n_layers = conf["n_layers"]
        thresholds = np.asarray(conf["confidence_thresholds"], dtype=np.float32)
        depth_conf = conf["depth_confidence"]
        width_conf = conf["width_confidence"]
        pruning_th = conf["pruning_keypoint_threshold"]
        do_early_stop = depth_conf > 0
        do_point_pruning = width_conf > 0

        k0 = _normalize_keypoints(np.asarray(kp0), hw0)
        k1 = _normalize_keypoints(np.asarray(kp1), hw1)
        if np.any(np.abs(k0) > 1) or np.any(np.abs(k1) > 1):
            raise ValueError("LightGlue keypoints must lie inside the image")

        d0, e0 = run(self._rel("encode.onnx"), {"keypoints": k0[None], "descriptors": np.asarray(desc0, dtype=np.float32)[None]})
        d1, e1 = run(self._rel("encode.onnx"), {"keypoints": k1[None], "descriptors": np.asarray(desc1, dtype=np.float32)[None]})

        m, n = len(k0), len(k1)
        ind0 = np.arange(m)
        ind1 = np.arange(n)
        min_matchability = np.float32(1 - width_conf)
        for i in range(n_layers):
            outs = run(self._rel(f"layer{i}.onnx"), {"desc0": d0, "desc1": d1, "enc0": e0, "enc1": e1})
            d0, d1 = outs[0], outs[1]
            if i == n_layers - 1:
                continue  # no early stopping or pruning after the last layer

            token0, token1, match0, match1 = outs[2:]
            if do_early_stop:
                confidences = np.concatenate([token0, token1], -1)
                n_unconfident = np.float32(np.count_nonzero(confidences < thresholds[i]))
                ratio_confident = np.float32(1.0) - n_unconfident / np.float32(m + n)
                if ratio_confident > np.float32(depth_conf):
                    break
            else:
                token0 = token1 = None

            if do_point_pruning and d0.shape[1] > pruning_th:
                keep0 = match0[0] > min_matchability
                if token0 is not None:  # low-confidence points are never pruned
                    keep0 |= token0[0] <= thresholds[i]
                keep0 = np.nonzero(keep0)[0]
                ind0, d0, e0 = ind0[keep0], d0[:, keep0], e0[..., keep0, :]
            if do_point_pruning and d1.shape[1] > pruning_th:
                keep1 = match1[0] > min_matchability
                if token1 is not None:
                    keep1 |= token1[0] <= thresholds[i]
                keep1 = np.nonzero(keep1)[0]
                ind1, d1, e1 = ind1[keep1], d1[:, keep1], e1[..., keep1, :]
            if d0.shape[1] < 2 or d1.shape[1] < 2:
                # Pruning left (almost) no points on one side: nothing to match, and the
                # ONNX graphs fail on empty inputs ("narrowing_error" in a Split node)
                return np.empty((0, 1), dtype=np.float32), np.empty((0, 2), dtype=np.int64)

        d0, d1 = np.ascontiguousarray(d0), np.ascontiguousarray(d1)
        m0, m1, max0 = run(self._rel("assign.onnx"), {"desc0": d0, "desc1": d1, "layer": np.array(i, dtype=np.int64)})
        m0, m1, max0 = m0[0], m1[0], max0[0]

        # kornia `filter_matches`
        mutual0 = np.arange(len(m0)) == m1[m0]
        mscores0 = np.where(mutual0, np.exp(max0), np.float32(0))
        valid0 = mutual0 & (mscores0 > np.float32(conf["filter_threshold"]))
        sel = np.nonzero(valid0)[0]
        idxs = np.stack([ind0[sel], ind1[m0[sel]]], axis=-1).astype(np.int64)
        scores = mscores0[sel].astype(np.float32).reshape(-1, 1)

        return scores, idxs
