"""Lazy imports of optional dependencies.

PyTorch, kornia and torchvision are only needed by optional models (SuperPoint/SuperGlue,
DeDoDe, RAFT, and the `backend="torch"` option of `DiskFD`/`LightGlueMatcher`). They are
installed with the ``torch`` extra: ``pip install "valis-wsi[torch]"``. The default
registration runs DISK + LightGlue on onnxruntime (see `valis.ort_models`) and never
imports them.
"""
import importlib

TORCH_EXTRA_MODULES = ("torch", "kornia", "torchvision", "einops")

TORCH_EXTRA_MSG = ('{what} requires the optional dependency "{module}", which is not installed. '
                   'Install it with: pip install "valis-wsi[torch]"')


class LazyModule(object):
    """Module proxy that imports `name` on first attribute access.

    Raises an ImportError explaining how to install the ``torch`` extra if the
    module is missing.
    """

    def __init__(self, name, what=None):
        self._lazy_name = name
        self._lazy_what = what or "This feature"
        self._lazy_module = None

    def _load(self):
        if self._lazy_module is None:
            try:
                self._lazy_module = importlib.import_module(self._lazy_name)
            except ImportError as e:
                missing = (getattr(e, "name", None) or self._lazy_name).split(".")[0]
                if missing not in TORCH_EXTRA_MODULES:
                    raise
                raise ImportError(TORCH_EXTRA_MSG.format(what=self._lazy_what, module=missing)) from e

        return self._lazy_module

    def __getattr__(self, attr):
        if attr.startswith("_lazy_"):
            raise AttributeError(attr)
        return getattr(self._load(), attr)

    def __repr__(self):
        return f"<lazy module '{self._lazy_name}'>"


def require_torch(what):
    """Import torch, or raise an ImportError naming `what` and the ``torch`` extra."""
    return LazyModule("torch", what)._load()
