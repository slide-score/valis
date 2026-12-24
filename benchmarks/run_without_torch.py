"""Run a Python script with torch, kornia, torchvision and einops made unimportable.

Proves that a code path does not need the optional ``torch`` extra:

    PYTHONPATH=. python benchmarks/run_without_torch.py benchmarks/bench_register.py --src ...

Any attempt to import a blocked module raises ImportError (libraries that import them
optionally fall back as if they were not installed). Attempts are listed on exit.
"""
import atexit
import importlib.abc
import os
import runpy
import sys

BLOCKED = ("torch", "kornia", "torchvision", "einops")
ATTEMPTS = []


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            ATTEMPTS.append(name)
            raise ImportError(f"import of {name} blocked by run_without_torch.py", name=name)
        return None


def _report():
    loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    print(f"[run_without_torch] blocked import attempts: {sorted(set(ATTEMPTS)) or 'none'}; "
          f"loaded blocked modules: {loaded or 'none'}", file=sys.stderr)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for m in list(sys.modules):
        if m.split(".")[0] in BLOCKED:
            sys.exit(f"{m} was imported before the blocker was installed")
    sys.meta_path.insert(0, _Blocker())
    atexit.register(_report)
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
