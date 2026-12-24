"""Run a script as if VALIS's optional / removed dependencies were not installed.

    python benchmarks/block_optional_deps.py benchmarks/bench_register.py --src ...

Imports of the blocked top-level modules raise ImportError. Override the list
with BLOCKED_MODULES="jpype,scyjava,..." (comma-separated).
"""
import importlib.abc
import os
import runpy
import sys

DEFAULT_BLOCKED = "jpype,_jpype,scyjava,aicspylibczi,bs4,lxml,ome_types"
BLOCKED = {m for m in os.environ.get("BLOCKED_MODULES", DEFAULT_BLOCKED).split(",") if m}


class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"{fullname} is blocked by block_optional_deps.py")
        return None


for name in list(sys.modules):
    if name.split(".")[0] in BLOCKED:
        del sys.modules[name]
sys.meta_path.insert(0, _Blocker())

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    print(f"[block_optional_deps] blocking: {sorted(BLOCKED)}", flush=True)
    runpy.run_path(script, run_name="__main__")
    leaked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    assert not leaked, f"blocked modules were imported: {leaked}"
