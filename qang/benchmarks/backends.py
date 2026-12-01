"""Optional angular benchmark backends. NVIDIA backends are lazy and capability-gated."""

from __future__ import annotations

import importlib
from typing import Any


BACKENDS = {
    "cudaq": {"extra": "cudaq", "module": "qang.benchmarks.backends_cudaq"},
    "custatevec": {"extra": "cuquantum", "module": "qang.benchmarks.backends_cuquantum"},
    "cutensornet": {"extra": "cuquantum", "module": "qang.benchmarks.backends_cuquantum"},
}


def available_backends() -> list[str]:
    return list(BACKENDS)


def load_backend(name: str):
    spec = BACKENDS.get(name)
    if spec is None:
        return None, f"unknown backend {name!r}; known: {available_backends()}"
    try:
        mod = importlib.import_module(spec["module"])
    except Exception as exc:  # pragma: no cover - depends on env
        return None, f"backend {name!r} unavailable: install `qang[{spec['extra']}]` if supported. ({exc})"
    return mod, None


def capability(name: str) -> dict[str, Any]:
    mod, err = load_backend(name)
    if err:
        return {"backend": name, "available": False, "error": err}
    cap = getattr(mod, "capabilities", None)
    if callable(cap):
        data = cap()
        if name in ("custatevec", "cutensornet"):
            sub = (data.get("submodules") or {}).get(name, {})
            return {"backend": name, "available": bool(sub.get("available")), "error": sub.get("error"), "details": data}
        return data
    return {"backend": name, "available": False, "error": "backend has no capabilities()"}
