"""CUDA-Q angular benchmark backend (optional, lazy)."""

from __future__ import annotations

import math
from typing import Any, Optional

from .angular_metrics import benchmark_result


def _load():
    try:
        import cudaq  # type: ignore
        from qang.integrations import cudaq as qc
        return cudaq, qc, None
    except Exception as exc:  # pragma: no cover - env dependent
        return None, None, exc


def capabilities() -> dict[str, Any]:
    cudaq, qc, err = _load()
    if err:
        return {"backend": "cudaq", "available": False, "error": str(err), "targets": []}
    targets = []
    try:
        targets = qc.available_targets(include_unavailable=True)
    except Exception:
        pass
    current = None
    try:
        get_target = getattr(cudaq, "get_target", None)
        if callable(get_target):
            t = get_target()
            current = getattr(t, "name", str(t))
    except Exception:
        current = None
    return {"backend": "cudaq", "available": True, "error": None, "targets": targets, "current_target": current}


def run_angular_case(case: str = "ry_pi_3", shots: int = 4096, target: Optional[str] = None,
                     weight: Optional[int] = None) -> dict[str, Any]:
    cudaq, qc, err = _load()
    if err:
        return benchmark_result("cudaq", False, case, error=str(err), meta={"extra": "cudaq"})

    # Case: single-qubit RY(theta)|0>, ideal qg_Z = cos(theta).
    theta = math.pi / 3 if case == "ry_pi_3" else math.pi / 4
    ideal = [math.cos(theta)]
    try:
        kernel = cudaq.make_kernel()
        q = kernel.qalloc(1)
        kernel.ry(theta, q[0])
        kernel.mz(q)
        out = qc.run_qg(kernel, shots=shots, weight=weight, target=target)
        meta = dict(out.get("meta", {}))
        meta["case_theta"] = theta
        return benchmark_result("cudaq", True, case, qg_z=out.get("qg_z"), reference_qg_z=ideal,
                                shots=shots, time_s=meta.get("time_s"), kept_fraction=out.get("kept_fraction"),
                                meta=meta)
    except Exception as exc:  # pragma: no cover - env dependent
        return benchmark_result("cudaq", True, case, error=str(exc), meta={"target": target, "shots": shots})
