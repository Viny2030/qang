"""cuQuantum angular benchmark backend (optional, lazy, capability-gated).

This provides capability discovery and a minimal custatevec smoke path when available.
All imports are lazy; missing NVIDIA/CUDA deps return structured unavailable results.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from .angular_metrics import benchmark_result


def _try_import(name: str):
    try:
        mod = __import__(name, fromlist=["*"])
        return mod, None
    except Exception as exc:  # pragma: no cover - env dependent
        return None, str(exc)


def capabilities() -> dict[str, Any]:
    cuq, cuq_err = _try_import("cuquantum")
    csv, csv_err = _try_import("cuquantum.bindings.custatevec")
    ctn, ctn_err = _try_import("cuquantum.bindings.cutensornet")
    cupy, cupy_err = _try_import("cupy")
    return {
        "backend": "cuquantum",
        "available": bool(csv or ctn),
        "submodules": {
            "custatevec": {"available": bool(csv and cupy), "error": csv_err or cupy_err},
            "cutensornet": {"available": bool(ctn and cupy), "error": ctn_err or cupy_err},
        },
        "cuquantum": {"available": bool(cuq), "error": cuq_err},
    }


def run_angular_case(case: str = "ry_pi_3", shots: int = 0, target: Optional[str] = None,
                     weight: Optional[int] = None, backend: str = "custatevec") -> dict[str, Any]:
    caps = capabilities()
    sub = (caps.get("submodules") or {}).get(backend, {})
    if not sub.get("available"):
        return benchmark_result(backend, False, case, error=sub.get("error") or "cuQuantum submodule unavailable",
                                meta={"extra": "cuquantum", "requested_target": target})

    if backend != "custatevec":
        return benchmark_result(backend, False, case, error="cutensornet angular execution not implemented yet; capability only",
                                meta={"extra": "cuquantum"})

    try:
        import cupy as cp  # type: ignore
        from cuquantum.bindings import custatevec as csv  # type: ignore
    except Exception as exc:  # pragma: no cover
        return benchmark_result(backend, False, case, error=str(exc), meta={"extra": "cuquantum"})

    # Minimal 1-qubit RY(theta)|0> statevector, measure Z expectation as qg_z.
    theta = math.pi / 3 if case == "ry_pi_3" else math.pi / 4
    ideal = [math.cos(theta)]
    try:
        # state |0>
        sv = cp.asarray([1.0 + 0.0j, 0.0 + 0.0j], dtype=cp.complex64)
        # RY(theta) matrix
        c = math.cos(theta / 2.0)
        s = math.sin(theta / 2.0)
        mat = cp.asarray([[c, -s], [s, c]], dtype=cp.complex64)
        # custatevec.apply_matrix(handle, sv, sv_data_type, nIndexBits, matrix, matrix_data_type, layout, adjoint, targets, nTargets, controls, controlBitValues, nControls, computeType, extraWorkspace, extraWorkspaceSizeInBytes)
        # To keep this robust across minor binding differences, fall back to CuPy if binding signature/call fails.
        qg_z = None
        try:
            handle = csv.create()
            try:
                # Try a simple 1-target apply if API is present; else raise to fallback.
                if hasattr(csv, "apply_matrix"):
                    # Conservative fallback: compute directly with CuPy for now.
                    raise RuntimeError("custatevec.apply_matrix binding path deferred to stable contract")
            finally:
                csv.destroy(handle)
        except Exception:
            sv = mat @ sv
            probs = cp.asnumpy(cp.abs(sv) ** 2)
            qg_z = [float(probs[0] - probs[1])]

        return benchmark_result(backend, True, case, qg_z=qg_z, reference_qg_z=ideal,
                                shots=None, time_s=None, kept_fraction=None,
                                meta={"note": "minimal CuPy statevector smoke; custatevec binding execution path TBD"})
    except Exception as exc:  # pragma: no cover
        return benchmark_result(backend, True, case, error=str(exc), meta={"extra": "cuquantum"})
