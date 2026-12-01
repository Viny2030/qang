"""NumPy-only angular benchmark metrics over canonical qg outputs."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from ..interop import canonical_counts, qg_z_profile


def _as_qg_z(qg_z=None, counts=None) -> np.ndarray:
    if qg_z is not None:
        return np.asarray(qg_z, dtype=float)
    if counts is None:
        raise ValueError("provide qg_z or counts")
    canon = counts if isinstance(next(iter(counts)), tuple) else canonical_counts(counts)
    return np.asarray([q for q, _ in qg_z_profile(canon)], dtype=float)


def angular_metrics(qg_z=None, counts=None, reference_qg_z=None, shots: Optional[int] = None,
                    time_s: Optional[float] = None, kept_fraction: Optional[float] = None) -> dict[str, Any]:
    q = _as_qg_z(qg_z=qg_z, counts=counts)
    clipped = np.clip(q, -1.0, 1.0)
    out: dict[str, Any] = {
        "qg_z": q.tolist(),
        "mqg": (1000.0 * q).tolist(),
        "qang_angle_deg": (np.degrees(np.arccos(clipped))).tolist(),
        "shots": shots,
        "time_s": time_s,
        "kept_fraction": kept_fraction,
    }
    if reference_qg_z is not None:
        ref = np.asarray(reference_qg_z, dtype=float)
        if ref.shape != q.shape:
            raise ValueError("reference_qg_z shape must match qg_z")
        err = np.abs(q - ref)
        out["reference_qg_z"] = ref.tolist()
        out["mae_mqg"] = float(1000.0 * err.mean())
        out["max_abs_mqg"] = float(1000.0 * err.max())
    return out


def benchmark_result(backend: str, available: bool, case: str, qg_z=None, counts=None, reference_qg_z=None,
                     shots: Optional[int] = None, time_s: Optional[float] = None,
                     kept_fraction: Optional[float] = None, meta: Optional[dict] = None,
                     error: Optional[str] = None) -> dict[str, Any]:
    res: dict[str, Any] = {
        "backend": backend,
        "case": case,
        "available": bool(available),
        "error": error,
        "meta": dict(meta or {}),
    }
    if not available or error is not None or (qg_z is None and counts is None):
        return res
    res["metrics"] = angular_metrics(qg_z=qg_z, counts=counts, reference_qg_z=reference_qg_z,
                                     shots=shots, time_s=time_s, kept_fraction=kept_fraction)
    return res
