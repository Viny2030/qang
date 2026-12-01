"""
qang.integrations.cudaq - qang on NVIDIA CUDA-Q (book, chapter 32).

CUDA-Q runs the same circuits on CPU and NVIDIA GPU simulators (``cudaq.set_target("nvidia")``) and on hardware
providers. This module adds the qang rotation to its kernel builder and reads its sample results:

  * ``rqang(kernel, qubit, qg)``        ``kernel.ry(arccos(qg), qubit)`` on a ``cudaq.make_kernel()`` builder;
  * ``canonical_counts(result)``        {(b_0, ..., b_{n-1}): count} from a ``cudaq.SampleResult``
                                        (CUDA-Q bitstrings put qubit 0 first);
  * ``qg_readout(result, weight)``      qg_Z profile, and the filtered profile with its kept fraction.
  * ``available_targets()``             targets exposed by the installed CUDA-Q build (capability helper).
  * ``run_qg(...)``                     sample a kernel and return qg readout + backend metadata.

CUDA-Q ships wheels for Linux (and WSL on Windows) and macOS, not for native Windows.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from . import require
from ._gpu import GPUResult, normalize_qg_z
from ._sdk import readout, theta_from_qg

cudaq = require("cudaq", "cudaq")

__all__ = [
    "rqang",
    "canonical_counts",
    "qg_readout",
    "available_targets",
    "has_target",
    "set_target_safe",
    "run_qg",
]


def rqang(kernel, qubit, qg: float):
    kernel.ry(theta_from_qg(qg), qubit)
    return kernel


def canonical_counts(result) -> dict:
    return {tuple(int(b) for b in bits): int(c) for bits, c in result.items()}


def qg_readout(result, weight: Optional[int] = None) -> dict:
    return readout(canonical_counts(result), weight)


def _target_name(target: Any) -> str:
    if target is None:
        return ""
    if isinstance(target, str):
        return target
    return str(getattr(target, "name", target))


def available_targets(include_unavailable: bool = False) -> list[str]:
    """Return CUDA-Q target names. Falls back defensively across CUDA-Q API versions."""
    get_targets = getattr(cudaq, "get_targets", None)
    if callable(get_targets):
        try:
            targets = get_targets(include_unavailable=include_unavailable)
        except TypeError:
            targets = get_targets()
        return [_target_name(t) for t in targets]
    get_target = getattr(cudaq, "get_target", None)
    if callable(get_target):
        try:
            return [_target_name(get_target())]
        except Exception:
            return []
    return []


def has_target(name: str, include_unavailable: bool = False) -> bool:
    fn = getattr(cudaq, "has_target", None)
    if callable(fn):
        try:
            return bool(fn(name, include_unavailable=include_unavailable))
        except TypeError:
            try:
                return bool(fn(name))
            except Exception:
                pass
    return name in available_targets(include_unavailable=include_unavailable)


def set_target_safe(target: str, **kwargs: Any):
    """Set CUDA-Q target with an actionable error when unavailable."""
    if target and not has_target(target, include_unavailable=True):
        names = available_targets(include_unavailable=True)
        hint = f" Available targets: {names}." if names else ""
        raise ValueError(f"CUDA-Q target {target!r} is not known to this CUDA-Q build.{hint}")
    try:
        cudaq.set_target(target, **kwargs)
    except Exception as exc:  # pragma: no cover - environment/GPU dependent
        raise RuntimeError(
            f"Could not set CUDA-Q target {target!r}. Check CUDA-Q installation, GPU/driver, and target support."
        ) from exc
    return target


def run_qg(kernel, *kernel_args, shots: int = 1024, weight: Optional[int] = None, target: Optional[str] = None,
           target_kwargs: Optional[dict] = None, **sample_kwargs: Any) -> dict:
    """Sample a CUDA-Q kernel and return qg readout plus backend metadata.

    This is additive and does not change `rqang`/`canonical_counts`/`qg_readout`.
    """
    if target is not None:
        set_target_safe(target, **(target_kwargs or {}))
    t0 = time.perf_counter()
    result = cudaq.sample(kernel, *kernel_args, shots_count=int(shots), **sample_kwargs)
    dt = time.perf_counter() - t0
    out = qg_readout(result, weight=weight)
    out["qg_z"] = normalize_qg_z(out["qg_z"])
    if "filtered_qg_z" in out:
        out["filtered_qg_z"] = normalize_qg_z(out["filtered_qg_z"])
    meta = GPUResult(
        backend="cudaq",
        target=target or _target_name(getattr(cudaq, "get_target", lambda: "")()),
        n_qubits=len(out["qg_z"]),
        shots=int(shots),
        time_s=dt,
        ok=True,
    ).to_meta()
    out["meta"] = meta
    return out
