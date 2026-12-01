"""Internal helpers for optional GPU backends (CUDA-Q, cuQuantum). Not part of public API."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, asdict
from typing import Any, Optional


@dataclass
class GPUResult:
    backend: str
    target: Optional[str] = None
    n_qubits: Optional[int] = None
    shots: Optional[int] = None
    time_s: Optional[float] = None
    ok: bool = True
    error: Optional[str] = None

    def to_meta(self) -> dict:
        return asdict(self)


def optional_import(module: str, extra: str):
    try:
        return importlib.import_module(module), None
    except Exception as exc:  # pragma: no cover - depends on environment
        return None, ImportError(
            f"this optional GPU backend needs {module!r}. Install it with `pip install \"qang[{extra}]\"`. ({exc})"
        )


def normalize_qg_z(qg_z) -> list[float]:
    return [float(v) for v in qg_z]
