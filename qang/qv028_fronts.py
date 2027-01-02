"""qang.qv028_fronts - ganancia de sesgo del punto drag-free en m-qg (corrige v021/T04)."""
from __future__ import annotations

from typing import Dict

from .qecho import drag_free_point, readout_affine

__all__ = ["FRONT_FUNCS", "t01_drag_free_point_error"]


def t01_drag_free_point_error(e01: float = 0.03, e10: float = 0.02, m_probe: float = 200.0) -> Dict:
    """Error de lectura en ``m_probe`` menos el error en el punto fijo, en m-qg.

    Parameters
    ----------
    e01, e10 : float
        Probabilidades de error de lectura.
    m_probe : float
        Lectura de prueba en m-qg.
    """
    m_star = drag_free_point(e01, e10)
    error_probe = abs(readout_affine(m_probe, e01, e10) - m_probe)
    error_star = abs(readout_affine(m_star, e01, e10) - m_star)
    return {
        "program": "qang-v028",
        "topic": "T01",
        "value": float(error_probe - error_star),
        "unit": "m-qg",
        "m_star": float(m_star),
        "backend": "exact",
    }


FRONT_FUNCS = {"T01": t01_drag_free_point_error}
