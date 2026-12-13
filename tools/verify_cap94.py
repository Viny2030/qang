# tools/verify_cap94.py
"""Cap. 94 — verifica: par de Bell, intercambio de entrelazamiento, fidelidad,
correlador qg_ZZ y fracción de heralding (`qang.qinternet`).

No afirma ventaja de repetidor, memoria cuántica ni hardware. NumPy exacto.

    python tools/verify_cap94.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang import qinternet as QI  # noqa: E402

SEED = 175002


def _close(a: float, b: float, tol: float = 1e-9) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def main() -> None:
    # Par de Bell |Phi+> normalizado
    phi = QI.bell_pair()
    phi = np.asarray(phi, dtype=complex).reshape(-1)
    assert phi.shape == (4,), phi.shape
    _close(np.linalg.norm(phi), 1.0)
    _close(abs(phi[0]) ** 2, 0.5)
    _close(abs(phi[3]) ** 2, 0.5)
    assert abs(phi[1]) < 1e-12 and abs(phi[2]) < 1e-12

    # Correlador qg_ZZ: +1 para |Phi+>, -1 para |01>
    _close(QI.qg_zz_correlator(phi), 1.0)
    _close(QI.qg_zz_correlator(np.array([0, 1, 0, 0], complex)), -1.0)
    # Z⊗Z es invariante bajo fase global
    _close(QI.qg_zz_correlator(1j * phi), 1.0)

    # Intercambio: dos |Phi+> dan |Phi+> en (A,D) con fidelidad 1
    psi_ad = np.asarray(QI.entanglement_swapping(phi, phi), dtype=complex).reshape(-1)
    assert psi_ad.shape == (4,), psi_ad.shape
    _close(np.linalg.norm(psi_ad), 1.0)
    _close(QI.qg_zz_correlator(psi_ad), 1.0)
    fidelity = QI.swapped_bell_fidelity(psi_ad)
    _close(fidelity, 1.0, 1e-9)
    # Fidelidad es el solapamiento al cuadrado y está en [0, 1]
    overlap = abs(np.vdot(phi, psi_ad)) ** 2
    _close(fidelity, overlap, 1e-9)
    assert -1e-12 <= fidelity <= 1.0 + 1e-12

    # Intercambio con un par localmente rotado: fidelidad baja pero sigue acotada
    rx = np.array([[0, -1j], [-1j, 0]], complex)
    rotated = np.kron(np.eye(2), rx) @ phi
    psi_rot = QI.entanglement_swapping(rotated, phi)
    f_rot = QI.swapped_bell_fidelity(psi_rot)
    assert 0.0 - 1e-12 <= f_rot <= 1.0 + 1e-12
    assert f_rot < 1.0 - 1e-6

    # Fracción mantenida de heralding: N_efectivo = p * N
    _close(QI.kept_fraction_heralding(0.8), 0.8)
    _close(QI.kept_fraction_heralding(1.0), 1.0)
    _close(QI.kept_fraction_heralding(0.0), 0.0)
    assert QI.kept_fraction_heralding(0.3) <= QI.kept_fraction_heralding(0.7)

    print({
        "media": 0.0, "desvio": 0.0, "varianza": 0.0,
        "qg": "qg_Z/qg_ZZ/m-qg; m-qg no es métrica de red",
        "backend": "exact-numpy", "seed": SEED,
        "fidelidad": round(float(fidelity), 12),
        "qg_ZZ": round(float(QI.qg_zz_correlator(phi)), 12),
        "mantenido": QI.kept_fraction_heralding(0.8),
        "fidelidad_rotada": round(float(f_rot), 6),
    })
    print("verify_cap94: OK; repetidores, memoria y hardware siguen sin_verificar")


if __name__ == "__main__":
    main()
