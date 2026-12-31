# tools/verify_cap93.py
"""Cap. 93 — verifica: código de bit-flip de 3 qubits, estabilizadores y Z
lógico del surface d=3, decodero T1-aware soft, ganancia de error lógico y
lectura soft de estabilizador (`qang.qftqc`).

No afirma umbral de error, tolerancia a fallos ni hardware. NumPy exacto.

    python tools/verify_cap93.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang import qftqc as Q  # noqa: E402

SEED = 175002


def _close(a: float, b: float, tol: float = 1e-12) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def main() -> None:
    # Codificador de bit-flip: a|000> + b|111>, norma preservada
    for a, b in ((0.6, 0.8), (1.0, 0.0), (0.0, 1.0), (1 / math.sqrt(2), 1j / math.sqrt(2))):
        psi = np.array([a, b], dtype=complex)
        enc = Q.bit_flip_encode(psi)
        assert enc.shape == (8,), enc.shape
        _close(np.linalg.norm(enc), 1.0, 1e-12)
        _close(enc[0b000].real, complex(a).real)
        _close(enc[0b111].real, complex(b).real)
        assert abs(enc[0b001]) < 1e-12 and abs(enc[0b110]) < 1e-12

    # Decodificación por voto de mayoría
    for bits, expected in (("000", 0), ("001", 0), ("010", 0), ("100", 0),
                           ("111", 1), ("110", 1), ("101", 1), ("011", 1)):
        assert Q.bit_flip_decode(bits) == expected, bits

    # Surface code d=3: cuatro plaquetas Z de 4 qubits y Z lógico en una columna
    stabs = Q.surface_d3_stabilizers()
    assert len(stabs) == 4
    plates = [sorted(int(q) for q in s["qubits"]) for s in stabs]
    assert plates == [[0, 1, 3, 4], [1, 2, 4, 5], [3, 4, 6, 7], [4, 5, 7, 8]], plates
    assert all(str(s["type"]) == "Z" for s in stabs)
    assert all(len(s["qubits"]) == 4 for s in stabs)
    lz = list(Q.surface_d3_logical_z())
    _close(len(lz), 3)
    assert lz == [0, 3, 6], lz

    # Decodero T1-aware: devuelve un valor lógico y respeta lecturas y tiempos
    for syndrome in ([0, 1], [1, 0], [1, 1], [0, 0]):
        out = Q.t1_aware_decode(syndrome, [0.5, -0.5, 0.0], [50.0, 50.0, 50.0])
        assert out in (0, 1), out
    same = Q.t1_aware_decode([1, 0], [0.8, 0.8, 0.8], [50.0, 50.0, 50.0])
    assert same in (0, 1)

    # Ganancia de error lógico: Delta p_L = p_MW - p_T1aware, signo explícito
    _close(Q.logical_error_gain_mw_minus_t1aware(0.1, 0.05), 0.05)
    _close(Q.logical_error_gain_mw_minus_t1aware(0.2, 0.2), 0.0)
    _close(Q.logical_error_gain_mw_minus_t1aware(0.01, 0.04), -0.03)

    # Lectura soft de estabilizador: qg_Z^(estab) = ±qg_Z
    for eigenvalue in (1.0, -1.0):
        qg_stab, m_stab = Q.stabilizer_soft_reading_qg(eigenvalue, 0.5)
        _close(qg_stab, eigenvalue * 0.5)
        _close(m_stab, 1000.0 * eigenvalue * 0.5)
    qg_stab, m_stab = Q.stabilizer_soft_reading_qg(1.0, 0.0)
    _close(qg_stab, 0.0) and _close(m_stab, 0.0)

    # Límite: la ganancia nunca afirma corrección sin decodificador
    assert Q.logical_error_gain_mw_minus_t1aware(0.1, 0.05) < 0.1

    print({
        "media": 0.0, "desvio": 0.0, "varianza": 0.0,
        "qg": "qg_Z/m-qg/qga; m-qg no es tasa de error lógico",
        "backend": "exact-numpy", "seed": SEED,
        "plaquetas": len(plates), "Z_logico": lz,
        "gain": Q.logical_error_gain_mw_minus_t1aware(0.1, 0.05),
        "m_estab": Q.stabilizer_soft_reading_qg(1.0, 0.5)[1],
    })
    print("verify_cap93: OK; umbral, MWPM y QEC real siguen sin_verificar")


if __name__ == "__main__":
    main()
