"""tools/verify_qfingerprint.py -- cap. 123: las mismas métricas sin qang y con qang."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qfingerprint as F  # noqa: E402
from qang import qfalsify  # noqa: E402

N, M, SEED = 10, 64, 175006


def without_qang(overlap_states, v, e01, e10):
    """SWAP test por matriz densidad."""
    a, b = overlap_states
    rho = [v * np.outer(s, s) + (1 - v) * np.eye(M) / M for s in (a, b)]
    p = 0.5 * (1 + np.trace(rho[0] @ rho[1]))
    return (1 - e01) * p + e10 * (1 - p)


def main() -> None:
    g = F.random_code(N, M, SEED)
    words = np.array([F.codeword(g, x) for x in range(2**N)])
    states = (-1.0) ** words / np.sqrt(M)
    eps = F.max_overlap(g)
    overlaps = np.abs(states[1:] @ states[0])
    assert abs(eps - overlaps.max()) < 1e-12
    worst = (states[0], states[1 + int(np.argmax(overlaps))])
    print(f"n={N} m={M} solapamiento maximo={eps:.6f}")
    for v, e in ((1.0, 0.0), (0.95, 0.0), (0.9, 0.02), (0.7, 0.02)):
        row = []
        for label, pair in (("iguales", (states[0], states[0])), ("distintas", worst)):
            a = without_qang(pair, v, e, e)
            b = F.accept_probability(1.0 if label == "iguales" else eps, M, v, e, e)
            assert abs(a - b) < 1e-12
            row.append(f"{label}: sin={a:.6f} con={b:.6f}")
        eq = F.accept_probability(1.0, M, v, e, e)
        diff = F.accept_probability(eps, M, v, e, e)
        k = qfalsify.shots_for_power(diff, eq)
        print(f"v={v:.2f} e={e:.2f} {row[0]} | {row[1]} | rondas={k} qubits={F.qubits(M, k)} bits_clasicos={N}")
    print("verify_qfingerprint: OK (simulation only; no hardware, no gain at this size)")


if __name__ == "__main__":
    main()
