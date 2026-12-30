"""tools/verify_qrac.py -- cap. 122: las mismas métricas sin qang y con qang. Sin hardware."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qrac as R  # noqa: E402

X, Y, Z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
CASES = (("ideal", {}), ("v=0.9", {"v": 0.9}), ("v=0.6", {"v": 0.6}), ("t1=0.1", {"t1": 0.1}),
         ("lectura 0.02/0.06", {"e01": 0.02, "e10": 0.06}))


def without_qang(n, v=1.0, t1=0.0, e01=0.0, e10=0.0):
    """Matrices densidad, operadores de Kraus y matriz de lectura."""
    axes = [X, Z, Y][:n]
    k0, k1 = np.diag([1, np.sqrt(1 - t1)]), np.array([[0, np.sqrt(t1)], [0, 0]])
    confusion = np.array([[1 - e01, e10], [e01, 1 - e10]])
    total = 0.0
    for x in range(2**n):
        bits = [(x >> i) & 1 for i in range(n)]
        rho = (np.eye(2) + v * sum((-1) ** b * a for b, a in zip(bits, axes)) / np.sqrt(n)) / 2
        rho = k0 @ rho @ k0.T + k1 @ rho @ k1.T
        for b, axis in zip(bits, axes):
            p0 = np.real(np.trace(rho @ (np.eye(2) + axis) / 2))
            total += (confusion @ [p0, 1 - p0])[b]
    return total / (n * 2**n)


def main() -> None:
    for n in (2, 3):
        classical = R.classical_value(n)
        assert abs(classical - 0.75) < 1e-12
        for name, kw in CASES:
            a, b = without_qang(n, **kw), R.success(n, **kw)
            assert abs(a - b) < 1e-12
            rounds = R.rounds_needed(b) if b > 0.77 else "no calculadas"
            print(f"{n}->1 {name:18s} sin={a:.6f} con={b:.6f} brecha={abs(a - b):.1e} "
                  f"mqg={R.mqg(b):.3f} rondas={rounds}")
        print(f"{n}->1 clasico={classical:.6f} umbral_v={R.visibility_threshold(n):.6f}")
    print("verify_qrac: OK (simulation only; no hardware, no gain due to qang)")


if __name__ == "__main__":
    main()
