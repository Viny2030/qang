"""tools/verify_qsat.py -- cap. 124: las mismas métricas sin qang y con qang."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qsat as S  # noqa: E402
from qang.qcolor import apply_readout  # noqa: E402

N, M, SEED, SHOTS = 8, 34, 175006, 4000


def main() -> None:
    f = S.random_formula(N, M, SEED)
    cost = S.satisfied(N, f)
    best = cost.max()
    _, phase, mix = max((S.run_qaoa(N, f, a, b) @ cost, a, b)
                        for a in range(0, 500, 20) for b in range(0, 500, 20))
    ideal = S.run_qaoa(N, f, phase, mix)
    print(f"n={N} clausulas={M} optimo={best:.0f} azar={M * 7 / 8:.3f} angulos=({phase},{mix}) "
          f"ideal={ideal @ cost:.6f} P_opt={ideal[cost == best].sum():.6f}")
    bits = (np.arange(2**N)[:, None] >> np.arange(N)) & 1
    for e in (0.01, 0.05):
        noisy = apply_readout(ideal, e, e)
        counts = np.random.default_rng(SEED).multinomial(SHOTS, noisy / noisy.sum())
        freq = counts / SHOTS
        for label, p in (("exacto", noisy), (f"{SHOTS} disparos", freq)):
            # sin qang: cada correlador <Z_S> dividido por (1-2e)^|S| con NumPy puro
            corr = S.correlators(p, N, f)
            mine = {s: (p @ np.prod(1 - 2 * bits[:, list(s)], axis=1)) / (1 - 2 * e) ** len(s) for s in corr}
            a = S.expected_from_correlators(mine, f)
            b = S.expected_from_correlators(S.correct_correlators(corr, e), f)
            assert abs(a - b) < 1e-9
            print(f"e={e:.2f} {label:14s} crudo={p @ cost:.6f} corregido sin={a:.6f} con={b:.6f} "
                  f"brecha={abs(a - b):.1e}")
    print("verify_qsat: OK (simulation only; no hardware, no gain over brute force)")


if __name__ == "__main__":
    main()
