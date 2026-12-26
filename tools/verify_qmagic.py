"""tools/verify_qmagic.py -- cuadrado mágico (cap. 119): valores, umbrales y rondas.

Simulación exacta y con semilla; sin hardware.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qfalsify  # noqa: E402
from qang import qmagic as M  # noqa: E402

SEED = 175006


def main() -> None:
    assert abs(M.classical_value() - M.CLASSICAL_WIN) < 1e-15
    assert abs(M.win_probability() - 1.0) < 1e-12
    gap = max(abs(M.win_probability(v, e) - M.win_probability_formula(v, e))
              for v in (1.0, 0.95, 0.9, 0.5) for e in (0.0, 0.01, 0.05))
    assert gap < 1e-12
    print(f"classical=8/9 ({M.mqg(M.CLASSICAL_WIN):.3f} m-qg) quantum=1 (1000 m-qg) formula_gap={gap:.1e}")
    print(f"thresholds: v={M.visibility_threshold():.6f} e={M.readout_threshold():.6f} "
          f"gamma={M.t1_threshold():.6f}")
    for v in (1.0, 0.95, 0.9):
        p = M.win_probability(v)
        print(f"v={v:.2f} p={p:.6f} mqg={M.mqg(p):.3f} rounds={M.rounds_needed(p)}")
    for v in (0.95, 0.80):
        prediction = {"claim": "p>8/9", "n": 127, "alpha": 0.05, "v": v, "seed": SEED}
        wins = M.simulate_rounds(127, v=v, seed=SEED)
        print(f"sim v={v:.2f} wins={wins}/127 decision={M.evaluate_rounds(wins, 127)} "
              f"hash={qfalsify.register(prediction)[:16]}")
    print("verify_qmagic: OK (simulation only; no hardware, no nonlocality claim)")


if __name__ == "__main__":
    main()
