"""Verificación del capítulo 116: inferencia causal cuántica, límites y criterio de dos qubits.

Disparos muestreados con NumPy (sin hardware). Uso: python tools/verify_cap116.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from cqi_cap116 import classify_observational  # noqa: E402

from qang.causal import qang_causal_estimate, simulate_bloch_shots  # noqa: E402

I3 = np.eye(3)
BELL = np.diag([1.0, -1.0, 1.0])
ZZ = np.diag([0.0, 0.0, 1.0])
_AMP = np.diag([np.sqrt(0.7), np.sqrt(0.7), 0.7])
_PARTIAL = np.diag([np.sin(0.6), -np.sin(0.6), 1.0])

# nombre: (correlador exacto C, veredictos que no afirman nada falso)
CASES = {
    "directa_identidad": (I3, {"directa"}),
    "comun_Bell": (BELL, {"comun"}),
    "comun_clasica_Z": (ZZ, {"indeterminado"}),
    "sin_relacion": (0 * I3, {"indeterminado"}),
    "despolarizante_0.5": (0.5 * I3, {"directa", "indeterminado"}),
    "amortiguacion_0.3": (_AMP, {"directa", "indeterminado"}),
    "estado_parcial": (_PARTIAL, {"comun", "indeterminado"}),
    "werner_0.25": (0.25 * BELL, {"indeterminado"}),
    "mezcla_50_50": (0.5 * I3 + 0.5 * BELL, {"mezcla_u_otro"}),
    "70_directa_30_confusor": (0.7 * I3 + 0.3 * ZZ, {"mezcla_u_otro"}),
}


def v018_rates(r: float, shots: int, reps: int = 400) -> dict[str, float]:
    """Etiquetas de qang.causal cuando la intervención no hace nada (r0 = r1)."""
    v = (0.6 * r, 0.0, 0.8 * r)
    tally: Counter[str] = Counter()
    for s in range(reps):
        c0 = simulate_bloch_shots(*v, shots=shots, seed=2 * s + 1)
        c1 = simulate_bloch_shots(*v, shots=shots, seed=2 * s + 2)
        tally[qang_causal_estimate(c0, c1, n_boot=500, seed=s)["code"]] += 1
    return {k: n / reps for k, n in sorted(tally.items())}


def two_qubit_rates(name: str, shots: int, calibrated: bool, reps: int = 200) -> dict[str, int]:
    c = CASES[name][0]
    tally: Counter[str] = Counter()
    for r in range(reps):
        rng = np.random.default_rng(10_000 + r)
        tot = np.full((3, 3), shots)
        k = rng.binomial(tot, np.clip((1 + c) / 2, 0, 1))
        res = classify_observational(k, tot, n_boot=1000, seed=r, calibrated=calibrated)
        tally[res["verdict"]] += 1
    return dict(tally)


# Cifras impresas en las tablas del capitulo 116 (semillas fijas).
BOOK_V018_COHERENT = {"r1.0_n256": 0.350, "r0.6_n256": 0.903, "r0.3_n1024": 0.910, "r0.15_n4096": 0.968}
BOOK_CALIBRATED = {  # fraccion de veredictos correctos con 256, 2048 y 8192 disparos
    "directa_identidad": (0.975, 0.985, 0.980),
    "comun_Bell": (0.980, 0.995, 0.990),
    "estado_parcial": (0.960, 0.985, 0.975),
    "amortiguacion_0.3": (1.000, 1.000, 1.000),
    "comun_clasica_Z": (0.955, 0.945, 0.935),
    "werner_0.25": (1.000, 1.000, 1.000),
    "mezcla_50_50": (1.000, 1.000, 1.000),
    "70_directa_30_confusor": (0.020, 0.020, 0.040),
}


def check_chapter_tables(out: dict) -> None:
    for key, printed in BOOK_V018_COHERENT.items():
        computed = out[f"v018_nulo_{key}"].get("coherent", 0.0)
        assert abs(computed - printed) <= 5e-4 + 1e-12, (key, computed, printed)
    for name, row in BOOK_CALIBRATED.items():
        for shots, printed in zip((256, 2048, 8192), row):
            tally = out[f"calibrado_{name}_{shots}"]
            computed = sum(tally.get(v, 0) for v in CASES[name][1]) / sum(tally.values())
            assert abs(computed - printed) <= 5e-4 + 1e-12, (name, shots, computed, printed)


def main() -> None:
    out: dict[str, object] = {}
    for r, n in ((1.0, 256), (0.6, 256), (0.3, 1024), (0.15, 4096)):
        out[f"v018_nulo_r{r}_n{n}"] = v018_rates(r, n)
        print(f"v0.18 nulo r={r} shots={n}: {out[f'v018_nulo_r{r}_n{n}']}")
    for n in (256, 2048, 8192):
        for name, (_, ok) in CASES.items():
            for label, cal in (("inicial", False), ("calibrado", True)):
                tally = two_qubit_rates(name, n, cal)
                out[f"{label}_{name}_{n}"] = tally
                acc = sum(tally.get(v, 0) for v in ok) / 200
                print(f"{n:5d} {name:24s} {label:9s} ok={acc:.3f} {tally}")
    check_chapter_tables(out)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "cap116_born.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("verify_cap116: OK (tablas del capitulo reproducidas)")


if __name__ == "__main__":
    main()
