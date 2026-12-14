"""P3/medida (simulado, evidencia toy): w1_1d (sin_verificar en catalogo).

Wasserstein-1 1D empirica entre distribuciones de lecturas qg (sinteticas).
Control: misma distribucion -> W1~0. Separacion declarada -> W1>0.
Sin datos reales; sin hardware.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.qmonitor import w1_1d  # noqa: E402


def _stats(v):
    a = np.asarray(v, float)
    n = a.size
    m = float(a.mean()) if n else None
    if n < 2:
        return {"n": int(n), "media": m, "desvio": None, "varianza": None}
    var = float(a.var(ddof=1))
    return {"n": int(n), "media": m, "desvio": float(math.sqrt(var)), "varianza": var}


def run(*, seeds):
    rows = []
    for shift in [0.0, 0.1, 0.5]:
        vals = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            a = rng.normal(0.0, 0.1, size=256)
            b = rng.normal(shift, 0.1, size=256)
            vals.append(float(w1_1d(a, b)))
        rows.append({"shift": shift, "w1_1d": _stats(vals)})
    ctrl = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        a = rng.normal(0.0, 0.1, size=256)
        ctrl.append(float(w1_1d(a, a.copy())))
    return {
        "experimento": "p3_w1_1d_smoke",
        "estado": "simulado",
        "backend": "numpy",
        "seeds": seeds,
        "n_runs": len(seeds),
        "control_identico": _stats(ctrl),
        "rows": rows,
        "nota": "Evidencia numerica toy para w1_1d (catalogo sin_verificar). Sin datos reales; sin hardware; sin measured gain.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p3_w1_1d_smoke.json"))
    args = ap.parse_args()
    seeds = [0, 1, 2] if args.smoke else list(range(10))
    res = run(seeds=seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("control_identico", res["control_identico"])
    for r in res["rows"]:
        print("shift", r["shift"], "w1_media", r["w1_1d"]["media"], "var", r["w1_1d"]["varianza"])
    print("estado", res["estado"])


if __name__ == "__main__":
    main()
