"""P3/medida (simulado, evidencia toy): latency_mqg e idle_watch.

Toy con trazas sinteticas declaradas. Sin trazas reales de dispositivo/control.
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

from qang.qmonitor import idle_watch, latency_mqg  # noqa: E402


def _stats(v):
    a = np.asarray(v, float)
    n = a.size
    m = float(a.mean()) if n else None
    if n < 2:
        return {"n": int(n), "media": m, "desvio": None, "varianza": None}
    var = float(a.var(ddof=1))
    return {"n": int(n), "media": m, "desvio": float(math.sqrt(var)), "varianza": var}


def run(*, seeds):
    lat_rows = []
    for lat in [0.0, 50.0, 100.0, 150.0]:
        lat_rows.append(latency_mqg(lat, ref_ms=100.0))
    idle_rows = []
    for drift in [0.0, 0.01, 0.06]:
        alerts = []
        maxes = []
        for seed in seeds:
            rng = np.random.default_rng(seed)
            series = np.concatenate([[0.0], rng.normal(drift, 0.005, size=20)])
            out = idle_watch(series, threshold_mqg=50.0)
            alerts.append(1.0 if out["alert"] else 0.0)
            maxes.append(out["drift_mqg_max_abs"])
        idle_rows.append({
            "drift_target_qg": drift,
            "alert_rate": _stats(alerts),
            "drift_max_mqg": _stats(maxes),
        })
    return {
        "experimento": "p3_latency_idle_smoke",
        "estado": "simulado",
        "backend": "numpy",
        "seeds": seeds,
        "n_runs": len(seeds),
        "latency_mqg": lat_rows,
        "idle_watch": idle_rows,
        "nota": "Evidencia numerica toy (trazas sinteticas declaradas). Catalogo sin_verificar. Sin trazas reales; sin hardware; sin measured gain.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/results/p3_latency_idle_smoke.json"))
    args = ap.parse_args()
    seeds = [0, 1, 2] if args.smoke else list(range(10))
    res = run(seeds=seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in res["latency_mqg"]:
        print("latency_ms", r["latency_ms"], "qg", r["qg"], "m_qg", r["m_qg"])
    for r in res["idle_watch"]:
        print("drift_target", r["drift_target_qg"], "alert_rate_media", r["alert_rate"]["media"], "drift_max_media", r["drift_max_mqg"]["media"])
    print("estado", res["estado"])


if __name__ == "__main__":
    main()
