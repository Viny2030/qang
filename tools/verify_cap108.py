"""tools/verify_cap108.py - Verificación numérica de qang.qtelemetry vs z-score clásico."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qtelemetry import angular_drift_score, symmetry_residual  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(7)
    n = 512
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    base = np.sin(2.0 * np.pi * 15.0 * t) + rng.normal(0.0, 0.1, size=n)
    nominal = np.sin(2.0 * np.pi * 15.0 * t) + rng.normal(0.0, 0.1, size=n)
    drift = nominal + 0.45 * np.sin(2.0 * np.pi * 63.0 * t) + 0.25

    drift_nom = angular_drift_score(base, nominal)
    drift_fault = angular_drift_score(base, drift)

    z_nom = abs(float(np.mean(nominal) - np.mean(base))) / max(float(np.std(base)), 1e-12)
    z_fault = abs(float(np.mean(drift) - np.mean(base))) / max(float(np.std(base)), 1e-12)

    res_nom = symmetry_residual(nominal, order=2)
    res_fault = symmetry_residual(drift, order=2)

    assert drift_fault > drift_nom, "Se esperaba mayor deriva angular en la ventana con fallo"
    print(f"drift_nom={drift_nom:.4f} drift_fault={drift_fault:.4f}")
    print(f"z_nom={z_nom:.4f} z_fault={z_fault:.4f}")
    print(f"sym_res_nom={res_nom:.4f} sym_res_fault={res_fault:.4f}")
    print("verify_cap108: OK (unverified on real telemetry/hardware)")


if __name__ == "__main__":
    main()
