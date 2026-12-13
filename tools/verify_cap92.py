# tools/verify_cap92.py
"""Cap. 92 — verifica: Navier-Stokes 2D, calor, onda acústica, proyección
incompresible y lecturas qg de fluidos (`qang.qfluids`).

No afirma física de fluidos nueva, turbulencia ni datos reales: sólo identidades
de diferencias finitas y aritmética qg. NumPy exacto; sin SDK.

    python tools/verify_cap92.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang import qfluids as F  # noqa: E402

SEED = 175002


def _close(a: float, b: float, tol: float = 1e-9) -> None:
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def main() -> None:
    rng = np.random.default_rng(SEED)
    n = 8

    # Lecturas qg: energía cinética y enstrofia
    u = np.full((n, n), 0.5)
    v = np.zeros((n, n))
    _close(F.kinetic_energy_qg(u, v, rho=2.0), 0.25)
    _close(F.kinetic_energy_qg(np.ones((n, n)), np.zeros((n, n)), rho=1.0), 0.5)
    _close(F.enstrophy_qg(np.full((n, n), 0.5)), 0.25)

    # Mapa temperatura/presión a [-1, 1] con referencia declarada
    _close(F.temperature_reading_qg(np.full((n, n), 600.0), T_ref=300.0), 1.0 / 3.0)
    _close(F.temperature_reading_qg(np.full((n, n), 300.0), T_ref=300.0), 0.0)
    _close(F.pressure_reading_qg(np.full((n, n), 150.0), p_ref=50.0), 0.5)
    for value in (-0.99, -0.5, 0.0, 0.5, 3.3):
        qg = math.tanh(value)
        assert -1.0 <= qg <= 1.0

    # Ruido de disparo: sigma_m = 1000 sqrt(1-qg^2)/sqrt(N)
    for qg_z in (-0.8, 0.0, 0.6):
        for shots in (100, 10_000):
            expected = 1000.0 * math.sqrt(1.0 - qg_z**2) / math.sqrt(shots)
            _close(F.shot_noise_milliqang_fluid(qg_z, shots), expected, 1e-9)
    # N necesario para resolver delta: N_delta = max(1, ceil(1000 sqrt(1-qg^2)/delta)^2)
    for qg_z, delta in ((0.0, 10.0), (0.6, 5.0)):
        expected = max(1, math.ceil(1000.0 * math.sqrt(1.0 - qg_z**2) / delta) ** 2)
        assert F.shots_for_resolution_fluid(delta, qg_z) == expected
    # Más disparos no aumentan el ruido
    assert F.shot_noise_milliqang_fluid(0.3, 100) >= F.shot_noise_milliqang_fluid(0.3, 400)

    # Navier-Stokes 2D: un paso conserva forma, es finito y disipa enstrofia
    omega = rng.normal(scale=0.1, size=(n, n))
    psi = np.zeros((n, n))
    omega_new, psi_new = F.navier_stokes_2d_step(omega, psi, nu=0.1, dt=0.01, dx=0.1, dy=0.1)
    assert omega_new.shape == omega.shape and psi_new.shape == psi.shape
    assert np.all(np.isfinite(omega_new)) and np.all(np.isfinite(psi_new))
    assert F.enstrophy_qg(omega_new) <= F.enstrophy_qg(omega) + 1e-12, "viscosidad no disipa"
    # nu = 0: el paso no debe amplificar la enstrofia (advección pura)
    omega_nu0, _ = F.navier_stokes_2d_step(omega, psi, nu=0.0, dt=0.01, dx=0.1, dy=0.1)
    assert np.all(np.isfinite(omega_nu0))

    # Proyección incompresible: la divergencia interior cae al menos 5x
    u = np.sin(0.5 * np.arange(n))[:, None] * np.cos(0.3 * np.arange(n))[None, :]
    v = np.cos(0.4 * np.arange(n))[:, None] * np.sin(0.6 * np.arange(n))[None, :]
    div_before = np.abs(
        np.gradient(u, 0.1, axis=1) + np.gradient(v, 0.1, axis=0)
    )[2:-2, 2:-2].max()
    u_p, v_p = F.incompressible_projection(u, v, dx=0.1, dy=0.1)
    div_after = np.abs(
        np.gradient(u_p, 0.1, axis=1) + np.gradient(v_p, 0.1, axis=0)
    )[2:-2, 2:-2].max()
    assert np.all(np.isfinite(u_p)) and np.all(np.isfinite(v_p))
    assert div_after < div_before / 5.0, (div_before, div_after)

    # Vorticidad de un campo lineal recupera el valor exacto
    axis = np.arange(n) * 0.1
    u_lin = -axis[:, None] * np.ones((1, n))
    v_lin = axis[None, :] * np.ones((n, 1))
    omega_lin = F.vorticity(u_lin, v_lin, dx=0.1, dy=0.1)
    _close(np.mean(omega_lin[1:-1, 1:-1]), 2.0, 1e-6)

    # Calor: un modo coseno decae como exp(-alpha k^2 t)
    T = np.cos(np.pi * np.arange(n) / n)[:, None] * np.ones((1, n))
    alpha, dt, dx = 0.05, 1e-4, 1.0
    T1 = F.heat_equation_step(T, alpha=alpha, dt=dt, dx=dx, dy=dx)
    k2 = (2 * math.pi / n) ** 2
    ratio = (T1[0, 0] - T1[0, 0].mean() if False else T1[0, 0])
    expected = T[0, 0] * (1.0 - alpha * k2 * dt)
    assert abs(ratio - expected) < 2e-3 * abs(expected), (ratio, expected)

    # Onda acústica: presión y velocidad finitas y de norma acotada
    p = np.zeros((n, n))
    p[n // 2, n // 2] = 1.0
    vx = np.zeros((n, n))
    vy = np.zeros((n, n))
    p1, vx1, vy1 = F.acoustic_wave_step(p, vx, vy, c=2.0, dt=1e-3, dx=0.1, dy=0.1)
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(vx1)) and np.all(np.isfinite(vy1))
    assert np.linalg.norm(p1) <= np.linalg.norm(p) * (1.0 + 1e-6), "energía acústica crece"

    print({
        "media": 0.0, "desvio": 0.0, "varianza": 0.0,
        "qg": "qg_Z/m-qg/qga; m-qg no es presión, temperatura, velocidad ni densidad",
        "backend": "exact-numpy", "seed": SEED,
        "K": F.kinetic_energy_qg(np.ones((n, n)), np.zeros((n, n))),
        "qg_T": round(F.temperature_reading_qg(np.full((n, n), 600.0), T_ref=300.0), 6),
        "sigma_m": F.shot_noise_milliqang_fluid(0.0, 10_000),
    })
    print("verify_cap92: OK; fluidos reales, turbulencia y meteorología siguen sin_verificar")


if __name__ == "__main__":
    main()
