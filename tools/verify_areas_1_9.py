"""Smoke reproducible de areas 1-9 (qang). Metricas resumen; sin datos reales."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _r(x):
    if not isinstance(x, (int, float, np.floating)):
        return x
    # round(x, 6) convertia en 0.0 magnitudes como raan_dot ~ 2e-7
    return float(f"{x:.6e}") if 0.0 < abs(x) < 1e-6 else round(float(x), 6)


def _check(out: dict) -> None:
    """Contrasta cada metrica con su formula escrita aparte de qang."""
    close = math.isclose
    mu, j2, re_km = 398600.4418, 1.08262668e-3, 6378.137
    n1, n2 = math.sqrt(mu / 7000.0**3), math.sqrt(mu / 7000.1**3)
    o = out["orbit"]
    assert close(o["max_abs_error_mqg"], 1000 * 0.1 / 14000.1, rel_tol=1e-9)
    dphi = abs(0.0002 + (n2 - n1) * 5400.0)
    assert close(o["phase_err_qga"], 1000 * dphi / (2 * math.pi), rel_tol=1e-6)
    phase = 0.1002 + n2 * 5400.0
    assert close(o["phase_shot_sigma_mqg"], 10 * abs(math.sin(phase)), rel_tol=1e-6)
    raan = -1.5 * j2 * (re_km / (7000.0 * (1 - 0.001**2))) ** 2 * n1 * math.cos(math.radians(98.7))
    assert close(o["raan_dot_rad_s"], raan, rel_tol=1e-4)

    s = out["sensors"]
    assert close(s["nv_radius_qg"], math.sqrt(0.1**2 + 0.2**2 + 0.95**2), rel_tol=1e-12)
    assert close(s["shot_sigma_mqg"], 10 * math.sqrt(1 - 0.95**2), rel_tol=1e-12)
    assert close(s["readout_corrected_mqg"], (900 - 10) / 0.95, rel_tol=1e-12)

    m = out["metrology"]
    assert close(m["ramsey_fisher_phi"], 0.81, rel_tol=1e-6)
    redshift = 2 * math.pi * 429e12 * 9.80665 / 299792458.0**2
    assert close(m["shots_resolve_1m_3sigma"], (3 / redshift) ** 2, rel_tol=1e-4)

    q = out["satcom_qkd"]
    qber = 0.25 * 0.1 * (1 - 0.02) + 0.02 / 2
    h2 = -qber * math.log2(qber) - (1 - qber) * math.log2(1 - qber)
    assert close(q["bell_fidelity_demo"], 1.0, abs_tol=1e-9)
    assert close(q["qber"], qber, rel_tol=1e-6)
    assert close(q["key_rate"], 1 - h2 - 2 * qber, rel_tol=1e-5)

    mean_blob = 2 * math.pi * 2.0 * 2.0 / 256  # masa de la gaussiana / celdas
    assert close(out["atmos"]["mean_qg"], (mean_blob - 1) / (mean_blob + 1), abs_tol=2e-4)

    neighbour = math.exp(-0.5 * (100.0 / 500.0) ** 2)
    eta = 1 + 9.81 * 50.0 * 0.5**2 / 100.0**2 * (2 * neighbour - 2)
    assert close(out["ocean"]["eta0_qg"], (eta - 1) / (eta + 1), rel_tol=1e-6)
    assert close(out["ocean"]["cfl"], math.sqrt(9.81 * 50.0) * 0.5 / 100.0, rel_tol=1e-9)

    assert close(out["seismo"]["cfl"], 0.1, rel_tol=1e-12)
    assert close(out["seismo"]["peak_displacement_qg"], (1e-6 - 1) / (1e-6 + 1), rel_tol=1e-12)

    rs = 2 * 1.32712440018e20 / 299792458.0**2 / 1000.0  # km, una masa solar

    def reading(r: float) -> float:
        return 1 - 2 * rs / r

    bh = out["black_hole"]
    assert close(bh["rs_error_mqg"], 1000 * (reading(29540.0) - reading(29533.9)), rel_tol=1e-3)
    assert close(bh["shot_sigma_mqg"], 10 * math.sqrt(1 - reading(29533.9) ** 2), rel_tol=1e-3)

    # |0> es estacionario bajo amortiguamiento: el smoke no ejercita la dinamica.
    assert close(out["open_lindblad"]["qg_z"], 1.0, abs_tol=1e-12)
    assert close(out["open_lindblad"]["qg_s"], 0.0, abs_tol=1e-9)


def main() -> None:
    out: dict[str, dict] = {}

    # 1-2 viajes espaciales / orbitas / satelites
    from qang import qorbit

    truth = qorbit.propagate_circular(7000.0, 5400.0, 0.1)
    meas = qorbit.propagate_circular(7000.1, 5400.0, 0.1002)
    cq = qorbit.compare_with_qang(truth, meas, n_shots=10000)
    j2 = qorbit.propagate_j2_secular(7000.0, 0.001, math.radians(98.7), 0.0, 0.0, 0.0, 5400.0)
    out["orbit"] = {
        "status": "simulacion_fisica_estandar",
        "max_abs_error_mqg": cq["max_abs_error_mqg"],
        "phase_err_qga": cq["phase_err_qga"],
        "phase_shot_sigma_mqg": cq["phase_shot_sigma_mqg"],
        "raan_dot_rad_s": j2["raan_dot_rad_s"],
        "backend": "numpy/exacto",
        "seed": None,
        "n_shots": 10000,
    }

    # 3 sensores
    from qang import qsensors

    _, _, _, r = qsensors.nv_vector_reading_qg(0.1, 0.2, 0.95)
    sig = qsensors.shot_noise_sensor_milliqang(0.95, 10000)
    inv = qsensors.readout_affine_invert(900.0, 0.02, 0.03)
    out["sensors"] = {
        "status": "simulacion_fisica_estandar",
        "nv_radius_qg": r,
        "shot_sigma_mqg": sig,
        "readout_corrected_mqg": inv,
        "backend": "numpy/exacto",
        "seed": None,
        "n_shots": 10000,
    }

    # 4 metrologia / relojes
    from qang import qmetro
    import jax.numpy as jnp

    fisher = float(qmetro.ramsey_fisher_phi(jnp.pi / 2, jnp.array(0.9)))
    shots_1m = float(qmetro.shots_to_resolve_height(2 * math.pi * 429e12, 1.0, 1.0))
    out["metrology"] = {
        "status": "simulacion_fisica_estandar",
        "ramsey_fisher_phi": fisher,
        "shots_resolve_1m_3sigma": shots_1m,
        "backend": "jax",
        "seed": None,
    }

    # 4b comms satelital / qkd (parte de espacio)
    from qang import qinternet, qkd

    fid = float(qinternet.swapped_bell_fidelity(qinternet.bell_pair()))
    qber = float(qkd.qber(0.1, 0.02))
    kr = float(qkd.key_rate_individual(qber))
    out["satcom_qkd"] = {
        "status": "simulacion_fisica_estandar",
        "bell_fidelity_demo": fid,
        "qber": qber,
        "key_rate": kr,
        "backend": "numpy/exacto",
        "seed": None,
    }

    # 5 atmosfera
    from qang import qatmos

    field = qatmos.gaussian_blob_2d(16, 16, 1.0, (8.0, 8.0), (2.0, 2.0), 1.0, 1.0, 0.0)
    f2 = qatmos.advection_diffusion_step(field, u=1.0, v=0.0, dt=0.1, dx=1.0, dy=1.0, kappa=0.01)
    out["atmos"] = {
        "status": "simulacion_fisica_estandar",
        "mean_qg": float(qatmos.mean_reading_qg(np.array(f2), 1.0)),
        "backend": "numpy/exacto",
        "seed": None,
    }

    # 6 oceano
    from qang import qocean

    eta = qocean.gaussian_surface(nx=64, amplitude_m=1.0, center_m=3200.0, sigma_m=500.0, dx=100.0)
    u = np.zeros(eta.shape[0] + 1)
    depth = np.full_like(eta, 50.0)
    eta2, _u2 = qocean.shallow_water_step(eta, u, depth=depth, dt=0.5, dx=100.0, g=9.81)
    out["ocean"] = {
        "status": "simulacion_fisica_estandar",
        "eta0_qg": float(qocean.eta_reading_qg(float(eta2[32]), 1.0)),
        "cfl": float(qocean.cfl_shallow_water(50.0, 0.5, 100.0)),
        "backend": "numpy/exacto",
        "seed": None,
    }

    # 7 tierra/sismica
    from qang import qseismo

    n = 200
    u0 = np.zeros(n)
    u_prev = np.zeros(n)
    u2, _u_prev2 = qseismo.elastic_wave_step_1d(u0, u_prev, c_m_s=1000.0, dt_s=0.001, dx_m=10.0, source=1.0, source_index=50)
    out["seismo"] = {
        "status": "simulacion_fisica_estandar",
        "cfl": float(qseismo.cfl_1d_wave(1000.0, 0.001, 10.0)),
        "peak_displacement_qg": float(qseismo.displacement_reading_qg(float(np.max(np.abs(u2))), 1.0)),
        "backend": "numpy/exacto",
        "seed": None,
    }

    # 8 agujero negro (exploratorio)
    from qang import qbh

    t = qbh._baseline(29533.9, 1.0)
    m = qbh._baseline(29540.0, 1.0)
    cb = qbh.compare_with_qang(t, m, n_shots=10000)
    out["black_hole"] = {
        "status": "modelado_teorico_exploratorio_unverified",
        "rs_error_mqg": cb["rs_error_mqg"],
        "shot_sigma_mqg": cb["shot_sigma_mqg"],
        "backend": "numpy/exacto",
        "seed": None,
        "n_shots": 10000,
    }

    # 9 sistemas abiertos
    from qang import qopen

    rho0 = np.array([[1, 0], [0, 0]], dtype=complex)
    H = qopen.hamiltonian_z(1.0)
    jumps = qopen.amplitude_damping_jump(0.1)
    rhos = qopen.evolve(rho0, H, jumps, t_max=1.0, steps=100)
    q = qopen.qg_readings(rhos[-1])
    out["open_lindblad"] = {
        "status": "simulacion_fisica_estandar",
        "qg_z": q["qg_z"],
        "qg_s": q["qg_s"],
        "backend": "numpy-rk4",
        "seed": None,
    }

    for k, v in out.items():
        print(k + ":", {kk: _r(vv) for kk, vv in v.items()})
    _check(out)

    # Dinamica que el smoke no cubria: desde |1>, qg_Z(t) = 1 - 2 exp(-gamma t).
    excited = np.array([[0, 0], [0, 1]], dtype=complex)
    decayed = qopen.evolve(excited, H, jumps, t_max=1.0, steps=100)[-1]
    assert math.isclose(qopen.qg_readings(decayed)["qg_z"], 1 - 2 * math.exp(-0.1), abs_tol=1e-8)
    print("VERIFY_AREAS_1_9: OK")


if __name__ == "__main__":
    main()
