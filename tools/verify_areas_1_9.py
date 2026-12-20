"""Smoke reproducible de areas 1-9 (qang). Metricas resumen; sin datos reales."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _r(x):
    return round(float(x), 6) if isinstance(x, (int, float, np.floating)) else x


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
    print("VERIFY_AREAS_1_9: OK")


if __name__ == "__main__":
    main()
