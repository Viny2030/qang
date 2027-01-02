import os
import subprocess
import sys
from pathlib import Path
import pytest; jax = pytest.importorskip("jax")
import numpy as np, jax.numpy as jnp
from qang.qgeom import state_from_qga, bloch_from_state, bargmann_phase, solid_angle_triangle, berry_phase_latitude

def test_bargmann_equals_minus_half_solid_angle():
    ps = [state_from_qga(a, p) for a, p in ((40., 10.), (200., 300.), (330., 700.))]
    Om = float(solid_angle_triangle(*[bloch_from_state(q) for q in ps]))
    assert abs(float(bargmann_phase(*ps)) + Om / 2) < 1e-12

def test_latitude_equator():
    assert abs(float(berry_phase_latitude(0.0)) + np.pi) < 1e-15

def test_verify_cap10_geometric_gate_uses_geodesic_loop_phase():
    """El lazo de 3 pulsos (arco geodésico d) encierra el triángulo polo-(θ,0)-(θ,Δφ), no el casquete de latitud."""
    root = Path(__file__).resolve().parents[1]
    rs = [bloch_from_state(state_from_qga(a, p)) for a, p in ((0.0, 0.0), (150.0, 0.0), (150.0, 0.6 * 1000 / (2 * np.pi)))]
    om = abs(float(solid_angle_triangle(*rs)))
    run = subprocess.run([sys.executable, str(root / "tools" / "verify_cap10.py")], capture_output=True, text=True,
                         encoding="utf-8", env={**os.environ, "PYTHONPATH": str(root), "PYTHONIOENCODING": "utf-8"})
    assert run.returncode == 0, run.stderr
    assert f"R_Z(Ω={om:.4f} rad = {om * 1000 / (2 * np.pi):.1f} qga)" in run.stdout

def test_cap10_middle_leg_needs_a_detuned_pulse():
    """El eje del arco (θ,0)→(θ,Δφ) sale del ecuador: cifras del cap. 10."""
    theta, dphi = 150 * 2 * np.pi / 1000, 0.6
    a, b = (np.array(bloch_from_state(state_from_qga(150.0, p * 1000 / (2 * np.pi)))) for p in (0.0, dphi))
    axis = np.cross(a, b) / np.linalg.norm(np.cross(a, b))
    rabi = float(np.hypot(axis[0], axis[1]))
    assert abs(abs(axis[2]) / rabi - 1.31) < 0.01
    d = float(np.arccos(a @ b))
    assert abs((2 * theta + d * rabi) * 1000 / (2 * np.pi) - 346.5) < 0.05
