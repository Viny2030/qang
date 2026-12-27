"""tools/verify_qpe.py -- estimación de fase (cap. 121): las mismas métricas sin qang y con qang.

"Sin qang" es una implementación independiente en NumPy puro. Las dos reciben los
mismos datos muestreados. Simulación con semilla; sin hardware.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qpe as P  # noqa: E402

SEED = 175006
T, SHOTS, PHASES = 6, 200, 1000
TOL = 1000 / 2 ** (T + 1)  # medio paso de la rejilla de la QFT, en qga
CASES = (("ideal", 1.0, 0.0, 0.0), ("v=0.7", 0.7, 0.0, 0.0),
         ("lectura 0.01/0.08", 1.0, 0.01, 0.08), ("v=0.8 + lectura", 0.8, 0.01, 0.08))


# ---- sin qang ---------------------------------------------------------------
def np_correct(q, e01, e10):
    confusion = np.array([[1 - e01, e10], [e01, 1 - e10]])
    probs = np.linalg.solve(confusion, np.array([(1 + q) / 2, (1 - q) / 2]))
    return probs[0] - probs[1]


def np_estimate(x, y):
    """Fase en vueltas."""
    estimate = 0.0
    for j in range(len(x)):
        if x[j] == 0 and y[j] == 0:
            continue
        base = (np.angle(x[j] + 1j * y[j]) / (2 * np.pi)) % 1 / 2**j
        step = 1 / 2**j
        estimate = (base + np.round((estimate - base) / step) * step) % 1
    return estimate


def np_qft(phase_turns, v):
    """Distribución de la QFT inversa por matriz densidad."""
    dim = 2**T
    k = np.arange(dim)
    differing = np.array([[bin(a ^ b).count("1") for b in k] for a in k])
    psi = np.exp(2j * np.pi * k * phase_turns) / np.sqrt(dim)
    rho = np.outer(psi, psi.conj()) * v**differing
    basis = np.exp(2j * np.pi * np.outer(k, k) / dim) / np.sqrt(dim)
    return np.real(np.einsum("ky,kl,ly->y", basis.conj(), rho, basis))


def metrics(errors_qga):
    e = np.asarray(errors_qga)
    return float(np.sqrt(np.mean(e**2))), float(np.mean(e < TOL))


def circ(turns_a, turns_b):
    d = abs(turns_a - turns_b) % 1
    return 1000 * min(d, 1 - d)


def main() -> None:
    print(f"t={T} disparos={SHOTS} por base, {PHASES} fases, usos de U={P.applications(T, SHOTS)}, "
          f"tolerancia={TOL} qga")
    for name, v, e01, e10 in CASES:
        rng = np.random.default_rng(SEED)
        phases = rng.uniform(0, 1000, PHASES)
        errors = {k: [] for k in ("sin crudo", "con crudo", "sin corr", "con corr")}
        gap = 0.0
        for phase in phases:
            x, y = P.sample_quadratures(*P.quadratures(phase, T, v, e01, e10), SHOTS, rng)
            raw_np, raw_q = np_estimate(x, y), P.estimate_iterative(x, y)
            fix_np = np_estimate([np_correct(a, e01, e10) for a in x], [np_correct(a, e01, e10) for a in y])
            fix_q = P.estimate_iterative(P.correct_readout(x, e01, e10), P.correct_readout(y, e01, e10))
            gap = max(gap, circ(raw_np, raw_q / 1000), circ(fix_np, fix_q / 1000))
            for key, value in (("sin crudo", raw_np), ("con crudo", raw_q / 1000),
                               ("sin corr", fix_np), ("con corr", fix_q / 1000)):
                errors[key].append(circ(value, phase / 1000))
        assert gap < 1e-9
        for key, errs in errors.items():
            rms, ok = metrics(errs)
            print(f"iterativa {name:18s} {key:9s} rms={rms:.4f} qga exito={ok:.3f}")
        print(f"iterativa {name:18s} brecha max sin/con = {gap:.1e} qga")

    # QFT inversa con el mismo número de usos de U: 2*SHOTS disparos.
    for name, v in (("ideal", 1.0), ("v=0.7", 0.7)):
        rng = np.random.default_rng(SEED)
        phases = rng.uniform(0, 1000, PHASES)
        errors, gap = {"sin": [], "con": []}, 0.0
        for phase in phases:
            with_q = P.qft_distribution(phase, T, v)
            without = np_qft(phase / 1000, v)
            gap = max(gap, float(np.abs(with_q - without).max()))
            counts = rng.multinomial(2 * SHOTS, with_q / with_q.sum())
            errors["sin"].append(circ(np.argmax(counts) / 2**T, phase / 1000))
            errors["con"].append(circ(P.estimate_qft(counts) / 1000, phase / 1000))
        assert gap < 1e-10
        for key, errs in errors.items():
            rms, ok = metrics(errs)
            print(f"qft       {name:18s} {key:9s} rms={rms:.4f} qga exito={ok:.3f}")
        print(f"qft       {name:18s} brecha max de probabilidad = {gap:.1e}")
    print("verify_qpe: OK (simulation only; no hardware, no gain due to qang)")


if __name__ == "__main__":
    main()
