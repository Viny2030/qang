"""Métricas QMC/QBN/QCN de los notebooks metrics_ext, probadas contra valores conocidos.

Uso: python tools/cap116_metrics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
I2 = np.eye(2)
PAULIS = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))


def ry(a: float) -> np.ndarray:
    return np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])


def bloch(rho: np.ndarray) -> np.ndarray:
    return np.array([np.trace(rho @ s).real for s in PAULIS])


def sample(r: np.ndarray, shots: int, rng: np.random.Generator) -> np.ndarray:
    return 2 * rng.binomial(shots, np.clip((1 + r) / 2, 0, 1)) / shots - 1


def linear_entropy(r: np.ndarray) -> float:
    return float(np.clip(0.5 * (1 - r @ r), 0, 0.5))


def qmc(p: float, shots: int, seed: int, steps: int = 8, theta: float = 0.35) -> tuple[float, float]:
    """(I_QMC, Sigma_stat) tal como los define el notebook; shots=0 usa valores exactos."""
    rng = np.random.default_rng(seed)
    rho = np.diag([1.0, 0.0]).astype(complex)
    ent, ang = [], []
    for _ in range(steps + 1):
        r = bloch(rho)
        if shots:
            r = sample(r, shots, rng)
        ent.append(linear_entropy(r))
        n = max(np.linalg.norm(r), 1e-12)
        ang.append((np.arccos(np.clip(r[2] / n, -1, 1)), np.arctan2(r[1], r[0])))
        u = ry(theta)
        rho = u @ rho @ u.conj().T
        rho = (1 - p) * rho + p / 3 * sum(s @ rho @ s for s in PAULIS)
    i_qmc = sum(max(0.0, b - a) for a, b in zip(ent, ent[1:]))
    dth = ang[-1][0] - ang[-2][0]
    dph = (ang[-1][1] - ang[-2][1] + np.pi) % (2 * np.pi) - np.pi
    return float(i_qmc), float(np.hypot(dth, dph))


def csi_radial(r0: np.ndarray, r1: np.ndarray, eps: float = 1e-6) -> float:
    """CSI del notebook metrics_ext: parte perpendicular frente a paralela."""
    d = r1 - r0
    u = r0 / max(np.linalg.norm(r0), eps)
    par = float(d @ u)
    perp = float(np.linalg.norm(d - par * u))
    return perp / (perp + abs(par) + eps)


def noncommutation(angle: float = 0.8) -> float:
    """N_do: rotar y luego postseleccionar |0>, frente al orden inverso."""
    rho = 0.5 * (I2 + 0.6 * PAULIS[0] + 0.8 * PAULIS[2])
    u, p0 = ry(angle), np.diag([1.0, 0.0])
    norm = lambda m: m / np.trace(m)
    a = norm(p0 @ u @ rho @ u.conj().T @ p0)
    b = u @ norm(p0 @ rho @ p0) @ u.conj().T
    return float(np.linalg.norm(bloch(a) - bloch(b)))


def main() -> None:
    out: dict[str, object] = {}
    for p in (0.0, 0.07):
        exact = qmc(p, 0, 0)
        for shots in (256, 4096):
            v = np.array([qmc(p, shots, s) for s in range(400)])
            out[f"qmc_p{p}_n{shots}"] = {
                "I_exacto": exact[0], "I_medio": float(v[:, 0].mean()),
                "Sigma_exacto": exact[1], "Sigma_medio": float(v[:, 1].mean()),
            }
    r0 = np.array([0.6, 0.0, 0.8])
    out["csi_rotacion_pura"] = csi_radial(r0, np.array([0.0, 0.6, 0.8]))
    out["csi_contraccion_pura"] = csi_radial(r0, 0.5 * r0)
    a, b = np.array([0.2, 0.0, 0.6]), np.array([0.45, 0.15, 0.78])
    rho = lambda r: 0.5 * (I2 + sum(x * s for x, s in zip(r, PAULIS)))
    out["d_qbn"] = 0.5 * float(np.linalg.norm(b - a))
    out["distancia_de_traza"] = 0.5 * float(np.abs(np.linalg.eigvalsh(rho(b) - rho(a))).sum())
    out["n_do"] = noncommutation()
    print(json.dumps(out, indent=1))
    (ROOT / "reports" / "cap116_metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
