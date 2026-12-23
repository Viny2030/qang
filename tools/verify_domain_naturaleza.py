"""tools/verify_domain_naturaleza.py - Contraste sin qang vs. con qang en naturaleza (N1-N4).

Verifica los ganchos declarados en `book/es/apendice_h.qmd` (fila naturaleza N1-N4)
con API real: `qang.integrations.sklearn`, `qang.integrations.torch`,
`qang.qscramble`, `qang.complementarity`, `qang.integrations.jax`,
`qang.channels` y `qang.geometric`. Determinista, seed=175003, sin dataset
ecologico ni hardware.

Sin `measured_gain`: identidades de reexpresion y cierre de Kraus sobre
ganchos internos; la validez en biologia/ecologia sigue `sin_verificar`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import channels, complementarity, geometric, qscramble  # noqa: E402
from qang.integrations import jax as qj  # noqa: E402
from qang.integrations import sklearn as sk  # noqa: E402
from qang.integrations import torch as th  # noqa: E402

SEED = 175003
PAULI = (
    np.array([[0, 1], [1, 0]], complex),
    np.array([[0, -1j], [1j, 0]], complex),
    np.array([[1, 0], [0, -1]], complex),
)


def _stats(values):
    a = np.asarray(values, dtype=float)
    return float(np.mean(a)), float(np.std(a)), float(np.var(a))


def _binary_entropy(p: float) -> float:
    p = min(max(p, 1e-300), 1.0 - 1e-16)
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _state(q, phi=0.0):
    return np.array([math.cos(math.acos(q) / 2.0),
                     np.exp(1j * phi) * math.sin(math.acos(q) / 2.0)])


def verify() -> dict:
    rng = np.random.default_rng(SEED)

    # --- A. N1: QNN con/sin filtro qg (gamma=0 => identidad) ---
    X = rng.uniform(-1.0, 1.0, (24, 3))
    y = ((X[:, 0] + X[:, 1]) > 0.0).astype(int)
    kw = dict(n_qubits=4, weight=1, layers=2, epochs=10, lr=0.1, seed=SEED)
    c_sin = sk.WeightQNNClassifier(qang=False, **kw).fit(X, y)
    c_con = sk.WeightQNNClassifier(qang=True, **kw).fit(X, y)
    d_sin, d_con = c_sin.decision_function(X), c_con.decision_function(X)
    n1_binary_gap = float(np.max(np.abs(d_sin - d_con)))
    params_gap = float(max(
        np.max(np.abs(a - b)) for a, b in zip(c_sin.model_.params_, c_con.model_.params_)
    ))
    y3 = (X[:, 0] > 0.33).astype(int) + (X[:, 1] > 0.33).astype(int)
    m_sin = sk.MultiClassQNNClassifier(n_qubits=4, layers=2, epochs=10, lr=0.1,
                                       seed=SEED, qang=False).fit(X, y3)
    m_con = sk.MultiClassQNNClassifier(n_qubits=4, layers=2, epochs=10, lr=0.1,
                                       seed=SEED, qang=True).fit(X, y3)
    n1_multi_gap = float(np.max(np.abs(m_sin.decision_function(X) - m_con.decision_function(X))))
    net_sin = th.WeightQNNTorch(3, 2, qang=False, t1=0.0)
    net_con = th.WeightQNNTorch(3, 2, qang=True, t1=0.0)
    net_con.load_state_dict(net_sin.state_dict())
    xt = torch.tensor(X[:8], dtype=torch.float64)
    n1_torch_gap = float(torch.max(torch.abs(net_sin(xt) - net_con(xt))).item())
    n1_acc = float((c_con.predict(X) == y).mean())

    # --- B. N2: entropia de Renyi-2, qg_S_mean, von Neumann y suma entropica ---
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2.0)
    product_state = np.array([0.0, 1.0, 0.0, 0.0])
    psi = np.array([1.0, 2.0, 0.0, 3.0], dtype=float)
    psi /= np.linalg.norm(psi)
    n2_renyi = {}
    n2_smean = {}
    for name, state in (("bell", bell), ("prod", product_state), ("generic", psi)):
        T = state.reshape(2, -1)
        rho = T @ T.conj().T
        sin_renyi = -math.log2(float(np.real(np.trace(rho @ rho))))
        con_renyi = qscramble.renyi2_subsystem(state, 2, 1)
        n2_renyi[name] = abs(sin_renyi - con_renyi)
        p = np.abs(state) ** 2
        idx = np.arange(4)
        sin_smean = sum(
            _binary_entropy((1.0 + float(np.sum((1.0 - 2.0 * ((idx >> (1 - q)) & 1)) * p))) / 2.0)
            for q in range(2)
        ) / 2.0
        n2_smean[name] = abs(sin_smean - qscramble.qg_S_mean(state, 2, 2))
    rs = np.linspace(0.0, 1.0, 11)
    n2_vn_gap = max(abs(complementarity.von_neumann_entropy_bits(float(r)) - _binary_entropy((1.0 + r) / 2.0))
                    for r in rs)
    grid = np.linspace(-1.0, 1.0, 9)
    n2_ent_gap = max(
        abs(complementarity.entropic_sum(float(qz), float(qx))
            - _binary_entropy((1.0 + qz) / 2.0) - _binary_entropy((1.0 + qx) / 2.0))
        for qz in grid for qx in grid
    )

    # --- C. N3: matriz y probabilidad de transicion, trayectoria de Chebyshev ---
    qs = (-0.75, -0.5, 0.0, 0.5, 0.75)
    n3_mat_gap = max(
        float(np.max(np.abs(np.asarray(qj.transition_matrix(q))
                            - 0.5 * np.array([[1 + q, 1 - q], [1 - q, 1 + q]]))))
        for q in qs
    )
    n3_prob_gap = 0.0
    for q1 in qs:
        for q2 in qs:
            for p1 in (0.0, 0.7):
                for p2 in (0.0, 1.3):
                    sin_p = float(abs(np.vdot(_state(q1, p1), _state(q2, p2))) ** 2)
                    con_p = float(qj.transition_probability(q1, q2, p1, p2))
                    n3_prob_gap = max(n3_prob_gap, abs(sin_p - con_p))
    ks = np.arange(6)
    cheb_sin = np.cos((2 * ks + 1) * np.arccos(np.array(qs)[:, None]))
    n3_cheb_gap = float(np.max(np.abs(np.asarray(qj.chebyshev_trajectory(np.array(qs)[:, None], ks)) - cheb_sin)))

    # --- D. N4: deficit disipativo, desfase y fase geometrica ---
    vecs = np.array([[0.3, -0.2, 0.5], [0.0, 0.0, 0.8], [0.6, 0.6, 0.0]])
    n4_def_gap = float(np.max(np.abs(np.asarray(qj.dissipative_deficit(vecs))
                                     - np.sqrt(np.clip(1.0 - np.sum(vecs * vecs, axis=1), 0.0, None)))))
    lam = 0.1
    kraus = channels.phase_damping(lam)
    cp_err = float(np.max(np.abs(np.eye(2) - sum(K.conj().T @ K for K in kraus))))
    r = np.array([0.4, -0.2, 0.5])
    rho = (np.eye(2) + sum(r[i] * PAULI[i] for i in range(3))) / 2.0
    out = channels.apply_kraus(kraus, rho)
    sin_z = float(np.real(np.trace(PAULI[2] @ out)))
    sin_x = float(np.real(np.trace(PAULI[0] @ out)))
    n4_pd_z_gap = abs(sin_z - r[2])
    n4_pd_x_gap = abs(sin_x - math.sqrt(1.0 - lam) * r[0])
    path = np.array([[math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]
                     for th, ph in [(math.pi / 3, 0.0), (math.pi / 3, 2 * math.pi / 3),
                                    (math.pi / 3, 4 * math.pi / 3)]])
    spinors = [_state(float(z), math.atan2(float(y), float(x))) for x, y, z in path]
    overlap = 1.0 + 0.0j
    for k in range(len(spinors)):
        overlap *= np.vdot(spinors[k], spinors[(k + 1) % len(spinors)])
    sin_turns = (-float(np.angle(overlap)) / (2.0 * math.pi)) % 1.0
    con_turns = geometric.geometric_phase_qg(path).phi
    n4_phase_gap = abs(sin_turns - con_turns)

    total_gap = max(
        n1_binary_gap, n1_multi_gap, n1_torch_gap,
        max(n2_renyi.values()), max(n2_smean.values()), n2_vn_gap, n2_ent_gap,
        n3_mat_gap, n3_prob_gap, n3_cheb_gap,
        n4_def_gap, cp_err, n4_pd_z_gap, n4_pd_x_gap, n4_phase_gap,
    )
    return {
        "n1": (n1_binary_gap, params_gap, n1_multi_gap, n1_torch_gap, n1_acc),
        "n2": (n2_renyi, n2_smean, n2_vn_gap, n2_ent_gap, bell, product_state, psi),
        "n3": (n3_mat_gap, n3_prob_gap, n3_cheb_gap),
        "n4": (n4_def_gap, cp_err, n4_pd_z_gap, n4_pd_x_gap, sin_turns, con_turns, n4_phase_gap),
        "total_gap": total_gap,
    }


def main() -> None:
    r = verify()
    n1 = r["n1"]
    n2 = r["n2"]
    n3 = r["n3"]
    n4 = r["n4"]
    print(f"backend=python-numpy+torch seed={SEED} status=exact (sin qang vs con qang)")
    print(f"total_max_gap={r['total_gap']:.3e} sin_dataset_ecologico sin_hardware sin_measured_gain")
    print(
        "N1.QNN: "
        f"binary_gap={n1[0]:.3e} params_gap={n1[1]:.3e} multiclass_gap={n1[2]:.3e} "
        f"torch_gap={n1[3]:.3e} acc_sintetica={n1[4]:.6f}"
    )
    print(
        "N2.entropia: "
        f"renyi2_max={max(n2[0].values()):.3e} qg_S_mean_max={max(n2[1].values()):.3e} "
        f"vn_gap={n2[2]:.3e} entropic_sum_gap={n2[3]:.3e} "
        f"renyi2(bell)={qscramble.renyi2_subsystem(n2[4], 2, 1):.6f} "
        f"renyi2(prod)={qscramble.renyi2_subsystem(n2[5], 2, 1):.6f}"
    )
    print(
        "N3.transicion: "
        f"matrix_gap={n3[0]:.3e} prob_gap={n3[1]:.3e} chebyshev_gap={n3[2]:.3e}"
    )
    print(
        "N4.disipacion: "
        f"deficit_gap={n4[0]:.3e} kraus_cp={n4[1]:.3e} "
        f"phase_damping_z_gap={n4[2]:.3e} phase_damping_x_gap={n4[3]:.3e} "
        f"qg_Phi_sin={n4[4]:.6f} qg_Phi_con={n4[5]:.6f} gap={n4[6]:.3e}"
    )
    print("limite: identidades/QFT sobre ganchos internos; sin datos biologicos/ecologicos")
    assert r["total_gap"] < 1e-9, "sin qang y con qang no coinciden"
    print("verify_domain_naturaleza: OK (exact re-expression; no measured gain)")


if __name__ == "__main__":
    main()
