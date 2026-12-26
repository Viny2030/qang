"""tools/verify_qtransformer.py -- smoke test (1-4) con resumen de métricas `qg`.

Contrasta identidades exactas contra `qang.qml` y `qang.qsp`; sin datasets,
sensores ni hardware. Clasificación: `modelado teórico exploratorio / unverified`,
cero `measured_gain`. backend=python-numpy, seed=175006.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qga import QGA_PER_TURN  # noqa: E402
_RAD_PER_QGA = 2.0 * math.pi / QGA_PER_TURN

from qang import qsp  # noqa: E402
from qang.qml import WeightQNN, kept_fraction as qml_kept  # noqa: E402
from qang.qtransformer import (  # noqa: E402
    QLinearRBS,
    TokenEmbeddingQGA,
    kernel_attention_qg,
    qsp_attention_qg,
)

SEED = 175006
L, D, N, LAYERS = 4, 4, 5, 2
GAMMA, DEPHASING = 0.08, 0.0


def _stats(v):
    a = np.asarray(v, float)
    return float(np.mean(a)), float(np.std(a)), float(np.var(a))


def main() -> None:
    rng = np.random.default_rng(SEED)
    X = rng.uniform(-1.0, 1.0, (L, D))

    lin = QLinearRBS(N, LAYERS)
    qml = WeightQNN(N, 1, LAYERS)
    th_qga = rng.uniform(0.0, 1000.0, lin.n_theta)

    # (1) embedding en qga: coincide con WeightQNN.encode sin fase
    emb = TokenEmbeddingQGA(N)
    psi = emb.encode(X)
    ref = WeightQNN(N, 1).encode(X)
    gap_emb = float(np.max(np.abs(psi - ref)))
    rd = emb.readout(psi)
    qgm, qgs, qgv = _stats(rd["qg_z"])
    mqg_m, mqg_s, mqg_v = _stats(rd["m_qg"])

    # (2) QLinearRBS: idéntico a WeightQNN.probs (sin fase) y F4 bajo T1
    theta_rad = _RAD_PER_QGA * th_qga
    out = lin.forward(th_qga, psi, gamma=GAMMA, dephasing=DEPHASING, qang=True)
    probs_qml = qml.probs(theta_rad, ref, GAMMA, DEPHASING)
    gap_lin = float(np.max(np.abs(out["probs"] - probs_qml)))
    qg_qml = qml.qg_z(probs_qml, qang=True)
    gap_f4 = float(np.max(np.abs(out["qg_z"] - qg_qml)))
    gap_kf = abs(out["kept_fraction"] - qml_kept(GAMMA, 1, lin.depth))

    # (3) atención por kernel de fidelidad vs. z_only
    a_fid = kernel_attention_qg(out["qg_z"], psi=psi)
    a_z = kernel_attention_qg(out["qg_z"])
    gap_kernel = max(
        float(np.max(np.abs(a_fid["kernel"] - np.abs(psi.conj() @ psi.T) ** 2))),
        abs(float(np.max(a_fid["weights"].sum(axis=1) - 1.0))),
        abs(float(np.max(a_z["weights"].sum(axis=1) - 1.0))),
    )

    # (4) atención QSP: Chebyshev T_d(x) con phis=0 y Hadamard test
    phis = np.zeros(4)
    a_qsp = qsp_attention_qg(out["qg_z"], phis, shots=2000, seed=SEED)
    x = qsp.signal_from_qg(out["qg_z"])
    cheb = np.polynomial.chebyshev.chebval(x, [0] * 3 + [1])
    gap_qsp = max(
        float(np.max(np.abs(a_qsp["qg_out"] - cheb))),
        abs(float(np.max(a_qsp["weights"].sum(axis=1) - 1.0))),
    )

    total = max(gap_emb, gap_lin, gap_f4, gap_kf, gap_kernel, gap_qsp)
    print(f"backend=python-numpy seed={SEED} status=exploratory_unverified sin_dataset sin_hardware sin_measured_gain")
    print(f"Q1 embedding: qg(media={qgm:.6f},desvio={qgs:.6f},varianza={qgv:.6e}) "
          f"m_qg(media={mqg_m:.3f},desvio={mqg_s:.3f},varianza={mqg_v:.3f}) gap={gap_emb:.3e}")
    print(f"Q2 qlinear: kept_fraction={out['kept_fraction']:.6f} gap_vs_qml={gap_lin:.3e} "
          f"gap_F4={gap_f4:.3e} gap_kept={gap_kf:.3e}")
    print(f"Q3 kernel_attn: kind={a_fid['kernel_kind']}/{a_z['kernel_kind']} "
          f"H={a_fid['entropy']:.6f} mean_offdiag={a_fid['mean_offdiag_kernel']:.6f} "
          f"shots_for_kernel={a_fid['shots_for_kernel']:.3e} gap={gap_kernel:.3e}")
    print(f"Q4 qsp_attn: H={a_qsp['entropy']:.6f} shot_error={a_qsp['shot_error']:.6f} "
          f"qg_out(media={np.mean(a_qsp['qg_out']):.6f},desvio={np.std(a_qsp['qg_out']):.6f},"
          f"varianza={np.var(a_qsp['qg_out']):.6e}) gap={gap_qsp:.3e}")
    print(f"total_max_gap={total:.3e}")
    assert total < 1e-10, "identidades exactas rotas"
    print("verify_qtransformer: OK (exact toy identities; transformer exploratory; no measured gain)")


if __name__ == "__main__":
    main()
