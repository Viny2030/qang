"""tools/verify_qtransformer.py -- smoke test (1-12) con resumen de métricas `qg`.

Contrasta identidades exactas contra `qang.qml`, `qang.qsp`, `qang.sectors`,
`qang.qga`, `qang.qmitigation_alloc` y `qang.qshots`; sin datasets, sensores
ni hardware. Clasificación: `modelado teórico exploratorio / unverified`,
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
from qang.qga import cone_phase_qga  # noqa: E402
from qang.qml import WeightQNN, kept_fraction as qml_kept  # noqa: E402
from qang.qtransformer import (  # noqa: E402
    QLinearRBS,
    QTransformerEncoder,
    TokenEmbeddingQGA,
    default_sublayers,
    kernel_attention_qg,
    multihead_sector_attention_qg,
    positional_phase_qga,
    preregistered_gain_protocol,
    qsp_attention_qg,
    robust_inference_pipeline,
    sector_attention_qg,
    temporal_q_transformer,
    trainability_diagnostics,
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

    # (5) sector attention RBS peso 1: kept exacto = (1-gamma)**weight
    sub5 = default_sublayers(N)
    n5 = sum(len(s) for s in sub5)
    a5 = sector_attention_qg(X, N, 1, np.zeros(n5), sub5, gamma=GAMMA)
    gap5 = max(abs(a5["kept_fraction"] - (1.0 - GAMMA)),
               abs(float(np.max(a5["weights"].sum(axis=1) - 1.0))))

    # (6) multi-head por sectores: fusion y correlacion ZZ factorizada
    n3 = sum(len(s) for s in default_sublayers(3))
    a6 = multihead_sector_attention_qg(X, np.zeros(2 * n3), n_heads=2)
    zq = np.array([[1.0 - 2.0 * ((st >> (2 - q)) & 1) for q in range(3)] for st in range(8)])
    P0, P1 = (h["probs"] for h in a6["heads"])
    joint = P0[:, :, None] * P1[:, None, :]
    zz = np.einsum("tij,ia,jb->ab", joint, zq, zq) / L
    gap6 = float(np.max(np.abs(a6["qg_zz_matrix"] - zz)))

    # (7) fase posicional y fase de Berry en qga
    pos = np.array([0.0, 125.0, 250.0, 375.0, 500.0])
    a7 = positional_phase_qga(pos, 0.7)
    gap7 = max(float(np.max(np.abs(a7["azimuth_recovered"] - pos))),
               float(np.max(np.abs(a7["berry_phase_qga"] - np.vectorize(cone_phase_qga)(a7["qg_z"])))))

    # (8) encoder hibrido: F4 exacto bajo T1 igual, gap raw > 0
    enc = QTransformerEncoder(N, LAYERS, 1)
    th_enc = rng.uniform(0.0, QGA_PER_TURN, enc.n_theta)
    e0 = enc.forward(X, th_enc)
    e4 = enc.forward(X, th_enc, gamma=GAMMA, qang=True)
    er = enc.forward(X, th_enc, gamma=GAMMA, qang=False)
    gap8 = float(np.max(np.abs(e4["qg_z"] - e0["qg_z"])))

    # (9) serie temporal sintetica: F4 recupera prediccion ideal
    series = np.sin(np.linspace(0.0, 3.0 * np.pi, 10))
    a9 = temporal_q_transformer(series, 4, gamma=GAMMA)
    a9_raw = temporal_q_transformer(series, 4, gamma=GAMMA, qang=False)
    gap9 = a9["gap_vs_ideal"]

    # (10-12) entrenabilidad, pipeline robusto y protocolo falsable
    a10 = trainability_diagnostics(X, th_enc, N, 2)
    a11 = robust_inference_pipeline(X, th_enc)
    a12 = preregistered_gain_protocol(a11["gap_raw"], a11["gap_qang"])

    total = max(gap_emb, gap_lin, gap_f4, gap_kf, gap_kernel, gap_qsp,
                gap5, gap6, gap7, gap8, gap9, a10["fd_consistency_gap"],
                abs(a11["alloc_sum"] - 4000), a11["readout_roundtrip_gap"])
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
    print(f"Q5 sector_attn: kept={a5['kept_fraction']:.6f} leakage={a5['leakage']:.6f} "
          f"H={a5['entropy']:.6f} gap={gap5:.3e}")
    print(f"Q6 multihead: H={a6['entropy']:.6f} qg_ZZ={a6['qg_zz']:.6f} "
          f"shot_budget={a6['shot_budget']:.3e} gap={gap6:.3e}")
    print(f"Q7 pos_phase: berry_qga(media={np.mean(a7['berry_phase_qga']):.3f}) gap={gap7:.3e}")
    print(f"Q8 encoder: qg(media={np.mean(e4['qg_z']):.6f},desvio={np.std(e4['qg_z']):.6f},"
          f"varianza={np.var(e4['qg_z']):.6e}) kept={e4['kept_fraction']:.6f} "
          f"gap_F4={gap8:.3e} gap_raw={np.max(np.abs(er['qg_z'] - e0['qg_z'])):.6f}")
    print(f"Q9 temporal: rmse={a9['rmse']:.6f} phase_drift_qga={a9['phase_drift_qga']:.3f} "
          f"gap_F4={gap9:.3e} gap_raw={a9_raw['gap_vs_ideal']:.6f} "
          f"rmse_persistencia={a9['rmse_persistence']:.6f}")
    print(f"Q10 trainability: fd_gap={a10['fd_consistency_gap']:.3e} "
          f"grad_var={a10['grad_var_qga']:.3e} grad_sq_sum={a10['grad_sq_sum']:.3e}")
    print(f"Q11 robust: media={a11['media']:.6f} desvio={a11['desvio']:.6f} "
          f"varianza={a11['varianza']:.6e} gap_qang={a11['gap_qang']:.6f} "
          f"gap_raw={a11['gap_raw']:.6f} alloc={a11['alloc_sum']}")
    print(f"Q12 protocol: decision={a12['decision']} measured_gain={a12['measured_gain']:.1f} "
          f"hash={a12['prediction_hash'][:16]}")
    print(f"total_max_gap={total:.3e}")
    assert total < 1e-10, "identidades exactas rotas"
    print("verify_qtransformer: OK (exact toy identities; transformer exploratory; no measured gain)")


if __name__ == "__main__":
    main()
