"""qang.qtransformer -- bloques exploratorios (1-12) para un Transformer cuántico sobre `qang`.

Bloques 1-4 (identidades exactas vs. ``qang.qml`` y ``qang.qsp``), seguidos de
la extension 5-12 (juguete sintetico, ``unverified``):
  5 ``sector_attention_qg`` (RBS en sector de peso k),
  6 ``multihead_sector_attention_qg`` (cabezas por sectores),
  7 ``positional_phase_qga`` (fase posicional / Berry en qga),
  8 ``QTransformerEncoder`` (encoder hibrido N capas),
  9 ``temporal_q_transformer`` (ventanas temporales),
 10 ``trainability_diagnostics`` (diferencias finitas / var-grad),
 11 ``robust_inference_pipeline`` (T1/dephasing + filtro + shots),
 12 ``preregistered_gain_protocol`` (contraste falsable sin/con qang).

Nombrados en el orden del listado aprobado:

  1. ``TokenEmbeddingQGA``: carga unaria de tokens en el sector de peso 1,
     con fase posicional opcional en qga (1000 qga = 1 vuelta); lectura
     ``qg_Z``, ``m_qg`` y ángulo ``qga_from_p0``.
  2. ``QLinearRBS``: mezcla lineal weight-conserving por rotaciones Givens/RBS
     parametrizadas en qga, con el mismo modelo exacto por bloques y el
     filtro de simetría de ``qang.qml`` bajo T1 igual (F1/F4).
  3. ``kernel_attention_qg``: self-attention por fidelidad de estado
     (``|<\u03c8_i|\u03c8_j>|**2``) o por kernel de lectura ``z_only_kernel``,
     seguida de softmax clásico y mezcla de features ``qg_Z`` (modelo híbrido).
  4. ``qsp_attention_qg``: re-ponderación polinómica no lineal de cada
     componente ``qg_Z`` mediante QSP de 1 qubit (``qang.qsp``), con
     lectura opcional en shots vía Hadamard test; scores por kernel en qg.

Clasificación: ``modelado teórico exploratorio / unverified``. Las capas RBS
conservan el peso de Hamming y son clásicamente simulables (dimensión C(n,1)=n);
esto estudia robustez y geometría ``qg``, no demuestra ventaja cuántica.
NumPy only; sin datasets, sensores ni hardware.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from . import qfalsify, qmitigation_alloc, qshots, qsp, sectors
from .qga import QGA_PER_TURN, azimuth_qga, cone_phase_qga, qga_from_p0, radians_from_qga

_RAD_PER_QGA = 2.0 * math.pi / QGA_PER_TURN

__all__ = [
    "TokenEmbeddingQGA",
    "QLinearRBS",
    "kernel_attention_qg",
    "qsp_attention_qg",
    "sector_attention_qg",
    "multihead_sector_attention_qg",
    "positional_phase_qga",
    "QTransformerEncoder",
    "temporal_q_transformer",
    "trainability_diagnostics",
    "robust_inference_pipeline",
    "preregistered_gain_protocol",
    "default_sublayers",
    "kept_fraction",
]


def kept_fraction(gamma: float, weight: int, depth: int) -> float:
    """Fracción de disparos que conservan el sector bajo T1 igual (§77/§78)."""
    return float((1.0 - gamma) ** (weight * depth))


def default_sublayers(n: int) -> list[list[tuple[int, int]]]:
    """Malla de pares RBS (alineada con ``qang.qml._default_sublayers``)."""
    even = [(i, i + 1) for i in range(0, n - 1, 2)]
    odd = [(i, i + 1) for i in range(1, n - 1, 2)]
    out = [even, odd]
    if n > 2:
        out.append([(n - 1, 0)])
    return [s for s in out if s]


def _bit(n: int, q: int) -> int:
    return 1 << (n - 1 - q)


def _basis_pairs(n: int, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Índices (i, j) con bit a=1,b=0 y su pareja a=0,b=1."""
    ba, bb = _bit(n, a), _bit(n, b)
    ii, jj = [], []
    for s in range(1 << n):
        if (s & ba) and not (s & bb):
            ii.append(s)
            jj.append(s ^ ba ^ bb)
    return np.array(ii, int), np.array(jj, int)


def _qg_readout(psi: np.ndarray, n: int) -> np.ndarray:
    """qg_Z^(q) = 1 - 2 p(exc_q) para amplitudes normalizadas en peso 1."""
    p = np.abs(psi[:, [_bit(n, q) for q in range(n)]]) ** 2
    return 1.0 - 2.0 * p


def _mean_offdiag(K: np.ndarray) -> float:
    """Media de los elementos fuera de la diagonal (0 si hay un solo token)."""
    L = len(K)
    return float(K[~np.eye(L, dtype=bool)].mean()) if L > 1 else 0.0


def _softmax_rows(S: np.ndarray) -> np.ndarray:
    z = np.asarray(S, float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class TokenEmbeddingQGA:
    """(1) Embedding unario angular en qga.

    Para cada token ``x`` (d features) forma ``v = (x, 1)/|(x, 1)|`` y carga
    ``psi_k = v_k exp(i 2*pi*phi_k/1000)`` sobre la base ``|e_k>`` (peso 1,
    qubit k = bit n-1-k), con ``n = d + 1``. Con ``phi = 0`` coincide con
    ``qang.qml.WeightQNN(n, 1).encode(X)``.

    ``pos_qga`` añade una fase posicional lineal ``phi_k = pos * step_qga * k``
    (por defecto ``step_qga=0``); ``phase_qga`` permite pasar una matriz
    explícita ``(L, n)`` en qga. La fase conserva peso y norma.
    """

    def __init__(self, n_qubits: int, step_qga: float = 0.0):
        self.n = int(n_qubits)
        self.d = self.n - 1
        if self.d < 1:
            raise ValueError("n_qubits must be >= 2")
        self.step_qga = float(step_qga)

    def encode(self, X: np.ndarray, pos_qga: Optional[Sequence[float]] = None,
               phase_qga: Optional[np.ndarray] = None) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        if X.shape[1] != self.d:
            raise ValueError(f"need {self.d} features, got {X.shape[1]}")
        L = len(X)
        v = np.concatenate([X, np.ones((L, 1))], axis=1)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        if phase_qga is None:
            pos = np.zeros(L) if pos_qga is None else np.asarray(pos_qga, float)
            if len(pos) != L:
                raise ValueError("pos_qga must have one entry per token")
            phi = pos[:, None] * self.step_qga * np.arange(self.n)[None, :]
        else:
            phi = np.asarray(phase_qga, float)
            if phi.shape != (L, self.n):
                raise ValueError(f"phase_qga must have shape {(L, self.n)}, got {phi.shape}")
        phase = np.exp(1j * _RAD_PER_QGA * phi)
        psi = np.zeros((L, 1 << self.n), dtype=complex)
        for q in range(self.n):
            psi[:, _bit(self.n, q)] = v[:, q] * phase[:, q]
        return psi

    def readout(self, psi: np.ndarray) -> dict[str, np.ndarray]:
        """Devuelve ``qg_z`` (L, n), ``m_qg`` (L, n) y ``qga`` (L, n)."""
        qg_z = _qg_readout(psi, self.n)
        p_exc = (1.0 - qg_z) / 2.0
        return {
            "qg_z": qg_z,
            "m_qg": 1000.0 * qg_z,
            "qga": np.vectorize(qga_from_p0)(np.clip(1.0 - p_exc, 0.0, 1.0)),
        }


class QLinearRBS:
    """(2) Capa lineal weight-conserving en qga (RBS/Givens, sector peso 1).

    ``theta_qga`` son ``n_theta = layers * sum(len(s) for s in sublayers)``
    ángulos en qga; el simulador es exacto por bloques y admite T1 igual
    (``gamma``) y dephasing (``dephasing``) tras cada subcapa. El filtro
    ``qang=True`` recupera exactamente la lectura ideal bajo T1 igual (F4),
    con fracción conservada ``kept_fraction(gamma, 1, depth)``.
    """

    def __init__(self, n_qubits: int, layers: int = 2,
                 sublayers: Optional[Sequence[Sequence[tuple[int, int]]]] = None):
        self.n = int(n_qubits)
        self.layers = int(layers)
        self.sublayers = list(sublayers) if sublayers is not None else default_sublayers(self.n)
        self.n_theta = self.layers * sum(len(s) for s in self.sublayers)
        self.depth = self.layers * len(self.sublayers)
        self._pairs = {(a, b): _basis_pairs(self.n, a, b)
                       for s in self.sublayers for a, b in s}

    def sublayer_unitaries(self, theta_qga: Sequence[float]) -> list[np.ndarray]:
        """Unitaria ``(n, n)`` de cada subcapa RBS en el sector de peso 1."""
        th = np.asarray(theta_qga, float)
        out, k = [], 0
        for _ in range(self.layers):
            for sub in self.sublayers:
                B = np.eye(self.n, dtype=complex)
                for a, b in sub:
                    c, s = math.cos(radians_from_qga(th[k])), math.sin(radians_from_qga(th[k]))
                    R = np.eye(self.n, dtype=complex)
                    R[a, a], R[b, b], R[a, b], R[b, a] = c, c, -s, s
                    B = R @ B
                    k += 1
                out.append(B)
        return out

    def forward(self, theta_qga: Sequence[float], psi: np.ndarray,
                gamma: Optional[float] = None, dephasing: float = 0.0,
                qang: bool = True) -> dict[str, np.ndarray | float]:
        """Propaga estados ``(L, 2**n)`` y devuelve probabilidades, ``qg_z``,
        ``kept_fraction`` y ``gap`` (desviación máx. respecto al caso ideal,
        antes de filtrar)."""
        th = np.asarray(theta_qga, float)
        if th.shape != (self.n_theta,):
            raise ValueError(f"need {self.n_theta} angles in qga, got {th.shape}")
        psi = np.atleast_2d(np.asarray(psi, complex))
        L = len(psi)
        n = self.n
        g = 0.0 if gamma is None else float(gamma)
        d = float(dephasing)
        # Base del sector 1 indexada por q = 0..n-1 (|e_q> = bit n-1-q),
        # alineada con ``qang.qml.WeightQNN``. Bloque exacto {peso 0, peso 1},
        # válido con fase compleja (qga).
        psi1 = psi[:, [_bit(n, q) for q in range(n)]]
        M1 = np.einsum("si,sj->sij", psi1, np.conj(psi1))
        M0 = np.zeros(L, float)
        for B in self.sublayer_unitaries(th):
                M1 = B[None] @ M1 @ np.conj(B.T)[None]
                if g:
                    for q in range(n):
                        M0 = M0 + g * np.real(M1[:, q, q])
                        f = np.where(np.arange(n) == q, math.sqrt(1.0 - g), 1.0)
                        M1 = M1 * f[None, :, None] * f[None, None, :]
                if d:
                    for q in range(n):
                        z = (np.arange(n) == q).astype(float)
                        f = np.where(z[:, None] == z[None, :], 1.0, 1.0 - 2.0 * d)
                        M1 = M1 * f[None]
        diag1 = np.real(np.einsum("sii->si", M1))
        tr1 = diag1.sum(axis=1)
        probs = np.zeros((L, 1 << n), float)
        probs[:, 0] = M0
        probs[:, sorted(_bit(n, q) for q in range(n))] = diag1[:, ::-1]
        z1 = 1.0 - 2.0 * np.eye(n)
        qg_ideal = (np.abs(psi1) ** 2) @ z1
        if qang:
            qg_z = (diag1 / np.maximum(tr1[:, None], 1e-300)) @ z1
        else:
            qg_z = M0[:, None] + diag1 @ z1
        gap = float(np.max(np.abs(qg_z - qg_ideal))) if (g or d) else 0.0
        kf = kept_fraction(g, 1, self.depth)
        return {"probs": probs, "qg_z": qg_z, "kept_fraction": kf, "gap": gap}


def kernel_attention_qg(features: np.ndarray, psi: Optional[np.ndarray] = None,
                        temperature: float = 1.0, sigma: float = 0.01) -> dict[str, np.ndarray | float]:
    """(3) Self-attention por kernel cuántico + softmax clásico (híbrido).

    Con ``psi`` (L, 2**n) usa la fidelidad exacta ``K_ij = |<psi_i|psi_j>|^2``
    (en sector peso 1 equivale a ``unary_kernel``). Sin ``psi`` usa
    ``z_only_kernel = prod_q (1 + qg_z_iq qg_z_jq)/2`` sobre las lecturas,
    que es una línea base clásica de lectura, no una fidelidad cuántica.
    """
    F = np.atleast_2d(np.asarray(features, float))
    L = len(F)
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if psi is not None:
        P = np.atleast_2d(np.asarray(psi, complex))
        if len(P) != L:
            raise ValueError("psi and features must have the same length")
        amp = P.conj() @ P.T
        K = np.abs(amp) ** 2
        kernel_kind = "fidelity"
    else:
        K = np.prod((1.0 + F[:, None, :] * F[None, :, :]) / 2.0, axis=-1)
        kernel_kind = "z_only"
    K = np.clip(K, 0.0, 1.0)
    A = _softmax_rows(K / float(temperature))
    out = A @ F
    entropy = float(np.mean(-np.sum(np.where(A > 0, A * np.log(np.maximum(A, 1e-300)), 0.0), axis=1)))
    mean_k = _mean_offdiag(K)
    shots = mean_k * (1.0 - mean_k) / float(sigma) ** 2
    return {"weights": A, "kernel": K, "out": out, "entropy": entropy,
            "mean_offdiag_kernel": mean_k, "shots_for_kernel": shots,
            "kernel_kind": kernel_kind}


def qsp_attention_qg(qg_z: np.ndarray, phis_qga: Sequence[float],
                     weights: Optional[Sequence[float]] = None,
                     temperature: float = 1.0, shots: Optional[int] = None,
                     seed: int = 0) -> dict[str, np.ndarray | float]:
    """(4) Re-ponderación QSP de lecturas ``qg_Z`` y atención por kernel en qg.

    Para cada componente ``q = qg_Z`` toma la señal ``x = signal_from_qg(q)``
    (``qsp``) y aplica ``P(x) = <0|U_phis(x)|0>``; la lectura del ancilla del
    Hadamard test es ``qg_Z^anc = Re P(x) = 2 p0 - 1``. Con ``phis = 0`` y
    ``d = len(phis)-1`` se obtiene ``T_d(x)`` (Chebyshev). ``shots`` muestrea
    el Hadamard test binomial y reporta el error de disparo.
    """
    Q = np.atleast_2d(np.asarray(qg_z, float))
    if np.any(np.abs(Q) > 1.0):
        raise ValueError("qg_z must lie in [-1, 1]")
    x = qsp.signal_from_qg(Q)
    p0 = qsp.hadamard_test_p0(x, phis_qga, weights)
    qg_out = 2.0 * p0 - 1.0
    shot_error = 0.0
    if shots is not None:
        if int(shots) <= 0:
            raise ValueError("shots must be > 0")
        k0 = qsp.sample_hadamard_test(x, phis_qga, weights, shots=int(shots), rng=seed)
        qg_hat = 2.0 * np.asarray(k0, float) / int(shots) - 1.0
        shot_error = float(np.max(np.abs(qg_hat - qg_out)))
    attn = kernel_attention_qg(qg_out, temperature=temperature)
    return {"qg_out": qg_out, "weights": attn["weights"], "out": attn["out"],
            "entropy": attn["entropy"], "shot_error": shot_error,
            "polynomial": np.real(qsp.wqsp_poly(x, phis_qga, weights))}


# ---------------------------------------------------------------------------
# Bloques 5-12: extension exploratoria (juguete sintetico, NumPy only)
# ---------------------------------------------------------------------------

def _softmax(X: np.ndarray) -> np.ndarray:
    z = np.asarray(X, float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _apply_qubit_kraus(amp: np.ndarray, n: int, q: int, gamma: float, jump: bool) -> np.ndarray:
    """Aplica K0 o K1 de amplitude damping sobre el qubit q (convencion ``_bit``)."""
    b = _bit(n, q)
    one = (np.arange(1 << n) & b) != 0
    if jump:
        out = np.zeros_like(amp)
        out[:, np.arange(1 << n)[one] ^ b] = amp[:, one] * math.sqrt(gamma)
        return out
    f = np.ones(1 << n, float)
    f[one] = math.sqrt(1.0 - gamma)
    return amp * f[None, :]


def _t1_probs(psi: np.ndarray, n: int, gamma: float) -> np.ndarray:
    """Probabilidades tras T1 igual en los n qubits (suma de 2**n Kraus)."""
    amp0 = np.atleast_2d(np.asarray(psi, complex))
    out = np.zeros((len(amp0), 1 << n), float)
    for jumps in range(1 << n):
        amp = amp0.copy()
        for q in range(n):
            amp = _apply_qubit_kraus(amp, n, q, gamma, bool((jumps >> q) & 1))
        out += np.abs(amp) ** 2
    return out


def _sector_rbs_matrix(n: int, weight: int, sublayers, theta_qga: Sequence[float]):
    """Matriz unitaria RBS dentro del sector de peso ``weight``."""
    S = np.asarray(sectors.sector_states(n, weight), int)
    pos = {int(s): i for i, s in enumerate(S)}
    U = np.eye(len(S), dtype=complex)
    th = np.asarray(theta_qga, float)
    k = 0
    for sub in sublayers:
        B = np.eye(len(S), dtype=complex)
        for a, b in sub:
            ba, bb = _bit(n, a), _bit(n, b)
            c = math.cos(radians_from_qga(th[k]))
            s = math.sin(radians_from_qga(th[k]))
            k += 1
            R = np.eye(len(S), dtype=complex)
            for i, st in enumerate(S):
                if (st & ba) and not (st & bb):
                    j = pos[int(st) ^ ba ^ bb]
                    R[i, i], R[j, j], R[i, j], R[j, i] = c, c, -s, s
            B = R @ B
        U = B @ U
    return U, S


def sector_attention_qg(X: np.ndarray, n_qubits: int, weight: int = 1,
                        theta_qga: Optional[Sequence[float]] = None,
                        sublayers: Optional[Sequence[Sequence[tuple[int, int]]]] = None,
                        gamma: Optional[float] = None, temperature: float = 1.0,
                        sigma: float = 0.01) -> dict[str, np.ndarray | float]:
    """(5) Self-attention por mezcla RBS dentro de un sector de peso k.

    Cada token carga probabilidades ``softmax(X_i)`` sobre las ``C(n,k)``
    bases del sector (amplitudes sqrt), mezcladas por RBS weight-conserving.
    Bajo T1 igual en los n qubits, la masa que permanece en el sector es
    exactamente ``(1-gamma)**weight`` (solo el Kraus sin salto conserva peso).
    """
    X = np.atleast_2d(np.asarray(X, float))
    L = len(X)
    n, k = int(n_qubits), int(weight)
    S = np.asarray(sectors.sector_states(n, k), int)
    if X.shape[1] > len(S):
        raise ValueError(f"sector C({n},{k}) has {len(S)} states, got {X.shape[1]} features")
    if X.shape[1] < len(S):
        X = np.pad(X, ((0, 0), (0, len(S) - X.shape[1])))
    v = _softmax(X)
    sub = list(sublayers) if sublayers is not None else default_sublayers(n)
    n_theta = sum(len(s) for s in sub)
    th = np.zeros(n_theta) if theta_qga is None else np.asarray(theta_qga, float)
    if th.shape != (n_theta,):
        raise ValueError(f"need {n_theta} angles in qga, got {th.shape}")
    U, S = _sector_rbs_matrix(n, k, sub, th)
    psi = np.zeros((L, 1 << n), dtype=complex)
    psi[:, S] = (np.sqrt(v) @ U.T)
    K = np.abs(psi @ psi.conj().T) ** 2
    A = _softmax_rows(K / float(temperature))
    P = np.abs(psi) ** 2
    probs_raw = P
    if gamma is None:
        filtered, kept = P, np.ones(L, float)
    else:
        probs_raw = _t1_probs(psi, n, float(gamma))
        pairs = [sectors.filter_distribution(row, n, k) for row in probs_raw]
        filtered = np.asarray([p for p, _ in pairs], float)
        kept = np.asarray([f for _, f in pairs], float)
    ent = float(np.mean(-np.sum(np.where(filtered > 0, filtered * np.log(np.maximum(filtered, 1e-300)), 0.0), axis=1)))
    mean_k = _mean_offdiag(K)
    return {"weights": A, "kernel": K, "out": A @ P, "probs": filtered,
            "probs_raw": probs_raw,
            "entropy": ent, "leakage": float(np.mean(1.0 - kept)),
            "kept_fraction": float(np.mean(kept)),
            "shots_for_kernel": mean_k * (1.0 - mean_k) / float(sigma) ** 2,
            "sector": S, "n_qubits": n, "weight": k, "depth": len(sub)}


def multihead_sector_attention_qg(features: np.ndarray, theta_qga: Sequence[float],
                                  n_heads: int = 2, weight: int = 1,
                                  gamma: Optional[float] = None) -> dict[str, np.ndarray | float]:
    """(6) Multi-head = cabezas independientes en sectores/registros tensor-producto.

    Los features se reparten en ``n_heads`` bloques; cada cabeza corre
    ``sector_attention_qg`` en su propio sector y se fusionan por concatenacion
    clasica. ``qg_zz_matrix[a, b]`` es ``<Z_a Z_b>`` entre el qubit ``a`` de una
    cabeza y el ``b`` de otra, promediado sobre tokens y pares de cabezas; con
    registros independientes es ``<Z_a><Z_b>`` del mismo token. ``qg_zz`` es la
    entrada ``[0, 0]``. La media de la matriz no informa: el sector la fija en
    ``(1 - 2 weight / n_h) ** 2``. Con una sola cabeza no hay pares (``nan``).
    """
    F = np.atleast_2d(np.asarray(features, float))
    L, D = F.shape
    H = int(n_heads)
    if H < 1 or D % H:
        raise ValueError("n_heads must divide the number of features")
    d_h = D // H
    n_h = d_h + int(weight)
    sub = default_sublayers(n_h)
    per_head = sum(len(s) for s in sub)
    th = np.asarray(theta_qga, float)
    if th.shape != (H * per_head,):
        raise ValueError(f"need {H * per_head} angles in qga, got {th.shape}")
    heads = [sector_attention_qg(F[:, h * d_h:(h + 1) * d_h], n_h, weight,
                                 th[h * per_head:(h + 1) * per_head], sub, gamma)
             for h in range(H)]
    psi = np.concatenate([h["out"] for h in heads], axis=1)
    z = []
    for h in heads:
        P = h["probs"]
        exc = np.column_stack([P[:, [(st & _bit(n_h, q)) != 0 for st in range(1 << n_h)]].sum(axis=1)
                               for q in range(n_h)])
        z.append(1.0 - 2.0 * exc)
    pairs = [z[a][:, :, None] * z[b][:, None, :] for a in range(H) for b in range(a + 1, H)]
    zz = np.mean(pairs, axis=(0, 1)) if pairs else np.full((n_h, n_h), np.nan)
    return {"out": psi, "heads": heads, "qg_zz": float(zz[0, 0]), "qg_zz_matrix": zz,
            "shot_budget": float(sum(h["shots_for_kernel"] for h in heads)),
            "entropy": float(np.mean([h["entropy"] for h in heads])),
            "kept_fraction": float(np.mean([h["kept_fraction"] for h in heads]))}


def positional_phase_qga(pos_qga: Sequence[float], p0: float = 0.5) -> dict[str, np.ndarray]:
    """(7) Encoding posicional en fase qga y fase geometrica de Berry.

    ``pos_qga`` fija el azimut ``phi_qga = pos mod 1000``; ``p0`` fija la
    latitud ``qg_Z = 2 p0 - 1``. Identidades: ``azimuth_qga(qg_X,qg_Y)``
    recupera ``phi_qga`` y ``cone_phase_qga(qg_Z) = 500 (1 + qg_Z)`` coincide
    en modulo con ``|berry_phase_latitude(qg_Z)|`` convertida a qga.
    """
    phi = np.mod(np.asarray(pos_qga, float), QGA_PER_TURN)
    p = np.full_like(phi, float(p0))
    qz = 2.0 * p - 1.0
    r = np.sqrt(np.maximum(0.0, 1.0 - qz ** 2))
    qx = r * np.cos(_RAD_PER_QGA * phi)
    qy = r * np.sin(_RAD_PER_QGA * phi)
    alpha_qga = np.vectorize(qga_from_p0)(p)
    return {"qg_x": qx, "qg_y": qy, "qg_z": qz, "azimuth_qga": phi,
            "azimuth_recovered": np.vectorize(azimuth_qga)(qx, qy),
            "alpha_qga": alpha_qga,
            "berry_phase_qga": np.vectorize(cone_phase_qga)(qz)}


class QTransformerEncoder:
    """(8) Encoder híbrido N capas: Q-Attention + Q-FFN(RBS) + Add&Norm clásico.

    Cada capa mezcla estados ``psi_mix = A @ psi`` (combinacion clásica de
    amplitudes en sector peso 1, renormalizada), aplica ``QLinearRBS`` y entrega
    a la capa siguiente el estado ``B psi_mix`` (simulacion clásica exacta).
    En modo ``kernel`` la atencion depende solo de los estados, y su kernel no
    cambia con la rotacion comun ``B``: las rotaciones de las capas se componen.
    En modo ``qsp`` la atencion usa las lecturas ``F = (F + qg_Z)/2`` y cada
    capa consume ademas ``qsp_degree + 1`` fases en qga.

    Bajo T1 igual, el filtro F4 recupera exactamente la lectura ideal con fraccion
    conservada ``kept_fraction(gamma, 1, layers * ffn.depth)``; sin filtro, la
    poblacion perdida queda en el vacio (qg_Z = +1). El dephasing requiere
    matrices densidad y solo se admite con ``layers=1``. Clasicamente simulable.
    """

    def __init__(self, n_qubits: int = 5, layers: int = 2, rbs_layers: int = 1,
                 mode: str = "kernel", qsp_degree: int = 3):
        if mode not in ("kernel", "qsp"):
            raise ValueError("mode must be 'kernel' or 'qsp'")
        self.n = int(n_qubits)
        self.layers = int(layers)
        self.mode = mode
        self.qsp_degree = int(qsp_degree)
        self.embed = TokenEmbeddingQGA(self.n)
        self.ffn = QLinearRBS(self.n, rbs_layers)
        self.n_phi = self.qsp_degree + 1 if mode == "qsp" else 0
        self.n_theta = self.layers * (self.n_phi + self.ffn.n_theta)

    def forward(self, X: np.ndarray, theta_qga: Sequence[float],
                pos_qga: Optional[Sequence[float]] = None,
                gamma: Optional[float] = None, dephasing: float = 0.0,
                qang: bool = True) -> dict[str, np.ndarray | float]:
        th = np.asarray(theta_qga, float)
        if th.shape != (self.n_theta,):
            raise ValueError(f"need {self.n_theta} angles in qga, got {th.shape}")
        if dephasing and self.layers > 1:
            raise ValueError("dephasing needs density matrices: only layers=1 is supported")
        psi = self.embed.encode(X, pos_qga=pos_qga)
        bits = [_bit(self.n, q) for q in range(self.n)]
        F = self.embed.readout(psi)["qg_z"]
        kf = 1.0
        k = 0
        ent = 0.0
        for _ in range(self.layers):
            if self.mode == "kernel":
                attn = kernel_attention_qg(F, psi=psi)
            else:
                phis = th[k:k + self.n_phi]
                k += self.n_phi
                attn = qsp_attention_qg(F, phis)
            A = attn["weights"]
            ent = float(attn["entropy"])
            psi_mix = A @ psi
            psi_mix = psi_mix / np.maximum(np.linalg.norm(psi_mix, axis=1, keepdims=True), 1e-300)
            angles = th[k:k + self.ffn.n_theta]
            out = self.ffn.forward(angles, psi_mix, gamma=gamma, dephasing=dephasing, qang=qang)
            k += self.ffn.n_theta
            qg = out["qg_z"]
            if not qang:  # lo perdido en capas anteriores sigue en el vacio
                qg = (1.0 - kf) + kf * qg
            kf *= float(out["kept_fraction"])
            part = psi_mix[:, bits]
            for B in self.ffn.sublayer_unitaries(angles):
                part = part @ B.T
            psi = np.zeros_like(psi_mix)
            psi[:, bits] = part
            F = np.clip(0.5 * (F + qg), -1.0, 1.0)
        return {"qg_z": qg, "m_qg": 1000.0 * qg,
                "kept_fraction": kf, "entropy": ent,
                "depth": self.layers * self.ffn.depth, "last": out}


def temporal_q_transformer(series: Sequence[float], window: int,
                           theta_qga: Optional[Sequence[float]] = None,
                           gamma: Optional[float] = None,
                           dephasing: float = 0.0, qang: bool = True,
                           seed: int = 175006) -> dict[str, np.ndarray | float]:
    """(9) Q-Transformer temporal sobre ventanas deslizantes (serie sintetica).

    Cada ventana de ``window`` muestras se carga como token (``n=window+1``);
    la prediccion lineal del siguiente valor usa pesos fijos ``w`` sobre
    ``qg_Z``, sin entrenamiento ni dataset. Reporta RMSE ideal/F4/raw y drift
    de fase en qga (``cone_phase_qga`` sobre sigmoid(pred)).
    """
    s = np.asarray(series, float)
    w_len = int(window)
    if w_len < 1 or len(s) <= w_len:
        raise ValueError("need len(series) > window >= 1")
    L = len(s) - w_len
    X = np.stack([s[i:i + w_len] for i in range(L)])
    y = s[w_len:]
    enc = QTransformerEncoder(w_len + 1, layers=1)
    th = np.zeros(enc.n_theta) if theta_qga is None else np.asarray(theta_qga, float)
    w = np.linspace(-1.0, 1.0, w_len + 1)
    w = w / np.linalg.norm(w)
    ideal = enc.forward(X, th)["qg_z"] @ w
    pred = enc.forward(X, th, gamma=gamma, dephasing=dephasing, qang=qang)["qg_z"] @ w
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    def sig(v):
        return 1.0 / (1.0 + np.exp(-np.clip(v, -30.0, 30.0)))

    p_phase = np.vectorize(cone_phase_qga)(2.0 * sig(pred) - 1.0)
    y_phase = np.vectorize(cone_phase_qga)(2.0 * sig(y) - 1.0)
    drift = float(np.mean(np.abs(np.mod(p_phase - y_phase + QGA_PER_TURN / 2, QGA_PER_TURN) - QGA_PER_TURN / 2)))
    rmse_last = float(np.sqrt(np.mean((X[:, -1] - y) ** 2)))
    return {"pred": pred, "ideal": ideal, "target": y, "rmse": rmse,
            "rmse_persistence": rmse_last,
            "phase_drift_qga": drift,
            "gap_vs_ideal": float(np.max(np.abs(pred - ideal))),
            "backend": "python-numpy", "seed": int(seed)}


def trainability_diagnostics(X: np.ndarray, theta_qga: Sequence[float],
                             n_qubits: int = 5, rbs_layers: int = 2,
                             n_seeds: int = 8, seed: int = 0) -> dict[str, float]:
    """(10) Diagnostico de entrenabilidad: gradientes de un observable.

    Derivada central en qga de la observable lineal ``mean(qg_Z @ v)`` con
    dos pasos (1e-4 y 5e-5) como verificacion de consistencia numerica. Las
    subcapas RBS no conmutantes producen armonicos 1 y 2 en theta, por lo que
    la regla de dos terminos no es exacta aqui; se reporta ``fd_consistency_gap``,
    la suma y varianza de gradientes entre parametros y la varianza de la perdida
    entre ``n_seeds`` puntos aleatorios (sin ley de escalado demostrada; la suma
    de gradientes al cuadrado no es informacion de Fisher).
    """
    lin = QLinearRBS(n_qubits, rbs_layers)
    psi = TokenEmbeddingQGA(n_qubits).encode(np.atleast_2d(np.asarray(X, float)))
    th = np.asarray(theta_qga, float)
    if th.shape != (lin.n_theta,):
        raise ValueError(f"need {lin.n_theta} angles in qga, got {th.shape}")

    v = np.linspace(-1.0, 1.0, n_qubits)

    def obs(t):
        return float(np.mean(lin.forward(t, psi)["qg_z"] @ v))

    def loss(t):
        f = lin.forward(t, psi)["qg_z"] @ v
        return float(np.mean(f ** 2))

    grads = np.empty(lin.n_theta, float)
    fd = np.empty(lin.n_theta, float)
    for k in range(lin.n_theta):
        tp, tm = th.copy(), th.copy()
        tp[k], tm[k] = th[k] + 1e-4, th[k] - 1e-4
        grads[k] = (obs(tp) - obs(tm)) / 2e-4
        tp[k], tm[k] = th[k] + 5e-5, th[k] - 5e-5
        fd[k] = (obs(tp) - obs(tm)) / 1e-4
    rng = np.random.default_rng(seed)
    losses = [loss(rng.uniform(0.0, QGA_PER_TURN, lin.n_theta)) for _ in range(n_seeds)]
    return {"fd_consistency_gap": float(np.max(np.abs(grads - fd))),
            "grad_var_qga": float(np.var(grads)),
            "grad_sq_sum": float(np.sum(grads ** 2)),
            "effective_rank_fraction": float(np.mean(np.abs(grads) > 1e-8)),
            "loss_var_seeds": float(np.var(losses)), "n_theta": int(lin.n_theta)}


def robust_inference_pipeline(X: np.ndarray, theta_qga: Sequence[float],
                              gamma: float = 0.08, dephasing: float = 0.02,
                              total_shots: int = 4000, e01: float = 0.02,
                              e10: float = 0.03, seed: int = 175006) -> dict[str, object]:
    """(11) Pipeline sim->ruido->filtro->shots con resumen de metricas `qg`.

    Asigna ``total_shots`` con ``qmitigation_alloc.optimal_allocation`` y
    verifica el roundtrip exacto de ``qshots.invert_readout``. Sin hardware.
    """
    lin = QLinearRBS(5, 2)
    psi = TokenEmbeddingQGA(5).encode(np.atleast_2d(np.asarray(X, float)))
    ideal = lin.forward(theta_qga, psi)["qg_z"]
    f4 = lin.forward(theta_qga, psi, gamma=gamma, dephasing=dephasing, qang=True)["qg_z"]
    raw = lin.forward(theta_qga, psi, gamma=gamma, dephasing=dephasing, qang=False)["qg_z"]
    variances = np.maximum(np.var(f4, axis=0), 1e-9).tolist()
    alloc = qmitigation_alloc.optimal_allocation(int(total_shots), variances, [1.0] * 5)
    m_obs = 1000.0 * f4[:, 0]
    m_corr = np.array([qshots.invert_readout(v, e01, e10) for v in m_obs])
    m_round = (1.0 - e01 - e10) * m_corr + 1000.0 * (e10 - e01)
    def stats(v):
        a = np.asarray(v, float)
        return float(np.mean(a)), float(np.std(a)), float(np.var(a))

    m, s, v = stats(f4)
    return {"media": m, "desvio": s, "varianza": v, "qg": f4,
            "backend": "python-numpy", "seed": int(seed),
            "gap_qang": float(np.max(np.abs(f4 - ideal))),
            "gap_raw": float(np.max(np.abs(raw - ideal))),
            "alloc_sum": int(sum(alloc)), "alloc": alloc,
            "readout_roundtrip_gap": float(np.max(np.abs(m_round - m_obs)))}


def preregistered_gain_protocol(gap_raw: float, gap_qang: float,
                                n: int = 100, k: Optional[int] = None, p0: float = 0.5,
                                seed: int = 175006) -> dict[str, object]:
    """(12) Protocolo falsable de ganancia `qang`.

    Registra con ``qang.qfalsify.register`` la prediccion (``n``, ``p0`` y la
    metrica; nunca el resultado). ``k`` es el numero de exitos observados en
    ``n`` ensayos: sin ``k`` no hay datos, ``decision="sin_datos"`` y
    ``measured_gain=0``. Con datos decide ``qang.qfalsify.decide`` y la ganancia
    solo es positiva si la regla confirma y ``gap_raw > gap_qang``.
    """
    prediction = {"seed": int(seed), "backend": "python-numpy", "n": int(n),
                  "p0": float(p0), "metric": "gap_raw_minus_gap_qang",
                  "scope": "exploratory_unverified_sin_dataset"}
    digest = qfalsify.register(prediction)
    decision = "sin_datos" if k is None else qfalsify.decide(int(k), int(n), float(p0))
    gain = max(0.0, float(gap_raw) - float(gap_qang)) if decision == "confirmada" else 0.0
    return {"prediction_hash": digest, "decision": decision,
            "measured_gain": gain, "gap_raw": float(gap_raw), "gap_qang": float(gap_qang),
            "backend": "python-numpy", "seed": int(seed),
            "status": "exploratory_unverified"}
