"""qang.qtransformer -- bloques exploratorios (1-4) para un Transformer cuántico sobre `qang`.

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

from . import qsp
from .qga import QGA_PER_TURN, qga_from_p0, radians_from_qga

_RAD_PER_QGA = 2.0 * math.pi / QGA_PER_TURN

__all__ = [
    "TokenEmbeddingQGA",
    "QLinearRBS",
    "kernel_attention_qg",
    "qsp_attention_qg",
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
            "qga": np.vectorize(qga_from_p0)(p_exc),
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
        k = 0
        for _ in range(self.layers):
            for sub in self.sublayers:
                B = np.eye(n, dtype=complex)
                for a, b in sub:
                    c, s = math.cos(radians_from_qga(th[k])), math.sin(radians_from_qga(th[k]))
                    R = np.eye(n, dtype=complex)
                    R[a, a], R[b, b], R[a, b], R[b, a] = c, c, -s, s
                    B = R @ B
                    k += 1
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
    mean_k = float(np.mean(K - np.eye(L))) if L > 1 else 0.0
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
