"""Inferencia causal cuántica para dos qubits (A, B), leída en unidades qg.

Propuesta de extensión; no modifica qang.causal. La física no es nueva:
matriz de influencia = tomografía de proceso (Chuang-Nielsen 1997) y criterio
de signos observacional = Ried et al. (2015).

C[i, j]  correlador observacional <a_i b_j>   (medir A en sigma_i, luego B en sigma_j)
M[i, j]  efecto intervencional ½(<sigma_j | do(A=+i)> - <sigma_j | do(A=-i)>)
Delta = C - M  confusión (válida cuando A observado es máximamente mezclado)
"""
from __future__ import annotations
import numpy as np

AXES = ("X", "Y", "Z")
# signos de las 4 probabilidades de Pauli (I, X, Y, Z) de un canal unital
_FACES = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)


def canonical_t(c: np.ndarray) -> np.ndarray:
    """c = O1 diag(t) O2^T con O1, O2 rotaciones propias. Acepta lotes (..., 3, 3)."""
    s = np.linalg.svd(c, compute_uv=False)
    s = np.array(s)
    s[..., 2] *= np.where(np.linalg.det(c) < 0, -1.0, 1.0)
    return s


def margins(c: np.ndarray):
    """(margen_canal, margen_estado); >= 0 significa compatible."""
    t = canonical_t(c)
    proj = t @ _FACES.T
    return (1.0 + proj).min(axis=-1) / 4.0, (1.0 - proj).min(axis=-1) / 4.0


def nearest_compatible(c: np.ndarray, sign: int) -> np.ndarray:
    """Matriz compatible más cercana: sign=+1 canal unital, sign=-1 estado."""
    u, s, vt = np.linalg.svd(c)
    s = s.copy()
    if np.linalg.det(u) < 0:
        u[:, 2] *= -1
        s[2] *= -1
    if np.linalg.det(vt) < 0:
        vt[2] *= -1
        s[2] *= -1
    probs = (1.0 + _FACES @ (sign * s)) / 4.0
    # proyección euclídea sobre el simplex
    v = np.sort(probs)[::-1]
    css = np.cumsum(v) - 1.0
    k = np.nonzero(v - css / np.arange(1, 5) > 0)[0][-1]
    probs = np.maximum(probs - css[k] / (k + 1), 0.0)
    return u @ np.diag(sign * (_FACES.T @ probs)) @ vt


def classify_observational(n_plus: np.ndarray, n_tot: np.ndarray, n_boot=2000,
                           alpha=0.01, seed=0, calibrated=True) -> dict:
    """n_plus[i, j]: disparos con a*b = +1 para las bases (i, j).

    Supuestos: marginales máximamente mezcladas y mecanismo unital.
    """
    rng = np.random.default_rng(seed)
    n_plus, n_tot = np.asarray(n_plus), np.asarray(n_tot)
    p = n_plus / n_tot
    c = 2 * p - 1
    # Los mecanismos ideales caen sobre el borde, donde el margen estimado queda
    # sesgado hacia abajo. Con calibrated=True se rechaza solo si el margen es menor
    # que lo que produce el ruido de disparos desde el punto compatible más cercano.
    # calibrated=False conserva la regla inicial (bootstrap percentil), para comparar.
    if calibrated:
        rejected = []
        for idx, sign in ((0, 1), (1, -1)):
            p0 = np.clip((1 + nearest_compatible(c, sign)) / 2, 0.0, 1.0)
            null = 2 * rng.binomial(n_tot, p0, size=(n_boot, 3, 3)) / n_tot - 1
            threshold = float(np.quantile(margins(null)[idx], alpha))
            rejected.append(float(margins(c)[idx]) < min(threshold, -1e-9))
    else:
        boot = 2 * rng.binomial(n_tot, p, size=(n_boot, 3, 3)) / n_tot - 1
        rejected = [float(np.quantile(m, 1 - alpha)) < 0 for m in margins(boot)]
    no_ch, no_st = rejected
    verdict = {(False, True): "directa", (True, False): "comun",
               (False, False): "indeterminado", (True, True): "mezcla_u_otro"}[(no_ch, no_st)]
    return {"verdict": verdict, "C": c, "C_mqg": 1000 * c, "t": canonical_t(c),
            "margin_channel": float(margins(c)[0]), "margin_state": float(margins(c)[1])}


def intervention_matrix(n_plus_do: np.ndarray, n_tot: np.ndarray) -> dict:
    """n_plus_do[s, i, j]: disparos b=+1 midiendo sigma_j tras do(A = s·i), s=0 (+), 1 (-)."""
    n_plus_do, n_tot = np.asarray(n_plus_do, float), np.asarray(n_tot, float)
    e = 2 * n_plus_do / n_tot - 1
    m = 0.5 * (e[0] - e[1])
    var = (1 - e ** 2) / n_tot
    se = 0.5 * np.sqrt(var[0] + var[1])
    # error estándar mínimo para no declarar certeza cuando e = ±1
    se = np.maximum(se, 1.0 / n_tot[0])
    z = np.abs(m) / se
    return {"M": m, "se": se, "M_mqg": 1000 * m, "effect": bool(z.max() > 3.5),
            "frobenius": float(np.linalg.norm(m))}
