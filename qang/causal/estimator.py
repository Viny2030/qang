from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np

from .types import BlochCounts
from .metrics import (
    qang_state,
    wrap_angle,
    geodesic_angle,
    csi_qang,
    bures_bloch_distance,
)


def _exp_from_counts(counts: BlochCounts) -> Tuple[float, float, float]:
    out = []
    for n_pos, n_neg in (counts.X, counts.Y, counts.Z):
        n_tot = n_pos + n_neg
        if n_tot <= 0:
            raise ValueError("Cada base {X, Y, Z} debe tener al menos 1 shot.")
        out.append((n_pos - n_neg) / n_tot)
    return out[0], out[1], out[2]


def _boot_exp(counts: BlochCounts, n_boot: int, rng: np.random.Generator):
    out = []
    for n_pos, n_neg in (counts.X, counts.Y, counts.Z):
        n_tot = n_pos + n_neg
        k = rng.binomial(n=n_tot, p=np.clip(n_pos / n_tot, 0.0, 1.0), size=n_boot)
        out.append((2.0 * k - n_tot) / n_tot)
    return tuple(out)


def qang_causal_estimate(
    counts_base: BlochCounts,
    counts_do: BlochCounts,
    n_boot: int = 2000,
    seed: int = 42,
    coh_tol: float = 0.03,
    conf_tol: float = 0.005,
    r_min: float = 0.1,
    ideal_ref: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """Estimador causal puntual + bootstrap multinomial + guardrail polar/radial."""
    rng = np.random.default_rng(seed)
    q0 = qang_state(*_exp_from_counts(counts_base), r_min=r_min)
    q1 = qang_state(*_exp_from_counts(counts_do), r_min=r_min)

    r0_vec = np.array([float(q0["ex"]), float(q0["ey"]), float(q0["ez"])])
    r1_vec = np.array([float(q1["ex"]), float(q1["ey"]), float(q1["ez"])])
    dr_vec = r1_vec - r0_vec
    ate_qang = float(np.linalg.norm(dr_vec))

    # Ángulo geodésico y distancia de Bures (invariantes a singularidad polar)
    d_geo = geodesic_angle(r0_vec, r1_vec)
    d_bures = bures_bloch_distance(r0_vec, r1_vec)
    csi_val = csi_qang(r0_vec, r1_vec)

    r_low = (float(q0["r"]) < r_min) or (float(q1["r"]) < r_min)
    if r_low:
        d_theta = float("nan")
        d_phi = float("nan")
        d_coh = 0.0
    else:
        d_theta = float(q1["theta"] - q0["theta"])
        d_phi = float(wrap_angle(q1["phi"] - q0["phi"]))
        d_coh = d_geo

    d_conf = float(q1["qg_S"] - q0["qg_S"])
    d_r = float(q1["r"] - q0["r"])

    # Bootstrap multinomial vectorizado sobre el ángulo geodésico
    b0_ex, b0_ey, b0_ez = _boot_exp(counts_base, n_boot, rng)
    b1_ex, b1_ey, b1_ez = _boot_exp(counts_do, n_boot, rng)
    b0 = qang_state(b0_ex, b0_ey, b0_ez)
    b1 = qang_state(b1_ex, b1_ey, b1_ez)

    dot = b0_ex * b1_ex + b0_ey * b1_ey + b0_ez * b1_ez
    denom = np.maximum(b0["r"] * b1["r"], 1e-12)
    bd_coh = np.arccos(np.clip(dot / denom, -1.0, 1.0))
    if r_low:
        bd_coh = np.zeros_like(bd_coh)
    bd_conf = b1["qg_S"] - b0["qg_S"]

    ci_coh = tuple(float(x) for x in np.percentile(bd_coh, [2.5, 97.5]))
    ci_conf = tuple(float(x) for x in np.percentile(bd_conf, [2.5, 97.5]))

    coh_sig = (not r_low) and (ci_coh[0] > coh_tol)
    conf_sig = (ci_conf[0] > conf_tol) or (ci_conf[1] < -conf_tol)

    if coh_sig and not conf_sig:
        diag, code = "Causa directa coherente", "coherent"
    elif not coh_sig and conf_sig:
        diag, code = "Confusión / decoherencia inducida", "confounder"
    elif coh_sig and conf_sig:
        diag, code = "Causa mixta (CPTP ruidoso)", "mixed"
    else:
        diag, code = "Independencia causal local", "null"

    estimates: Dict[str, float] = {
        "delta_theta": d_theta,
        "delta_phi": d_phi,
        "delta_coh": d_coh,
        "delta_bures": d_bures,
        "delta_conf": d_conf,
        "delta_r": d_r,
        "csi_qang": csi_val,
        "ate_qang": ate_qang,
    }
    if ideal_ref is not None:
        ref_ate = float(ideal_ref["estimates"]["ate_qang"])  # type: ignore[index]
        estimates["delta_hw"] = ate_qang - ref_ate

    return {
        "base": {k: float(v) for k, v in q0.items()},
        "do": {k: float(v) for k, v in q1.items()},
        "estimates": estimates,
        "ci95": {"delta_coh": ci_coh, "delta_conf": ci_conf},
        "r_low_guardrail": r_low,
        "diagnosis": diag,
        "code": code,
    }
