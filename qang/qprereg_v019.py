from __future__ import annotations

from typing import Dict


def _p(
    topic: str,
    name: str,
    family: str,
    metric: str,
    null_value: float,
    threshold: float,
    direction: str,
    expected_status: str,
    nuance: str,
    n_total: int = 65536,
) -> Dict:
    return {
        "program": "qang-v019",
        "topic": topic,
        "name": name,
        "family": family,
        "metric": metric,
        "null_value": null_value,
        "threshold": threshold,
        "direction": direction,
        "n_total": n_total,
        "n_control": n_total,
        "control_offset_qga": 50,
        "alpha": 0.05,
        "seed": 172000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p("T01", "hierarchical_noniid", "qbayes_noniid", "coverage_gain", 0.85, 0.05, "gain", "exact", "simulation"),
    "T02": _p("T02", "second_order_entropy_bias", "qestim_nonlinear", "bias_reduction_pp", 5.0, 1.0, "gain", "exact", "simulation"),
    "T03": _p("T03", "geometric_sector_metric", "qgeom_sector", "curvature_ratio", 1.0, 1.2, "gain", "exact", "simulation"),
    "T04": _p("T04", "concentration_of_measure", "qconcentration", "tail_exponent", 0.0, 0.3, "gain", "exact", "simulation"),
    "T05": _p("T05", "zero_noise_allocation", "qmitigation_alloc", "mse_ratio", 1.0, 2.0, "gain", "exact", "simulation"),
    "T06": _p("T06", "curvature_aware_pairing", "qcurvature", "curvature_gap_rad", 0.0, 0.1, "gain", "exact", "simulation"),
    "T07": _p("T07", "heterogeneous_leakage", "qleakage_hetero", "bias_mqg", 20.0, 5.0, "gain", "exact", "simulation"),
    "T08": _p("T08", "preregistered_audit", "qaudit", "false_positive_rate", 0.05, 0.05, "no_gain", "exact", "simulation"),
    "T09": _p("T09", "collective_neutrino_phase", "qv019_fronts", "phase_drift_qga", 50.0, 10.0, "gain", "exact", "simulation"),
    "T10": _p("T10", "beyond_pyscf_chemistry", "qv019_fronts", "energy_error_mha", 5.0, 1.6, "gain", "unverified", "optional_sdk"),
    "T11": _p("T11", "nonmarkov_metrology", "qv019_fronts", "coherence_deviation_pct", 20.0, 5.0, "gain", "exact", "simulation"),
    "T12": _p("T12", "relativistic_demarcation", "qdemarc_rel", "eta_upper", 0.5, 0.693, "against", "against", "theoretical_bound"),
    "T13": _p("T13", "robotic_feedback_loop", "qv019_fronts", "success_fidelity", 0.5, 0.9, "gain", "exact", "simulation"),
    "T14": _p("T14", "quantum_bandit", "qv019_fronts", "regret_ratio", 1.0, 0.5, "gain", "exact", "simulation"),
    "T15": _p("T15", "sector_mixer", "qv019_fronts", "mixing_gain", 0.0, 0.1, "gain", "exact", "simulation"),
    "T16": _p("T16", "changepoint_detection", "qv019_fronts", "detection_delay", 20.0, 5.0, "gain", "exact", "simulation"),
    "T17": _p("T17", "bioexciton_transfer", "qv019_fronts", "transfer_efficiency", 0.5, 0.8, "gain", "exact", "simulation"),
    "T18": _p("T18", "radical_pair_coherence", "qv019_fronts", "t2_ratio", 1.0, 1.5, "gain", "exact", "simulation"),
    "T19": _p("T19", "atmospheric_polarization", "qv019_fronts", "contrast_gain", 0.0, 0.2, "gain", "exact", "simulation"),
    "T20": _p("T20", "two_stream_affine", "qtwostream", "entropy_reduction", 0.0, 0.0, "no_gain", "no gain", "theoretical_bound"),
    "T21": _p("T21", "geophysical_inversion", "qv019_fronts", "rmse_ms", 3.0, 1.0, "gain", "exact", "simulation"),
    "T22": _p("T22", "gravimeter_network", "qv019_fronts", "fusion_gain", 1.0, 1.01, "no_gain", "no gain", "fusion_bound"),
    "T23": _p("T23", "astrophysical_polarimetry", "qv019_fronts", "polarization_bias", 0.05, 0.02, "gain", "exact", "simulation"),
    "T24": _p("T24", "space_link_qkd", "qv019_fronts", "secure_key_ratio", 1.0, 1.0, "no_gain", "no gain", "loss_bound", 10000000),
    "T25": _p("T25", "scrambling_symmetry", "qv019_fronts", "recoverable_fraction", 0.2, 0.5, "gain", "exact", "simulation"),
    "T26": _p("T26", "uhe_neutrino_coherence", "qneutrino_uhe", "separation_resolution_m", 1.0e-7, 4.0e-8, "no_gain", "no gain", "energy_bound"),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
