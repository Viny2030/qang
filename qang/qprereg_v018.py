from __future__ import annotations

from typing import Dict


def _p(
    topic: str,
    name: str,
    family: str,
    metric: str,
    null_value: float,
    threshold: float,
    n_total: int,
    expected_status: str,
    nuance: str,
) -> Dict:
    return {
        "program": "qang-v018",
        "topic": topic,
        "name": name,
        "family": family,
        "metric": metric,
        "null_value": null_value,
        "threshold": threshold,
        "n_total": n_total,
        "n_control": n_total,
        "control_offset_qga": 50,
        "alpha": 0.05,
        "seed": 171000 + int(topic[1:]),
        "expected_status": expected_status,
        "nuance": nuance,
    }


PREDICTIONS: Dict[str, Dict] = {
    "T01": _p("T01", "noniid_bayesian_quantization", "qbayes_noniid", "posterior_drift_mqg", 8.0, 2.0, 65536, "exact", "simulation"),
    "T02": _p("T02", "nonlinear_estimation", "qestim_nonlinear", "delta_bias_fraction", 5.0, 1.0, 65536, "exact", "simulation"),
    "T03": _p("T03", "geometric_sector_metric", "qgeom_sector", "curvature_ratio", 1.0, 1.2, 65536, "exact", "simulation"),
    "T04": _p("T04", "concentration_of_measure", "qconcentration", "tail_exponent", 0.0, 0.3, 65536, "exact", "simulation"),
    "T05": _p("T05", "zero_noise_allocation", "qmitigation_alloc", "mse_ratio", 1.0, 2.0, 65536, "exact", "simulation"),
    "T06": _p("T06", "curvature_aware_pairing", "qcurvature", "curvature_gap_rad", 0.0, 0.1, 65536, "exact", "simulation"),
    "T07": _p("T07", "heterogeneous_leakage", "qleakage_hetero", "bias_mqg", 20.0, 5.0, 65536, "exact", "simulation"),
    "T08": _p("T08", "metrological_audit", "qaudit", "false_positive_rate", 0.05, 0.05, 65536, "exact", "simulation"),
    "T09": _p("T09", "collective_neutrino_phase", "qcollective", "phase_drift_qga", 50.0, 10.0, 65536, "exact", "simulation"),
    "T10": _p("T10", "beyond_pyscf_chemistry", "qchem_beyond", "energy_error_mha", 5.0, 1.6, 65536, "unverified", "optional_sdk"),
    "T11": _p("T11", "nonmarkov_metrology", "qmetro_nonmarkov", "coherence_deviation_pct", 20.0, 5.0, 65536, "exact", "simulation"),
    "T12": _p("T12", "relativistic_demarcation", "qdemarc_rel", "eta_upper", 0.5, 0.693, 65536, "against", "theoretical_bound"),
    "T13": _p("T13", "robotic_feedback_loop", "qrobot_loop", "success_fidelity", 0.5, 0.9, 65536, "exact", "simulation"),
    "T14": _p("T14", "quantum_bandit", "qbandit", "regret_ratio", 1.0, 0.5, 65536, "exact", "simulation"),
    "T15": _p("T15", "sector_mixer", "qsector_mixer", "mixing_gain", 0.0, 0.1, 65536, "exact", "simulation"),
    "T16": _p("T16", "changepoint_detection", "qchangepoint", "detection_delay", 20.0, 5.0, 65536, "exact", "simulation"),
    "T17": _p("T17", "bioexciton_transfer", "qbioexciton", "transfer_efficiency", 0.5, 0.8, 65536, "exact", "simulation"),
    "T18": _p("T18", "radical_pair_coherence", "qradical", "t2_ratio", 1.0, 1.5, 65536, "exact", "simulation"),
    "T19": _p("T19", "atmospheric_polarization", "qatmos", "contrast_gain", 0.0, 0.2, 65536, "exact", "simulation"),
    "T20": _p("T20", "two_stream_entropy", "qtwostream", "entropy_reduction", 0.0, 0.0, 65536, "no gain", "theoretical_bound"),
    "T21": _p("T21", "geophysical_inversion", "qgeo_inverse", "rmse_ms", 3.0, 1.0, 65536, "exact", "simulation"),
    "T22": _p("T22", "gravimeter_network", "qgravnet", "fusion_gain", 1.0, 1.01, 65536, "no gain", "fusion_bound"),
    "T23": _p("T23", "astrophysical_polarimetry", "qastro_pol", "polarization_bias", 0.05, 0.02, 65536, "exact", "simulation"),
    "T24": _p("T24", "space_link_qkd", "qspace_link", "secure_key_ratio", 1.0, 1.0, 10000000, "no gain", "loss_bound"),
    "T25": _p("T25", "scrambling_symmetry", "qscramble_sym", "recoverable_fraction", 0.2, 0.5, 65536, "exact", "simulation"),
    "T26": _p("T26", "uhe_neutrino_separation", "qneutrino_uhe", "separation_resolution_m", 1.0e-7, 4.0e-8, 65536, "no gain", "energy_bound"),
}


def topics() -> tuple:
    return tuple(PREDICTIONS)


def prediction(topic: str) -> Dict:
    return dict(PREDICTIONS[topic.upper()])


def all_predictions() -> Dict[str, Dict]:
    return {key: dict(value) for key, value in PREDICTIONS.items()}
