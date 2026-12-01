"""Noise-aware compilation/routing helpers for qang.

NumPy-only, pure functions. Models readout/decay/crosstalk proxies for
neutral-atom (Rydberg) and trapped-ion readout scenarios. Outputs qg_Z, m-qg,
and qga readings; compares naive selection ("sin qang") vs qang-aware cost.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .qga import qga_from_p0

__all__ = [
    "NoiseParams",
    "CrosstalkZZParams",
    "RydbergParams",
    "TrappedIonParams",
    "CompileCandidate",
    "CompileReport",
    "qg_z_to_mqg",
    "mqg_to_qg_z",
    "qga_from_qg_z",
    "readout_affine_mqg",
    "invert_readout_mqg",
    "apply_decay_dephasing",
    "crosstalk_zz_penalty",
    "rydberg_readout",
    "trapped_ion_readout",
    "score_candidate",
    "rank_candidates",
    "compare_without_vs_with_qang",
    "format_comparison_table",
]


def _f(value: Any, name: str) -> float:
    try:
        out = float(value)
    except Exception as exc:  # pragma: no cover - defensive
        raise TypeError(f"{name} must be numeric") from exc
    if not np.isfinite(out):
        raise ValueError(f"{name} must be finite")
    return out


def _clip_qg_z(qg_z: float) -> float:
    return float(np.clip(_f(qg_z, "qg_z"), -1.0, 1.0))


def _p0_from_qg_z(qg_z: float) -> float:
    return float(np.clip((1.0 + _clip_qg_z(qg_z)) / 2.0, 0.0, 1.0))


@dataclass(frozen=True)
class NoiseParams:
    t1_s: float | None = None
    tphi_s: float | None = None
    e01: float = 0.0
    e10: float = 0.0
    qg_z_ground: float = -1.0

    def __post_init__(self) -> None:
        for name in ("t1_s", "tphi_s"):
            value = getattr(self, name)
            if value is not None and _f(value, name) <= 0.0:
                raise ValueError(f"{name} must be > 0 when provided")
        for name in ("e01", "e10"):
            value = _f(getattr(self, name), name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if not -1.0 <= _f(self.qg_z_ground, "qg_z_ground") <= 1.0:
            raise ValueError("qg_z_ground must be in [-1, 1]")


@dataclass(frozen=True)
class CrosstalkZZParams:
    nu_hz_matrix: Sequence[Sequence[float]] | np.ndarray | None = None
    pair_nu_hz: Mapping[tuple[int, int], float] | None = None
    duration_s: float = 0.0
    weight: float = 1.0

    def __post_init__(self) -> None:
        if _f(self.duration_s, "duration_s") < 0.0:
            raise ValueError("duration_s must be >= 0")
        _f(self.weight, "weight")


@dataclass(frozen=True)
class RydbergParams:
    blockade_radius: float
    e_gr: float = 0.0
    e_rg: float = 0.0
    p_loss_per_s: float = 0.0
    omega: float | None = None
    delta: float | None = None
    min_pair_distance: float | None = None

    def __post_init__(self) -> None:
        if _f(self.blockade_radius, "blockade_radius") <= 0.0:
            raise ValueError("blockade_radius must be > 0")
        for name in ("e_gr", "e_rg"):
            value = _f(getattr(self, name), name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if not 0.0 <= _f(self.p_loss_per_s, "p_loss_per_s") <= 1e6:
            raise ValueError("p_loss_per_s must be finite and >= 0")
        if self.min_pair_distance is not None and _f(self.min_pair_distance, "min_pair_distance") < 0.0:
            raise ValueError("min_pair_distance must be >= 0 when provided")


@dataclass(frozen=True)
class TrappedIonParams:
    e_bright_dark: float = 0.0
    e_dark_bright: float = 0.0
    crosstalk_matrix: Sequence[Sequence[float]] | np.ndarray | None = None
    heating_rate: float = 0.0
    heating_weight: float = 0.0

    def __post_init__(self) -> None:
        for name in ("e_bright_dark", "e_dark_bright"):
            value = _f(getattr(self, name), name)
            if not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if _f(self.heating_rate, "heating_rate") < 0.0:
            raise ValueError("heating_rate must be >= 0")
        _f(self.heating_weight, "heating_weight")


@dataclass(frozen=True)
class CompileCandidate:
    name: str
    qg_z_ideal: float
    duration_s: float
    noise: NoiseParams = field(default_factory=NoiseParams)
    crosstalk: CrosstalkZZParams | None = None
    rydberg: RydbergParams | None = None
    ion: TrappedIonParams | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.name):
            raise ValueError("name must be non-empty")
        _clip_qg_z(self.qg_z_ideal)
        if _f(self.duration_s, "duration_s") < 0.0:
            raise ValueError("duration_s must be >= 0")


@dataclass(frozen=True)
class CompileReport:
    name: str
    qg_z_raw: float
    mqg_raw: float
    qga_raw: float
    qg_z_inv: float | None
    mqg_inv: float | None
    cost_total: float
    components: dict[str, float]
    selected: bool
    rationale: str


def qg_z_to_mqg(qg_z: float) -> float:
    return 1000.0 * _clip_qg_z(qg_z)


def mqg_to_qg_z(mqg: float) -> float:
    return _clip_qg_z(_f(mqg, "mqg") / 1000.0)


def qga_from_qg_z(qg_z: float) -> float:
    return float(qga_from_p0(_p0_from_qg_z(qg_z)))


def readout_affine_mqg(mqg: float, e01: float, e10: float) -> float:
    m = _f(mqg, "mqg")
    e01f = _f(e01, "e01")
    e10f = _f(e10, "e10")
    if not 0.0 <= e01f < 1.0 or not 0.0 <= e10f < 1.0:
        raise ValueError("readout errors must be in [0, 1)")
    k = 1.0 - e01f - e10f
    return float(k * m + 1000.0 * (e10f - e01f))


def invert_readout_mqg(mqg_raw: float, e01: float, e10: float, k_min: float = 1e-9) -> float | None:
    e01f = _f(e01, "e01")
    e10f = _f(e10, "e10")
    k = 1.0 - e01f - e10f
    if abs(k) < _f(k_min, "k_min"):
        return None
    return float((_f(mqg_raw, "mqg_raw") - 1000.0 * (e10f - e01f)) / k)


def apply_decay_dephasing(qg_z: float, duration_s: float, noise: NoiseParams) -> dict[str, float]:
    z = _clip_qg_z(qg_z)
    t = _f(duration_s, "duration_s")
    if t < 0.0:
        raise ValueError("duration_s must be >= 0")
    t1 = noise.t1_s
    tphi = noise.tphi_s
    gamma1 = 0.0 if t1 is None else float(1.0 - np.exp(-t / t1))
    gamma_phi = 0.0 if tphi is None else float(0.5 * (1.0 - np.exp(-t / tphi)))
    z_t1 = float((1.0 - gamma1) * z + gamma1 * _clip_qg_z(noise.qg_z_ground))
    z_out = float((1.0 - 2.0 * gamma_phi) * z_t1)
    z_out = _clip_qg_z(z_out)
    return {
        "qg_z": z_out,
        "mqg": qg_z_to_mqg(z_out),
        "qga": qga_from_qg_z(z_out),
        "gamma1": gamma1,
        "gamma_phi": gamma_phi,
    }


def _matrix_pairs(matrix: Sequence[Sequence[float]] | np.ndarray | None) -> list[tuple[int, int, float]]:
    if matrix is None:
        return []
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("matrix must be square")
    pairs: list[tuple[int, int, float]] = []
    n = arr.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            v = float(arr[i, j])
            if not np.isfinite(v):
                raise ValueError("matrix entries must be finite")
            if v != 0.0:
                pairs.append((i, j, v))
    return pairs


def crosstalk_zz_penalty(
    crosstalk: CrosstalkZZParams | None,
    active_pairs: Sequence[tuple[int, int]] | None = None,
) -> float:
    if crosstalk is None:
        return 0.0
    duration = _f(crosstalk.duration_s, "duration_s")
    weight = _f(crosstalk.weight, "weight")
    pair_map: dict[tuple[int, int], float] = {}
    for i, j, v in _matrix_pairs(crosstalk.nu_hz_matrix):
        pair_map[(i, j)] = float(v)
    if crosstalk.pair_nu_hz:
        for (i, j), v in crosstalk.pair_nu_hz.items():
            a, b = (int(i), int(j))
            if a == b:
                continue
            if a > b:
                a, b = b, a
            pair_map[(a, b)] = float(_f(v, "pair_nu_hz"))
    items = pair_map.items()
    if active_pairs is not None:
        active = {tuple(sorted((int(a), int(b)))) for a, b in active_pairs}
        items = [(k, v) for k, v in pair_map.items() if k in active]
    penalty = 0.0
    for _, nu in items:
        theta = 2.0 * np.pi * abs(float(nu)) * duration
        penalty += abs(theta)
    return float(weight * penalty)


def _readout_components(qg_z_physical: float, e01: float, e10: float, k_min: float = 1e-9) -> dict[str, float | None]:
    mqg = qg_z_to_mqg(qg_z_physical)
    mqg_raw = readout_affine_mqg(mqg, e01, e10)
    mqg_inv = invert_readout_mqg(mqg_raw, e01, e10, k_min=k_min)
    qg_raw = mqg_to_qg_z(mqg_raw)
    qg_inv = None if mqg_inv is None else mqg_to_qg_z(mqg_inv)
    return {
        "qg_z_raw": qg_raw,
        "mqg_raw": float(mqg_raw),
        "qga_raw": qga_from_qg_z(qg_raw),
        "qg_z_inv": qg_inv,
        "mqg_inv": None if mqg_inv is None else float(np.clip(mqg_inv, -1000.0, 1000.0)),
        "qga_inv": None if qg_inv is None else qga_from_qg_z(qg_inv),
    }


def rydberg_readout(
    qg_z_ideal: float,
    duration_s: float,
    params: RydbergParams,
    noise: NoiseParams | None = None,
) -> dict[str, float | bool | None]:
    base_noise = noise or NoiseParams()
    physical = apply_decay_dephasing(qg_z_ideal, duration_s, base_noise)
    qg_z_phys = float(physical["qg_z"])
    p_loss = float(1.0 - np.exp(-_f(params.p_loss_per_s, "p_loss_per_s") * _f(duration_s, "duration_s")))
    p_r_true = _p0_from_qg_z(qg_z_phys)
    p_g_true = 1.0 - p_r_true
    e_gr = _f(params.e_gr, "e_gr")
    e_rg = _f(params.e_rg, "e_rg")
    p_det_r = p_r_true * (1.0 - e_rg) * (1.0 - p_loss) + p_g_true * e_gr * (1.0 - p_loss)
    qg_z_after_loss = float(np.clip(1.0 - 2.0 * p_det_r - p_loss, -1.0, 1.0))
    mqg_after_loss = qg_z_to_mqg(qg_z_after_loss)
    mqg_raw = readout_affine_mqg(mqg_after_loss, e_gr, e_rg)
    mqg_inv = invert_readout_mqg(mqg_raw, e_gr, e_rg)
    qg_raw = mqg_to_qg_z(mqg_raw)
    qg_inv = None if mqg_inv is None else mqg_to_qg_z(mqg_inv)
    blocked = False
    if params.min_pair_distance is not None:
        blocked = bool(_f(params.min_pair_distance, "min_pair_distance") < _f(params.blockade_radius, "blockade_radius"))
    blockade_penalty = float("inf") if blocked else 0.0
    return {
        "qg_z_physical": qg_z_phys,
        "p_loss": p_loss,
        "qg_z_raw": qg_raw,
        "mqg_raw": float(mqg_raw),
        "qga_raw": qga_from_qg_z(qg_raw),
        "qg_z_inv": qg_inv,
        "mqg_inv": None if mqg_inv is None else float(np.clip(mqg_inv, -1000.0, 1000.0)),
        "qga_inv": None if qg_inv is None else qga_from_qg_z(qg_inv),
        "blocked": blocked,
        "blockade_penalty": blockade_penalty,
    }


def trapped_ion_readout(
    qg_z_ideal: float,
    duration_s: float,
    params: TrappedIonParams,
    noise: NoiseParams | None = None,
) -> dict[str, float | None]:
    base_noise = noise or NoiseParams()
    physical = apply_decay_dephasing(qg_z_ideal, duration_s, base_noise)
    qg_z_phys = float(physical["qg_z"])
    ro = _readout_components(qg_z_phys, params.e_bright_dark, params.e_dark_bright)
    xt_penalty = 0.0
    for _, _, v in _matrix_pairs(params.crosstalk_matrix):
        xt_penalty += abs(float(v))
    heat_penalty = float(_f(params.heating_rate, "heating_rate") * _f(duration_s, "duration_s") * _f(params.heating_weight, "heating_weight"))
    ro.update({
        "qg_z_physical": qg_z_phys,
        "crosstalk_penalty": float(xt_penalty),
        "heating_penalty": float(heat_penalty),
    })
    return ro


def _candidate_physical(candidate: CompileCandidate) -> dict[str, float | bool | None]:
    physical = apply_decay_dephasing(candidate.qg_z_ideal, candidate.duration_s, candidate.noise)
    out: dict[str, float | bool | None] = {
        "qg_z_physical": float(physical["qg_z"]),
        "gamma1": float(physical["gamma1"]),
        "gamma_phi": float(physical["gamma_phi"]),
    }
    if candidate.ion is not None:
        out.update(trapped_ion_readout(candidate.qg_z_ideal, candidate.duration_s, candidate.ion, candidate.noise))
    elif candidate.rydberg is not None:
        out.update(rydberg_readout(candidate.qg_z_ideal, candidate.duration_s, candidate.rydberg, candidate.noise))
    else:
        out.update(_readout_components(float(physical["qg_z"]), candidate.noise.e01, candidate.noise.e10))
    out["crosstalk_zz_penalty"] = crosstalk_zz_penalty(candidate.crosstalk)
    return out


def _default_weights() -> dict[str, float]:
    return {
        "decay": 500.0,
        "dephasing": 250.0,
        "readout_bias": 1.0,
        "readout_inv_instability": 200.0,
        "crosstalk_zz": 100.0,
        "ion_crosstalk": 100.0,
        "heating": 100.0,
        "rydberg_loss": 1000.0,
        "blockade": 1e9,
    }


def score_candidate(candidate: CompileCandidate, weights: dict[str, float] | None = None) -> CompileReport:
    w = _default_weights()
    if weights:
        w.update({k: float(v) for k, v in weights.items()})
    data = _candidate_physical(candidate)
    ideal = _clip_qg_z(candidate.qg_z_ideal)
    qg_raw = float(data["qg_z_raw"])  # type: ignore[arg-type]
    mqg_raw = float(data["mqg_raw"])  # type: ignore[arg-type]
    qga_raw = float(data["qga_raw"])  # type: ignore[arg-type]
    qg_inv = data.get("qg_z_inv")
    mqg_inv = data.get("mqg_inv")
    qg_inv_f = None if qg_inv is None else float(qg_inv)
    mqg_inv_f = None if mqg_inv is None else float(mqg_inv)

    components: dict[str, float] = {}
    components["decay"] = float(w["decay"] * abs(ideal - float(data["qg_z_physical"])))
    components["dephasing"] = float(w["dephasing"] * float(data.get("gamma_phi", 0.0)))
    bias_mqg = abs(mqg_raw - qg_z_to_mqg(float(data["qg_z_physical"])))
    components["readout_bias"] = float(w["readout_bias"] * bias_mqg / 1000.0)
    components["readout_inv_instability"] = 0.0 if mqg_inv_f is not None else float(w["readout_inv_instability"])
    components["crosstalk_zz"] = float(w["crosstalk_zz"] * float(data.get("crosstalk_zz_penalty", 0.0)))
    components["ion_crosstalk"] = float(w["ion_crosstalk"] * float(data.get("crosstalk_penalty", 0.0)))
    components["heating"] = float(w["heating"] * float(data.get("heating_penalty", 0.0)))
    components["rydberg_loss"] = float(w["rydberg_loss"] * float(data.get("p_loss", 0.0)))
    blocked = bool(data.get("blocked", False))
    components["blockade"] = float(w["blockade"] if blocked else 0.0)
    cost_total = float(sum(components.values()))

    rationale = "ok"
    if blocked:
        rationale = "blocked:Rydberg"
    elif mqg_inv_f is None:
        rationale = "readout:non-invertible"
    return CompileReport(
        name=candidate.name,
        qg_z_raw=qg_raw,
        mqg_raw=mqg_raw,
        qga_raw=qga_raw,
        qg_z_inv=qg_inv_f,
        mqg_inv=mqg_inv_f,
        cost_total=cost_total,
        components=components,
        selected=False,
        rationale=rationale,
    )


def rank_candidates(
    candidates: Sequence[CompileCandidate],
    weights: dict[str, float] | None = None,
) -> list[CompileReport]:
    reports = [score_candidate(c, weights=weights) for c in candidates]
    if not reports:
        return []
    best_idx = min(range(len(reports)), key=lambda i: (reports[i].cost_total, reports[i].name))
    out: list[CompileReport] = []
    for i, r in enumerate(reports):
        out.append(CompileReport(**{**r.__dict__, "selected": i == best_idx}))
    return out


def _naive_key(candidate: CompileCandidate) -> tuple[float, float, str]:
    ro = candidate.noise.e01 + candidate.noise.e10
    if candidate.ion is not None:
        ro = candidate.ion.e_bright_dark + candidate.ion.e_dark_bright
    if candidate.rydberg is not None:
        ro = candidate.rydberg.e_gr + candidate.rydberg.e_rg
    return (float(candidate.duration_s), float(ro), candidate.name)


def compare_without_vs_with_qang(
    candidates: Sequence[CompileCandidate],
    weights: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    reports = rank_candidates(candidates, weights=weights)
    if not candidates:
        return []
    naive_idx = min(range(len(candidates)), key=lambda i: _naive_key(candidates[i]))
    naive_name = candidates[naive_idx].name
    qang_name = next(r.name for r in reports if r.selected)
    rows: list[dict[str, Any]] = []
    for cand, rep in zip(candidates, reports):
        rows.append({
            "name": cand.name,
            "qg_Z_raw": rep.qg_z_raw,
            "mqg_raw": rep.mqg_raw,
            "qga_raw": rep.qga_raw,
            "qg_Z_inv": rep.qg_z_inv,
            "mqg_inv": rep.mqg_inv,
            "cost_total": rep.cost_total,
            "selected_without_qang": cand.name == naive_name,
            "selected_with_qang": rep.selected,
            "rationale": rep.rationale,
        })
    for row in rows:
        row["delta_selection"] = (
            "same" if naive_name == qang_name else f"without={naive_name} -> with={qang_name}"
        )
    return rows


def format_comparison_table(rows: Sequence[Mapping[str, Any]]) -> str:
    headers = [
        "name", "qg_Z_raw", "mqg_raw", "qga_raw", "qg_Z_inv", "mqg_inv",
        "cost_total", "sel_without", "sel_with", "delta_selection",
    ]
    lines = [" | ".join(headers)]
    for row in rows:
        vals = [
            str(row.get("name", "")),
            f"{float(row.get('qg_Z_raw', 0.0)):+.6f}",
            f"{float(row.get('mqg_raw', 0.0)):+.3f}",
            f"{float(row.get('qga_raw', 0.0)):.3f}",
            "" if row.get("qg_Z_inv") is None else f"{float(row['qg_Z_inv']):+.6f}",
            "" if row.get("mqg_inv") is None else f"{float(row['mqg_inv']):+.3f}",
            f"{float(row.get('cost_total', 0.0)):.6g}",
            "yes" if row.get("selected_without_qang") else "no",
            "yes" if row.get("selected_with_qang") else "no",
            str(row.get("delta_selection", "")),
        ]
        lines.append(" | ".join(vals))
    return "\n".join(lines)
