from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang.qml import WeightQNN
from qang.qmitigation_alloc import optimal_allocation
from qang.qshots import aer_z_memory, apply_readout_confusion, qg_z_from_bits
from qang.qcompile import CompileCandidate, NoiseParams, compare_without_vs_with_qang

THETA_QGA = 80.0
E01 = 0.06
E10 = 0.02
SHOTS_GRID = (256, 1024, 4096, 8192)
N_BOOT = 200
SEED = 177701


def _check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def corrected_qg_z(bits: np.ndarray, e01: float, e10: float) -> float:
    k = 1.0 - e01 - e10
    raw = qg_z_from_bits(bits)
    return float(np.clip((raw - (e10 - e01)) / k, -1.0, 1.0))


def score(bits: np.ndarray, e01: float, e10: float, corrected: bool, readout_seed: int) -> float:
    obs = apply_readout_confusion(bits, e01=e01, e10=e10, seed=readout_seed)
    return corrected_qg_z(obs, e01, e10) if corrected else qg_z_from_bits(obs)


def bootstrap_scores(bits, e01, e10, corrected, rng, n_boot=N_BOOT):
    n = len(bits)
    out = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(bits, size=n, replace=True)
        out[i] = score(sample, e01, e10, corrected, readout_seed=int(rng.integers(0, 2**31 - 1)))
    return out


def _sample_features(model, theta, x, shots, qang, gamma, rng):
    probs = model.probs(theta, model.encode(x), gamma=gamma)[0]
    probs = probs / probs.sum()
    counts = rng.multinomial(shots, probs)
    sampled = counts / shots
    return model.qg_z(sampled[None, :], qang=qang)[0]


def _loss_from_features(features, model, head, y):
    z = float(features @ head[:-1] + head[-1])
    p = 1.0 / (1.0 + np.exp(-z))
    return float((p - y) ** 2)


def _gradient_estimates(n_total: int = 1024, n_rep: int = 120, gamma: float = 0.08):
    rng = np.random.default_rng(SEED + 900)
    model = WeightQNN(n_qubits=2, weight=1, layers=1, sublayers=[[(0, 1)]], readout="z")
    theta0 = np.array([0.35], dtype=float)
    x = np.array([[0.2]], dtype=float)
    y = 1.0
    head = np.array([0.7, -0.3, 0.1], dtype=float)
    h = 0.2
    c_spsa = 0.15

    def loss(theta, shots, qang, local_rng):
        feat = _sample_features(model, theta, x, shots=shots, qang=qang, gamma=gamma, rng=local_rng)
        return _loss_from_features(feat, model, head, y)

    def exact(theta, qang):
        probs = model.probs(theta, model.encode(x), gamma=gamma)
        feat = model.qg_z(probs, qang=qang)[0]
        return _loss_from_features(feat, model, head, y)

    true_ps = (exact(theta0 + np.array([h]), True) - exact(theta0 - np.array([h]), True)) / (2 * h)

    rows = []
    for method in ("parameter_shift", "spsa"):
        for mode in ("naive", "qang_alloc"):
            est = np.empty(n_rep, dtype=float)
            for i in range(n_rep):
                local = np.random.default_rng(SEED + 1000 + i)
                if method == "parameter_shift":
                    t_plus, t_minus = theta0 + np.array([h]), theta0 - np.array([h])
                    delta = None
                else:
                    delta = local.choice([-1.0, 1.0], size=theta0.shape)
                    t_plus, t_minus = theta0 + c_spsa * delta, theta0 - c_spsa * delta
                if mode == "naive":
                    n_plus = n_total // 2
                    n_minus = n_total - n_plus
                    qang = False
                else:
                    # qang-aware: corrected/filtered readout + fixed-budget allocation by
                    # estimated feature variance proxy (higher variance gets more shots).
                    probe = np.random.default_rng(SEED + 2000 + i)
                    p_plus = model.probs(t_plus, model.encode(x), gamma=gamma)[0]
                    p_minus = model.probs(t_minus, model.encode(x), gamma=gamma)[0]
                    v_plus = float(np.sum(p_plus * (1 - p_plus)))
                    v_minus = float(np.sum(p_minus * (1 - p_minus)))
                    n_plus, n_minus = optimal_allocation(n_total, [v_plus, v_minus], [1.0, 1.0])
                    qang = True
                    local = probe
                l_plus = loss(t_plus, n_plus, qang, local)
                l_minus = loss(t_minus, n_minus, qang, local)
                if method == "parameter_shift":
                    est[i] = (l_plus - l_minus) / (2 * h)
                else:
                    est[i] = ((l_plus - l_minus) / (2 * c_spsa)) * delta[0]
            bias = float(np.mean(est) - true_ps)
            std = float(np.std(est, ddof=1))
            mse = float(np.mean((est - true_ps) ** 2))
            rows.append({"method": method, "mode": mode, "bias": bias, "std": std, "mse": mse, "mean": float(np.mean(est))})
    return true_ps, rows


def check() -> list[str]:
    errors: list[str] = []
    ideal_qg = float(np.cos(2 * np.pi * THETA_QGA / 1000.0))
    rows = []
    for n in SHOTS_GRID:
        bits = aer_z_memory(THETA_QGA, shots=n, seed=SEED + n)
        raw = bootstrap_scores(bits, E01, E10, False, np.random.default_rng(SEED + 10 + n))
        corr = bootstrap_scores(bits, E01, E10, True, np.random.default_rng(SEED + 20 + n))
        row = {
            "N": n,
            "raw_mean": float(raw.mean()),
            "corr_mean": float(corr.mean()),
            "raw_bias": abs(float(raw.mean()) - ideal_qg),
            "corr_bias": abs(float(corr.mean()) - ideal_qg),
            "raw_std": float(raw.std(ddof=1)),
            "corr_std": float(corr.std(ddof=1)),
            "raw_mse": float(np.mean((raw - ideal_qg) ** 2)),
            "corr_mse": float(np.mean((corr - ideal_qg) ** 2)),
        }
        rows.append(row)

    report = compare_without_vs_with_qang(
        [
            CompileCandidate(
                name="fast_bad_t1",
                qg_z_ideal=ideal_qg,
                duration_s=1e-6,
                noise=NoiseParams(t1_s=5e-6, tphi_s=10e-6, e01=0.01, e10=0.01),
            ),
            CompileCandidate(
                name="slow_good_t1",
                qg_z_ideal=ideal_qg,
                duration_s=2e-6,
                noise=NoiseParams(t1_s=5e-3, tphi_s=10e-3, e01=0.01, e10=0.01),
            ),
        ]
    )

    last = rows[-1]
    _check(last["corr_bias"] < last["raw_bias"], "corrected bias should be smaller than raw bias at largest N", errors)
    _check(last["corr_mse"] < last["raw_mse"], "corrected MSE should be smaller than raw MSE at largest N", errors)
    _check(last["corr_bias"] < 0.02, f"corrected bias too large: {last['corr_bias']}", errors)
    _check(last["raw_bias"] > 0.05, f"raw bias unexpectedly small: {last['raw_bias']}", errors)
    by_name = {r["name"]: r for r in report}
    selected_without = next(r["name"] for r in report if r["selected_without_qang"])
    selected_with = next(r["name"] for r in report if r["selected_with_qang"])
    cost_ratio = by_name["fast_bad_t1"]["cost_total"] / by_name["slow_good_t1"]["cost_total"]
    _check(selected_without == "fast_bad_t1", "naive selection should pick fast_bad_t1", errors)
    _check(selected_with == "slow_good_t1", "qang selection should pick slow_good_t1", errors)
    _check(cost_ratio > 100.0, "qang-aware cost ratio should be large", errors)

    true_grad, grad_rows = _gradient_estimates()
    grad_by = {(r["method"], r["mode"]): r for r in grad_rows}
    for method in ("parameter_shift", "spsa"):
        naive = grad_by[(method, "naive")]
        qang = grad_by[(method, "qang_alloc")]
        _check(qang["mse"] <= naive["mse"] * 1.05, f"{method}: qang MSE should not exceed naive MSE materially", errors)
        _check(abs(qang["bias"]) <= abs(naive["bias"]) + 0.02, f"{method}: qang bias should not be worse than naive", errors)
        _check(np.isfinite(qang["std"]) and qang["std"] > 0, f"{method}: std must be finite/nonzero", errors)

    print("cap77 finite-shot QML/encoding audit:")
    print("theta_qga =", THETA_QGA)
    print("ideal_qg_z =", round(ideal_qg, 6))
    print("N | raw_bias | corr_bias | raw_std | corr_std | raw_mse | corr_mse")
    for r in rows:
        print(
            f"{r['N']} | {r['raw_bias']:.6f} | {r['corr_bias']:.6f} | {r['raw_std']:.6f} | "
            f"{r['corr_std']:.6f} | {r['raw_mse']:.6f} | {r['corr_mse']:.6f}"
        )
    print("selection =", selected_without, "->", selected_with)
    print("cost_ratio =", round(cost_ratio, 6))
    print("gradient_true_parameter_shift =", round(true_grad, 6))
    print("method | mode | bias | std | mse")
    for r in grad_rows:
        print(f"{r['method']} | {r['mode']} | {r['bias']:.6f} | {r['std']:.6f} | {r['mse']:.6f}")
    print(f"{'PASS' if not errors else 'FAIL'}  ({len(errors)} errors)")
    return errors


if __name__ == "__main__":
    raise SystemExit(1 if check() else 0)
