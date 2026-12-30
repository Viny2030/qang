"""tools/verify_qanomaly.py -- cap. 125: las mismas métricas sin qang y con qang, y líneas base."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qanomaly as A  # noqa: E402

SEEDS = range(175006, 175026)


def np_auc(score, y):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def main() -> None:
    out = {k: [] for k in ("fidelidad sin", "fidelidad con", "fidelidad 100 disparos", "RBF", "Mahalanobis")}
    gap = 0.0
    for seed in SEEDS:
        ref, test, y = A.make_data(seed)
        d = test[:, None, :] - ref[None, :, :]
        without = np.prod(np.cos(d / 2) ** 2, axis=2)
        with_q = A.fidelity_kernel(test, ref)
        gap = max(gap, float(np.abs(without - with_q).max()))
        rbf = np.exp(-(d**2).sum(axis=2) / 4)  # mismo ancho que la fidelidad cerca de 0
        delta = test - ref.mean(axis=0)
        maha = np.einsum("ij,jk,ik->i", delta, np.linalg.inv(np.cov(ref.T)), delta)
        sampled = A.sampled_kernel(with_q, 100, np.random.default_rng(seed))
        out["fidelidad sin"].append(np_auc(1 - without.mean(axis=1), y))
        out["fidelidad con"].append(A.auc(A.scores(with_q), y))
        out["fidelidad 100 disparos"].append(A.auc(A.scores(sampled), y))
        out["RBF"].append(A.auc(A.scores(rbf), y))
        out["Mahalanobis"].append(np_auc(maha, y))
    assert gap < 1e-12
    for name, values in out.items():
        print(f"{name:24s} AUC={np.mean(values):.6f} desvio={np.std(values):.6f}")
    diff = np.array(out["fidelidad con"]) - np.array(out["RBF"])
    print(f"brecha max de nucleo sin/con={gap:.1e}; fidelidad-RBF={diff.mean():+.6f} "
          f"gana en {(diff > 0).sum()}/{len(diff)} semillas")
    print("verify_qanomaly: OK (synthetic data; no gain over classical baselines claimed)")


if __name__ == "__main__":
    main()
