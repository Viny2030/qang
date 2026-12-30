"""tools/verify_qcolor.py -- coloreado one-hot con filtro por nodo (cap. 120).

Simulación exacta con matriz densidad y muestreo con semilla; sin hardware.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qang import qcolor as Q  # noqa: E402

SEED = 175006
# Ángulos (fase, mezclador) en qga de una capa, elegidos en la simulación ideal (rejilla de 25 qga).
CASES = (("triangulo c=3", 3, 3, Q.TRIANGLE, (425.0, 75.0)),
         ("ciclo4 c=2", 4, 2, Q.CYCLE4, (125.0, 175.0)))


# ---- sin qang: matrices de Kronecker, sin usar qang.qcolor -------------------
def np_run(n, c, edges, angles, t1):
    nq = n * c
    idx = np.arange(2**nq)
    bits = ((idx[:, None] >> np.arange(nq)) & 1).reshape(-1, n, c)
    valid = (bits.sum(axis=2) == 1).all(axis=1)
    cost = sum((bits[:, a] * bits[:, b]).sum(axis=1) for a, b in edges)

    def op(m, q):
        return np.kron(np.kron(np.eye(2 ** (nq - 1 - q)), m), np.eye(2**q))

    x, y = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]])
    pairs = [(k, (k + 1) % c) for k in range(c if c > 2 else 1)]
    psi = valid / np.sqrt(valid.sum())
    rho = np.outer(psi, psi).astype(complex)
    for phase, mix in angles:
        beta = 2 * np.pi * mix / 1000
        u = np.diag(np.exp(-2j * np.pi * phase / 1000 * cost))
        for node in range(n):
            for a, b in pairs:
                qa, qb = node * c + a, node * c + b
                h = (op(x, qa) @ op(x, qb) + op(y, qa) @ op(y, qb)) / 2
                u = (np.eye(2**nq) - 1j * np.sin(beta) * h + (np.cos(beta) - 1) * h @ h) @ u
        rho = u @ rho @ u.conj().T
        for q in range(nq):
            k0 = op(np.array([[1, 0], [0, np.sqrt(1 - t1)]]), q)
            k1 = op(np.array([[0, np.sqrt(t1)], [0, 0]]), q)
            d0 = np.diag(k0)
            rho = rho * np.outer(d0, d0) + k1 @ rho @ k1.T
    probs = np.real(np.diag(rho))
    kept = probs[valid].sum()
    filtered = np.where(valid, probs, 0) / kept
    proper = valid & (cost == 0)
    weight = bits.reshape(-1, nq).mean(axis=1)
    witness = 1000 * ((1 - 2 * probs @ weight) - (1 - 2 / c))
    return np.array([kept, probs @ cost, filtered @ cost, probs[proper].sum(), witness])


def compare() -> None:
    for name, n, c, edges, angles in CASES:
        cost = Q.conflicts(n, c, edges)
        proper = Q.valid_mask(n, c) & (cost == 0)
        raw = Q.run_qaoa(n, c, edges, [angles], t1=0.05)
        filtered, kept = Q.filter_coloring(raw, n, c)
        with_q = np.array([kept, raw @ cost, filtered @ cost, raw[proper].sum(), Q.witness_mqg(raw, n, c)])
        without = np_run(n, c, edges, [angles], 0.05)
        gap = np.abs(with_q - without).max()
        assert gap < 1e-9
        for label, m in (("sin qang", without), ("con qang", with_q)):
            print(f"{name} t1=0.05 {label}: kept={m[0]:.6f} conf_raw={m[1]:.6f} conf_filtrado={m[2]:.6f} "
                  f"propia_raw={m[3]:.6f} testigo={m[4]:.3f}")
        print(f"{name} brecha max sin/con = {gap:.1e}")


def main() -> None:
    compare()
    for name, n, c, edges, angles in CASES:
        cost = Q.conflicts(n, c, edges)
        proper = Q.valid_mask(n, c) & (cost == 0)
        for layers in (1, 3):
            seq = [angles] * layers
            ideal = Q.run_qaoa(n, c, edges, seq)
            for gamma in (0.02, 0.05):
                raw = Q.run_qaoa(n, c, edges, seq, t1=gamma)
                filtered, kept = Q.filter_coloring(raw, n, c)
                gap = np.abs(filtered - ideal).max()
                assert gap < 1e-12
                assert abs(kept - Q.kept_fraction(gamma, n, layers)) < 1e-12
                assert raw @ cost < ideal @ cost  # sin filtro parece haber menos conflictos
                assert abs(raw[proper].sum() - kept * filtered[proper].sum()) < 1e-12
                print(f"{name} L={layers} t1={gamma:.2f} kept={kept:.6f} gap={gap:.1e} "
                      f"conf ideal={ideal @ cost:.6f} raw={raw @ cost:.6f} "
                      f"filtrado={filtered @ cost:.6f} proper ideal={ideal[proper].sum():.6f} "
                      f"raw={raw[proper].sum():.6f} witness={Q.witness_mqg(raw, n, c):.3f} "
                      f"shots1000={Q.shots_needed(1000, kept)}")

    n, c, edges, angles = 3, 3, Q.TRIANGLE, (425.0, 75.0)
    cost = Q.conflicts(n, c, edges)
    # El desfase tras la última capa no se ve al medir en Z: se usan tres capas.
    ideal3 = Q.run_qaoa(n, c, edges, [angles] * 3)
    for p in (0.02, 0.05):
        filtered, kept = Q.filter_coloring(Q.run_qaoa(n, c, edges, [angles] * 3, dephasing=p), n, c)
        print(f"desfase L=3 p={p:.2f} kept={kept:.6f} L1={np.abs(filtered - ideal3).sum():.6f} "
              f"conf={filtered @ cost:.6f} ideal={ideal3 @ cost:.6f}")
    ideal = Q.run_qaoa(n, c, edges, [angles])
    for e in (0.01, 0.03):
        filtered, kept = Q.filter_coloring(Q.apply_readout(ideal, e, e), n, c)
        print(f"lectura e={e:.2f} kept={kept:.6f} L1={np.abs(filtered - ideal).sum():.6f} "
              f"conf={filtered @ cost:.6f}")

    raw = Q.run_qaoa(n, c, edges, [angles], t1=0.05)
    shots = np.random.default_rng(SEED).multinomial(20000, raw / raw.sum())
    filtered, kept = Q.filter_coloring(shots, n, c)
    print(f"muestreo 20000 t1=0.05 kept={kept:.4f} conf raw={shots @ cost / 20000:.4f} "
          f"filtrado={filtered @ cost:.4f}")
    print("verify_qcolor: OK (simulation only; no hardware, no gain over classical colouring)")


if __name__ == "__main__":
    main()
