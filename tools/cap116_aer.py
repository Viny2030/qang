"""Experimentos con disparos en Qiskit Aer (simulación, sin hardware).

    python tools/cap116_aer.py
"""
import json
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
from cqi_cap116 import AXES, classify_observational, intervention_matrix, margins

HERE = Path(__file__).resolve().parent


def to_z(qc, q, axis):
    if axis == "X":
        qc.h(q)
    elif axis == "Y":
        qc.sdg(q); qc.h(q)


def from_z(qc, q, axis):
    if axis == "X":
        qc.h(q)
    elif axis == "Y":
        qc.h(q); qc.s(q)


GATES = {"identidad": lambda qc, q: qc.id(q),
         "rz90": lambda qc, q: qc.rz(np.pi / 2, q),
         "ry60": lambda qc, q: qc.ry(np.pi / 3, q)}


def direct_obs(i, j, gate):
    qc = QuantumCircuit(2, 2)          # q0 ancilla (deja A máximamente mezclado), q1 = sistema
    qc.h(0); qc.cx(0, 1)
    to_z(qc, 1, i); qc.measure(1, 0); from_z(qc, 1, i)
    GATES[gate](qc, 1)
    to_z(qc, 1, j); qc.measure(1, 1)
    return qc


def common_obs(i, j):
    qc = QuantumCircuit(2, 2)          # q0 = A, q1 = B, fuente Phi+
    qc.h(0); qc.cx(0, 1)
    to_z(qc, 0, i); to_z(qc, 1, j)
    qc.measure(0, 0); qc.measure(1, 1)
    return qc


def classical_obs(i, j):
    qc = QuantumCircuit(3, 2)          # q2 = Z oculto; lo copia a A y a B y se traza
    qc.h(2); qc.cx(2, 0); qc.cx(2, 1)
    to_z(qc, 0, i); to_z(qc, 1, j)
    qc.measure(0, 0); qc.measure(1, 1)
    return qc


def prep(qc, q, sign, axis):
    if sign < 0:
        qc.x(q)
    from_z(qc, q, axis)


def direct_do(s, i, j, gate):
    qc = QuantumCircuit(1, 1)
    prep(qc, 0, s, i); GATES[gate](qc, 0); to_z(qc, 0, j); qc.measure(0, 0)
    return qc


def common_do(s, i, j, classical=False):
    qc = QuantumCircuit(3, 1)          # q0 = A intervenido, q1 = B, q2 = resto de la fuente
    if classical:
        qc.h(2); qc.cx(2, 0); qc.cx(2, 1)
    else:
        qc.h(2); qc.cx(2, 1)
    qc.reset(0); prep(qc, 0, s, i)     # do(A): se descarta A y se prepara de nuevo
    to_z(qc, 1, j); qc.measure(1, 0)
    return qc


def noise_model():
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(depolarizing_error(0.002, 1), ["h", "x", "s", "sdg", "id", "ry"])
    nm.add_all_qubit_quantum_error(depolarizing_error(0.01, 2), ["cx"])
    nm.add_all_qubit_readout_error(ReadoutError([[0.98, 0.02], [0.02, 0.98]]))
    return nm


class Lab:
    def __init__(self, shots, seed, noisy):
        self.sim = AerSimulator(noise_model=noise_model()) if noisy else AerSimulator()
        self.shots, self.rng = shots, np.random.default_rng(seed)

    def counts(self, qc, shots):
        if shots == 0:
            return {}
        seed = int(self.rng.integers(1, 2 ** 31))
        return self.sim.run(qc, shots=shots, seed_simulator=seed).result().get_counts()

    def mechanism(self, spec):
        """spec: lista de (peso, tipo, puerta). Cada disparo sortea un mecanismo."""
        obs, tot = np.zeros((3, 3), int), np.full((3, 3), self.shots)
        do = np.zeros((2, 3, 3), int)
        weights = [w for w, _, _ in spec]
        for a, i in enumerate(AXES):
            for b, j in enumerate(AXES):
                split = self.rng.multinomial(self.shots, weights)
                for n, (_, kind, gate) in zip(split, spec):
                    qc = (direct_obs(i, j, gate) if kind == "directa"
                          else common_obs(i, j) if kind == "comun" else classical_obs(i, j))
                    for key, k in self.counts(qc, int(n)).items():
                        if key.count("1") % 2 == 0:
                            obs[a, b] += k
                for s, sign in enumerate((1, -1)):
                    split = self.rng.multinomial(self.shots, weights)
                    for n, (_, kind, gate) in zip(split, spec):
                        qc = (direct_do(sign, i, j, gate) if kind == "directa"
                              else common_do(sign, i, j, classical=(kind == "clasica")))
                        do[s, a, b] += self.counts(qc, int(n)).get("0", 0)
        return obs, do, tot


CASES = {
    "directa_identidad": ([(1.0, "directa", "identidad")], "directa", True),
    "directa_rz90": ([(1.0, "directa", "rz90")], "directa", True),
    "directa_ry60": ([(1.0, "directa", "ry60")], "directa", True),
    "comun_Bell": ([(1.0, "comun", None)], "comun", False),
    "comun_clasica_Z": ([(1.0, "clasica", None)], "indeterminado", False),
    "mezcla_50_50": ([(0.5, "directa", "identidad"), (0.5, "comun", None)], None, True),
}


def main(shots=2048, reps=40):
    out = {}
    for noisy in (False, True):
        label = "ruido" if noisy else "ideal"
        print(f"\n=== Aer {label}, {shots} disparos por configuración, {reps} repeticiones")
        for name, (spec, expected, has_effect) in CASES.items():
            tally, eff, ms, ds = {}, 0, [], []
            for r in range(reps):
                lab = Lab(shots, 1000 * r + 17, noisy)
                obs, do, tot = lab.mechanism(spec)
                res = classify_observational(obs, tot, seed=r)
                iv = intervention_matrix(do, np.stack([tot, tot]))
                tally[res["verdict"]] = tally.get(res["verdict"], 0) + 1
                eff += iv["effect"]
                ms.append(iv["M"]); ds.append(res["C"] - iv["M"])
            m, d = np.mean(ms, axis=0), np.mean(ds, axis=0)
            row = dict(esperado=expected, veredictos=tally, efecto_do_detectado=eff / reps,
                       efecto_verdadero=has_effect,
                       norma_M=round(float(np.linalg.norm(m)), 3),
                       norma_Delta=round(float(np.linalg.norm(d)), 3))
            out[f"{label}_{name}"] = row
            print(f"  {name:18s} {tally}  efecto_do={eff / reps:.2f}  |M|={row['norma_M']}  |C-M|={row['norma_Delta']}")

    print("\n=== Potencia del criterio observacional según disparos (Aer con ruido)")
    for n in (128, 512, 2048, 8192):
        for name in ("directa_identidad", "comun_Bell"):
            tally = {}
            for r in range(40):
                obs, _, tot = Lab(n, 5000 + r, True).mechanism(CASES[name][0])
                v = classify_observational(obs, tot, seed=r)["verdict"]
                tally[v] = tally.get(v, 0) + 1
            out[f"potencia_{name}_{n}"] = tally
            print(f"  shots={n:<5} {name:18s} {tally}")
    (HERE.parent / "reports" / "cap116_aer.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
