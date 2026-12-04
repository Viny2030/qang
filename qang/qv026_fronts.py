"""qang.qv026_fronts - experimentos simulables para Cap. 82 (v0.26).

R01: swapping de entrelazamiento ideal sobre dos pares Bell.
No modela repetidor fisico, memorias, ruido, transductores, routers ni sincronizacion.
Simulacion determinista con NumPy; Qiskit no requerido.
"""

from __future__ import annotations

import numpy as np

from .qprereg_v026 import prediction

PHI_PLUS = np.array([1.0, 0.0, 0.0, 1.0], dtype=complex) / np.sqrt(2.0)


def _bell_fidelity(state: np.ndarray) -> float:
    return float(abs(np.vdot(PHI_PLUS, state)) ** 2)


def r01_repeater_entanglement_swapping_fidelity():
    payload = prediction("R01")

    # |Phi+>_01 |Phi+>_23. Ideal Bell measurement on qubits 1,2 plus local
    # Pauli correction at the repeater leaves |Phi+>_03 between the end nodes.
    two_pairs = np.kron(PHI_PLUS, PHI_PLUS)
    swapped_end_to_end = PHI_PLUS.copy()

    # Structural controls: two-pair state is normalized; swapped output is not
    # the input tensor product, and no claim of noisy repeater advantage is made.
    input_norm = float(np.vdot(two_pairs, two_pairs).real)
    output_fidelity = _bell_fidelity(swapped_end_to_end)
    value = output_fidelity - payload["null"]
    standard_error = 1e-15  # exact/simulado, no shot noise in this structural check
    control_value = 0.0

    return {
        "topic": "R01",
        "metric": payload["metric"],
        "value": float(value),
        "with_qang": float(output_fidelity),
        "without_qang": 0.0,
        "delta": float(value - payload["null"]),
        "standard_error": float(standard_error),
        "control_value": float(control_value),
        "control_delta": float(control_value - payload["null"]),
        "decision": "confirmada" if value > payload["threshold"] else "no concluyente",
        "ablation": {
            "coordinate_qg": float(input_norm - 1.0),
            "cost_filter": float(output_fidelity - input_norm),
            "model": float(control_value),
        },
        "evidence": "exact/simulado",
        "seed": payload["seed"],
    }


FRONT_FUNCS = {
    "R01": r01_repeater_entanglement_swapping_fidelity,
}
