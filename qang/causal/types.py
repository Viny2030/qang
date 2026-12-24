from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class BlochCounts:
    """Conteos tomográficos (n_plus, n_minus) en las bases de Pauli {X, Y, Z}."""

    X: Tuple[int, int]
    Y: Tuple[int, int]
    Z: Tuple[int, int]

    def total_shots(self) -> Dict[str, int]:
        return {
            "X": int(self.X[0] + self.X[1]),
            "Y": int(self.Y[0] + self.Y[1]),
            "Z": int(self.Z[0] + self.Z[1]),
        }


@dataclass(frozen=True)
class TwoQubitCounts:
    """Conteos por pareja de bases de Pauli (ej. 'XX', 'XY', ..., 'ZZ').

    Convención little-endian de Qiskit: en 'b1b0', b0 corresponde al qubit A (q0)
    y b1 al qubit B (q1).
    """

    bases: Dict[str, Dict[str, int]]
