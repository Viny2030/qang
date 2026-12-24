import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from verify_cap116 import two_qubit_rates, v018_rates  # noqa: E402


def test_calibrated_recovers_ideal_boundary_cases():
    assert two_qubit_rates("directa_identidad", 2048, True, reps=20).get("directa", 0) >= 18
    assert two_qubit_rates("comun_Bell", 2048, True, reps=20).get("comun", 0) >= 18


def test_initial_rule_fails_on_boundary():
    assert two_qubit_rates("directa_identidad", 2048, False, reps=10) == {"mezcla_u_otro": 10}


def test_partial_confounding_reads_as_direct():
    """Límite declarado en el capítulo: 'directa' no excluye confusión."""
    assert two_qubit_rates("70_directa_30_confusor", 2048, True, reps=20).get("directa", 0) >= 18


def test_v018_false_positive_at_low_polarization():
    """Defecto declarado en el capítulo: efecto nulo etiquetado como coherente."""
    assert v018_rates(0.15, 4096, reps=40).get("coherent", 0) > 0.8
