import pytest

from qang import qrac as R


@pytest.mark.parametrize("n", [2, 3])
def test_classical_bound_and_ideal(n):
    assert R.classical_value(n) == pytest.approx(0.75)
    assert R.success(n) == pytest.approx(0.5 + 0.5 / n**0.5)
    assert R.success(n, v=R.visibility_threshold(n)) == pytest.approx(0.75)


def test_noise_and_validation():
    assert R.success(2, t1=0.2) == pytest.approx(0.5 + (0.8**0.5 + 0.8) / 2 / 2**0.5 / 2)
    assert R.success(2, e01=0.02, e10=0.06) < R.success(2)
    assert R.rounds_needed(R.success(2)) > 0
    with pytest.raises(ValueError):
        R.success(4)
