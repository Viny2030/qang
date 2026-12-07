from __future__ import annotations

import math
from pathlib import Path

import pytest

from qang import Qang, qfalsify, qg_s_from_qg_z, qga, qledger
from qang import probability, statistics

ROOT = Path(__file__).resolve().parents[1]
PURE_BOOK = ROOT / "book-pure-utility"


def test_pure_utility_source_has_no_placeholders() -> None:
    for path in PURE_BOOK.glob("*.qmd"):
        source = path.read_text(encoding="utf-8")
        assert "milliqang_from_qga?" not in source
        assert "Corrección:" not in source
        assert "API probability verificada" not in source


@pytest.mark.parametrize(
    ("p0", "qg_z", "qg_s", "m_qg"),
    [
        (0.0, -1.0, 0.0, -1000.0),
        (0.5, 0.0, 1.0, 0.0),
        (0.75, 0.5, 0.8112781244591328, 500.0),
        (1.0, 1.0, 0.0, 1000.0),
    ],
)
def test_unit_conversions_are_exact(p0: float, qg_z: float, qg_s: float, m_qg: float) -> None:
    polar = Qang.from_probability(p0, mode="polar")
    entropic = Qang.from_probability(p0, mode="entropic")

    assert polar.value == pytest.approx(qg_z)
    assert polar.milliqang == pytest.approx(m_qg)
    assert probability.milliqang_from_p0(p0) == pytest.approx(m_qg)
    assert probability.p0_from_milliqang(m_qg) == pytest.approx(p0)
    assert entropic.value == pytest.approx(qg_s)
    assert qg_s_from_qg_z(qg_z) == pytest.approx(qg_s)


def test_shot_noise_and_interval_api() -> None:
    theta = math.pi / 2
    n = 400

    assert statistics.var_qg_z_shot_noise(theta, n) == pytest.approx(1 / n)
    assert probability.shot_noise_milliqang(theta, n) == pytest.approx(1000 / math.sqrt(n))
    assert probability.sigma_m(theta, n) == pytest.approx(1000 / math.sqrt(n))
    assert statistics.wilson_qg_estimate(200, n).qg_z == pytest.approx(0.0)
    assert statistics.bayes_qg_estimate(200, n).qg_z == pytest.approx(0.0)
    assert statistics.qg_estimate(200, n, method="wilson").qg_z == pytest.approx(0.0)
    assert statistics.qg_s_estimate(200, n)[0] == pytest.approx(1.0)


def test_qga_is_not_m_qg() -> None:
    assert qga.QGA_PER_TURN == 1000.0
    assert qga.radians_from_qga(250.0) == pytest.approx(math.pi / 2)
    assert qga.p0_from_qga(250.0) == pytest.approx(0.5)
    assert qga.milliqang_from_qga(250.0) == pytest.approx(0.0)
    assert qga.qga_from_milliqang(0.0) == pytest.approx(250.0)
    assert qga.qga_from_milliqang(1000.0) == pytest.approx(0.0)


def test_qfalsify_roundtrip_and_binomial() -> None:
    prediction = {"claim": "test", "metric": "p", "threshold": 0.5, "direction": "greater", "alpha": 0.05, "seed": 1}
    digest = qfalsify.register(prediction)

    assert qfalsify.verify_registration(dict(reversed(list(prediction.items()))), digest)
    assert not qfalsify.verify_registration({**prediction, "threshold": 0.6}, digest)
    assert qfalsify.binom_upper(60, 100, 0.5) == pytest.approx(0.02844, abs=1e-5)
    assert qfalsify.decide(60, 100, 0.5) == "confirmada"
    assert qfalsify.holm([0.001, 0.03, 0.04]) == (True, False, False)


def test_qledger_statuses_and_pqc_row() -> None:
    assert set(qledger.STATUSES) == {
        "exact",
        "measured gain",
        "tested on hardware",
        "mixed",
        "no gain",
        "against",
        "unverified",
        "not adopted",
    }

    rows = qledger.load_ledger(str(ROOT / "book"), first=19, last=19)
    row = next(row for row in rows if row["id"] == "pqc_out_of_scope")
    assert qledger.primary_status(row["status"]) == "against"


def test_pure_utility_book_structure() -> None:
    quarto = (PURE_BOOK / "_quarto.yml").read_text(encoding="utf-8")
    for name in ("index.qmd", "unit.qmd", "statistics.qmd", "api.qmd", "falsification.qmd", "demarcation.qmd"):
        assert name in quarto
        assert (PURE_BOOK / name).is_file()
