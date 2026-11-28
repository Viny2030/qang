from pathlib import Path

from qang.qfalsify import file_sha256, register, register_with_code, verify_registration_with_code
from qang.qledger import load_ledger, parse_appendix_h
from qang.qprereg_v018 import all_predictions, prediction, topics


ROW = "| `H51.1` | `family` | `formula` | `foo` | `exact` |\n"


def test_prediction_set_is_stable():
    assert topics() == tuple(f"T{i:02d}" for i in range(1, 27))
    assert len(all_predictions()) == 26
    for topic, payload in all_predictions().items():
        assert payload["topic"] == topic
        assert payload["control_offset_qga"] == 50
        assert payload["alpha"] == 0.05


def test_prediction_is_a_copy():
    first = prediction("T01")
    first["seed"] = -1
    assert prediction("T01")["seed"] == 171001


def test_code_hash_registration(tmp_path: Path):
    code = tmp_path / "experiment.py"
    code.write_text("value = 1\n", encoding="utf-8")
    payload = prediction("T01")
    digest, code_digest = register_with_code(payload, str(code))
    assert digest == register(payload)
    assert code_digest == file_sha256(str(code))
    assert verify_registration_with_code(payload, str(code), digest, code_digest)
    assert not verify_registration_with_code(payload, str(code), digest, "0" * 64)


def test_parse_appendix_h_accepts_english_heading():
    text = "## 51.6 Appendix H\n" + ROW
    rows = parse_appendix_h(text, 51)
    assert len(rows) == 1
    assert rows[0]["id"] == "H51.1"
    assert rows[0]["cap"] == 51


def test_load_ledger_reads_qjax_and_prefers_legacy(tmp_path: Path):
    en_dir = tmp_path / "en"
    en_dir.mkdir()
    (en_dir / "qjax51.qmd").write_text("## 51.6 Appendix H\n" + ROW, encoding="utf-8")
    rows = load_ledger(str(tmp_path), 51, 51)
    assert [r["id"] for r in rows] == ["H51.1"]

    legacy = tmp_path / "cap51_ledger.md"
    legacy.write_text("## 51.6 Apéndice H\n| `H51.0` | `family` | `formula` | `foo` | `exact` |\n", encoding="utf-8")
    rows = load_ledger(str(tmp_path), 51, 51)
    assert [r["id"] for r in rows] == ["H51.0"]
