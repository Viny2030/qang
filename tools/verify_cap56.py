import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qang.qfalsify import verify_registration_with_code
from qang.qledger import STATUSES, load_ledger, primary_status, unresolved
from qang.qprereg_v018 import prediction, topics


BOOK = ROOT / "book"


def main() -> None:
    print("[1] frozen baseline is untouched")
    legacy = load_ledger(str(BOOK), 7, 31)
    assert len(legacy) == 90

    print("[2] v0.18 ledger")
    rows = load_ledger(str(BOOK), 7, 52)
    new_rows = [row for row in rows if row["cap"] in (51, 52)]
    assert len(new_rows) == 8
    assert len({(row["cap"], row["id"]) for row in rows}) == len(rows)
    assert len(rows) > len(legacy)

    print("[3] status vocabulary")
    bad = [
        row
        for row in rows
        if primary_status(row["status"]) not in STATUSES
        and not (row["cap"] == 45 and row["id"] == "T13_mse_gain")
    ]
    assert bad == []

    print("[4] inherited unresolved reference")
    assert unresolved(rows, str(ROOT / "qang"), str(ROOT / "tools")) == [
        (39, "mitiq_filter_zne", "execute_with_filter_zne")
    ]

    print("[5] verifiers and chapters")
    missing = [n for n in range(7, 53) if not (ROOT / "tools" / f"verify_cap{n:02d}.py").exists()]
    assert missing == []
    for cap in range(51, 57):
        for lang in ("en", "es"):
            assert (BOOK / lang / f"qjax{cap}.qmd").exists()

    print("[6] outline chapters contribute no rows")
    outline_rows = load_ledger(str(BOOK), 53, 55)
    assert outline_rows == []
    assert not any((ROOT / "tools" / f"verify_cap{n:02d}.py").exists() for n in (53, 54, 55))

    print("[7] v023 simulation fronts contribute no ledger rows")
    assert load_ledger(str(BOOK), 70, 73) == []

    print("[8] preregistration register")
    lines = {}
    for line in (ROOT / "examples" / "data" / "v018.prereg").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            lines[parts[0]] = parts
    assert set(lines) == set(topics())
    for topic, parts in lines.items():
        payload = prediction(topic)
        code_path = str(ROOT / parts[3])
        assert verify_registration_with_code(payload, code_path, parts[1], parts[2])
        assert payload["control_offset_qga"] == 50

    print("verify_cap56: OK")


if __name__ == "__main__":
    main()
