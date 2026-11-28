from pathlib import Path

from qang.qfalsify import file_sha256, verify_registration_with_code
from qang.qledger import STATUSES
from qang.qprereg_v018 import all_predictions, prediction, topics


ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v018.prereg"


def main() -> None:
    print("[1] preregistration file")
    lines = [line.strip() for line in PREREG.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 26

    print("[2] topic coverage and canonical hashes")
    seen = {}
    expected_code_hash = None
    for line in lines:
        parts = line.split()
        assert len(parts) == 5, line
        topic, digest, code_digest, code_path, timestamp = parts
        assert topic.startswith("T") and topic[1:].isdigit()
        assert len(digest) == 64 and len(code_digest) == 64
        assert timestamp.endswith("+00:00")
        payload = prediction(topic)
        target = ROOT / code_path
        assert target.exists(), code_path
        assert file_sha256(str(target)) == code_digest
        assert verify_registration_with_code(payload, str(target), digest, code_digest)
        assert payload["program"] == "qang-v018"
        assert payload["control_offset_qga"] == 50
        assert payload["alpha"] == 0.05
        assert payload["n_total"] == payload["n_control"]
        assert payload["expected_status"] in STATUSES
        assert payload["seed"] == 171000 + int(topic[1:])
        if expected_code_hash is None:
            expected_code_hash = code_digest
        assert code_digest == expected_code_hash
        assert topic not in seen
        seen[topic] = digest

    print("[3] exact topic set")
    assert set(seen) == set(topics()) == set(all_predictions())

    print("[4] no measured gain claim from registration alone")
    for value in all_predictions().values():
        assert value["expected_status"] != "measured gain"
        assert "hardware" not in value["nuance"]

    print("verify_prereg_v018: OK")


if __name__ == "__main__":
    main()
