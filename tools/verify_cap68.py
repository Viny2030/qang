from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v022, qv022_fronts
from qang.qfalsify import file_sha256, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v022.prereg"
TOPICS = ("T03",)


def check() -> list[str]:
    errors = []
    rows = [line.split() for line in PREREG.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    row = {item[0]: item for item in rows}
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    for topic in TOPICS:
        if topic not in row:
            errors.append(f"missing {topic}")
            continue
        _, digest, _, _, _ = row[topic]
        payload = qprereg_v022.prediction(topic)
        if not verify_registration_with_code(payload, str(code_path), digest, code_digest):
            errors.append(f"prereg mismatch {topic}")
        result = qv022_fronts.FRONT_FUNCS[topic]()
        if result["decision"] != "confirmada" or result["value"] <= payload["threshold"]:
            errors.append(f"{topic} value={result['value']}")
    return errors


def main():
    errors = check()
    if errors:
        print("cap68: FAIL")
        for error in errors:
            print(" -", error)
        return 1
    print("cap68: OK (kernel Gram, recuperacion de lectura)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
