from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v021, qv021_fronts
from qang.qfalsify import file_sha256, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v021.prereg"
TOPICS = ('T01', 'T02', 'T03', 'T04')

def check() -> list[str]:
    errors = []
    rows = [l.split() for l in PREREG.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    row = {r[0]: r for r in rows}
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    for topic in TOPICS:
        if topic not in row: errors.append(f"missing {topic}"); continue
        _, digest, cd, cp, _ = row[topic]
        p = qprereg_v021.prediction(topic)
        if not verify_registration_with_code(p, str(code_path), digest, code_digest):
            errors.append(f"prereg mismatch {topic}")
        v = qv021_fronts.FRONT_FUNCS[topic]()
        if p["direction"] == "gain" and not (v > p["threshold"]): errors.append(f"{topic} value={v}")
        if p["direction"] == "no_gain" and not (v <= p["threshold"]): errors.append(f"{topic} value={v}")
    return errors

def main():
    errors = check()
    if errors:
        print("cap63: FAIL"); [print(" -",e) for e in errors]; return 1
    print("cap63: OK (Readout affine/sector/drag-free)"); return 0

if __name__ == "__main__":
    raise SystemExit(main())
