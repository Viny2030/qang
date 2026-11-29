from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qprereg_v020, qv020_fronts
from qang.qfalsify import file_sha256, register

EXPECTED = {
    "T01": ("ramsey_polar_angle_bias", "gain"),
    "T02": ("ramsey_polar_angle_mse", "gain"),
    "T03": ("noniid_coverage", "gain"),
    "T04": ("nonlinear_entropy_bias", "gain"),
}

def check() -> list[str]:
    errors = []
    for t, (name, direction) in EXPECTED.items():
        p = qprereg_v020.prediction(t)
        if p["name"] != name or p["direction"] != direction:
            errors.append(f"{t}: unexpected payload")
        v = qv020_fronts.FRONT_FUNCS[t]()
        if direction == "gain" and not v > p["threshold"]:
            errors.append(f"{t}: value {v} <= threshold {p['threshold']}")
    for lang in ("es","en"):
        chap = ROOT/"book"/lang/"qjax60.qmd"
        if not chap.exists():
            errors.append(f"{lang}: missing qjax60")
            continue
        text = chap.read_text(encoding="utf-8")
        if "qjax60" not in text:
            errors.append(f"{lang}: missing anchor")
        for row in ("H60.1","H60.2","H60.3","H60.4"):
            if row not in text:
                errors.append(f"{lang}: missing {row}")
    if "T01" not in (ROOT/"examples/data/v020.prereg").read_text(encoding="utf-8"):
        errors.append("v020.prereg missing T01")
    return errors

def main() -> int:
    errors = check()
    if errors:
        for e in errors: print("ERROR:", e)
        return 1
    print("cap60: OK (T01-T04, polar Ramsey/NISQ)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
