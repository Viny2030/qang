from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qprereg_v020, qv020_fronts

EXPECTED = {
    "T09": ("dualrail_loss_bias", "gain"),
    "T10": ("dualrail_acceptance", "gain"),
    "T11": ("polarization_stokes_bias", "gain"),
    "T12": ("polarization_ci_coverage", "gain"),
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
        chap = ROOT/"book"/lang/"qjax62.qmd"
        if not chap.exists():
            errors.append(f"{lang}: missing qjax62")
            continue
        text = chap.read_text(encoding="utf-8")
        if "qjax62" not in text:
            errors.append(f"{lang}: missing anchor")
        for row in ("H62.1","H62.2","H62.3","H62.4"):
            if row not in text:
                errors.append(f"{lang}: missing {row}")
    return errors

def main() -> int:
    errors = check()
    if errors:
        for e in errors: print("ERROR:", e)
        return 1
    print("cap62: OK (T09-T12, dual-rail/polarization)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
