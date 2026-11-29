from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from qang import qprereg_v020, qv020_fronts

EXPECTED = {
    "T05": ("audit_fpr_calibration", "no_gain"),
    "T06": ("audit_drift_detection_speed", "gain"),
    "T07": ("count_interval_coverage", "gain"),
    "T08": ("qgl_effect_estimation_error", "no_gain"),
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
        if direction == "no_gain" and not v <= p["threshold"]:
            errors.append(f"{t}: value {v} > threshold {p['threshold']}")
    for lang in ("es","en"):
        chap = ROOT/"book"/lang/"qjax61.qmd"
        if not chap.exists():
            errors.append(f"{lang}: missing qjax61")
            continue
        text = chap.read_text(encoding="utf-8")
        if "qjax61" not in text:
            errors.append(f"{lang}: missing anchor")
        for row in ("H61.1","H61.2","H61.3","H61.4"):
            if row not in text:
                errors.append(f"{lang}: missing {row}")
    return errors

def main() -> int:
    errors = check()
    if errors:
        for e in errors: print("ERROR:", e)
        return 1
    print("cap61: OK (T05-T08, audit/counts)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
