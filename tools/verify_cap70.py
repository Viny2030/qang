from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import verify_v023

TOPICS = ("F01",)


def main():
    errors = []
    try:
        verify_v023.verify_preregistration()
        verify_v023.verify_manifest()
    except ValueError as exc:
        errors.append(str(exc))
    for topic in TOPICS:
        result = verify_v023.qv023_fronts.FRONT_FUNCS[topic]()
        if result["decision"] != "confirmada":
            errors.append(f"{topic}: decision={result['decision']}")
    if errors:
        print("cap70: FAIL")
        for error in errors:
            print(" -", error)
        return 1
    print("cap70: OK (máscara espectral antes de Born)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
