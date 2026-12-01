"""Export v022 prereg/front results into PaperOrchestra raw materials.

Handoff-only by default. Does not install or execute PaperOrchestra.
"""

from __future__ import annotations

import json
from pathlib import Path

from qang import qprereg_v022, qv022_fronts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_orchestra" / "v022" / "raw_materials"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for topic in qprereg_v022.topics():
        rows.append({
            "topic": topic,
            "payload": qprereg_v022.prediction(topic),
            "result": qv022_fronts.FRONT_FUNCS[topic](),
        })
    (OUT / "front_results.json").write_text(
        json.dumps({"program": "qang-v022", "topics": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote {OUT / 'front_results.json'}")
    print("handoff-only: no PaperOrchestra execution")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
