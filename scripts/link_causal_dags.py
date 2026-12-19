"""Enlaza el SVG del DAG en el bloque «Inferencia causal» de cada capítulo ES.

Idempotente: si el capítulo ya tiene el enlace, no lo duplica. No toca los
capítulos metodológicos sin DAG físico ni el mapa transversal (qjax103).
"""

import pathlib
import re

root = pathlib.Path("book/es")
fig = root / "figuras" / "causal"
excl = {"qjax31.qmd", "qjax32.qmd", "qjax36.qmd", "qjax47.qmd", "qjax103.qmd"}

linked = already = missing = 0
for qmd in sorted(root.glob("*.qmd")):
    if qmd.name in excl:
        continue
    txt = qmd.read_text(encoding="utf-8", errors="ignore")
    if "## Inferencia causal" not in txt:
        continue
    rel = f"figuras/causal/dag_{qmd.stem}.svg"
    if not (fig / f"dag_{qmd.stem}.svg").exists():
        missing += 1
        continue
    if rel in txt:
        already += 1
        continue
    new_txt, n = re.subn(
        r"(## Inferencia causal[^\n]*\n)",
        rf"\1\n![DAG causal]({rel})\n",
        txt,
        count=1,
    )
    if n:
        qmd.write_text(new_txt, encoding="utf-8")
        linked += 1

print(f"Enlazados={linked} Ya={already} SinSVG={missing}")
