"""tools/audit_causal.py — verificación por capítulo del bloque de inferencia causal.

Comprueba, para cada capítulo de las ediciones activas, que el bloque exista y
que su DAG (Mermaid) y su SVG sean coherentes. No es un gate de CI: informa de
la cobertura real y de las excepciones declaradas.

    python tools/audit_causal.py            # resumen
    python tools/audit_causal.py --verbose  # una línea por capítulo
"""

import argparse
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import CANONICAL, ENABLED  # noqa: E402

BOOK = ROOT / "book"
EXEMPT = {"qjax31.qmd", "qjax32.qmd", "qjax36.qmd", "qjax47.qmd", "qjax103.qmd"}
HEADING = {"es": "## Inferencia causal", "en": "## Causal inference"}
LABELS = {
    "T": ("Tratamiento ($T$)", "Intervención conceptual", "Treatment ($T$)", "Conceptual intervention"),
    "Y": ("Desenlace ($Y$)", "Desenlace conceptual", "Outcome ($Y$)", "Conceptual outcome"),
    "Z": (
        "Confusores ($Z$)", "Confusores/supuestos críticos",
        "Confounders ($Z$)", "Confounders/critical assumptions",
    ),
    "M": ("Mediadores ($M$)", "Mediators ($M$)"),
    "C": (
        "Colisionador / sesgo de selección", "Colisionador / sesgo", "Colisionador",
        "Sesgo de selección", "Sesgo de selección/postselección",
        "Collider / selection bias", "Collider", "Selection bias",
        "Selection / postselection bias",
    ),
    "Supuestos": ("Supuestos", "Supuestos de identificabilidad", "Assumptions", "Identification assumptions"),
    "Amenazas": ("Amenazas", "Mala especificación de modelo", "Extrapolación de régimen", "Threats"),
    "Alcance": ("Alcance", "Scope"),
}
STATUS = (
    "exact", "mixed", "against", "no gain", "unverified", "tested on hardware",
    "metodológico", "operativo", "conceptual", "simulación", "sin_verificar",
    "modelado teórico exploratorio", "methodological", "operational", "simulation",
    "no real data", "point empirical evidence", "standard physical simulation",
    "exploratory theoretical modeling", "ajuste lineal determinista",
    "deterministic linear fit", "lineal determinista",
)
HEAD = re.compile(r"^## (?:Inferencia causal|Causal inference)[^\n]*\n(.*?)(?=^##\s|\Z)", re.M | re.S)
MERMAID = re.compile(r"```\{mermaid\}\n(.*?)\n```", re.S)
NODE = re.compile(r"([A-Z])\[")
EDGE = re.compile(r"([A-Z])(?:\[[^\]]*\])?\s*(?:-->|-\.->)\s*([A-Z])")


def check(path, lang):
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = HEAD.search(text)
    if not m:
        return ["sin-bloque"]
    block = m.group(1)
    stem = path.stem
    flags = []
    if f"sec-causal-{stem}" not in text[: m.start(1)][-96:]:
        flags.append("id")
    if stem != "qjax103" and not re.search(
        r">\s*\*\*(?:Inferencia causal|Causal inference|Chapter causal inference)", block
    ):
        flags.append("resumen")
    present = {k: any(f"**{lab}:**" in block for lab in v) for k, v in LABELS.items()}
    if stem != "qjax103":
        for k in ("T", "Y", "Z"):
            if not present[k]:
                flags.append("label:" + k)
    if path.name not in EXEMPT and stem not in ("qjax102", "qjax103"):
        for k in ("M", "C", "Supuestos", "Amenazas", "Alcance"):
            if not present[k]:
                flags.append("warn:" + k)
    if path.name in EXEMPT:
        if not any(note in block for note in ("No se incluye DAG", "Physical causal DAG not included")) and stem != "qjax103":
            flags.append("warn:exento-sin-nota")
        return flags
    dag = MERMAID.search(block)
    if not dag:
        flags.append("mermaid")
        return flags
    d = dag.group(1)
    nodes = set(NODE.findall(d))
    edges = EDGE.findall(d)
    for n in ("Z", "T", "M", "Y"):
        if n not in nodes:
            flags.append("nodo:" + n)
    for e in (("Z", "T"), ("Z", "Y"), ("T", "M"), ("M", "Y")):
        if e not in edges:
            flags.append("arista:" + "".join(e))
    if not any(s in block for s in STATUS):
        flags.append("estatus")
    if lang in ("es", "en"):
        svg = BOOK / lang / "figuras" / "causal" / f"dag_{stem}.svg"
        title = "DAG causal" if lang == "es" else "Causal DAG"
        if path.name in EXEMPT:
            pass
        elif not svg.exists():
            flags.append("svg")
        else:
            s = svg.read_text(encoding="utf-8")
            if "marker-end" not in s or "<path" not in s:
                flags.append("svg-sin-aristas")
            if f"{title} — {stem}" not in s:
                flags.append("svg-stem")
        if path.name not in EXEMPT and f"figuras/causal/dag_{stem}.svg" not in block:
            flags.append("svg-link")
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    total = {}
    for lang in ENABLED:
        chapters = sorted((BOOK / lang).glob("*.qmd"))
        results = [(p, check(p, lang)) for p in chapters]
        with_block = [(p, f) for p, f in results if f != ["sin-bloque"]]
        bad = [(p, f) for p, f in with_block if f]
        total[lang] = (len(chapters), len(with_block), bad)
        print(f"{lang}: {len(chapters)} cap. | {len(with_block)} bloques | {len(bad)} con observaciones")
        if a.verbose:
            for p, f in results:
                print(f"  {'OK ' if f != ['sin-bloque'] and not f else '---' if f == ['sin-bloque'] else 'CHK'} {p.stem:12s} {','.join(f)}")
        elif bad:
            print("  " + "; ".join(f"{p.stem}:{','.join(f)}" for p, f in bad[:12]))
            if len(bad) > 12:
                print(f"  … y {len(bad) - 12} más (usar --verbose)")
        missing = [p.stem for p, f in results if f == ["sin-bloque"]]
        if missing:
            print(f"  sin bloque ({len(missing)}): {', '.join(missing[:8])}{' …' if len(missing) > 8 else ''}")
    gap = total[CANONICAL][1] - max(n for _, n, _ in total.values())
    if gap > 0:
        print(f"GAP de paridad: {CANONICAL} tiene {gap} bloques más que la otra edición activa")
    return 0


if __name__ == "__main__":
    sys.exit(main())
