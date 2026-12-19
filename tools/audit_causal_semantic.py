"""Auditoría semántica del bloque de inferencia causal, capítulo por capítulo.

Complementa a `tools/audit_causal.py` (estructura): aquí se comprueba que el DAG
tenga la forma de una cadena causal identificable (Z → T/Y, T → M → Y,
colisionador con ≥2 padres, sin ciclos), que el textoNO sobre- reclame
causalidad empírica en simulaciones/frontera y que unidades y estatus sean
coherentes. No es gate de CI; escribe un informe detallado en
`experiments/results/causal_semantic_audit.json`.

    python tools/audit_causal_semantic.py            # resumen
    python tools/audit_causal_semantic.py --verbose  # una línea por capítulo
"""

import argparse
import json
import pathlib
import re
import sys
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BOOK = ROOT / "book" / "es"
REPORT = ROOT / "experiments" / "results" / "causal_semantic_audit.json"

HEAD = re.compile(r"^## Inferencia causal[^\n]*\n(.*?)(?=^##\s|\Z)", re.M | re.S)
MERMAID = re.compile(r"```\{mermaid\}\n(.*?)\n```", re.S)
NODE = re.compile(r"([A-Z])\[([^\]]*)\](:::col)?")
EDGE = re.compile(r"([A-Z])(?:\[[^\]]*\])?\s*(-\.->|-->)\s*([A-Z])")
STATUS = ("exact", "mixed", "against", "no gain", "unverified", "tested on hardware", "sin_verificar")
CAVEAT = (
    "interno al modelo", "interna al modelo", "no observacional", "sin datos",
    "sin hardware", "sin gravedad", "no generaliz", "hipotét", "unverified",
    "sin identificación", "no identificación", "sensibilidad del modelo",
    "conceptual", "sin verificar", "no aplica",
)
DOMAINS = {f"qjax{n:02d}" for n in (*range(87, 92), *range(97, 102))}
UNITS = ("qg_Z", "m-qg", "qga", "mqg", "qg")


def cycles(edges):
    adj = {}
    for a, _, b in edges:
        adj.setdefault(a, set()).add(b)
    seen, stack = set(), []

    def visit(n):
        if n in stack:
            return True
        if n in seen:
            return False
        seen.add(n)
        stack.append(n)
        if any(visit(m) for m in adj.get(n, ())):
            return True
        stack.pop()
        return False

    return any(visit(n) for n in adj)


def check(path):
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m = HEAD.search(txt)
    if not m:
        return None
    block = m.group(1)
    stem = path.stem
    flags = []
    dm = MERMAID.search(block)
    if not dm:
        return {"chapter": stem, "flags": ["SIN-DAG"], "edges": [], "nodes": {}}
    nodes, edges = {}, []
    for nid, label, collider in NODE.findall(dm.group(1)):
        nodes[nid] = (label.strip(), bool(collider))
    edges = [(a, k, b) for a, k, b in EDGE.findall(dm.group(1))]
    pairs = {(a, b) for a, _, b in edges}
    incoming = Counter(b for a, _, b in edges)
    outgoing = Counter(a for a, _, b in edges)

    if cycles(edges):
        flags.append("TOPO:ciclo")
    if "Z" in nodes and outgoing["Z"] == 0:
        flags.append("TOPO:Z-sin-salida")
    if any(b == "Z" for _, _, b in edges):
        flags.append("TOPO:Z-con-entrada")
    if ("Z", "T") not in pairs:
        flags.append("TOPO:no-Z→T")
    if ("Z", "Y") not in pairs:
        flags.append("TOPO:no-Z→Y")
    if ("T", "M") not in pairs or ("M", "Y") not in pairs:
        flags.append("TOPO:no-T→M→Y")
    colliders = [n for n, (_, col) in nodes.items() if col]
    for n in colliders:
        if incoming[n] < 2:
            flags.append(f"TOPO:colisionador-{n}-grado{incoming[n]}")
    if not colliders:
        flags.append("TOPO:sin-colisionador")
    col_set = {n for n, (_, col) in nodes.items() if col}
    if any(a == "Y" and b not in col_set for a, _, b in edges):
        flags.append("TOPO:Y-como-padre-raro")

    summary = re.search(r">\s*\*\*[^\n]*?\*\*\s*(.+)", block)
    summary_text = summary.group(1) if summary else ""
    if not all(x in summary_text for x in ("Tratamiento", "Desenlace")):
        flags.append("TEXTO:resumen-sin-T/Y")
    labels = set(re.findall(r"^- \*\*(.+?):\*\*", block, re.M))
    for tokens, key in ((("Tratamiento", "Intervención"), "T"), (("Desenlace",), "Y"), (("Confusor",), "Z")):
        if not any(t in lab for t in tokens for lab in labels):
            flags.append(f"TEXTO:sin-{key}")
    for nid, (label, _) in nodes.items():
        if "$" in label or "\\" in label:
            flags.append(f"SVG:LaTeX-en-{nid}")

    if stem in DOMAINS or stem == "qjax102":
        if not any(c in block.lower() for c in CAVEAT):
            flags.append("ALCANCE:sin-caveat-modelo")
    if stem == "qjax102" and "no identificación causal" not in block.lower():
        flags.append("ALCANCE:qjax102-sin-aviso")

    units = [u for u in UNITS if u in txt.lower() or u in txt]
    if not units:
        flags.append("UNIDADES:ausentes")
    s_alc = re.search(r"Alcance:?\s*([^\n]+)", summary_text)
    b_alc = re.search(r"\*\*Alcance:?\*\*:?\s*([^\n]+)", block)
    s_status = {s for s in STATUS if s_alc and s in s_alc.group(1)}
    b_status = {s for s in STATUS if b_alc and s in b_alc.group(1)}
    if s_status and b_status and not (s_status & b_status):
        flags.append("ESTATUS:resumen-vs-bullet")

    return {
        "chapter": stem,
        "flags": flags,
        "edges": len(edges),
        "nodes": sorted(nodes),
        "colliders": colliders,
        "status_summary": sorted(s_status),
        "status_bullet": sorted(b_status),
        "units": units,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    rows = [r for p in sorted(BOOK.glob("qjax*.qmd")) + sorted(BOOK.glob("cap*.qmd"))
            if (r := check(p)) is not None]
    bad = [r for r in rows if r["flags"]]
    codes = Counter(f for r in bad for f in r["flags"])
    print(f"capítulos con bloque: {len(rows)} | sin observaciones: {len(rows) - len(bad)} | con flags: {len(bad)}")
    print("flags:", ", ".join(f"{k}={v}" for k, v in codes.most_common()) or "ninguno")
    for r in bad:
        if a.verbose:
            print(f"  {r['chapter']:12s} {','.join(r['flags'])}")
    if bad and not a.verbose:
        print("  " + "; ".join(f"{r['chapter']}:{','.join(r['flags'])}" for r in bad[:10]))
        if len(bad) > 10:
            print(f"  … y {len(bad) - 10} más (--verbose)")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"informe: {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
