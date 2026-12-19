"""Genera los SVG de los DAG reales declarados en el bloque Mermaid de cada capítulo.

El SVG anterior dibujaba tres cajas sin aristas: no era un DAG y mostraba LaTeX
sin renderizar. Este generador lee el Mermaid del bloque «Inferencia causal» y
dibuja nodos, aristas (incluidas las punteadas de los modelos exploratorios) y
el marcador de colisionador.
"""

import argparse
import html
import pathlib
import re
import textwrap

# Capítulos metodológicos sin DAG físico y el mapa transversal (4 DAG en línea).
EXCLUDED = {"qjax31.qmd", "qjax32.qmd", "qjax36.qmd", "qjax47.qmd", "qjax103.qmd"}

_HEADING = re.compile(
    r"^## (?:Inferencia causal|Causal inference)[^\n]*\n(.*?)(?=^##\s|\Z)", re.M | re.S
)
_MERMAID = re.compile(r"```\{mermaid\}\n(.*?)\n```", re.S)
_NODE = re.compile(r"([A-Z])\[([^\]]*)\](:::col)?")
_EDGE = re.compile(r"([A-Z])(?:\[[^\]]*\])?\s*(-\.->|-->)\s*([A-Z])")

W, H = 1000, 340
BOX_W, BOX_H = 186, 60
ROW1, ROW2 = 110, 235
XS = {"Z": 30, "T": 285, "M": 540, "Y": 795}
COLORS = {"Z": "#38bdf8", "T": "#f59e0b", "M": "#a78bfa", "Y": "#22c55e"}


def causal_section(text):
    m = _HEADING.search(text)
    return m.group(1) if m else ""


def parse_dag(mermaid):
    """Devuelve (nodos -> etiqueta, colisionador) y aristas (origen, tipo, destino)."""
    nodes = {}
    for nid, label, collider in _NODE.findall(mermaid):
        nodes[nid] = (re.sub(r"\s+", " ", label).strip(), bool(collider))
    edges = [(src, kind, dst) for src, kind, dst in _EDGE.findall(mermaid)]
    return nodes, edges


def layout(nodes):
    pos = {}
    extra = 0
    for nid in nodes:
        if nid in XS:
            pos[nid] = (XS[nid], ROW1, 1)
        else:
            pos[nid] = (285 + 255 * extra, ROW2, 2)
            extra += 1
    return pos


def edge_path(src, dst, pos):
    xa, ya, ra = pos[src]
    xb, yb, rb = pos[dst]
    cx_a, cy_a = xa + BOX_W / 2, ya + BOX_H / 2
    cx_b, cy_b = xb + BOX_W / 2, yb + BOX_H / 2
    if ra == rb == 1:
        if abs(xa - xb) <= BOX_W + 40:
            x1, x2 = (xa + BOX_W, xb) if xb > xa else (xa, xb + BOX_W)
            return f"M {x1} {cy_a:.0f} L {x2:.0f} {cy_b:.0f}"
        lift = 100 if src == "Z" else 55
        return f"M {cx_a:.0f} {ya} Q {(cx_a + cx_b) / 2:.0f} {ya - lift} {cx_b:.0f} {yb}"
    if ra == 1 and rb == 2:
        return f"M {cx_a:.0f} {ya + BOX_H} L {cx_b:.0f} {yb}"
    if ra == 2 and rb == 1:
        return f"M {cx_a:.0f} {ya} L {cx_b:.0f} {yb + BOX_H}"
    return f"M {cx_a:.0f} {cy_a:.0f} L {cx_b:.0f} {cy_b:.0f}"


def lines(label):
    out = textwrap.wrap(label, width=24)[:3]
    if not out:
        return [""]
    if len(textwrap.wrap(label, width=24)) > 3:
        out[-1] = out[-1][:21] + "…"
    return out


def render(stem, nodes, edges, lang="es"):
    pos = layout(nodes)
    title = "DAG causal" if lang == "es" else "Causal DAG"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#94a3b8"/></marker></defs>',
        f'<rect width="{W}" height="{H}" fill="#0f172a" rx="10"/>',
        f'<text x="24" y="34" fill="#e2e8f0" font-family="Arial" font-size="16">'
        f'{title} — {html.escape(stem)}</text>',
    ]
    for src, kind, dst in edges:
        if src not in pos or dst not in pos:
            continue
        dash = ' stroke-dasharray="5 4"' if kind == "-.->" else ""
        parts.append(
            f'<path d="{edge_path(src, dst, pos)}" fill="none" stroke="#94a3b8" '
            f'stroke-width="1.6"{dash} marker-end="url(#arrow)"/>'
        )
    for nid, (label, collider) in nodes.items():
        x, y, _ = pos[nid]
        stroke = "#facc15" if collider else COLORS.get(nid, "#94a3b8")
        dash = ' stroke-dasharray="4 3"' if collider else ""
        parts.append(
            f'<rect x="{x}" y="{y}" width="{BOX_W}" height="{BOX_H}" fill="#1e293b" '
            f'stroke="{stroke}" stroke-width="1.6" rx="8"{dash}/>'
        )
        for i, line in enumerate(lines(label)):
            yy = y + 22 + i * 15
            parts.append(
                f'<text x="{x + BOX_W / 2:.0f}" y="{yy}" fill="#f8fafc" '
                f'font-family="Arial" font-size="12" text-anchor="middle">'
                f"{html.escape(line)}</text>"
            )
    parts.append("</svg>")
    return "".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--link", action="store_true")
    p.add_argument("--lang", choices=("es", "en"), default="es")
    a = p.parse_args()
    root = pathlib.Path("book") / a.lang
    out_dir = root / "figuras" / "causal"
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(a.only)
    generated = linked = 0
    for qmd in sorted(root.glob("*.qmd")):
        if qmd.name in EXCLUDED or (only and qmd.stem not in only):
            continue
        txt = qmd.read_text(encoding="utf-8", errors="ignore")
        section = causal_section(txt)
        if not section:
            continue
        m = _MERMAID.search(section)
        if not m:
            continue
        nodes, edges = parse_dag(m.group(1))
        if not nodes or not edges:
            continue
        rel = f"figuras/causal/dag_{qmd.stem}.svg"
        (out_dir / f"dag_{qmd.stem}.svg").write_text(
            render(qmd.stem, nodes, edges, a.lang), encoding="utf-8"
        )
        generated += 1
        caption = "DAG causal" if a.lang == "es" else "Causal DAG"
        heading = "Inferencia causal" if a.lang == "es" else "Causal inference"
        if a.link and rel not in txt:
            new, n = re.subn(
                rf"(^## {heading}[^\n]*\n)",
                rf"\1\n![{caption}]({rel})\n",
                txt,
                count=1,
                flags=re.M,
            )
            if n:
                qmd.write_text(new, encoding="utf-8")
                linked += 1
    print(f"SVG generados: {generated} | Enlazados: {linked}")


if __name__ == "__main__":
    main()
