import argparse, html, pathlib, re
ROOT = pathlib.Path("book/es")
OUT_DIR = ROOT / "figuras" / "causal"
EXCLUDED = {"qjax31.qmd", "qjax32.qmd", "qjax36.qmd", "qjax47.qmd", "qjax103.qmd"}

def extract_summary(text):
    m = re.search(r">\s*\*\*Inferencia causal del cap[ií]tulo:\*\*\s*(.+)", text)
    if not m:
        return "Tratamiento (T) no especificado."
    s = re.sub(r"\s+", " ", m.group(1)).strip()
    return s[:140] + ("..." if len(s) > 140 else "")

def write_svg(stem, summary, out_path):
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="190">'
        '<rect width="920" height="190" fill="#0f172a" rx="10"/>'
        f'<text x="24" y="34" fill="#e2e8f0" font-family="Arial" font-size="16">DAG Causal - {html.escape(stem)}</text>'
        f'<text x="24" y="58" fill="#94a3b8" font-family="Arial" font-size="12">{html.escape(summary)}</text>'
        '<rect x="40" y="92" width="210" height="58" fill="#1e293b" stroke="#38bdf8" rx="8"/>'
        '<text x="145" y="126" fill="#f8fafc" font-family="Arial" font-size="13" text-anchor="middle">Controles / Ruido</text>'
        '<rect x="355" y="92" width="210" height="58" fill="#1e293b" stroke="#f59e0b" rx="8"/>'
        '<text x="460" y="126" fill="#fcd34d" font-family="Arial" font-size="13" text-anchor="middle">Tratamiento (T)</text>'
        '<rect x="670" y="92" width="210" height="58" fill="#1e293b" stroke="#22c55e" rx="8"/>'
        '<text x="775" y="126" fill="#86efac" font-family="Arial" font-size="13" text-anchor="middle">Resultado (Y)</text>'
        '</svg>'
    )
    out_path.write_text(svg, encoding="utf-8")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=[])
    p.add_argument("--link", action="store_true")
    a = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    only = set(a.only)
    gen = linked = 0
    for qmd in sorted(ROOT.glob("*.qmd")):
        if qmd.name in EXCLUDED or (only and qmd.stem not in only):
            continue
        txt = qmd.read_text(encoding="utf-8", errors="ignore")
        if "## Inferencia causal" not in txt:
            continue
        rel = f"figuras/causal/dag_{qmd.stem}.svg"
        write_svg(qmd.stem, extract_summary(txt), OUT_DIR / f"dag_{qmd.stem}.svg")
        gen += 1
        if a.link and rel not in txt and 'flowchart ' not in txt and 'mermaid' not in txt:
            idx = txt.find("## Inferencia causal")
            end = txt.find("\n", idx)
            if end != -1:
                qmd.write_text(txt[:end] + "\n\n![DAG causal](" + rel + ")\n" + txt[end:], encoding="utf-8")
                linked += 1
    print(f"SVG generados: {gen} | Enlazados: {linked}")

if __name__ == "__main__":
    main()
