import pathlib, re, subprocess
root = pathlib.Path("book/es")
fig = root / "figuras" / "causal"
excl = {"qjax31.qmd", "qjax32.qmd", "qjax36.qmd", "qjax47.qmd", "qjax103.qmd"}
linked = skipped = missing = already = 0
for qmd in sorted(root.glob("*.qmd")):
    if qmd.name in excl: continue
    txt = qmd.read_text(encoding="utf-8", errors="ignore")
    if "## Inferencia causal" not in txt: continue
    if "mermaid" in txt or "flowchart " in txt: skipped += 1; continue
    rel = f"figuras/causal/dag_{qmd.stem}.svg"
    if not (fig / f"dag_{qmd.stem}.svg").exists(): missing += 1; continue
    if rel in txt: already += 1; continue
    new_txt, n = re.subn(r"(## Inferencia causal[^\n]*\n)", rf"\1\n![DAG causal]({rel})\n", txt, count=1)
    if n:
        qmd.write_text(new_txt.replace("\n\n\n>", "\n\n>"), encoding="utf-8")
        linked += 1
print(f"Enlazados={linked} Ya={already} Mermaid={skipped} SinSVG={missing}")
if pathlib.Path("scripts/audit_causal_dags.py").exists():
    subprocess.run(["python", "scripts/audit_causal_dags.py"], check=False)
