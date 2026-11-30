"""
Builds the Quarto book skeleton from the master indices declared in `tools/langs.py`:
one `_quarto.yml` and one `.qmd` per chapter and appendix per active edition. A chapter file that already
exists is never overwritten, so written chapters are safe; only `_quarto.yml` is regenerated.

python tools/make_book_skeleton.py
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from langs import ENABLED, SKELETON, config

BOOK = os.path.join(HERE, "..", "book")

MARKS = ("🔬", "🆕", "🧪", "⚠️")


EDITORIAL = (r"\s*\((?:el índice original[^)]*|the original index[^)]*)\)",
             r"\.?\s*El índice original citaba[^.]*\.?[^—]*", r"\.?\s*The original index cited[^.]*\.?[^—]*",
             r"\s*\((?:2 de 3 modelos simulados; hallazgo post hoc, no pre-registrado|2 of 3 simulated models; a post hoc "
             r"finding, not pre-registered)\)")


def clean(text):
    if "🔬" in text and not text.lstrip().startswith("🔬"):
        text = text[:text.index("🔬")].rstrip(" .;")
    for pat in EDITORIAL:
        text = re.sub(pat, "", text)
    for m in MARKS:
        text = text.replace(m, "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse(path, cfg):
    parts, apps, cur_part, cur_chap, in_app = [], [], None, None, False
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith(cfg["app_head"]):
            in_app = True
            continue
        if in_app:
            m = re.match(r"^([A-Z])\. (.+)$", line)
            if m:
                apps.append((m.group(1), clean(m.group(2))))
            continue
        m = re.match(cfg["part_re"], line)
        if m:
            cur_part = {"num": m.group(1), "title": clean(m.group(2)), "chapters": []}
            parts.append(cur_part)
            continue
        m = re.match(cfg["chap_re"], line)
        if m and cur_part is not None:
            cur_chap = {"num": int(m.group(1)), "title": clean(m.group(2)), "items": []}
            cur_part["chapters"].append(cur_chap)
            continue
        m = re.match(r"^(\d+\.\d+) (.+)$", line)
        if m and cur_chap is not None:
            cur_chap["items"].append((m.group(1), clean(m.group(2))))
    return parts, apps


def chapter_title(title):
    return re.sub(r"\s*\((?:no figuraba en los índices|not in either index)\)", "", title)


def chapter_filename(num):
    return f"{'cap' if num < 7 else 'qjax'}{num:02d}.qmd"


def write_if_missing(path, text):
    if os.path.exists(path):
        return False
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return True


def build(lang):
    cfg = SKELETON[lang]
    parts, apps = parse(os.path.join(BOOK, config(lang)["index"]), cfg)
    root = os.path.join(BOOK, lang)
    os.makedirs(root, exist_ok=True)
    created = 0
    yml_parts = []
    for p in parts:
        files = []
        for c in p["chapters"]:
            fn = chapter_filename(c["num"])
            files.append(fn)
            body = "\n".join(f"- **{n}** {t}" for n, t in c["items"])
            text = (f"# {chapter_title(c['title'])}\n\n::: {{.callout-note}}\n{cfg['draft']}\n:::\n\n{body}\n")
            created += write_if_missing(os.path.join(root, fn), text)
        yml_parts.append((p, files))
    app_files = []
    for letter, title in apps:
        fn = f"{cfg['appendix_prefix']}{letter.lower()}.qmd"
        app_files.append(fn)
        created += write_if_missing(os.path.join(root, fn),
                                    f"# {title}\n\n::: {{.callout-note}}\n{cfg['app_draft']}\n:::\n")
    created += write_if_missing(os.path.join(root, "index.qmd"), f"# {cfg['preface']} {{.unnumbered}}\n")
    created += write_if_missing(os.path.join(root, "references.bib"), "")
    lines = ["project:", "  type: book", "  output-dir: _book", "", "lang: " + cfg["quarto_lang"], "",
             "book:", f'  title: "{cfg["title"]}"', f'  subtitle: "{cfg["subtitle"]}"',
             '  author: "Vicente Humberto Monteverde"', '  date: "2026"',
             "  repo-url: https://github.com/Viny2030/qang", "  repo-subdir: book/" + lang,
             "  repo-actions: [issue]", "  search: true", "  downloads: [pdf, docx]",
             "  output-file: " + config(lang)["output_file"],
             "  sidebar:", "    tools:", f'      - text: "{cfg["other"]}"',
             f"        href: {cfg['other_url']}",
             "  chapters:", "    - index.qmd"]
    for p, files in yml_parts:
        lines.append(f'    - part: "{p["num"]}. {p["title"]}"')
        lines.append("      chapters:")
        lines += [f"        - {f}" for f in files]
    lines.append("  appendices:")
    lines += [f"    - {f}" for f in app_files]
    lines += ["", "bibliography: references.bib", "", "format:", "  html:", "    theme: cosmo", "    toc: true",
              "    number-sections: true", "    html-math-method: mathjax", "    code-copy: true",
              "  pdf:", "    documentclass: scrreprt", "    pdf-engine: xelatex", "    mainfont: DejaVu Serif",
              "    sansfont: DejaVu Sans", "    monofont: DejaVu Sans Mono", "    number-sections: true",
              "    toc: true", "  docx:", "    toc: true", "    number-sections: true", ""]
    with open(os.path.join(root, "_quarto.yml"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
    n_ch = sum(len(f) for _, f in yml_parts)
    print(f"{lang}: {len(parts)} parts, {n_ch} chapters, {len(app_files)} appendices, {created} new files")


if __name__ == "__main__":
    for lang in ENABLED:
        build(lang)
