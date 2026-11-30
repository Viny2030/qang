"""tools/make_book_landing.py — regenera las tarjetas de `book/index.html` desde `tools/langs.py`.

    python tools/make_book_landing.py
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import ENABLED, config

START = "<!-- LANGS:START -->"
END = "<!-- LANGS:END -->"
PATH = ROOT / "book" / "index.html"


def card(lang: str) -> str:
    """Tarjeta HTML de una edición activa."""
    cfg = config(lang)
    base = cfg["output_file"]
    return (
        f'    <section class="card" lang="{lang}">\n'
        f'      <h2>{cfg["landing_title"]}</h2>\n'
        f'      <p>{cfg["landing_desc"]}</p>\n'
        f'      <div class="links">\n'
        f'        <a class="main" href="{lang}/">{cfg["read_label"]}</a>\n'
        f'        <a href="{lang}/{base}.pdf">PDF</a>\n'
        f'        <a href="{lang}/{base}.docx">Word</a>\n'
        f'      </div>\n'
        f'    </section>'
    )


def render(text: str) -> str:
    """Sustituye el bloque marcado por las ediciones activas."""
    if START not in text or END not in text:
        raise ValueError(f"{PATH} must contain {START} and {END}")
    start = text.index(START) + len(START)
    end = text.index(END)
    grid = "\n  <div class=\"grid\">\n" + "\n".join(card(lang) for lang in ENABLED) + "\n  </div>\n  "
    return text[:start] + grid + text[end:]


def main() -> int:
    """Punto de entrada del generador."""
    original = PATH.read_text(encoding="utf-8")
    updated = render(original)
    if updated != original:
        PATH.write_text(updated, encoding="utf-8", newline="\n")
        print(f"book/index.html: {len(ENABLED)} ediciones activas")
    else:
        print(f"book/index.html: sin cambios ({len(ENABLED)} ediciones activas)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
