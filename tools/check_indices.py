"""tools/check_indices.py — comprueba que los índices maestros siguen al libro.

Los índices maestros de las ediciones activas (registro en `tools/langs.py`)
deben cubrir todos los capítulos que `_quarto.yml` publica y declarar las
partes XIV y XV. Este checker evita que un bloque nuevo quede fuera del índice
maestro, como pasó con los caps. 36–50. Sólo biblioteca estándar.

    python tools/check_indices.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import CANONICAL, ENABLED, config

CHAPTER = re.compile(r"^\s+- (?:cap|qjax)(\d+)\.qmd$", re.MULTILINE)
PATH = re.compile(r"`((?:tools|tests|examples|book)/[^`]+\.(?:py|qmd|md))`")


def heading(lang: str) -> re.Pattern:
    """Expresión del encabezado de capítulo en una edición."""
    word = re.escape(config(lang)["chapter_word"])
    return re.compile(rf"^###\s+{word}\s+(\d+)\.", re.MULTILINE)


def quarto_chapters(lang: str) -> set[int]:
    """Números de capítulo publicados en una edición."""
    text = (ROOT / "book" / lang / "_quarto.yml").read_text(encoding="utf-8")
    return {int(number) for number in CHAPTER.findall(text)}


def index_chapters(path: Path, lang: str) -> set[int]:
    """Números de capítulo documentados en un índice maestro."""
    return {int(number) for number in heading(lang).findall(path.read_text(encoding="utf-8"))}


def check() -> list[str]:
    """Devuelve las discrepancias entre índices y libro."""
    errors = []
    published = {}
    for lang in ENABLED:
        cfg = config(lang)
        published[lang] = quarto_chapters(lang)
        path = ROOT / "book" / cfg["index"]
        documented = index_chapters(path, lang)
        text = path.read_text(encoding="utf-8")
        missing = sorted(published[lang] - documented)
        extra = sorted(documented - published[lang])
        if missing:
            errors.append(f"{lang}: capítulos publicados sin índice: {missing}")
        if extra:
            errors.append(f"{lang}: capítulos en el índice que no publica _quarto.yml: {extra}")
        if cfg["part_xiv"] not in text:
            errors.append(f"{lang}: falta la parte XIV")
        if cfg["part_xv"] not in text:
            errors.append(f"{lang}: falta la parte XV")
        for reference in PATH.findall(text):
            if "*" in reference:
                continue
            if not (ROOT / reference).exists():
                errors.append(f"{lang}: ruta inexistente {reference}")
    common = published[CANONICAL] if CANONICAL in published else set()
    for lang in ENABLED:
        if published[lang] != common:
            errors.append(f"{lang}: publica capítulos distintos de {CANONICAL}")
    return errors


def main() -> int:
    """Punto de entrada del verificador."""
    errors = check()
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    count = len(quarto_chapters(CANONICAL))
    print(f"check_indices: OK ({count}/{count} capítulos por edición, XIV y XV presentes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
