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
from langs import CANONICAL, ENABLED, SKELETON, config

CHAPTER = re.compile(r"^\s+- (?:cap|qjax)(\d+)\.qmd$", re.MULTILINE)
APPENDIX_FILE = re.compile(r"^\s+- (?:apendice|appendice|appendix)_([a-z])\.qmd$", re.MULTILINE)
APPENDIX_INDEX = re.compile(r"^([A-Z])\. .+$")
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


def quarto_appendices(lang: str) -> set[str]:
    """Letras de apéndice publicadas en una edición."""
    text = (ROOT / "book" / lang / "_quarto.yml").read_text(encoding="utf-8")
    return {letter.upper() for letter in APPENDIX_FILE.findall(text)}


def index_appendices(path: Path, lang: str) -> set[str]:
    """Letras de apéndice documentadas en un índice maestro."""
    lines = path.read_text(encoding="utf-8").split("\n")
    head = SKELETON[lang]["app_head"]
    if head not in lines:
        return set()
    found = set()
    for line in lines[lines.index(head) + 1:]:
        match = APPENDIX_INDEX.match(line)
        if match:
            found.add(match.group(1))
        elif found and not line.strip():
            break
    return found


def check() -> list[str]:
    """Devuelve las discrepancias entre índices y libro."""
    errors = []
    published = {}
    appendices = {}
    for lang in ENABLED:
        cfg = config(lang)
        published[lang] = quarto_chapters(lang)
        appendices[lang] = quarto_appendices(lang)
        path = ROOT / "book" / cfg["index"]
        documented = index_chapters(path, lang)
        documented_appendices = index_appendices(path, lang)
        text = path.read_text(encoding="utf-8")
        missing = sorted(published[lang] - documented)
        extra = sorted(documented - published[lang])
        if missing:
            errors.append(f"{lang}: capítulos publicados sin índice: {missing}")
        if extra:
            errors.append(f"{lang}: capítulos en el índice que no publica _quarto.yml: {extra}")
        missing_app = sorted(appendices[lang] - documented_appendices)
        extra_app = sorted(documented_appendices - appendices[lang])
        if missing_app:
            errors.append(f"{lang}: apéndices publicados sin índice: {missing_app}")
        if extra_app:
            errors.append(f"{lang}: apéndices en el índice que no publica _quarto.yml: {extra_app}")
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
    common_appendices = appendices[CANONICAL] if CANONICAL in appendices else set()
    for lang in ENABLED:
        if published[lang] != common:
            errors.append(f"{lang}: publica capítulos distintos de {CANONICAL}")
        if appendices[lang] != common_appendices:
            errors.append(f"{lang}: publica apéndices distintos de {CANONICAL}")
    return errors


def main() -> int:
    """Punto de entrada del verificador."""
    errors = check()
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    count = len(quarto_chapters(CANONICAL))
    appendix_count = len(quarto_appendices(CANONICAL))
    print(f"check_indices: OK ({count}/{count} capítulos, {appendix_count}/{appendix_count} apéndices por edición, XIV y XV presentes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
