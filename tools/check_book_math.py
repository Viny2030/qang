"""tools/check_book_math.py — vigila la sintaxis que Quarto/Pandoc exige al libro.

Comprueba, en cada edición activa (`tools/langs.py`), las trampas que rompen el PDF
o lo degradan en silencio y que ya provocaron fallos de CI:

1. Bloques ```` ```math ````: Pandoc los emite como código resaltado, no como
   matemática (usar `$$ ... $$`).
2. Delimitadores `\\\\[ \\\\]` y `\\\\( \\\\)`: el lector `markdown` de Quarto no los
   reconoce, así que el contenido sale como texto y `\\\\dot`, `_` o `^` rompen
   xelatex con `Missing $ inserted` (usar `$$ ... $$` y `$ ... $`).
3. `\\\\rm` fuera de `\\\\mathrm`: con `unicode-math` (que Quarto carga al fijar
   `mainfont`) `\\\\rm` no está definido y aborta la compilación.
4. Capítulo publicado sin ancla `{#sec-...}`: no se puede referenciar.
5. Entradas repetidas en `_quarto.yml`: el capítulo se imprime dos veces y el
   `\\\\label` queda duplicado.
6. Numeración mezclada: un capítulo publicado numerado y otro `.unnumbered`
   corre los números impresos respecto de los títulos.

Sólo biblioteca estándar.

    python tools/check_book_math.py [raíz_del_repositorio]     (1 si hay errores)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from langs import ENABLED  # noqa: E402

FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})(.*)$")
FENCE_MATH = re.compile(r"^(\s*)(`{3,})\s*math\s*$")
INLINE_CODE = re.compile(r"`[^`\n]*`")
BLOCK_DELIM = re.compile(r"(?<!\\)\\[\[\]]")
INLINE_DELIM = re.compile(r"(?<!\\)\\[()]")
TEXT_CODE = re.compile(r"\\text\{[^}]*`[^}]*\}")
CHAPTER = re.compile(r"^# (.+)$")
ANCHOR = re.compile(r"\{#(sec-[A-Za-z0-9_-]+)[^}]*\}")
UNNUMBERED = re.compile(r"\{[^}]*\.unnumbered[^}]*\}")
YAML_ENTRY = re.compile(r"^\s+- (\w+\.qmd)\s*$", re.MULTILINE)
RM = re.compile(r"\\rm(?![A-Za-z])")
# Portada y bibliografía son `.unnumbered` por diseño: no cuentan como capítulos mezclados.
UNNUMBERED_ALLOWED = {"index.qmd", "bibliografia.qmd", "references.qmd"}

FENCE_OPEN = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")


def fence_state(line: str, open_mark: str | None) -> str | None:
    """Devuelve la marca del bloque abierto tras procesar `line`."""
    m = FENCE_OPEN.match(line)
    if not m:
        return open_mark
    mark, info = m.group(1), m.group(2)
    if open_mark is None:
        return mark
    if mark[0] == open_mark[0] and len(mark) >= len(open_mark) and not info.strip():
        return None
    return open_mark


def scan_file(path: Path) -> list[str]:
    """Errores de un `.qmd`."""
    errors: list[str] = []
    open_mark: str | None = None
    in_yaml = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if number == 1 and line.strip() == "---":
            in_yaml = True
            continue
        if in_yaml:
            if line.strip() == "---":
                in_yaml = False
            continue
        if open_mark is None and FENCE_MATH.match(line):
            errors.append(f"{path.name}:{number}: ```math no es matemática; usar $$ ... $$")
        open_mark = fence_state(line, open_mark)
        if open_mark is not None:
            continue
        plain = INLINE_CODE.sub("", line)
        if BLOCK_DELIM.match(plain):
            errors.append(f"{path.name}:{number}: delimitador {plain.strip()!r} no reconocido; usar $$")
        if INLINE_DELIM.search(plain):
            errors.append(f"{path.name}:{number}: delimitador \\( \\) no reconocido; usar $ ... $")
        if TEXT_CODE.search(plain):
            errors.append(f"{path.name}:{number}: code span dentro de \\text{{}} en matemáticas; sacarlo del bloque")
        if RM.search(plain):
            errors.append(f"{path.name}:{number}: \\rm no definido en unicode-math; usar \\mathrm")
        chapter = CHAPTER.match(line)
        if chapter:
            head = chapter.group(1)
            if not ANCHOR.search(head) and not UNNUMBERED.search(head):
                errors.append(f"{path.name}:{number}: capítulo sin ancla {{#sec-...}}")
    return errors


def scan_config(path: Path) -> list[str]:
    """Errores de `_quarto.yml`: entradas repetidas."""
    errors: list[str] = []
    text = path.read_text(encoding="utf-8")
    seen: dict[str, int] = {}
    for name in YAML_ENTRY.findall(text):
        seen[name] = seen.get(name, 0) + 1
    for name, count in seen.items():
        if count > 1:
            errors.append(f"{path.parent.name}/_quarto.yml: {name} aparece {count} veces")
    return errors


def published(directory: Path) -> list[Path]:
    """`.qmd` que `_quarto.yml` publica, en orden."""
    config = directory / "_quarto.yml"
    if not config.exists():
        return []
    return [directory / name for name in YAML_ENTRY.findall(config.read_text(encoding="utf-8"))]


def numbering_mixed(directory: Path) -> list[str]:
    """Avisa si una edición mezcla capítulos numerados y `.unnumbered`."""
    numbered = unnumbered = 0
    for path in published(directory):
        if path.name in UNNUMBERED_ALLOWED or not path.exists():
            continue
        open_mark: str | None = None
        for line in path.read_text(encoding="utf-8").splitlines():
            open_mark = fence_state(line, open_mark)
            if open_mark is not None:
                continue
            if not CHAPTER.match(line):
                continue
            if UNNUMBERED.search(line):
                unnumbered += 1
            else:
                numbered += 1
            break
    if numbered and unnumbered:
        return [
            f"book/{directory.name}: numeración mezclada ({numbered} capítulos numerados, "
            f"{unnumbered} .unnumbered); el PDF imprime números que no coinciden "
            f"con los títulos"
        ]
    return []


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
    errors: list[str] = []
    for lang in ENABLED:
        directory = root / "book" / lang
        for path in published(directory):
            if path.exists():
                errors.extend(scan_file(path))
        config = directory / "_quarto.yml"
        if config.exists():
            errors.extend(scan_config(config))
        errors.extend(numbering_mixed(directory))
    for error in errors[:60]:
        print(f"FALLA {error}")
    if len(errors) > 60:
        print(f"... y {len(errors) - 60} más")
    print(f"check_book_math: {'OK' if not errors else f'{len(errors)} problemas'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
