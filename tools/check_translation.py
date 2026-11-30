"""tools/check_translation.py — comprueba que una traducción conserva lo técnico.

Compara una edición fuente (por defecto ``es``, la canónica) con una edición
traducida y exige que se conserven los invariantes que una traducción nunca debe
romper:

  * **Código ejecutable Python**: se tokeniza cada bloque ```python``` y se
    comparan los tokens descartando comentarios y literales de cadena. Así la
    traducción puede traducir comentarios y docstrings sin alterar la lógica ni
    los identificadores, llamadas a la API y números. (La edición inglesa
    histórica renombró identificadores, por eso no es el patrón que se exige.)
  * **Numeración de secciones**: los mismos §N.M, en el mismo orden (lo que
    sostiene las referencias cruzadas del libro).

El resto (fórmulas, enlaces, etiquetas, citas) se localiza legítimamente por
edición y sólo se cuenta como información; las rutas y los módulos citados los
verifica ``check_book_parity.py``, y las llamadas a la API ``check_book_api.py``.

    python tools/check_translation.py --source es --target fr
    python tools/check_translation.py --source es --target fr --only cap01 qjax07
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import LANGS  # noqa: E402

BOOK = ROOT / "book"
_CHAPTER = re.compile(r"^(?:cap|qjax)\d+\.qmd$")
_APPENDIX = re.compile(r"^(?:apendice|appendice|appendix)_[a-z]\.qmd$")
_SECTION = re.compile(r"^#{2,3}\s+(\d+\.\d+)", re.MULTILINE)
_PY_FENCE = re.compile(r"```python[^\n]*\n(.*?)```", re.DOTALL)


_SKIP_TOKENS = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENCODING,
}
_STRING_TOKENS = {tokenize.STRING}
for _name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
    if hasattr(tokenize, _name):
        _STRING_TOKENS.add(getattr(tokenize, _name))


def _code_tokens(source: str) -> list[str]:
    """Tokens ejecutables: sin comentarios, literales de cadena ni formato."""
    tokens = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in _SKIP_TOKENS or tok.type in _STRING_TOKENS:
                continue
            tokens.append(tok.string)
    except (tokenize.TokenError, IndentationError):
        tokens.append("<TOKENIZE-ERROR>")
    return tokens


def python_logic(text: str) -> list[list[str]]:
    """Tokens ejecutables de cada bloque Python, en orden."""
    return [_code_tokens(source) for source in _PY_FENCE.findall(text)]


def sections(text: str) -> list[str]:
    """Números §N.M en orden."""
    return _SECTION.findall(text)


def iter_files(target: str, only: list[str] | None) -> list[str]:
    """Archivos de la edición destino que tienen pareja en la fuente."""
    names = [
        p.name
        for p in (BOOK / target).iterdir()
        if p.is_file() and (_CHAPTER.match(p.name) or _APPENDIX.match(p.name))
    ]
    names.sort()
    if only:
        names = [n for n in names if any(n.startswith(w) or n == w for w in only)]
    return names


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="es")
    parser.add_argument("--target", default="fr")
    parser.add_argument("--only", nargs="*", default=None, help="prefijos, p.ej. cap01 qjax07")
    parser.add_argument("--verbose", action="store_true", help="muestra también los recuentos informativos")
    args = parser.parse_args()

    for lang in (args.source, args.target):
        if lang not in LANGS:
            print(f"ERROR: idioma desconocido {lang!r}")
            return 1

    failures = 0
    checked = 0
    without_source = 0
    for name in iter_files(args.target, args.only):
        src = BOOK / args.source / name
        dst = BOOK / args.target / name
        if not src.exists():
            without_source += 1
            print(f"SKIP {name}: no existe en {args.source}")
            continue
        checked += 1
        source_text = src.read_text(encoding="utf-8")
        target_text = dst.read_text(encoding="utf-8")

        problems = []
        if python_logic(source_text) != python_logic(target_text):
            problems.append("bloques Python con código ejecutable distinto")
        if sections(source_text) != sections(target_text):
            problems.append(
                f"secciones desalineadas (fuente={len(sections(source_text))}, destino={len(sections(target_text))})"
            )
        if args.verbose:
            src_fences = len(_PY_FENCE.findall(source_text))
            print(f"INFO {name}: {src_fences} bloques python")
        if problems:
            failures += 1
            print(f"FAIL {name}: " + "; ".join(problems))

    print()
    print(f"archivos comparados: {checked}; con diferencias: {failures}; sin fuente: {without_source}")
    if failures:
        print("FAIL: la traducción altera código Python o la numeración de secciones")
        return 1
    print("OK: código Python y numeración de secciones se conservan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
