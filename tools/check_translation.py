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
    python tools/check_translation.py --source es --targets fr it pt --manifest book/translation_manifest.json
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tokenize
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import ENABLED, LANGS, SKELETON  # noqa: E402

BOOK = ROOT / "book"
_CHAPTER = re.compile(r"^(?:cap|qjax)\d+\.qmd$")
_APPENDIX = re.compile(r"^(?:apendice|appendice|appendix)_[a-z]\.qmd$")
_BIBLIOGRAPHY = re.compile(r"^(?:bibliografia|bibliographie|bibliography|references)\.qmd$")
_SECTION = re.compile(r"^#{2,3}\s+(\d+\.\d+)", re.MULTILINE)
_PY_FENCE = re.compile(r"```python[^\n]*\n(.*?)```", re.DOTALL)

_STUB_MARKERS = (
    "en preparaci",
    "em prepara",
    "in preparazione",
    "en préparation",
    "traduire",
    "traducir",
    "traducción",
    "tradução",
    "traduzione",
    "in preparation",
    "to be translated",
)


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
    """N�meros �N.M en orden."""
    return _SECTION.findall(text)


def is_stub(path: Path) -> bool:
    """Placeholder de traducci�n: archivo corto con marca expl�cita de borrador."""
    try:
        if path.stat().st_size >= 3000:
            return False
        text = path.read_text(encoding="utf-8", errors="ignore").casefold()
    except OSError:
        return False
    return any(marker in text for marker in _STUB_MARKERS)


def iter_files(target: str, only: list[str] | None) -> list[str]:
    """Archivos de la edici�n destino que tienen pareja en la fuente."""
    names = [
        p.name
        for p in (BOOK / target).iterdir()
        if p.is_file() and (_CHAPTER.match(p.name) or _APPENDIX.match(p.name) or _BIBLIOGRAPHY.match(p.name))
    ]
    names.sort()
    if only:
        names = [n for n in names if any(n.startswith(w) or n == w for w in only)]
    return names


def source_name(name: str, source: str, target: str) -> str:
    """Nombre equivalente en la fuente para ap�ndices y bibliograf�a localizados."""
    if _CHAPTER.match(name):
        return name
    if _APPENDIX.match(name):
        source_prefix = SKELETON[source]["appendix_prefix"]
        target_prefix = SKELETON[target]["appendix_prefix"]
        if name.startswith(target_prefix):
            return source_prefix + name[len(target_prefix) :]
        return name
    if _BIBLIOGRAPHY.match(name):
        for candidate in ("bibliografia.qmd", "references.qmd"):
            if (BOOK / source / candidate).exists():
                return candidate
    return name


def compare(name: str, source: str, target: str, include_stubs: bool) -> dict:
    """Clasifica un archivo destino y, si procede, compara sus invariantes."""
    src_name = source_name(name, source, target)
    src = BOOK / source / src_name
    dst = BOOK / target / name
    entry = {"source": src_name, "status": "translated", "problems": []}
    if not src.exists():
        entry["status"] = "missing_source"
        return entry
    if is_stub(dst) and not include_stubs:
        entry["status"] = "stub"
        return entry

    source_text = src.read_text(encoding="utf-8")
    target_text = dst.read_text(encoding="utf-8")
    if python_logic(source_text) != python_logic(target_text):
        entry["problems"].append("bloques Python con c�digo ejecutable distinto")
    if sections(source_text) != sections(target_text):
        entry["problems"].append(
            f"secciones desalineadas (fuente={len(sections(source_text))}, destino={len(sections(target_text))})"
        )
    if entry["problems"]:
        entry["status"] = "mismatch"
    return entry


def build_manifest(source: str, targets: list[str]) -> dict:
    """Cobertura estructural por edici�n; no afirma que el texto est� traducido."""
    payload: dict = {
        "schema_version": "1.0",
        "source_language": source,
        "description": "Cobertura de traducci�n: archivos traducidos, stubs y desajustes t�cnicos.",
        "languages": {},
    }
    for target in targets:
        files = {name: compare(name, source, target, include_stubs=False) for name in iter_files(target, None)}
        counts = {status: 0 for status in ("translated", "stub", "missing_source", "mismatch")}
        for entry in files.values():
            counts[entry["status"]] += 1
        payload["languages"][target] = {"total": len(files), **counts, "files": files}
    return payload


def _safe_stdout() -> None:
    """Fuerza UTF-8 en stdout para evitar fallos en consolas cp1252 (Windows)."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass


def main() -> int:
    _safe_stdout()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="es")
    parser.add_argument("--target", default="fr")
    parser.add_argument("--targets", nargs="*", default=None, help="lista explícita de ediciones destino")
    parser.add_argument("--all-targets", action="store_true", help="comprueba todas las ediciones habilitadas")
    parser.add_argument("--only", nargs="*", default=None, help="prefijos, p.ej. cap01 qjax07")
    parser.add_argument("--include-stubs", action="store_true", help="compara tambi�n los stubs de traducci�n")
    parser.add_argument("--manifest", type=Path, default=None, help="escribe un manifiesto JSON de cobertura")
    parser.add_argument("--verbose", action="store_true", help="muestra tambi�n los recuentos informativos")
    args = parser.parse_args()

    if args.source not in LANGS:
        print(f"ERROR: idioma desconocido {args.source!r}")
        return 1
    if args.targets:
        targets = list(args.targets)
    elif args.all_targets:
        targets = [t for t in ENABLED if t != args.source]
    else:
        targets = [args.target]
    for lang in targets:
        if lang not in LANGS:
            print(f"ERROR: idioma desconocido {lang!r}")
            return 1

    exit_code = 0
    for target in targets:
        failures = 0
        translated = 0
        stubs = 0
        without_source = 0
        for name in iter_files(target, args.only):
            entry = compare(name, args.source, target, args.include_stubs)
            status = entry["status"]
            if status == "missing_source":
                without_source += 1
                print(f"SKIP {name}: no existe {entry['source']} en {args.source}")
            elif status == "stub":
                stubs += 1
                if args.verbose:
                    print(f"STUB {name}: pendiente de traducci�n")
            elif status == "mismatch":
                failures += 1
                print(f"FAIL {name}: " + "; ".join(entry["problems"]))
            else:
                translated += 1
                if args.verbose:
                    src = BOOK / args.source / entry["source"]
                    src_fences = len(_PY_FENCE.findall(src.read_text(encoding="utf-8")))
                    print(f"INFO {name}: {src_fences} bloques python")

        print()
        print(
            f"[{target}] archivos: {translated + failures + stubs + without_source}; "
            f"traducidos: {translated}; stubs: {stubs}; con diferencias: {failures}; sin fuente: {without_source}"
        )
        if failures or without_source:
            print(f"FAIL [{target}]: la traducci�n altera c�digo Python, la numeraci�n o carece de fuente")
            exit_code = 1
        else:
            print(f"OK [{target}]: c�digo Python y numeraci�n de secciones se conservan")

    if args.manifest is not None:
        payload = build_manifest(args.source, targets)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"manifiesto: {args.manifest}")

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
