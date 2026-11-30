"""tools/check_book_parity.py — comprueba que las ediciones activas van juntas.

Dos comprobaciones sobre los capítulos `qjaxNN.qmd` de las ediciones activas
(registro en `tools/langs.py`):

  1. **Paridad de secciones**: cada capítulo tiene las mismas secciones (los
     mismos números §N.M) en todas las ediciones. Sin esto, una edición se
     queda atrás en silencio: los caps. 43 y 44 llegaron a tener §43.10/§44.10
     sólo en español.

  2. **Referencias vivas**: cada ruta que el capítulo cita entre acentos graves
     existe de verdad en el repositorio — módulos `qang.x`, `tools/...`,
     `tests/...`, `examples/...` y `book/...`. El cap. 38 citaba
     `book/es/cap34.qmd`, una ruta del nombre antiguo que ya no existe (ahora es
     `book/es/qjax34.qmd`), en las tres copias del capítulo.

Sale con 1 si algo falla, para que el job `checks` lo pare. Sólo biblioteca
estándar.

    python tools/check_book_parity.py
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import CANONICAL, ENABLED

BOOK = ROOT / "book"

# `qang.x`, `qang.y`... son marcadores de posición en prosa ("los qang.x que
# importa"), no rutas: no se comprueban.
_PLACEHOLDER = re.compile(r"^qang\.[xyz]$")

_MODULE = re.compile(r"^qang((?:\.[A-Za-z_][A-Za-z_0-9]*)+)$")
_PATH = re.compile(
    r"^(?:tools|tests|examples|book|docs|notebooks|manuscript)/[A-Za-z0-9_./-]*"
    r"\.(?:py|qmd|md|bib|json|prereg|ipynb|txt|csv)$"
)
_SECTION = re.compile(r"^#{2,3}\s+(\d+\.\d+)")


def sections(path: Path) -> list[str]:
    """Los números de sección (N.M) de un capítulo, en orden."""
    out = []
    for line in path.read_text(encoding="utf-8").split("\n"):
        match = _SECTION.match(line)
        if match:
            out.append(match.group(1))
    return out


def _module_names(path: Path) -> set[str]:
    """Nombres públicos definidos en un módulo (funciones, clases, constantes)."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return set()
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def module_exists(dotted: str) -> bool:
    """¿Existe `qang.a.b`? Puede ser un módulo, un paquete o un atributo.

    `qang.qan` es el módulo qang/qan.py; `qang.qan.iqan_fit` es la función
    iqan_fit de ese módulo; `qang.integrations.mitiq.execute_with_filter_zne` es
    un atributo del módulo qang/integrations/mitiq.py.
    """
    parts = dotted.split(".")[1:]  # sin el "qang" inicial
    if not parts:
        return False

    for k in range(len(parts), 0, -1):
        base = ROOT.joinpath("qang", *parts[:k])
        source = base.with_suffix(".py")
        if source.exists():
            attrs = parts[k:]
            if not attrs:
                return True
            return all(a in _module_names(source) for a in attrs)
        if (base / "__init__.py").exists():
            attrs = parts[k:]
            if not attrs:
                return True
            # en un paquete, el atributo puede estar en un subm�dulo o definido en __init__.py
            return all(
                (base / f"{a}.py").exists()
                or (base / a / "__init__.py").exists()
                or a in _module_names(base / "__init__.py")
                for a in attrs
            )
    # atributos del paquete ra�z qang/__init__.py (p.ej. qang.__version__)
    root_init = ROOT / "qang" / "__init__.py"
    if root_init.exists() and all(a in _module_names(root_init) for a in parts):
        return True
    return False


def references(path: Path) -> list[str]:
    """Las rutas entre acentos graves que el capítulo cita."""
    text = path.read_text(encoding="utf-8")
    found = []
    for raw in re.findall(r"`([^`\n]+)`", text):
        ref = raw.strip()
        if not ref or " " in ref:
            continue
        if _PLACEHOLDER.match(ref):
            continue
        if _MODULE.match(ref):
            found.append(ref)
        elif _PATH.match(ref):
            found.append(ref)
    return found


def main() -> int:
    chapters = sorted(BOOK.glob(f"{CANONICAL}/qjax*.qmd"))
    if not chapters:
        print(f"FAIL: no hay capítulos en book/{CANONICAL}/")
        return 1

    others = tuple(lang for lang in ENABLED if lang != CANONICAL)
    parity: list[str] = []
    broken: dict[str, set[str]] = {}
    missing: dict[str, list[str]] = {lang: [] for lang in others}
    total_refs = 0

    for canonical_path in chapters:
        paths = {CANONICAL: canonical_path}
        for lang in others:
            twin = BOOK / lang / canonical_path.name
            if twin.exists():
                paths[lang] = twin
            else:
                missing[lang].append(twin.name)

        base_sections = sections(canonical_path)
        for lang, path in paths.items():
            if lang == CANONICAL:
                continue
            twin_sections = sections(path)
            if base_sections != twin_sections:
                only_base = [s for s in base_sections if s not in twin_sections]
                only_twin = [s for s in twin_sections if s not in base_sections]
                parity.append(
                    f"{path.name} ({lang}): solo {CANONICAL} {only_base or '-'} | "
                    f"solo {lang} {only_twin or '-'}"
                )

        for lang, path in paths.items():
            for ref in references(path):
                total_refs += 1
                label = f"{lang}/{path.name}"
                if _MODULE.match(ref):
                    if not module_exists(ref):
                        broken.setdefault(label, set()).add(ref)
                elif not (ROOT / ref).exists():
                    broken.setdefault(label, set()).add(ref)

    print(f"capítulos comprobados: {len(chapters)}")
    print(f"referencias comprobadas: {total_refs}")

    print()
    missing_count = sum(len(names) for names in missing.values())
    if missing_count:
        print(f"FAIL ({missing_count}): capítulos sin traducción")
        for lang, names in missing.items():
            for name in names:
                print(f"        {lang}/{name}")
    else:
        print(f"OK   paridad de secciones entre {', '.join(ENABLED)}")

    if parity:
        print(f"FAIL ({len(parity)}): secciones desalineadas entre ediciones")
        for line in parity:
            print(f"        {line}")
    elif not missing_count:
        print("OK   todas las secciones existen en todas las ediciones")

    if broken:
        total = sum(len(v) for v in broken.values())
        print(f"FAIL ({total}): referencias rotas")
        for name, refs in sorted(broken.items()):
            print(f"        {name}")
            for ref in sorted(refs):
                print(f"            {ref}")
    else:
        print("OK   todas las rutas citadas existen")

    failed = bool(missing_count or parity or broken)
    print()
    print("FAIL" if failed else "OK: el libro está sincronizado")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
