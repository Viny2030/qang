"""tools/check_baselines.py — audita la tabla de dominios propuestos del Apéndice H.

Comprueba que los dominios del cuadro de investigación (razones, finanzas,
cognición, navegación, espacio, biofinanzas) estén declarados con dataset,
baseline sin qang, estatus y evidencia, y que las ediciones activas concuerden
(registro en `tools/langs.py`). Ninguna fila puede afirmar una ganancia medida
sin dataset, baseline y prerregistro citado. Sólo biblioteca estándar.

    python tools/check_baselines.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import BASELINE_KEYS, CANONICAL, ENABLED, config

SOURCES = {
    lang: ROOT / "book" / lang / config(lang)["appendix_h"] for lang in ENABLED
}
HEADERS = {lang: config(lang)["baseline_header"] for lang in ENABLED}
STATUS = {lang: config(lang)["baseline_status"] for lang in ENABLED}
EXPECTED = [
    tuple(config(lang)["domains"][i] for lang in ENABLED) + (key,)
    for i, key in enumerate(BASELINE_KEYS)
]
_PATH = re.compile(r"`((?:tools|tests|examples|book)/[^`]+)`")


def table(lang: str) -> list[list[str]]:
    """Lee la tabla de dominios de una edición y devuelve sus filas."""
    lines = SOURCES[lang].read_text(encoding="utf-8").split("\n")
    start = lines.index(HEADERS[lang]) + 2
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def check() -> list[str]:
    """Devuelve los problemas encontrados en las ediciones activas."""
    errors = []
    parsed = {}
    for lang in ENABLED:
        cfg = config(lang)
        rows = table(lang)
        parsed[lang] = rows
        if len(rows) != len(EXPECTED):
            errors.append(f"{lang}: {len(rows)} filas, se esperaban {len(EXPECTED)}")
        for row in rows:
            if len(row) != 5:
                errors.append(f"{lang}: fila con {len(row)} celdas: {row}")
                continue
            domain, dataset, baseline, status, evidence = row
            if status not in STATUS[lang]:
                errors.append(f"{lang}/{domain}: estatus desconocido {status!r}")
                continue
            if not evidence:
                errors.append(f"{lang}/{domain}: sin evidencia")
            if status == cfg["measured"]:
                for name, value in (("dataset", dataset), ("baseline", baseline)):
                    if value == "—":
                        errors.append(f"{lang}/{domain}: ganancia medida sin {name}")
                if ".prereg" not in evidence:
                    errors.append(f"{lang}/{domain}: ganancia medida sin prerregistro")
            for cell in (dataset, baseline, evidence):
                for path in _PATH.findall(cell):
                    if ":" in path:
                        path = path.split(":", 1)[0]
                    if not (ROOT / path).exists():
                        errors.append(f"{lang}/{domain}: ruta inexistente {path}")

    if len({len(rows) for rows in parsed.values()}) == 1:
        for i in range(len(EXPECTED)):
            rows = [parsed[lang][i] for lang in ENABLED]
            reference = rows[0]
            for lang, row in zip(ENABLED, rows):
                if STATUS[lang].get(row[3]) != STATUS[CANONICAL].get(reference[3]):
                    errors.append(f"fila {i + 1}: estatus {lang} distinto de {CANONICAL}")
                if len(row) == 5 and len(reference) == 5:
                    if (row[1] == "—") != (reference[1] == "—"):
                        errors.append(f"fila {i + 1}: dataset {lang} distinto de {CANONICAL}")
                    if (row[2] == "—") != (reference[2] == "—"):
                        errors.append(f"fila {i + 1}: baseline {lang} distinto de {CANONICAL}")

    domains = {
        lang: [row[0] for row in rows if len(row) == 5]
        for lang, rows in parsed.items()
    }
    for i, expected in enumerate(EXPECTED):
        for lang, name in zip(ENABLED, expected[:-1]):
            if i >= len(domains[lang]):
                continue
            if domains[lang][i] != name:
                errors.append(f"{lang}: fila {i + 1} es {domains[lang][i]!r}, se esperaba {name!r}")
    return errors


def main() -> int:
    """Punto de entrada del verificador."""
    errors = check()
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"check_baselines: OK (10 dominios, 0 ganancias medidas, {'/'.join(ENABLED)} de acuerdo)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
