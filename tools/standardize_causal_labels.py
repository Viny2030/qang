"""Estandariza las 8 etiquetas del bloque causal en las ediciones ES/EN.

Sólo rellena etiquetas ausentes con texto **ya declarado en el resumen** del
mismo bloque (`Riesgo de colisionador`, `Alcance`) o con una nota metodológica
explícita (`Supuestos`: identificabilidad interna al modelo). No inventa
resultados físicos ni toca los capítulos exentos (metodológicos, exploratorios
y el mapa transversal).

    python tools/standardize_causal_labels.py
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BOOK = ROOT / "book"
EXEMPT = {"qjax31", "qjax32", "qjax36", "qjax47", "qjax102", "qjax103"}
HEAD = re.compile(r"^## (?:Inferencia causal|Causal inference)[^\n]*\n(.*?)(?=^##\s|\Z)", re.M | re.S)
SUMMARY = re.compile(r"^>\s*\*\*[^\n]*?\*\*\s*(.*)$", re.M)

CANON = {
    "es": {
        "collider": "Colisionador / sesgo de selección",
        "assumptions": "Supuestos",
        "threats": "Amenazas",
        "scope": "Alcance",
        "collider_variants": r"(?:Colisionador / sesgo|Colisionador|Sesgo de selección)",
        "assumptions_variants": ("Supuestos", "Supuestos de identificabilidad"),
        "threats_variants": ("Amenazas", "Mala especificación de modelo", "Extrapolación de régimen"),
        "scope_variants": ("Alcance",),
        "threat_prefix": "Riesgo de colisionador:",
        "scope_prefix": "Alcance:",
        "assumptions_text": "identificabilidad interna al modelo/simulación; véase Alcance.",
    },
    "en": {
        "collider": "Collider / selection bias",
        "assumptions": "Assumptions",
        "threats": "Threats",
        "scope": "Scope",
        "collider_variants": r"(?:Collider / selection bias|Collider|Selection bias)",
        "assumptions_variants": ("Assumptions", "Identification assumptions"),
        "threats_variants": ("Threats", "Model misspecification", "Regime extrapolation"),
        "scope_variants": ("Scope",),
        "threat_prefix": "Collider risk:",
        "scope_prefix": "Scope:",
        "assumptions_text": "internal to the model/simulation; see Scope.",
    },
}


def summary_segments(block: str) -> list[str]:
    m = SUMMARY.search(block)
    return [part.strip() for part in m.group(1).split(" · ")] if m else []


def segment_value(segments: list[str], prefix: str) -> str | None:
    for part in segments:
        if part.startswith(prefix):
            return part[len(prefix):].strip()
    return None


def fix(text: str, lang: str) -> tuple[str, bool]:
    m = HEAD.search(text)
    if not m:
        return text, False
    block = m.group(1)
    rules = CANON[lang]
    n_col = 0
    canonical_col = f"- **{rules['collider']}:**"

    def normalize_collider(match: re.Match[str]) -> str:
        nonlocal n_col
        if match.group(0) != canonical_col:
            n_col += 1
        return canonical_col

    block = re.sub(
        rf"^- \*\*{rules['collider_variants']}:\*\*",
        normalize_collider,
        block,
        flags=re.M,
    )
    labels = set(re.findall(r"^- \*\*(.+?):\*\*", block, re.M))
    segments = summary_segments(block)
    trailing = "\n" * (len(block) - len(block.rstrip("\n")))
    additions: list[str] = []
    if not labels & set(rules["assumptions_variants"]):
        additions.append(f"- **{rules['assumptions']}:** {rules['assumptions_text']}")
    if not labels & set(rules["threats_variants"]):
        value = segment_value(segments, rules["threat_prefix"]) or (
            "riesgo de selección declarado en el resumen"
            if lang == "es" else "selection risk declared in the summary"
        )
        additions.append(f"- **{rules['threats']}:** {value.rstrip('.')}.")
    if not labels & set(rules["scope_variants"]):
        value = segment_value(segments, rules["scope_prefix"]) or (
            "véase el resumen del capítulo" if lang == "es" else "see the chapter summary"
        )
        additions.append(f"- **{rules['scope']}:** {value.rstrip('.')}.")

    if additions:
        lines = block.splitlines()
        last = max((i for i, line in enumerate(lines) if line.startswith("- **")), default=-1)
        lines[last + 1:last + 1] = additions
        block = "\n".join(lines) + trailing
    changed = bool(additions or n_col)
    if not changed:
        return text, False
    return text[: m.start(1)] + block + text[m.end(1):], True


def main() -> int:
    totals = {}
    for lang in ("es", "en"):
        changed = []
        for path in sorted((BOOK / lang).glob("*.qmd")):
            if path.stem in EXEMPT:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            new, hit = fix(text, lang)
            if hit:
                path.write_text(new, encoding="utf-8", newline="\n")
                changed.append(path.stem)
        totals[lang] = changed
        print(f"{lang}: {len(changed)} capítulos estandarizados: {', '.join(changed)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
