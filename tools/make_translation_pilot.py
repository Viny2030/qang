"""tools/make_translation_pilot.py — prepara una edición con paridad estructural completa.

Genera el índice maestro, los capítulos con los mismos números de sección que la edición canónica,
los apéndices y el `_quarto.yml` de una edición nueva. Los textos son borradores marcados como tales:
no se inventan resultados. La evidencia del apéndice H se copia de la edición inglesa y sólo se
traducen los nombres de dominio y de estatus.

    python tools/make_translation_pilot.py fr
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from langs import CANONICAL, SKELETON, config

CHAPTER_FILE = re.compile(r"^(?:cap|qjax)\d{2}\.qmd$")
SECTION = re.compile(r"^#{2,3}\s+(\d+\.\d+)", re.MULTILINE)

PART_WORD = {"fr": "PARTIE", "it": "PARTE", "pt": "PARTE"}
APPENDIX_WORD = {"fr": "Appendice", "it": "Appendice", "pt": "Apêndice"}
INDEX_NOTE = {
    "fr": "> Structure provisoire : les titres restent ceux de l'édition anglaise jusqu'à la traduction. Aucun résultat nouveau n'est ajouté.",
    "it": "> Struttura provvisoria: i titoli restano quelli dell'edizione inglese fino alla traduzione. Nessun nuovo risultato è aggiunto.",
    "pt": "> Estrutura provisória: os títulos permanecem os da edição inglesa até a tradução. Nenhum resultado novo é adicionado.",
}
CHAPTER_NOTE = {
    "fr": "Chapitre en préparation. Les numéros de section sont alignés avec l'édition de référence ; la traduction est en cours.",
    "it": "Capitolo in preparazione. I numeri di sezione sono allineati con l'edizione di riferimento ; la traduzione è in corso.",
    "pt": "Capítulo em preparação. Os números das seções seguem a edição de referência; a tradução está em andamento.",
}
PREFACE = {
    "fr": "# Préface {.unnumbered}\n\nCe volume est en cours de traduction. La structure et les références suivent l'édition anglaise ; aucun résultat nouveau n'est introduit.\n",
    "it": "# Prefazione {.unnumbered}\n\nQuesto volume è in traduzione. La struttura e i riferimenti seguono l'edizione inglese ; nessun nuovo risultato è introdotto.\n",
    "pt": "# Prefácio {.unnumbered}\n\nEste volume está em tradução. A estrutura e as referências seguem a edição em inglês; nenhum resultado novo é introduzido.\n",
}
APPENDIX_NOTE = {
    "fr": "Les intitulés des domaines et des statuts sont traduits ; les preuves renvoient aux artefacts existants.",
    "it": "Le denominazioni dei domini e degli stati sono tradotte ; le prove rimandano agli artefatti esistenti.",
    "pt": "Os nomes dos domínios e dos status foram traduzidos; as evidências apontam para os artefatos existentes.",
}
HEAD_REPLACEMENTS = {
    "fr": {
        "## Domains under evaluation": "## Domaines en évaluation",
        "## Open items before writing": "## Points ouverts avant rédaction",
    },
    "it": {
        "## Domains under evaluation": "## Domini in valutazione",
        "## Open items before writing": "## Punti aperti prima della scrittura",
    },
    "pt": {
        "## Domains under evaluation": "## Domínios em avaliação",
        "## Open items before writing": "## Pontos abertos antes da escrita",
    },
}


def write(path: Path, text: str) -> None:
    """Escribe un archivo UTF-8 con saltos LF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def baselines_module():
    """Carga `tools/check_baselines.py` sin duplicar su lógica de lectura."""
    spec = importlib.util.spec_from_file_location("check_baselines", HERE / "check_baselines.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_index(lang: str) -> None:
    """Crea el índice maestro a partir del inglés, conservando la numeración."""
    cfg, skeleton = config(lang), SKELETON[lang]
    reference = (ROOT / "book" / "INDICE_MAESTRO_EN.md").read_text(encoding="utf-8")
    lines = reference.split("\n")
    out = [f"# {skeleton['title']}", "", INDEX_NOTE[lang], ""]
    for i, line in enumerate(lines[1:], 1):
        if i == 1 and not line.strip():
            continue
        for old, new in HEAD_REPLACEMENTS[lang].items():
            line = line.replace(old, new)
        line = line.replace("## PART ", f"## {PART_WORD[lang]} ")
        line = line.replace("### Chapter ", f"### {cfg['chapter_word']} ")
        if line.startswith("## Appendices"):
            line = line.replace("## Appendices", skeleton["app_head"])
        line = line.replace("book/en/", f"book/{lang}/")
        line = line.replace("INDICE_MAESTRO_EN", cfg["index"].removesuffix(".md"))
        line = line.replace("appendix_", skeleton["appendix_prefix"])
        out.append(line)
    write(ROOT / "book" / cfg["index"], "\n".join(out).rstrip() + "\n")


def build_chapters(lang: str) -> None:
    """Crea capítulos con los encabezados de sección canónicos, sin contenido nuevo."""
    cfg = config(lang)
    skeleton = SKELETON[lang]
    root = ROOT / "book" / lang
    for source in sorted((ROOT / "book" / CANONICAL).glob("*.qmd")):
        if not CHAPTER_FILE.match(source.name):
            continue
        number = re.search(r"(\d+)", source.name).group(1)
        sections = SECTION.findall(source.read_text(encoding="utf-8"))
        lines = [
            f"# {cfg['chapter_word']} {number}",
            "",
            "::: {.callout-note}",
            CHAPTER_NOTE[lang],
            ":::",
        ]
        for section in sections:
            lines += [f"## {section}", ""]
        write(root / source.name, "\n".join(lines).rstrip() + "\n")


def build_appendices(lang: str) -> None:
    """Crea los apéndices; el H traduce sólo rótulos y conserva la evidencia."""
    cfg, skeleton = config(lang), SKELETON[lang]
    checker = baselines_module()
    inverse = {canonical: local for local, canonical in cfg["baseline_status"].items()}
    rows = []
    for row in checker.table("en"):
        if len(row) != 5:
            continue
        domain = cfg["domains"][len(rows)]
        status = inverse.get(checker.STATUS["en"].get(row[3]), row[3])
        cells = [cell.replace("book/en/", f"book/{lang}/").replace("appendix_", skeleton["appendix_prefix"])
                 for cell in row[1:]]
        rows.append([domain, *cells[:2], status, cells[3]])
    h_lines = [
        f"# {APPENDIX_WORD[lang]} H — catalogue des sous-mesures" if lang == "fr" else f"# {APPENDIX_WORD[lang]} H — catalogo delle sottomisure" if lang == "it" else f"# {APPENDIX_WORD[lang]} H — catálogo das submedidas",
        "",
        APPENDIX_NOTE[lang],
        "",
        cfg["baseline_header"],
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    h_lines += ["| " + " | ".join(row) + " |" for row in rows]
    write(ROOT / "book" / lang / f"{skeleton['appendix_prefix']}h.qmd", "\n".join(h_lines) + "\n")
    for letter in "ABCDEFGHIJKLM":
        if letter == "H":
            continue
        path = ROOT / "book" / lang / f"{skeleton['appendix_prefix']}{letter.lower()}.qmd"
        write(path, f"# {APPENDIX_WORD[lang]} {letter} — à traduire\n\n::: {{.callout-note}}\n{CHAPTER_NOTE[lang]}\n:::\n")


def build(lang: str) -> None:
    """Prepara todos los archivos y regenera `_quarto.yml`."""
    if lang not in ("fr", "it", "pt"):
        raise ValueError(f"pilot language must be fr, it or pt, got {lang!r}")
    root = ROOT / "book" / lang
    build_index(lang)
    build_chapters(lang)
    build_appendices(lang)
    write(root / "index.qmd", PREFACE[lang])
    write(root / "references.bib", "")
    spec = importlib.util.spec_from_file_location("make_book_skeleton", HERE / "make_book_skeleton.py")
    skeleton = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skeleton)
    skeleton.build(lang)
    print(f"{lang}: piloto con paridad estructural preparado en book/{lang}/")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "fr")
