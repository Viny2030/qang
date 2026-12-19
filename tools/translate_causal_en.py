"""Traduce al inglés el bloque «Inferencia causal» de cada capítulo ES.

Los capítulos EN no tenían este bloque (gap de paridad detectado por
``tools/audit_causal.py``). Este script:

  * traduce el resumen, las 8 etiquetas y la prosa del bloque;
  * conserva matemática ``$...$`` y código `` `...` `` mediante marcadores;
  * traduce las etiquetas de los nodos Mermaid sin tocar IDs ni aristas;
  * añade ``## Causal inference {#sec-causal-<cap>}`` al final del capítulo EN.

Requiere ``requests`` y acceso a translate.googleapis.com. El resultado se
guarda en caché bajo ``experiments/results/`` (git-ignorado) para que una
repetición no vuelva a consultar el servicio.

    python tools/translate_causal_en.py            # traduce los 103 capítulos
    python tools/translate_causal_en.py --limit 3  # prueba con 3
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time

import requests

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
ES = ROOT / "book" / "es"
EN = ROOT / "book" / "en"
CACHE = ROOT / "experiments" / "results" / "causal_en_cache.json"
URL = "https://translate.googleapis.com/translate_a/single"
SEP = " ZZSEPZZ "

HEAD = re.compile(r"^## Inferencia causal[^\n]*\n(.*?)(?=^##\s|\Z)", re.M | re.S)
BULLET = re.compile(r"^- \*\*(.+?):\*\*\s*(.*)$")
SUMMARY = re.compile(r"^>\s*\*\*Inferencia causal del capítulo:\*\*\s*(.*)$")
NODE = re.compile(r"([A-Z])\[([^\]]*)\]")
IMAGE = "![DAG causal]("

LABELS = {
    "Tratamiento ($T$)": "Treatment ($T$)",
    "Desenlace ($Y$)": "Outcome ($Y$)",
    "Confusores ($Z$)": "Confounders ($Z$)",
    "Mediadores ($M$)": "Mediators ($M$)",
    "Colisionador / sesgo de selección": "Collider / selection bias",
    "Colisionador / sesgo": "Collider / selection bias",
    "Colisionador": "Collider",
    "Sesgo de selección / postselección": "Selection / postselection bias",
    "Sesgo de selección": "Selection bias",
    "Supuestos de identificabilidad": "Identification assumptions",
    "Supuestos": "Assumptions",
    "Amenazas": "Threats",
    "Alcance": "Scope",
    "Intervención conceptual": "Conceptual intervention",
    "Desenlace conceptual": "Conceptual outcome",
    "Confusores/supuestos críticos": "Confounders/critical assumptions",
}
STATUS = {
    "`metodológico`": "`methodological`",
    "`operativo`": "`operational`",
    "`simulación`": "`simulation`",
    "`sin_verificar`": "`unverified`",
    "`no ganancia`": "`no gain`",
    "`sin verificar`": "`unverified`",
    "`no adoptada`": "`not adopted`",
}
# Frases dentro de `código` que el traductor no toca (protección de literals).
PHRASES = {
    "simulación física estándar": "standard physical simulation",
    "evidencia empírica puntual": "point empirical evidence",
    "modelado teórico exploratorio": "exploratory theoretical modeling",
    "simulación determinista/controlada": "deterministic/controlled simulation",
    "simulado con disparos": "simulated with shots",
    "sin datos reales": "no real data",
    "exact/simulado": "exact/simulated",
    "Estado: sin_verificar": "status: unverified",
    "sin_verificar": "unverified",
    "no_gain": "no gain",
    "metodológico": "methodological",
    "operativo": "operational",
    "simulado": "simulated",
}
MERMAID_FIX = {"Confusers": "Confounders", "Confuser": "Confounder"}

PROTECT = re.compile(r"(\$[^$\n]+\$|`[^`\n]+`)")


def protect(text: str) -> tuple[str, list[str]]:
    slots: list[str] = []

    def sub(match: re.Match[str]) -> str:
        slots.append(match.group(0))
        return f"QQQ{len(slots) - 1}QQQ"

    return PROTECT.sub(sub, text), slots


def restore(text: str, slots: list[str]) -> str:
    for i, value in enumerate(slots):
        text = text.replace(f"QQQ{i}QQQ", value)
    return text


def clean(text: str, slots: list[str]) -> str:
    out = restore(text, slots)
    out = out.replace("]", "").replace("[", "") if "QQQ" not in out else out
    for old, new in STATUS.items():
        out = out.replace(old, new)
    for old, new in PHRASES.items():
        out = out.replace(old, new)
    for old, new in MERMAID_FIX.items():
        out = out.replace(old, new)
    return out.strip()


def translate_batch(texts: list[str], cache: dict[str, str]) -> None:
    """Traduce textos únicos en lotes pequeños; fallback individual."""
    unique = [t for t in dict.fromkeys(texts) if t and t not in cache]
    chunks: list[list[str]] = []
    current: list[str] = []
    size = 0
    for text in unique:
        n = len(text) + len(SEP)
        if current and size + n > 3500:
            chunks.append(current)
            current, size = [], 0
        current.append(text)
        size += n
    if current:
        chunks.append(current)

    for chunk in chunks:
        protected = [protect(t) for t in chunk]
        query = SEP.join(p[0] for p in protected)
        parts: list[str] | None = None
        for attempt in range(3):
            try:
                r = requests.get(
                    URL,
                    params={"client": "gtx", "sl": "es", "tl": "en", "dt": "t", "q": query},
                    timeout=40,
                )
                r.raise_for_status()
                joined = "".join(item[0] for item in r.json()[0])
                candidate = joined.split(SEP)
                if len(candidate) == len(chunk):
                    parts = candidate
                    break
            except (requests.RequestException, ValueError, IndexError, KeyError):
                pass
            time.sleep(1 + attempt)
        if parts is None:
            for text in chunk:
                single, _ = protect(text)
                try:
                    r = requests.get(
                        URL,
                        params={"client": "gtx", "sl": "es", "tl": "en", "dt": "t", "q": single},
                        timeout=40,
                    )
                    r.raise_for_status()
                    translated = "".join(item[0] for item in r.json()[0])
                except (requests.RequestException, ValueError, IndexError, KeyError):
                    translated = single
                cache[text] = clean(translated, protect(text)[1])
        else:
            for text, translated, (_, slots) in zip(chunk, parts, protected):
                cache[text] = clean(translated, slots)


def tokenize(body: str) -> tuple[list[list[tuple[bool, str]]], list[str]]:
    """Convierte cada línea en fragmentos (traducir?, texto) y devuelve los textos."""
    lines: list[list[tuple[bool, str]]] = []
    texts: list[str] = []
    in_mermaid = False

    def add(parts: list[tuple[bool, str]]) -> None:
        lines.append(parts)
        for flag, text in parts:
            if flag and text:
                texts.append(text)

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_mermaid = stripped.startswith("```{mermaid}") if not in_mermaid else False
            add([(False, line)])
            continue
        if stripped.startswith(IMAGE):
            caption = "![Causal DAG]("
            add([(False, line.replace(IMAGE, caption, 1))])
            continue
        if in_mermaid and stripped.startswith(("flowchart", "classDef")):
            add([(False, line)])
            continue
        if in_mermaid:
            parts: list[tuple[bool, str]] = []
            for chunk in re.split(r"([A-Z]\[[^\]]*\])", line):
                m = NODE.fullmatch(chunk)
                if m:
                    parts.append((False, f"{m.group(1)}["))
                    parts.append((True, m.group(2)))
                    parts.append((False, "]"))
                else:
                    parts.append((False, chunk))
            add(parts)
            continue
        m = SUMMARY.match(line)
        if m:
            parts: list[tuple[bool, str]] = [(False, "> **Chapter causal inference:** ")]
            for i, chunk in enumerate(m.group(1).split(" · ")):
                if i:
                    parts.append((False, " · "))
                parts.append((True, chunk.strip()))
            add(parts)
            continue
        m = BULLET.match(line)
        if m:
            label = LABELS.get(m.group(1))
            if label is None:
                parts = [(False, "- **"), (True, m.group(1)), (False, ":** "), (True, m.group(2))]
            else:
                parts = [(False, f"- **{label}:** "), (True, m.group(2))]
            add(parts)
            continue
        if not stripped:
            add([(False, line)])
            continue
        add([(True, line)])
    return lines, texts


def render(lines: list[list[tuple[bool, str]]], cache: dict[str, str]) -> str:
    out = []
    for parts in lines:
        out.append("".join(cache.get(text, text) if flag else text for flag, text in parts))
    return "\n".join(out).strip("\n") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="sustituye un bloque EN ya traducido")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    chapter = re.compile(r"^(?:cap|qjax)\d+\.qmd$")
    sources = sorted(
        p for p in ES.glob("*.qmd") if chapter.match(p.name) and p.name != "qjax103.qmd"
    )
    if args.limit:
        sources = sources[: args.limit]
    parsed = []
    texts: list[str] = []
    for src in sources:
        es_text = src.read_text(encoding="utf-8", errors="ignore")
        m = HEAD.search(es_text)
        if not m:
            continue
        lines, needed = tokenize(m.group(1))
        parsed.append((src.stem, lines))
        texts.extend(needed)

    print(f"capítulos: {len(parsed)} | fragmentos a traducir: {len(texts)} | en caché: {sum(t in cache for t in texts)}")
    translate_batch(texts, cache)

    changed = 0
    for stem, lines in parsed:
        target = EN / f"{stem}.qmd"
        text = target.read_text(encoding="utf-8", errors="ignore")
        if f"sec-causal-{stem}" in text:
            if not args.force:
                continue
            text = re.sub(
                r"^## Causal inference[^\n]*\n(.*?)(?=^##\s|\Z)",
                "",
                text,
                count=1,
                flags=re.M | re.S,
            ).rstrip()
        section = f"## Causal inference {{#sec-causal-{stem}}}\n\n" + render(lines, cache)
        new = text.rstrip() + "\n\n" + section
        if not args.dry_run:
            target.write_text(new, encoding="utf-8", newline="\n")
        changed += 1

    if not args.dry_run:
        CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"capítulos EN actualizados: {changed} | caché: {CACHE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
