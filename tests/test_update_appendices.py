import importlib.util
import os
import sys

SPEC = importlib.util.spec_from_file_location("update_appendices", os.path.join(os.path.dirname(__file__), "..", "tools", "update_appendices.py"))


def _load(tmp_root):
    sys.argv = ["x", str(tmp_root)]
    m = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(m)
    return m


def test_put_section_idempotent(tmp_path):
    m = _load(os.path.join(os.path.dirname(__file__), ".."))
    p = tmp_path / "a.qmd"
    p.write_text("# Título\n\ntexto\n", encoding="utf-8")
    assert m.put_section(str(p), "## Nueva\n\ncuerpo") is True
    first = p.read_text(encoding="utf-8")
    assert first.count(m.BEGIN) == 1 and first.startswith("# Título")
    assert m.put_section(str(p), "## Nueva\n\ncuerpo") is False
    assert m.put_section(str(p), "## Nueva\n\notro") is True
    assert p.read_text(encoding="utf-8").count(m.BEGIN) == 1


def test_facts_hold():
    m = _load(os.path.join(os.path.dirname(__file__), ".."))
    f = m.facts()
    assert f["multi_keep"] == ["CZ", "Fredkin", "SWAP", "iSWAP"] and f["z_mono"] and not f["qgs_mono"]


def test_hand_written_text_is_kept(tmp_path):
    """put_manual repone en un apéndice recién generado el texto guardado en appendix_manual.json."""
    m = _load(os.path.join(os.path.dirname(__file__), ".."))
    p = tmp_path / "d.qmd"
    p.write_text("# Título\n\ncuerpo\n\n" + m.BEGIN + "\nx\n" + m.END + "\n", encoding="utf-8")
    assert m.put_manual(str(p), "es", "d") is True
    text = p.read_text(encoding="utf-8")
    assert m.MANUAL["es"]["d"]["date"] in text and "Fuentes de la sección" in text
    assert text.index("Fuentes de la sección") < text.index(m.BEGIN)
    assert m.put_manual(str(p), "es", "d") is False
    assert len(m.MANUAL["es"]["ledger_rows"]) == len(m.MANUAL["en"]["ledger_rows"]) == 263


def test_appendix_h_lists_every_catalog_measure():
    from qang import measures as M

    for lang, name in (("es", "apendice_h"), ("en", "appendix_h")):
        with open(os.path.join(os.path.dirname(__file__), "..", "book", lang, name + ".qmd"), encoding="utf-8") as fh:
            text = fh.read()
        missing = [m.key for m in M.CATALOG if "| " + m.text("symbol", lang).replace(r"\|", r"\Vert{}").replace("|", r"\vert{}") + " |" not in text]
        assert missing == [], (lang, missing)


def test_english_ledger_rows_are_in_english():
    import re

    m = _load(os.path.join(os.path.dirname(__file__), ".."))
    spanish = re.compile(r"\b(sin|con|por|para|cota|sesgo|modelo|testigo|referenciado|citado|notas)\b|[áéíóúñ]")
    assert [r for r in m.MANUAL["en"]["ledger_rows"] if spanish.search(r)] == []


def test_no_broken_pipe_escape_in_appendices():
    import glob

    book = os.path.join(os.path.dirname(__file__), "..", "book")
    for path in glob.glob(os.path.join(book, "e[sn]", "ap*.qmd")):
        with open(path, encoding="utf-8") as fh:
            assert r"\\vert" not in fh.read(), path
