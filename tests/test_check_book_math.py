import importlib.util
import os

_SPEC = importlib.util.spec_from_file_location(
    "check_book_math", os.path.join(os.path.dirname(__file__), "..", "tools", "check_book_math.py")
)
cbm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cbm)


def test_published_chapters_are_scanned(tmp_path):
    (tmp_path / "_quarto.yml").write_text("book:\n  chapters:\n    - qjax97.qmd\n")
    (tmp_path / "qjax97.qmd").write_text("# Capitulo {#sec-qjax97}\n\n$$x_{\\rm ref}$$\n", encoding="utf-8")

    assert [p.name for p in cbm.published(tmp_path)] == ["qjax97.qmd"]
    errors = cbm.scan_file(tmp_path / "qjax97.qmd")
    assert any("\\rm no definido" in e for e in errors)


def test_numbering_mixed_ignores_front_matter(tmp_path):
    (tmp_path / "_quarto.yml").write_text("book:\n  chapters:\n    - index.qmd\n    - qjax97.qmd\n", encoding="utf-8")
    (tmp_path / "index.qmd").write_text("# Indice {.unnumbered}\n", encoding="utf-8")
    (tmp_path / "qjax97.qmd").write_text("# Capitulo {#sec-qjax97}\n", encoding="utf-8")

    assert cbm.numbering_mixed(tmp_path) == []
