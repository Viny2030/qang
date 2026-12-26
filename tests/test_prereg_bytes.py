"""Los hashes registrados deben verificar en cualquier copia del repositorio.

Un manifiesto fija los bytes de un archivo, finales de línea incluidos. Si un
checkout los cambia, el prerregistro parece alterado aunque el texto sea el
mismo: `.gitattributes` es quien conserva los bytes con que se registró.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from qang.qfalsify import file_sha256, file_sha256_text

ROOT = Path(__file__).resolve().parents[1]


def _pins() -> list[tuple[str, str, str]]:
    """(registro, archivo, sha256) de cada manifiesto y prerregistro v0NN."""
    pins = set()
    for record in sorted((ROOT / "examples" / "data").glob("v0*.manifest")):
        for line in record.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and not line.startswith("#") and not parts[0].endswith(record.name):
                pins.add((record.name, parts[0], parts[1]))
    for record in sorted((ROOT / "examples" / "data").glob("v0*.prereg")):
        for line in record.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 5 and not line.startswith("#"):
                pins.add((record.name, parts[3], parts[2]))
    return sorted(pins)


@pytest.mark.parametrize("record,path,digest", _pins(), ids=lambda v: v if len(v) < 60 else v[:10])
def test_checkout_keeps_the_registered_bytes(record: str, path: str, digest: str) -> None:
    target = str(ROOT / path)
    assert digest in (file_sha256(target), file_sha256_text(target)), f"{record}: {path}"


SOURCES = ROOT / "examples" / "data" / "prereg_sources"


@pytest.mark.parametrize("source", sorted(SOURCES.glob("*.py")), ids=lambda p: p.stem)
def test_registered_source_matches_its_prereg(source: Path) -> None:
    record = ROOT / "examples" / "data" / f"{source.stem}.prereg"
    digest = record.read_text(encoding="utf-8").split()[0]
    assert digest in (file_sha256(str(source)), file_sha256_text(str(source)))


def test_all_recovered_sources_are_present() -> None:
    assert len(list(SOURCES.glob("*.py"))) == 8
