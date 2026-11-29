import importlib.util
import sys
from pathlib import Path

from qang import __version__, qprereg_v019, qv019_fronts

ROOT = Path(__file__).resolve().parent.parent


def _verifier():
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location("verify_cap57", ROOT / "tools/verify_cap57.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_version_and_topics():
    verifier = _verifier()
    assert __version__ >= "0.19.0"
    assert tuple(qprereg_v019.topics()) == tuple(f"T{index:02d}" for index in range(1, 27))
    assert all("direction" in qprereg_v019.prediction(topic) for topic in verifier.EXPECTED_PAYLOADS)
    assert qprereg_v019.prediction("T24")["n_total"] == 10000000
    assert len(qv019_fronts.FRONT_FUNCS) == 20


def test_book_parity():
    assert _verifier().check() == []


def test_master_indexes_cover_51_to_59():
    for name in ("INDICE_MAESTRO_ES.md", "INDICE_MAESTRO_EN.md"):
        text = (ROOT / "book" / name).read_text(encoding="utf-8")
        for number in range(51, 60):
            assert f"### Capítulo {number}." in text or f"### Chapter {number}." in text


def test_artifact_manifest_scope():
    verifier = _verifier()
    manifest = (ROOT / "examples/data/v019.manifest").read_text(encoding="utf-8")
    for relpath in verifier.EXPECTED_FILES:
        assert relpath in manifest
