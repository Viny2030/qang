from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v028, qv028_fronts
from qang.qfalsify import file_sha256_text, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v028.prereg"
MANIFEST = ROOT / "examples" / "data" / "v028.manifest"
REQUIRED = {
    "qang/qprereg_v028.py",
    "qang/qv028_fronts.py",
    "tools/verify_v028.py",
    "tests/test_qprereg_v028.py",
    "tests/test_qv028_fronts.py",
    "tests/test_verify_v028.py",
    "examples/data/v028.prereg",
}


def _read_rows(path, columns):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != columns:
            raise ValueError(f"{path.name}: expected {columns} cols")
        rows.append(parts)
    return rows


def verify_preregistration():
    rows = _read_rows(PREREG, 5)
    if [row[0] for row in rows] != qprereg_v028.topics():
        raise ValueError("v028.prereg topics mismatch")
    for topic, digest, code_digest, code_path, ts in rows:
        if code_path != "qang/qv028_fronts.py" or not ts:
            raise ValueError(topic)
        if not verify_registration_with_code(
            qprereg_v028.prediction(topic), str(ROOT / code_path), digest, code_digest
        ):
            raise ValueError(topic)
    return [row[0] for row in rows]


def verify_manifest():
    rows = _read_rows(MANIFEST, 2)
    reported = {path for path, _ in rows}
    if REQUIRED - reported:
        raise ValueError(REQUIRED - reported)
    for path, digest in rows:
        if file_sha256_text(str(ROOT / path)) != digest:
            raise ValueError(path)
    return sorted(reported)


def verify_fronts():
    for topic in qprereg_v028.topics():
        value = qv028_fronts.FRONT_FUNCS[topic]()["value"]
        if not value > qprereg_v028.prediction(topic)["threshold"]:
            raise ValueError(f"{topic}: value={value}")
    return True


def main():
    topics = verify_preregistration()
    paths = verify_manifest()
    verify_fronts()
    print(f"verify_v028: OK; topics={topics}; files={len(paths)}")


if __name__ == "__main__":
    main()
