from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v027, qv027_fronts
from qang.qfalsify import file_sha256_text, holm, power, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v027.prereg"
MANIFEST = ROOT / "examples" / "data" / "v027.manifest"
REQUIRED = {
    "qang/qprereg_v027.py",
    "qang/qv027_fronts.py",
    "tools/verify_v027.py",
    "tests/test_qprereg_v027.py",
    "tests/test_qv027_fronts.py",
    "tests/test_verify_v027.py",
    "examples/data/v027.prereg",
    "examples/data/v027.manifest",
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
    if [row[0] for row in rows] != list(qprereg_v027.topics()):
        raise ValueError("v027.prereg topics mismatch")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256_text(str(code_path))
    for topic, digest, stored_cd, stored_path, ts in rows:
        payload = qprereg_v027.prediction(topic)
        if stored_path != rows[0][3] or stored_cd != code_digest or not ts:
            raise ValueError(topic)
        if not verify_registration_with_code(payload, str(code_path), digest, code_digest):
            raise ValueError(topic)
        ref = payload["power_reference"]
        if payload["n_total"] < ref["min_shots"]:
            raise ValueError(f"{topic}: n_total below power minimum")
        if power(ref["min_shots"], ref["p0"], ref["p1"], payload["alpha"]) < ref["target"]:
            raise ValueError(f"{topic}: power reference does not reach target")
    return [row[0] for row in rows]


def verify_manifest():
    rows = _read_rows(MANIFEST, 2)
    reported = {path for path, _ in rows}
    if REQUIRED - reported:
        raise ValueError(REQUIRED - reported)
    for path, digest in rows:
        if path == "examples/data/v027.manifest":
            continue
        if file_sha256_text(str(ROOT / path)) != digest:
            raise ValueError(path)
    return sorted(reported)


def verify_fronts():
    assert set(qv027_fronts.FRONT_FUNCS) == set(qprereg_v027.topics())
    for topic in qprereg_v027.topics():
        payload = qprereg_v027.prediction(topic)
        result = qv027_fronts.FRONT_FUNCS[topic]()
        if result["decision"] != "confirmada":
            raise ValueError(f"{topic}: decision={result['decision']} value={result['value']}")
        if result["value"] > payload["threshold"]:
            raise ValueError(f"{topic}: residual={result['value']} > threshold={payload['threshold']}")
        if abs(result["delta"] - result["value"]) > 1e-12:
            raise ValueError(f"{topic}: delta mismatch")
    return True


def main():
    topics = verify_preregistration()
    paths = verify_manifest()
    verify_fronts()
    print(f"verify_v027: OK; topics={topics}; files={len(paths)}")


if __name__ == "__main__":
    main()
