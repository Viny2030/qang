from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v023, qv023_fronts
from qang.qfalsify import file_sha256, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v023.prereg"
MANIFEST = ROOT / "examples" / "data" / "v023.manifest"
REQUIRED = {
    "qang/qprereg_v023.py",
    "qang/qspectral.py",
    "qang/qv023_fronts.py",
    "tests/test_qprereg_v023.py",
    "tests/test_qspectral.py",
    "tests/test_qv023_fronts.py",
    "tools/verify_v023.py",
    "tools/verify_cap70.py",
    "tools/verify_cap71.py",
    "tools/verify_cap72.py",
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
    if [row[0] for row in rows] != list(qprereg_v023.topics()):
        raise ValueError("v023.prereg topics mismatch")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    for topic, digest, stored_cd, stored_path, ts in rows:
        payload = qprereg_v023.prediction(topic)
        if stored_path != rows[0][3] or stored_cd != code_digest or not ts:
            raise ValueError(topic)
        if not verify_registration_with_code(payload, str(code_path), digest, code_digest):
            raise ValueError(topic)
    return [row[0] for row in rows]


def verify_manifest():
    rows = _read_rows(MANIFEST, 2)
    reported = {path for path, _ in rows}
    if REQUIRED - reported:
        raise ValueError(REQUIRED - reported)
    for path, digest in rows:
        if file_sha256(str(ROOT / path)) != digest:
            raise ValueError(path)
    return sorted(reported)


def verify_fronts():
    assert set(qv023_fronts.FRONT_FUNCS) == set(qprereg_v023.topics())
    out = {}
    for topic in qprereg_v023.topics():
        payload = qprereg_v023.prediction(topic)
        result = qv023_fronts.FRONT_FUNCS[topic]()
        if result["decision"] != "confirmada":
            raise ValueError(f"{topic}: decision={result['decision']}")
        if result["value"] <= payload["threshold"]:
            raise ValueError(f"{topic}: value={result['value']}")
        if abs(result["delta"] - (result["value"] - payload["null"])) > 1e-12:
            raise ValueError(topic)
        if result["standard_error"] <= 0.0:
            raise ValueError(topic)
        if not {"coordinate_qg", "cost_filter", "model"} <= set(result["ablation"]):
            raise ValueError(topic)
        out[topic] = f"value={result['value']:.6g} decision={result['decision']}"
    return out


def main():
    checks = verify_preregistration()
    manifest = verify_manifest()
    fronts = verify_fronts()
    print("v023 prereg: " + ", ".join(checks))
    print(f"v023 manifest: {len(manifest)} files verified")
    for topic, result in fronts.items():
        print(f"{topic}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
