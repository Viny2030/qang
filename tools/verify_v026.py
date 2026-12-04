from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v026, qv026_fronts
from qang.qfalsify import file_sha256, holm, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v026.prereg"
MANIFEST = ROOT / "examples" / "data" / "v026.manifest"
REQUIRED = {
    "qang/qprereg_v026.py",
    "qang/qv026_fronts.py",
    "tools/verify_v026.py",
    "tests/test_qprereg_v026.py",
    "tests/test_qv026_fronts.py",
    "tests/test_verify_v026.py",
    "examples/data/v026.prereg",
    "examples/data/v026.manifest",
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
    if [row[0] for row in rows] != list(qprereg_v026.topics()):
        raise ValueError("v026.prereg topics mismatch")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    for topic, digest, stored_cd, stored_path, ts in rows:
        payload = qprereg_v026.prediction(topic)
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
        if path == "examples/data/v026.manifest":
            continue
        if file_sha256(str(ROOT / path)) != digest:
            raise ValueError(path)
    return sorted(reported)


def verify_fronts():
    assert set(qv026_fronts.FRONT_FUNCS) == set(qprereg_v026.topics())
    out = {}
    for topic in qprereg_v026.topics():
        payload = qprereg_v026.prediction(topic)
        result = qv026_fronts.FRONT_FUNCS[topic]()
        if result["decision"] != "confirmada":
            raise ValueError(f"{topic}: decision={result['decision']} value={result['value']}")
        if result["value"] <= payload["threshold"]:
            raise ValueError(f"{topic}: value={result['value']}")
        if abs(result["delta"] - (result["value"] - payload["null"])) > 1e-12:
            raise ValueError(topic)
        if result["standard_error"] <= 0.0:
            raise ValueError(topic)
        if result["evidence"] != "exact/simulado":
            raise ValueError(topic)
        if not {"coordinate_qg", "cost_filter", "model"} <= set(result["ablation"]):
            raise ValueError(topic)
        out[topic] = f"value={result['value']:.6g} decision={result['decision']}"
    return out


def verify_holm_rule():
    family = qprereg_v026.prediction("R01")["multiple_testing"]
    rejected = holm([0.01], alpha=family["alpha"])
    if list(rejected) != [True]:
        raise ValueError("Holm single-hypothesis mismatch")
    return list(rejected)


def main():
    checks = verify_preregistration()
    manifest = verify_manifest()
    fronts = verify_fronts()
    rejected = verify_holm_rule()
    print("v026 prereg: " + ", ".join(checks))
    print(f"v026 manifest: {len(manifest)} files verified")
    print("v026 holm: rejected=" + str(rejected))
    for topic, result in fronts.items():
        print(f"{topic}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
