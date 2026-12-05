from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v025, qv025_fronts
from qang.qfalsify import file_sha256_text, holm, power, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v025.prereg"
MANIFEST = ROOT / "examples" / "data" / "v025.manifest"
REQUIRED = {
    "qang/qprereg_v025.py",
    "qang/qv025_fronts.py",
    "tools/verify_v025.py",
    "tests/test_qprereg_v025.py",
    "tests/test_qv025_fronts.py",
    "tests/test_verify_v025.py",
    "examples/data/v025.prereg",
    "examples/data/v025.manifest",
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
    if [row[0] for row in rows] != list(qprereg_v025.topics()):
        raise ValueError("v025.prereg topics mismatch")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256_text(str(code_path))
    for topic, digest, stored_cd, stored_path, ts in rows:
        payload = qprereg_v025.prediction(topic)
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
        if path == "examples/data/v025.manifest":
            continue
        if file_sha256_text(str(ROOT / path)) != digest:
            raise ValueError(path)
    return sorted(reported)


def verify_fronts():
    assert set(qv025_fronts.FRONT_FUNCS) == set(qprereg_v025.topics())
    out = {}
    for topic in qprereg_v025.topics():
        payload = qprereg_v025.prediction(topic)
        result = qv025_fronts.FRONT_FUNCS[topic]()
        if result["decision"] != "confirmada":
            raise ValueError(f"{topic}: decision={result['decision']} value={result['value']} control={result['control_value']}")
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


def verify_holm_rule():
    family = qprereg_v025.prediction("S01")["multiple_testing"]
    rejected = holm([0.01, 0.02, 0.20], alpha=family["alpha"])
    if list(rejected) != [True, True, False]:
        raise ValueError("Holm step-down mismatch")
    return list(rejected)


def main():
    checks = verify_preregistration()
    manifest = verify_manifest()
    fronts = verify_fronts()
    rejected = verify_holm_rule()
    print("v025 prereg: " + ", ".join(checks))
    print(f"v025 manifest: {len(manifest)} files verified")
    print("v025 holm: rejected=" + str(rejected))
    for topic, result in fronts.items():
        print(f"{topic}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
