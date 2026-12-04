from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qang import qprereg_v024
from qang.qfalsify import file_sha256, holm, power, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v024.prereg"
MANIFEST = ROOT / "examples" / "data" / "v024.manifest"
REQUIRED = {
    "qang/qprereg_v024.py",
    "tests/test_qprereg_v024.py",
    "tests/test_cap77_finite_shots.py",
    "tests/test_cap78_prereg_hook.py",
    "tools/verify_v024.py",
    "tools/verify_cap77.py",
    "tools/verify_cap78.py",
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
    if [row[0] for row in rows] != list(qprereg_v024.topics()):
        raise ValueError("v024.prereg topics mismatch")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    for topic, digest, stored_cd, stored_path, ts in rows:
        payload = qprereg_v024.prediction(topic)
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
        if file_sha256(str(ROOT / path)) != digest:
            raise ValueError(path)
    return sorted(reported)


def verify_holm_rule():
    family = qprereg_v024.prediction("C01")["multiple_testing"]
    rejected = holm([0.01, 0.06], alpha=family["alpha"])
    if not rejected[0] or rejected[1]:
        raise ValueError("Holm step-down should reject the smallest p only")
    return rejected


def main():
    checks = verify_preregistration()
    manifest = verify_manifest()
    rejected = verify_holm_rule()
    print("v024 prereg: " + ", ".join(checks))
    print(f"v024 manifest: {len(manifest)} files verified")
    print("v024 holm: rejected=" + str(rejected))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
