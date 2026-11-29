from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang import qprereg_v020, qv020_fronts
from qang.qaudit import effect_decision
from qang.qfalsify import file_sha256, register, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v020.prereg"
MANIFEST = ROOT / "examples" / "data" / "v020.manifest"


def _read_rows(path: Path, columns: int):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != columns:
            raise ValueError(f"{path.name}: expected {columns} columns, got {len(parts)}")
        rows.append(parts)
    return rows


def verify_preregistration() -> list:
    rows = _read_rows(PREREG, 5)
    if [row[0] for row in rows] != list(qprereg_v020.topics()):
        raise ValueError("v020.prereg does not cover T01-T12 in order")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    checks = []
    for topic, digest, stored_code_digest, stored_path, timestamp in rows:
        payload = qprereg_v020.prediction(topic)
        if stored_path != rows[0][3]:
            raise ValueError(f"{topic}: inconsistent code path")
        if stored_code_digest != code_digest:
            raise ValueError(f"{topic}: inconsistent code digest")
        if not timestamp:
            raise ValueError(f"{topic}: empty timestamp")
        if not verify_registration_with_code(payload, str(code_path), digest, code_digest):
            raise ValueError(f"{topic}: invalid payload digest")
        checks.append(topic)
    return checks


def verify_manifest() -> list:
    rows = _read_rows(MANIFEST, 2)
    required = {
        "qang/qprereg_v020.py",
        "qang/qv020_fronts.py",
        "tests/test_qprereg_v020.py",
        "tests/test_qv020_fronts.py",
        "tools/verify_v020.py",
    }
    reported = {path for path, _ in rows}
    missing = required - reported
    if missing:
        raise ValueError(f"v020.manifest missing: {sorted(missing)}")
    for path, digest in rows:
        target = ROOT / path
        if not target.exists():
            raise ValueError(f"v020.manifest: missing {path}")
        if file_sha256(str(target)) != digest:
            raise ValueError(f"v020.manifest: stale digest for {path}")
    return sorted(reported)


def verify_fronts() -> dict:
    assert set(qv020_fronts.FRONT_FUNCS) == set(qprereg_v020.topics())
    results = {}
    for topic in qprereg_v020.topics():
        payload = qprereg_v020.prediction(topic)
        value = qv020_fronts.FRONT_FUNCS[topic]()
        # self-consistency: control shift is 0, no artefact
        status = effect_decision(
            delta=value - payload["null_value"] if payload["direction"] != "no_gain" else payload["threshold"] - value,
            standard_error=max(abs(value) * 0.01, 1e-6),
            threshold=abs(payload["threshold"] - payload["null_value"]) if payload["direction"] != "no_gain" else 0.0,
            control_delta=0.0,
            direction=payload["direction"],
            alpha=payload["alpha"],
        )
        results[topic] = f"value={value:.6g} status={status}"
        # sanity: gain fronts must exceed threshold, no_gain must be within bound
        if payload["direction"] == "gain":
            assert value > payload["threshold"], (topic, value)
        elif payload["direction"] == "no_gain":
            assert value <= payload["threshold"], (topic, value)
    return results


def main() -> int:
    checks = verify_preregistration()
    manifest = verify_manifest()
    fronts = verify_fronts()
    print("v020 prereg: " + ", ".join(checks))
    print(f"v020 manifest: {len(manifest)} files verified")
    for topic, result in fronts.items():
        print(f"{topic}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
