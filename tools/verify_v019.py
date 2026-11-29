from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qang import qdemarc_rel, qestim_nonlinear, qneutrino_uhe, qprereg_v018, qprereg_v019, qtwostream, qv019_fronts
from qang.qaudit import effect_decision
from qang.qfalsify import file_sha256, verify_registration_with_code

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "examples" / "data" / "v019.prereg"
MANIFEST = ROOT / "examples" / "data" / "v019.manifest"
V018_CODE = ROOT / "qang" / "qprereg_v018.py"
V018_DIGEST = "599700e9abc781a6dfbe6c534b550e0aa55c92331e38d679e67867ab49b7cee7"


def _read_rows(path: Path, columns: int):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) != columns:
            raise ValueError(f"{path.name}: esperadas {columns} columnas, encontradas {len(parts)}")
        rows.append(parts)
    return rows


def verify_preregistration() -> list:
    rows = _read_rows(PREREG, 5)
    if [row[0] for row in rows] != list(qprereg_v019.topics()):
        raise ValueError("v019.prereg no cubre T01,T02,T08,T12,T20,T26 en orden")
    code_path = ROOT / rows[0][3]
    code_digest = file_sha256(str(code_path))
    checks = []
    for topic, digest, stored_code_digest, stored_path, timestamp in rows:
        payload = qprereg_v019.prediction(topic)
        if stored_path != rows[0][3]:
            raise ValueError(f"{topic}: ruta de código inconsistente")
        if stored_code_digest != code_digest:
            raise ValueError(f"{topic}: hash de código inconsistente")
        if not timestamp:
            raise ValueError(f"{topic}: marca de tiempo vacía")
        if not verify_registration_with_code(payload, str(code_path), digest, code_digest):
            raise ValueError(f"{topic}: hash de payload inválido")
        checks.append(topic)
    return checks


def verify_manifest() -> list:
    rows = _read_rows(MANIFEST, 2)
    required = {
        "qang/qaudit.py",
        "qang/qbayes_noniid.py",
        "qang/qdemarc_rel.py",
        "qang/qestim_nonlinear.py",
        "qang/qneutrino_uhe.py",
        "qang/qprereg_v019.py",
        "qang/qtwostream.py",
        "qang/qv019_fronts.py",
        "tests/test_qprereg_v019.py",
        "tests/test_qresearch_v019.py",
        "tests/test_qv019_fronts.py",
        "tools/verify_v019.py",
    }
    reported = {path for path, _ in rows}
    missing = required - reported
    if missing:
        raise ValueError(f"v019.manifest falta: {sorted(missing)}")
    for path, digest in rows:
        target = ROOT / path
        if not target.exists():
            raise ValueError(f"v019.manifest: no existe {path}")
        if file_sha256(str(target)) != digest:
            raise ValueError(f"v019.manifest: hash desactualizado para {path}")
    return sorted(reported)


def verify_frozen_v018() -> str:
    digest = file_sha256(str(V018_CODE))
    if digest != V018_DIGEST:
        raise ValueError("el código congelado de v018 cambió")
    return digest


def verify_fronts() -> dict:
    assert qprereg_v018.prediction("T08")["expected_status"] == "exact"
    assert qestim_nonlinear.entropy_corrected(0.0, 100, 1.0) > 1.0
    assert effect_decision(0.1, 0.01, 0.05, 0.0) == "confirmada"
    assert qdemarc_rel.parameter_deficit() < 0.5
    assert qdemarc_rel.eta_upper() > 0.5
    assert qdemarc_rel.azimuth_blindness(0.0, 65536) == 0.0
    assert qtwostream.affine_gap(1.0, 0.0, 0.5, 0.8) < 1e-12
    assert qtwostream.entropy_reduction(1.0, 0.0, 0.5, 0.8) < 0.0
    separation = qneutrino_uhe.separation_m(qneutrino_uhe.GPC_METERS, 1.0e18, 7.5e-5)
    assert separation < 4.0e-8
    pending = set(qprereg_v019.topics()) - {"T01", "T02", "T08", "T12", "T20", "T26"}
    assert set(qv019_fronts.FRONT_FUNCS) == pending
    assert qprereg_v019.prediction("T24")["n_total"] == 10000000
    return {
        "T01": "hierarchical harness available",
        "T02": "entropy bias corrected",
        "T08": "control +50 qga and Holm active",
        "T12": "eta_upper=ln 2 > 0.5",
        "T20": "affine gap=0",
        "T26": f"separation={separation:.3e} m",
    }


def main() -> int:
    checks = verify_preregistration()
    manifest = verify_manifest()
    frozen = verify_frozen_v018()
    fronts = verify_fronts()
    print("v019 prereg: " + ", ".join(checks))
    print(f"v019 manifest: {len(manifest)} files verified")
    print(f"v018 frozen: {frozen}")
    for topic, result in fronts.items():
        print(f"{topic}: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
