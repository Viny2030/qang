"""Executable boundary checks: PQC is not a `qg` observable."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from qang import Qang, qledger

ROOT = Path(__file__).resolve().parents[1]
QANG_DIR = ROOT / "qang"
TOOLS_DIR = ROOT / "tools"
BOOK_DIR = ROOT / "book"

PQC_LEDGER_ID = "pqc_out_of_scope"
PQC_CAP = 19

NAMED_NONAPPLICABLE_FAMILIES = (
    "lattice",
    "hash",
    "code",
    "ML-KEM",
    "ML-DSA",
    "SLH-DSA",
    "HQC",
)

NO_PQC_QANG_CONSTRUCTORS = (
    "from_pqc",
    "from_lattice",
    "from_code",
    "from_hash",
    "from_isogenia",
    "from_mlkem",
    "from_mldsa",
    "from_slhdsa",
    "from_hqc",
)

NO_PQC_MODULES = (
    "qang.crypto",
    "qang.pqc",
    "qang.qcrypto",
)

POSITIVE_OR_VERIFIED_STATUSES = {
    "exact",
    "measured gain",
    "tested on hardware",
    "mixed",
    "no gain",
    "unverified",
    "not adopted",
}


@pytest.mark.parametrize("module_name", NO_PQC_MODULES)
def test_no_pqc_crypto_module_is_shipped(module_name: str) -> None:
    assert importlib.util.find_spec(module_name) is None


@pytest.mark.parametrize("constructor_name", NO_PQC_QANG_CONSTRUCTORS)
def test_qang_has_no_pqc_constructors(constructor_name: str) -> None:
    assert not hasattr(Qang, constructor_name)


@pytest.mark.parametrize("family_name", NAMED_NONAPPLICABLE_FAMILIES)
def test_qdemarc_names_nonapplicable_classical_families(family_name: str) -> None:
    source = (QANG_DIR / "qdemarc.py").read_text(encoding="utf-8")
    assert family_name in source


def test_qdemarc_does_not_infer_isogenia_support_or_insecurity() -> None:
    source = (QANG_DIR / "qdemarc.py").read_text(encoding="utf-8").lower()
    assert "isogen" not in source


def test_pqc_out_of_scope_is_against_in_qledger() -> None:
    rows = qledger.load_ledger(str(BOOK_DIR), first=PQC_CAP, last=PQC_CAP)
    matches = [row for row in rows if row["id"] == PQC_LEDGER_ID]

    assert len(matches) == 1
    row = matches[0]
    assert qledger.primary_status(row["status"]) == "against"
    assert "PQC" in row["formula"] or "PQC" in row["family"] or "PQC" in row["id"].upper()
    assert qledger.unresolved([row], str(QANG_DIR), str(TOOLS_DIR)) == []


def test_pqc_out_of_scope_is_not_positive_or_verified_status() -> None:
    rows = qledger.load_ledger(str(BOOK_DIR), first=PQC_CAP, last=PQC_CAP)
    row = next(row for row in rows if row["id"] == PQC_LEDGER_ID)
    status = qledger.primary_status(row["status"])

    assert status == "against"
    assert status not in POSITIVE_OR_VERIFIED_STATUSES


def test_pqc_is_explicitly_against_in_qdemarc_source() -> None:
    source = (QANG_DIR / "qdemarc.py").read_text(encoding="utf-8")
    assert "AGAINST (direct)" in source
    assert "PQC is classical" in source
    assert "no qubit measurement basis" in source
    assert "no m-qg reading" in source
