"""tools/audit_benchmark_schema.py - schema and integrity checks for experiment audits.

The audit file is the durable, machine-readable record of a qang benchmark or
falsification experiment.  This tool keeps the record honest without adding a
dependency: it validates the JSON schema, rejects NaN/Infinity, checks SHA-256
digests and relative artifact paths, recomputes the canonical preregistration
hash with :func:`qang.qfalsify.register`, and can emit a template whose
invariants match the property tests in ``tests/test_properties_qg.py``.

Examples
--------
    python tools/audit_benchmark_schema.py --emit-template audit.json
    python tools/audit_benchmark_schema.py --validate audit.json --check-hashes
    python tools/audit_benchmark_schema.py --check-book

Only the standard library is required; ``qang.qfalsify`` is used when the
package is importable and a byte-identical fallback is used otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0"
MASTER_SEED = 20261202
HASH_RE = re.compile(r"^[0-9a-f]{64}$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{2,63}$")
PATH_RE = re.compile(r"^[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$")
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")

STATUSES = ("pass", "fail", "skip", "error")
SEVERITIES = ("critical", "major", "minor", "info")
INVARIANT_STATUSES = ("planned", "active", "retired")
BOOK_STATUSES = ("ok", "partial", "missing")
TOLERANCE_KINDS = ("exact", "stochastic", "optional")
BOOK_LANGS = ("es", "en", "fr", "it", "pt")


def _canonical_fallback(prediction: Dict[str, Any]) -> str:
    return json.dumps(prediction, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


try:  # reuse the library primitive whenever the package is available
    from qang.qfalsify import canonical as _canonical  # type: ignore
except Exception:  # pragma: no cover - exercised in isolated tool checkouts
    _canonical = _canonical_fallback


def canonical(prediction: Dict[str, Any]) -> str:
    """Canonical JSON, identical to ``qang.qfalsify.canonical``."""
    return _canonical(prediction)


def register(prediction: Dict[str, Any]) -> str:
    """SHA-256 of the canonical preregistration payload."""
    return hashlib.sha256(canonical(prediction).encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _version(module: str, fallback: str = "unknown") -> str:
    try:
        imported = __import__(module)
        return str(getattr(imported, "__version__", fallback))
    except Exception:
        return fallback


INVARIANT_GROUPS = (
    "QG-CORE",
    "QG-MIX",
    "QG-SECT",
    "QG-FISH",
    "QG-GEOM",
    "QG-THERMO",
    "QG-HASH",
    "QG-API",
    "QG-BOOK",
    "QG-REPRO",
)


def _invariant(group: str, name: str, statement: str, tolerance_kind: str, tolerance: float = 0.0) -> Dict[str, Any]:
    return {
        "id": name,
        "group": group,
        "statement": statement,
        "status": "planned",
        "severity": "critical" if tolerance_kind == "exact" else "major",
        "tolerance": tolerance,
        "tolerance_kind": tolerance_kind,
    }


INVARIANTS: Tuple[Dict[str, Any], ...] = (
    _invariant("QG-CORE", "qg-z-domain", "qg_Z is exactly closed on [-1, 1] and rejects outside values.", "exact"),
    _invariant("QG-CORE", "qg-s-entropy", "qg_S equals the binary Shannon entropy H((1+qg_Z)/2).", "exact", 1e-12),
    _invariant("QG-CORE", "qg-s-symmetry", "qg_S(qg_Z) is invariant under qg_Z -> -qg_Z.", "exact", 1e-12),
    _invariant("QG-CORE", "qga-p0-roundtrip", "p0 and qga round-trip on [0, 1] and [0, 500] qga.", "stochastic", 1e-10),
    _invariant("QG-CORE", "qga-milliqang-roundtrip", "qga and milli-qang round-trip on the polar branch.", "stochastic", 1e-9),
    _invariant("QG-CORE", "qga-azimuth-period", "azimuth_qga reproduces atan2 modulo one turn.", "stochastic", 1e-9),
    _invariant("QG-MIX", "density-valid-pure", "A normalized pure statevector yields a valid rank-one density matrix.", "exact", 1e-12),
    _invariant("QG-MIX", "qg-z-density-pure", "qg_z_density matches the pure-state Z expectation.", "exact", 1e-12),
    _invariant("QG-MIX", "purity-bounds", "Qubit purity lies in [1/2, 1].", "stochastic", 1e-12),
    _invariant("QG-MIX", "von-neumann-pure", "The von Neumann entropy of a pure qubit state is zero.", "exact", 1e-12),
    _invariant("QG-MIX", "povm-standard-z", "The standard Z POVM reproduces the qg_S identity.", "exact", 1e-12),
    _invariant("QG-MIX", "povm-trine-valid", "The trine POVM is valid and its normalized entropy is bounded.", "stochastic", 1e-12),
    _invariant("QG-SECT", "hamming-weights", "Hamming weights match the binary digit sums.", "exact"),
    _invariant("QG-SECT", "filter-normalizes", "A non-empty filtered sector is normalized and supported on its weight.", "stochastic", 1e-12),
    _invariant("QG-SECT", "reweight-delta", "A delta sector distribution reproduces the hard filter.", "stochastic", 1e-12),
    _invariant("QG-SECT", "reweight-conserves", "Known sector probabilities are reproduced by reweighting.", "stochastic", 1e-12),
    _invariant("QG-FISH", "fisher-theta-one", "The per-shot Fisher information in theta is one away from the poles.", "exact", 1e-9),
    _invariant("QG-FISH", "fisher-qg", "Fisher information in qg_Z is 1/(1-qg_Z^2).", "exact", 1e-12),
    _invariant("QG-FISH", "cramer-rao", "The Cramer-Rao variance is (1-qg_Z^2)/N.", "exact", 1e-12),
    _invariant("QG-FISH", "shift-gradient", "The parameter-shift rule is exact for a+b cos + c sin.", "stochastic", 1e-12),
    _invariant("QG-GEOM", "duality-bound", "P^2 + V^2 equals the squared Bloch radius.", "exact", 1e-12),
    _invariant("QG-GEOM", "entropic-bound", "Maassen-Uffink holds for sampled Bloch vectors.", "stochastic", 1e-12),
    _invariant("QG-GEOM", "metric-qga", "The Fubini-Study metric has the documented qga prefactor.", "exact", 1e-15),
    _invariant("QG-THERMO", "work-variance", "Sudden-quench work variance is delta_omega^2(1-qg_Z^2)/4.", "exact", 1e-12),
    _invariant("QG-THERMO", "heat-entropy", "Thermal heat moments and entropy production obey the reset model.", "exact", 1e-12),
    _invariant("QG-THERMO", "ergotropy", "Ergotropy fraction equals (r-qg_Z)/(2r).", "exact", 1e-12),
    _invariant("QG-THERMO", "thermo-length", "Thermodynamic length integrates the Bures metric in qga.", "stochastic", 1e-9),
    _invariant("QG-THERMO", "stability-radius", "The stability radius is sqrt(epsilon/lambda_max).", "exact", 1e-12),
    _invariant("QG-HASH", "canonical-order", "Canonical JSON sorts keys and omits whitespace.", "exact"),
    _invariant("QG-HASH", "sha256-known", "The SHA-256 digest matches an independent computation.", "exact"),
    _invariant("QG-API", "exports", "Every name in qang.__all__ resolves and is unique.", "exact"),
    _invariant("QG-API", "measures-statuses", "The measure catalogue uses the documented status vocabulary.", "exact"),
    _invariant("QG-API", "schema-template", "The emitted audit template validates against this schema.", "exact"),
    _invariant("QG-BOOK", "book-status", "Book editions report chapter, stub and bibliography status.", "stochastic", 1e-12),
    _invariant("QG-BOOK", "translation-invariants", "Translated chapters preserve Python tokens and section numbers.", "stochastic", 1e-12),
    _invariant("QG-REPRO", "master-seed", "Property tests use the registered master seed.", "exact"),
    _invariant("QG-REPRO", "template-hash", "The template preregistration hash is reproducible.", "exact"),
)


def invariant_ids() -> Tuple[str, ...]:
    return tuple(item["id"] for item in INVARIANTS)


def _is_finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_is_finite(k) and _is_finite(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_is_finite(item) for item in value)
    return True


def _error(errors: List[str], path: str, message: str) -> None:
    errors.append(f"{path}: {message}")


def _require(mapping: Dict[str, Any], key: str, path: str, errors: List[str]) -> Any:
    if key not in mapping:
        _error(errors, path, f"missing required field {key!r}")
        return None
    return mapping[key]


def _check_timestamp(value: Any, path: str, errors: List[str]) -> None:
    if not isinstance(value, str) or not TIMESTAMP_RE.match(value):
        _error(errors, path, "must be an ISO-8601 UTC timestamp ending in Z")
        return
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        _error(errors, path, "is not a parseable timestamp")


def _check_hash(value: Any, path: str, errors: List[str]) -> None:
    if not isinstance(value, str) or not HASH_RE.match(value):
        _error(errors, path, "must be a lowercase 64-character SHA-256 hex digest")


def _check_relative_path(value: Any, path: str, errors: List[str]) -> None:
    if not isinstance(value, str) or not value:
        _error(errors, path, "must be a non-empty relative path")
        return
    if value.startswith(("/", "\\")) or ".." in Path(value).parts or not PATH_RE.match(value):
        _error(errors, path, "must be a normalized relative path without '..'")


def summary_for(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_status = Counter(result.get("status") for result in results)
    by_severity = Counter(result.get("severity") for result in results)
    return {
        "total": len(results),
        "passed": by_status.get("pass", 0),
        "failed": by_status.get("fail", 0),
        "skipped": by_status.get("skip", 0),
        "errors": by_status.get("error", 0),
        "by_status": {status: by_status.get(status, 0) for status in STATUSES},
        "by_severity": {severity: by_severity.get(severity, 0) for severity in SEVERITIES},
        "all_passed": bool(results) and all(result.get("status") == "pass" for result in results),
    }


STUB_MARKERS = (
    "en preparaci",
    "em prepara",
    "in preparazione",
    "en préparation",
    "traduire",
    "traducir",
    "traducción",
    "tradução",
    "traduzione",
    "in preparation",
    "to be translated",
)


def is_stub(path: Path) -> bool:
    """A translation stub is a short file carrying an explicit 'in preparation' marker."""
    try:
        if path.stat().st_size >= 3000:
            return False
        text = path.read_text(encoding="utf-8", errors="ignore").casefold()
    except OSError:
        return False
    return any(marker in text for marker in STUB_MARKERS)


def book_status(root: Path = ROOT) -> Dict[str, Dict[str, Any]]:
    """Structural status of every book edition: chapters, stubs, bibliography."""
    result: Dict[str, Dict[str, Any]] = {}
    chapter_re = re.compile(r"^(?:cap|qjax)\d+\.qmd$")
    now = utc_now()
    for lang in BOOK_LANGS:
        directory = root / "book" / lang
        if not directory.is_dir():
            result[lang] = {
                "status": "missing",
                "chapters": 0,
                "stubs": 0,
                "bibliography": False,
                "checked_utc": now,
                "details": "edition directory not found",
            }
            continue
        chapters = [path for path in directory.iterdir() if path.is_file() and chapter_re.match(path.name)]
        stubs = sum(1 for path in chapters if is_stub(path))
        bibliography = (directory / "bibliografia.qmd").exists() or (directory / "references.bib").exists()
        if not chapters:
            status = "missing"
        elif stubs or not bibliography:
            status = "partial"
        else:
            status = "ok"
        details = f"{len(chapters)} chapters, {stubs} stubs"
        if not bibliography:
            details += ", bibliography missing"
        result[lang] = {
            "status": status,
            "chapters": len(chapters),
            "stubs": stubs,
            "bibliography": bibliography,
            "checked_utc": now,
            "details": details,
        }
    return result


def template() -> Dict[str, Any]:
    prediction = {
        "experiment_id": "qang-property-audit",
        "claim": "deterministic property suite covers the registered qang invariants",
        "master_seed": MASTER_SEED,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": utc_now(),
        "experiment": {
            "id": "qang-property-audit",
            "title": "qang deterministic property audit",
            "owner": "qang maintainers",
            "description": "Template for a preregistered qang property or benchmark audit.",
            "created_utc": utc_now(),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "qang_version": _version("qang"),
            "numpy_version": _version("numpy"),
            "optional_dependencies": {},
        },
        "preregistration": {
            "registered_utc": utc_now(),
            "prediction": prediction,
            "canonical_sha256": register(prediction),
            "code_paths": [],
            "code_sha256": {},
        },
        "invariants": [dict(item) for item in INVARIANTS],
        "results": [],
        "artifacts": [],
        "book": book_status(),
        "summary": summary_for([]),
    }


def _result(invariant_id: str, passed: bool, observed: Any, expected: Any, notes: str) -> Dict[str, Any]:
    invariant = next(item for item in INVARIANTS if item["id"] == invariant_id)
    return {
        "invariant_id": invariant_id,
        "status": "pass" if passed else "fail",
        "severity": invariant["severity"],
        "passed": passed,
        "observed": observed,
        "expected": expected,
        "notes": notes,
    }


def book_audit(root: Path = ROOT) -> Dict[str, Any]:
    """A schema-valid audit record carrying the current book and translation status."""
    payload = template()
    payload["experiment"].update(
        {
            "id": "qang-book-audit",
            "title": "qang book and translation audit",
            "description": "Audit record for multilingual book structure and translation invariants.",
        }
    )
    prediction = {
        "experiment_id": "qang-book-audit",
        "claim": "book editions report status and translated chapters preserve Python tokens and section numbers",
        "master_seed": MASTER_SEED,
    }
    payload["preregistration"]["prediction"] = prediction
    payload["preregistration"]["canonical_sha256"] = register(prediction)
    status = book_status(root)
    payload["book"] = status
    manifest_path = root / "book" / "translation_manifest.json"
    manifest: Dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = load(manifest_path)
    languages = manifest.get("languages", {}) if isinstance(manifest, dict) else {}
    translations_ok = bool(languages) and all(
        entry.get("mismatch") == 0 and entry.get("missing_source") == 0 for entry in languages.values()
    )
    book_ok = all(entry["status"] != "missing" for entry in status.values())
    results = [
        _result(
            "book-status",
            book_ok,
            {lang: entry["status"] for lang, entry in status.items()},
            {lang: "ok|partial" for lang in BOOK_LANGS},
            "ES/EN are complete; FR/IT/PT record their remaining translation stubs.",
        ),
        _result(
            "translation-invariants",
            translations_ok,
            {lang: {key: entry[key] for key in ("translated", "stub", "mismatch", "missing_source")} for lang, entry in languages.items()},
            {"mismatch": 0, "missing_source": 0},
            "Localized appendix and bibliography names are mapped to the canonical edition.",
        ),
    ]
    payload["results"] = results
    payload["summary"] = summary_for(results)
    payload["artifacts"] = []
    if manifest_path.is_file():
        payload["artifacts"].append(
            {
                "name": "translation-manifest",
                "path": "book/translation_manifest.json",
                "sha256": file_sha256(manifest_path),
            }
        )
    return payload


def validate(payload: Any, *, check_files: bool = False, root: Path = ROOT) -> List[str]:
    """Return a list of schema errors; an empty list means the payload is valid."""
    errors: List[str] = []
    if not isinstance(payload, dict):
        return ["root: payload must be a JSON object"]
    if not _is_finite(payload):
        errors.append("root: payload contains NaN or Infinity")

    if payload.get("schema_version") != SCHEMA_VERSION:
        _error(errors, "schema_version", f"must equal {SCHEMA_VERSION!r}")
    _check_timestamp(payload.get("generated_utc"), "generated_utc", errors)

    experiment = _require(payload, "experiment", "root", errors)
    if isinstance(experiment, dict):
        for key in ("id", "title", "owner", "description"):
            value = _require(experiment, key, "experiment", errors)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                _error(errors, f"experiment.{key}", "must be a non-empty string")
        if isinstance(experiment.get("id"), str) and not ID_RE.match(experiment["id"]):
            _error(errors, "experiment.id", "must be a kebab-case identifier")
        _check_timestamp(experiment.get("created_utc"), "experiment.created_utc", errors)
    else:
        _error(errors, "experiment", "must be an object")

    environment = _require(payload, "environment", "root", errors)
    if isinstance(environment, dict):
        for key in ("python", "platform", "qang_version", "numpy_version"):
            value = _require(environment, key, "environment", errors)
            if value is not None and not isinstance(value, str):
                _error(errors, f"environment.{key}", "must be a string")
        extras = _require(environment, "optional_dependencies", "environment", errors)
        if extras is not None and not isinstance(extras, dict):
            _error(errors, "environment.optional_dependencies", "must be an object")
    else:
        _error(errors, "environment", "must be an object")

    prereg = _require(payload, "preregistration", "root", errors)
    if isinstance(prereg, dict):
        _check_timestamp(prereg.get("registered_utc"), "preregistration.registered_utc", errors)
        prediction = _require(prereg, "prediction", "preregistration", errors)
        if prediction is not None and not isinstance(prediction, dict):
            _error(errors, "preregistration.prediction", "must be an object")
        digest = _require(prereg, "canonical_sha256", "preregistration", errors)
        _check_hash(digest, "preregistration.canonical_sha256", errors)
        if isinstance(prediction, dict) and isinstance(digest, str) and HASH_RE.match(digest):
            if register(prediction) != digest:
                _error(errors, "preregistration.canonical_sha256", "does not match the canonical prediction")
        code_paths = _require(prereg, "code_paths", "preregistration", errors)
        code_hashes = _require(prereg, "code_sha256", "preregistration", errors)
        if code_paths is not None:
            if not isinstance(code_paths, list) or not all(isinstance(item, str) for item in code_paths):
                _error(errors, "preregistration.code_paths", "must be a list of relative paths")
            else:
                for index, item in enumerate(code_paths):
                    _check_relative_path(item, f"preregistration.code_paths[{index}]", errors)
        if code_hashes is not None:
            if not isinstance(code_hashes, dict):
                _error(errors, "preregistration.code_sha256", "must be an object")
            else:
                for key, value in code_hashes.items():
                    _check_relative_path(key, f"preregistration.code_sha256.{key}", errors)
                    _check_hash(value, f"preregistration.code_sha256.{key}", errors)
    else:
        _error(errors, "preregistration", "must be an object")

    invariants = _require(payload, "invariants", "root", errors)
    defined_ids: set[str] = set()
    if not isinstance(invariants, list) or not invariants:
        _error(errors, "invariants", "must be a non-empty list")
    else:
        for index, item in enumerate(invariants):
            path = f"invariants[{index}]"
            if not isinstance(item, dict):
                _error(errors, path, "must be an object")
                continue
            identifier = _require(item, "id", path, errors)
            if isinstance(identifier, str):
                if not ID_RE.match(identifier):
                    _error(errors, f"{path}.id", "must be a kebab-case identifier")
                elif identifier in defined_ids:
                    _error(errors, f"{path}.id", "duplicate invariant id")
                else:
                    defined_ids.add(identifier)
            group = _require(item, "group", path, errors)
            if group not in INVARIANT_GROUPS:
                _error(errors, f"{path}.group", f"must be one of {INVARIANT_GROUPS}")
            statement = _require(item, "statement", path, errors)
            if statement is not None and (not isinstance(statement, str) or not statement.strip()):
                _error(errors, f"{path}.statement", "must be a non-empty string")
            if item.get("status") not in INVARIANT_STATUSES:
                _error(errors, f"{path}.status", f"must be one of {INVARIANT_STATUSES}")
            if item.get("severity") not in SEVERITIES:
                _error(errors, f"{path}.severity", f"must be one of {SEVERITIES}")
            if item.get("tolerance_kind") not in TOLERANCE_KINDS:
                _error(errors, f"{path}.tolerance_kind", f"must be one of {TOLERANCE_KINDS}")
            tolerance = item.get("tolerance")
            if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or not math.isfinite(tolerance):
                _error(errors, f"{path}.tolerance", "must be a finite number")
            elif tolerance < 0:
                _error(errors, f"{path}.tolerance", "must be non-negative")

    results = _require(payload, "results", "root", errors)
    seen_results: set[str] = set()
    if not isinstance(results, list):
        _error(errors, "results", "must be a list")
        results = []
    else:
        for index, item in enumerate(results):
            path = f"results[{index}]"
            if not isinstance(item, dict):
                _error(errors, path, "must be an object")
                continue
            identifier = _require(item, "invariant_id", path, errors)
            if identifier not in defined_ids:
                _error(errors, f"{path}.invariant_id", "must name a declared invariant")
            elif identifier in seen_results:
                _error(errors, f"{path}.invariant_id", "duplicate result for this invariant")
            else:
                seen_results.add(identifier)
            status = item.get("status")
            if status not in STATUSES:
                _error(errors, f"{path}.status", f"must be one of {STATUSES}")
            severity = item.get("severity")
            if severity not in SEVERITIES:
                _error(errors, f"{path}.severity", f"must be one of {SEVERITIES}")
            passed = item.get("passed")
            if not isinstance(passed, bool):
                _error(errors, f"{path}.passed", "must be a boolean")
            elif status == "pass" and not passed:
                _error(errors, f"{path}.passed", "must be true when status is 'pass'")
            elif status in ("fail", "error") and passed:
                _error(errors, f"{path}.passed", "must be false when status is 'fail' or 'error'")
            if "tolerance" in item:
                tolerance = item["tolerance"]
                if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
                    _error(errors, f"{path}.tolerance", "must be a finite non-negative number")
            for key in ("observed", "expected", "notes"):
                if key in item and isinstance(item[key], (dict, list, tuple)) and not _is_finite(item[key]):
                    _error(errors, f"{path}.{key}", "contains NaN or Infinity")

    artifacts = _require(payload, "artifacts", "root", errors)
    seen_artifacts: set[str] = set()
    if not isinstance(artifacts, list):
        _error(errors, "artifacts", "must be a list")
    else:
        for index, item in enumerate(artifacts):
            path = f"artifacts[{index}]"
            if not isinstance(item, dict):
                _error(errors, path, "must be an object")
                continue
            name = _require(item, "name", path, errors)
            if name is not None:
                if not isinstance(name, str) or not name.strip():
                    _error(errors, f"{path}.name", "must be a non-empty string")
                elif name in seen_artifacts:
                    _error(errors, f"{path}.name", "duplicate artifact name")
                else:
                    seen_artifacts.add(name)
            relative = _require(item, "path", path, errors)
            _check_relative_path(relative, f"{path}.path", errors)
            _check_hash(item.get("sha256"), f"{path}.sha256", errors)
            if check_files and isinstance(relative, str) and PATH_RE.match(relative):
                target = (root / relative).resolve()
                try:
                    target.relative_to(root.resolve())
                except ValueError:
                    _error(errors, f"{path}.path", "escapes the repository root")
                else:
                    if not target.is_file():
                        _error(errors, f"{path}.path", "file does not exist")
                    elif isinstance(item.get("sha256"), str) and file_sha256(target) != item["sha256"]:
                        _error(errors, f"{path}.sha256", "does not match the artifact file")

    book = _require(payload, "book", "root", errors)
    if isinstance(book, dict):
        for lang in BOOK_LANGS:
            entry = _require(book, lang, "book", errors)
            if not isinstance(entry, dict):
                if entry is not None:
                    _error(errors, f"book.{lang}", "must be an object")
                continue
            if entry.get("status") not in BOOK_STATUSES:
                _error(errors, f"book.{lang}.status", f"must be one of {BOOK_STATUSES}")
            chapters = entry.get("chapters")
            stubs = entry.get("stubs")
            if not isinstance(chapters, int) or isinstance(chapters, bool) or chapters < 0:
                _error(errors, f"book.{lang}.chapters", "must be a non-negative integer")
            if not isinstance(stubs, int) or isinstance(stubs, bool) or stubs < 0:
                _error(errors, f"book.{lang}.stubs", "must be a non-negative integer")
            elif isinstance(chapters, int) and stubs > chapters:
                _error(errors, f"book.{lang}.stubs", "cannot exceed chapters")
            if not isinstance(entry.get("bibliography"), bool):
                _error(errors, f"book.{lang}.bibliography", "must be a boolean")
            _check_timestamp(entry.get("checked_utc"), f"book.{lang}.checked_utc", errors)
            details = entry.get("details")
            if not isinstance(details, str) or not details.strip():
                _error(errors, f"book.{lang}.details", "must be a non-empty string")
    else:
        _error(errors, "book", "must be an object")

    summary = _require(payload, "summary", "root", errors)
    if summary is None:
        pass
    elif not isinstance(summary, dict):
        _error(errors, "summary", "must be an object")
    else:
        expected = summary_for(results if isinstance(results, list) else [])
        for key in ("total", "passed", "failed", "skipped", "errors", "all_passed"):
            if summary.get(key) != expected[key]:
                _error(errors, f"summary.{key}", f"must equal {expected[key]!r}")
        if summary.get("by_status") != expected["by_status"]:
            _error(errors, "summary.by_status", "does not match the result counts")
        if summary.get("by_severity") != expected["by_severity"]:
            _error(errors, "summary.by_severity", "does not match the severity counts")

    if check_files:
        if isinstance(prereg, dict) and isinstance(prereg.get("code_sha256"), dict):
            for relative, digest in prereg["code_sha256"].items():
                if not isinstance(relative, str) or not PATH_RE.match(relative):
                    continue
                target = (root / relative).resolve()
                try:
                    target.relative_to(root.resolve())
                except ValueError:
                    _error(errors, f"preregistration.code_sha256.{relative}", "escapes the repository root")
                else:
                    if not target.is_file():
                        _error(errors, f"preregistration.code_sha256.{relative}", "file does not exist")
                    elif file_sha256(target) != digest:
                        _error(errors, f"preregistration.code_sha256.{relative}", "digest does not match the file")

    return errors


def check_hashes(payload: Any, root: Path = ROOT) -> List[str]:
    """Validate the payload and verify every declared file digest."""
    return validate(payload, check_files=True, root=root)


def load(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False, allow_nan=False) + "\n"


def _print_errors(errors: Iterable[str]) -> None:
    for error in errors:
        print(f"ERROR {error}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emit-template", nargs="?", const="-", metavar="PATH", help="write a template audit JSON")
    parser.add_argument("--emit-book-audit", nargs="?", const="-", metavar="PATH", help="write an audit JSON with current book status")
    parser.add_argument("--validate", metavar="PATH", help="validate an audit JSON file")
    parser.add_argument("--check-hashes", action="store_true", help="verify artifact and code digests")
    parser.add_argument("--check-book", action="store_true", help="print the current book status")
    args = parser.parse_args(argv)

    if args.emit_template is not None:
        payload = template()
        text = dump(payload)
        if args.emit_template == "-":
            sys.stdout.write(text)
        else:
            target = Path(args.emit_template)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            print(f"wrote {target}")
        return 0

    if args.emit_book_audit is not None:
        payload = book_audit()
        text = dump(payload)
        if args.emit_book_audit == "-":
            sys.stdout.write(text)
        else:
            target = Path(args.emit_book_audit)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            print(f"wrote {target}")
        return 0

    if args.check_book:
        status = book_status()
        print(dump(status).rstrip())
        return 0 if all(entry["status"] != "missing" for entry in status.values()) else 1

    if args.validate:
        path = Path(args.validate)
        try:
            payload = load(path)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"ERROR could not read {path}: {exc}")
            return 1
        errors = check_hashes(payload) if args.check_hashes else validate(payload)
        if errors:
            _print_errors(errors)
            print(f"FAIL: {len(errors)} schema error(s)")
            return 1
        print("OK: audit JSON is valid" + (" and digests match" if args.check_hashes else ""))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
