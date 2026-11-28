---
id: 1
title: "Simulate optional-dependency-free environment before declaring a test suite green"
status: actioned
type: open-source
skill: [qang-quantum-research]
proposes_skill: []
target_file: []
siblings_checked: "none — no family registry; qang-quantum-research is the only qang-specific skill in this install"
area: "validation workflow for optional extras"
date: 2026-11-27
session_context: "A local suite with all extras installed passed, while CI jobs without JAX failed on three tests that imported JAX-backed modules without importorskip."
parked_until:
resolved: 2026-11-27
resolution: "JAX-only modules are already guarded with pytest.importorskip('jax') in the test suite; verified the optional-dependency boundary with a simulated no-JAX run, so no further test change was needed."
reference:
commands_verified: "run: python -m pytest -q -> 1370 passed, 122 skipped in 831.80s; run: PYTHONPATH=<tempdir with jax.py raising ModuleNotFoundError(name='jax')> python -m pytest tests/test_report.py -q -k 'analogy or pqc' -> 5 skipped; run after adding importorskip('jax') -> 5 skipped in 0.91s; run: python -m pytest -q --maxfail=1 -> 1357 passed, 122 skipped in 887.15s; run: PYTHONPATH=<tempdir with jax.py raising ModuleNotFoundError(name='jax')> python -m pytest -q tests/test_aliases_and_demarcation.py tests/test_public_api.py tests/test_check_book_api.py -> 4 passed, 6 skipped in 12.77s; run: python tools/check_arch.py -> All architecture checks passed"
---

**Issue:** A full local suite passed because the local interpreter had every optional dependency installed, but CI jobs that deliberately omit SDK extras failed on tests importing JAX-backed modules without a skip guard.

**Suggested improvement:** In the qang validation workflow, after the ordinary suite, run the affected tests with optional dependencies simulated missing (or in the project's no-extras environment) before reporting validation as complete. Add `pytest.importorskip(<extra>)` to tests whose subject module imports that extra at module scope.

**Principle:** A green suite in a fully provisioned developer environment is not evidence that a project's no-extras CI target is green; verify optional-dependency boundaries explicitly.
