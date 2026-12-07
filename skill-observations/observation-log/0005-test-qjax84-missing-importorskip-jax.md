---
id: 5
title: "New chapter test test_qjax84 imported JAX-backed qang.qgeom without importorskip, breaking CI jobs without JAX"
status: actioned
type: open-source
skill: [qang-quantum-research, task-observer]
proposes_skill: []
target_file: []
siblings_checked: "family registry skill-families.md absent; sibling qang-quantum-research inherits the JAX-optional test rule; task-observer's observation id 1 rechecked — its claim that all JAX-only modules are guarded was incomplete (tests/test_qjax84.py lacked the guard); CI matrix jobs (test 3.11-3.13 with [all], core no-SDK 3.9/3.10 with [dev]) install no jax extra; 'all'/'integrations' exclude jax, 'jax' is a separate extra (python_version >= 3.10)"
area: "CI test matrix vs optional JAX backend; chapter-verifier tests"
date: 2026-12-05
session_context: "User reported CI 'Tests' run #585 failed on commit 8e05f0c; local suite passed because JAX was installed locally."
parked_until:
resolved: 2026-12-05
resolution: "Added pytest.importorskip('jax') to tests/test_qjax84.py (commit e1b94c6, pushed to main); verified 1 passed with JAX and, in a simulated no-JAX env (PYTHONPATH stub raising ModuleNotFoundError), 1 passed + 8 skipped with exit 0; repo convention test_qgeom.py line 1 already uses importorskip."
reference:
commands_verified: "run: pytest tests/test_qjax84.py -q -> 1 passed; run: ruff check tests/test_qjax84.py -> All checks passed; run: PYTHONPATH=<tempdir with jax.py raising ModuleNotFoundError(name='jax')> pytest tests/test_qjax84.py tests/test_qgeom.py tests/test_aliases_and_demarcation.py -q -> 1 passed, 8 skipped, EXITCODE=0; local full suite before fix: 1659 passed, 60 skipped; CI failing jobs read via gh run view 47533482308 --log-failed"
---

**Issue:** `tests/test_qjax84.py::test_verify_cap84` executes `tools/verify_cap84.py`, which does `from qang.qgeom import solid_angle_polygon`; `qang/qgeom.py:9` hard-imports `jax`. The test had no `pytest.importorskip("jax")`. CI run #585 (commit 8e05f0c) failed on `test (3.11/3.12/3.13)` and `core + test deps (no SDKs) (3.9/3.10)` with `ModuleNotFoundError: No module named 'jax'`, because those jobs install `.[all]` or `.[dev]` and neither includes the `jax` extra, while the `book + verifiers` job (which also lacks jax) passed because `verify_cap84` is not in its verifier list and `check_book_api.py` inspects code blocks statically. The local run passed only because JAX was installed. Prior commit 36a7727 was green; the test was introduced in e273dcb and failed from then on. Logged observation id 1 claimed all JAX-only modules are guarded with `pytest.importorskip('jax')`; `test_qgeom.py` line 1 already had it, this test did not.

**Suggested improvement:** Chapter-verifier tests wrapping JAX-only tools (`qang.qgeom`, any `qang.*` hard-importing jax) must start with `pytest.importorskip("jax")`, mirroring `tests/test_qgeom.py`. Verify in a simulated no-JAX environment (PYTHONPATH stub raising `ModuleNotFoundError(name='jax')`), remembering pytest 9 returns exit code 5 when a run collects nothing — always pair with at least one other collected test. Consider adding `verify_cap84.py` to the `book + verifiers` CI list with jax installed, or adding jax to `all`, as follow-ups; not required for the fix. Also: `new-observation.sh` in the task-observer install has CRLF line endings that break WSL bash; strip with `tr -d '\r'` into a temp copy, as already recorded in observation id 2.

**Principle:** A green local run proves nothing about optional-dependency-free CI; guard JAX-only tests with `pytest.importorskip` and re-run in a simulated absence of the dependency, matching the repo's own convention rather than trusting a previously logged claim that the guarding is already complete.

**Recurrence 2026-12-07:** `tests/test_regularized_energy_contract.py` hard-imported `jax.numpy`; CI run `47842183613` failed `test (3.11/3.12/3.13)`, `core + test deps (no SDKs) (3.9/3.10)`, `test (3.13)`, and `test (3.12)` with `ModuleNotFoundError: No module named 'jax'`. Fixed by `jnp = pytest.importorskip("jax").numpy` before importing `examples.regularized_energy`, with `# noqa: E402`. Verified `6 passed`, and simulated no-JAX (`PYTHONPATH` `jax.py` raising `ModuleNotFoundError(name='jax')`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`) with `tests/test_measures.py` paired -> regularized-energy test `SKIPPED`, no collection error; `ruff check` passed.
