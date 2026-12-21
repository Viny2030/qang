---
id: 10
title: "Variance output needs NA when replicates are insufficient"
status: actioned
type: open-source
skill: [qang-quantum-research]
proposes_skill: []
target_file: []
siblings_checked: "checked repo skill-families.md absent; no sibling skills identified; verdict instance-specific"
area: "reproducible experiments and metric summaries"
date: 2026-12-08
session_context: "QNN benchmark smoke test with one random initialization per arm"
parked_until:
resolved: 2026-12-08
resolution: "Outputs use NA/null when n_runs < 2; tests distinguish insufficient replication from measured zero."
reference:
commands_verified: "python -m pytest -q --tb=short tests/test_qg_qnn_benchmark.py -> 8 passed"
---

**Issue:** A single-run smoke test printed variance fields as zero, which can mimic a measured barren plateau. Variance across independent initializations is undefined until at least two replicates exist; a single gradient's nonzero components are not across-seed variance.

**Suggested improvement:** Require `NA`/`null`, not `0.0`, for across-seed standard deviation, variance, and gradient variance when `n_runs < 2`. Include a test distinguishing an observed zero variance from insufficient replication. Apply the rule to barren-plateau summaries and smoke-test output.

**Principle:** Unavailable statistics must never be reported as measured zeros; output states need explicit insufficient-replication sentinels.
