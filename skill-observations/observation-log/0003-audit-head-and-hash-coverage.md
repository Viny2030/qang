---
id: 3
title: "Audit repository HEAD and registration coverage before writing gap analyses"
status: open
type: open-source
skill: [qang-quantum-research]
proposes_skill: []
target_file: []
siblings_checked: "none — skill-families.md absent; qang-quantum-research is the only qang-specific skill in this install, so no sibling inherits the pre-flight rule"
area: "gap analysis and preregistration design"
date: 2026-11-29
session_context: "User requested a 26-front research roadmap for qang based on a 0.16.0 book; the local checkout was already 0.18.0 with 26 preregistered payloads and eight implemented research modules."
parked_until:
resolved:
resolution:
reference:
commands_verified: "run: git status --short && git log --oneline -5 -> HEAD d1105c2 'feat: land v0.18 preregistered research fronts'; run: read CHANGELOG.md -> 0.18.0 adds qprereg_v018, Caps. 51-56 and eight research modules; run: read qang/qprereg_v018.py -> T01-T26 payloads; run: read tools/verify_prereg_v018.py -> payload hash plus single-file code hash only"
---

**Issue:** A research plan drafted from the user's stated version (0.16.0, "undeveloped topics") would have duplicated T01-T08, which the current checkout already implements with exact formulas, verifiers and ledger rows, and would have treated preregistered `expected_status` values as observations. The existing SHA-256 registration binds the canonical payload and one code file (`qang/qprereg_v018.py`), not the experiment code, measurements, environment or calibration.

**Suggested improvement:** Add a pre-flight step to the qang-quantum-research workflow: read `git log`, `CHANGELOG.md`, chapters 51-56, `qang/qprereg_v018.py` and `tools/verify_prereg_v018.py` before claiming a frontier; report implemented versus outline-only status explicitly. When proposing a new preregistration, specify hashes for all experiment code, data snapshots, lockfiles and device calibration, and keep `expected_status` separate from observed ledger status.

**Principle:** Before asserting that a research frontier is open, verify the repository's current state and what its registrations actually bind; stale version claims and narrow hashes convert plans into duplicated work or false evidence.
