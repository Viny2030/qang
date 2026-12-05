---
id: 7
title: "check_book_parity verifies section numbers + live references, not non-empty bodies: empty English stubs pass CI"
status: open
type: open-source
skill: [qang-quantum-research, task-observer]
proposes_skill: []
target_file: []
siblings_checked: "family registry skill-families.md absent; propagate to qang-quantum-research (book editions/parity) and task-observer (don't trust a green check as proof of content); no other sibling"
area: "book editions, CI parity, verifying real coverage vs structural checks"
date: 2026-12-05
session_context: "User reported 'cap 84 en ingles no hay contenido'; book/en/qjax84.qmd was an empty-section stub ('English section mirror. Full draft source: book/es/qjax84.qmd') yet check_book_parity + check_indices were green."
parked_until:
resolved:
resolution:
reference:
commands_verified: "read tools/check_book_parity.py: _SECTION=re '^#{2,3}\\s+(\\d+\\.\\d+)', sections() collects numbers only; references checked for backticked paths; no body non-emptiness check; run: python tools/check_book_parity.py on stub -> OK; after full EN translation -> OK 78 chapters, 1848 refs; run: python tools/check_indices.py -> OK 84/84; python tools/check_book_api.py -> 0; quarto render book/en/qjax84.qmd -> created; python tools/verify_cap84.py -> verify_cap84: OK; pytest tests/test_qjax84.py -> 1 passed"
---

**Issue:** `qang` book CI `check_book_parity` checks (1) identical section numbers §N.M across editions and (2) that backticked paths/`qang.*` names exist, but NOT that sections have any body, prose, math, tables, or code. An empty-stub chapter (title + headings + 'Full draft source') and a one-line note passed `check_book_parity`, `check_indices`, and `check_book_api`. A green CI run does not mean a chapter is translated/complete; parity is structural. (Compounding: `check_book_parity` also fails on backticked `qang.x`/`tools/...`/`tests/...`/`book/...` names that don't resolve, so even honest conditional mentions of not-yet-added files break CI; and section parity is trivially satisfied by copying empty headings.)

**Suggested improvement:** For `qang-quantum-research`/book work, when asked about an edition or claiming a translation, verify body non-emptiness + content parity, not just `check_book_parity`. Consider adding to `tools/check_book_parity.py` a minimum-body-length / non-empty-section check and (for translations) a check that non-heading content exists per section; when referencing not-yet-created `verify_capNN.py`/`test_qjaxNN.py`, don't backtick the literal `tools/...py`/`tests/...py` path until the file exists. When trusting a check, confirm what it measures (here: structure, not content). Pattern itself reinforces the task-observer rule 'every instrument gets the same guard: empty output is a claim about the instrument.'

**Principle:** A structural check (sections present, references resolve) passing is not evidence of content completeness; verify the actual claim (non-empty, faithful translation) independently before reporting green.
