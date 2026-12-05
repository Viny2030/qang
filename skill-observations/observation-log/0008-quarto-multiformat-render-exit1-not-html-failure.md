---
id: 8
title: "Reported 'quarto render OK' when a book-project single-file render exited 1 (multi-format PDF/Word); HTML-only --to html succeeds"
status: open
type: open-source
skill: [qang-quantum-research, task-observer]
proposes_skill: []
target_file: []
siblings_checked: "family registry skill-families.md absent; propagate to qang-quantum-research (AGENTS.md says verify Quarto render) and task-observer (verify exit code + output; don't claim green from output file presence); no other sibling"
area: "Quarto rendering, verifying claims, exit codes"
date: 2026-12-05
session_context: "Cap-84 EN work; moved `quarto render book/en/qjax84.qmd` to background; output file appeared empty; `qjax84.html` existed; I reported render OK and pushed; harness then delivered a background-result with Exit code 1 + async stack tail."
parked_until:
resolved:
resolution:
reference:
commands_verified: "run: quarto render book/en/qjax84.qmd (book project; formats HTML+PDF+Word per .github/workflows/book.yml; needs TinyTeX) -> async stack tail, Exit code 1, but `_book/qjax84.html` created; run: quarto render book/en/qjax84.qmd --to html -> 'Output created: _book/qjax84.html', no error; repo CI Book installs TinyTeX and renders full `quarto render book/$lang`, not single-file multi-format"
---

**Issue:** Claimed `quarto render book/en/qjax84.qmd → OK` based on output-file presence + empty log + partial cleanup, before checking exit code; a `quarto render` inside a book project renders every format in `_quarto.yml` (HTML + PDF + Word; PDF needs TinyTeX) and can emit a partial HTML then exit 1 (async stack tail), delivered asynchronously via a harness background-result. AGENTS.md requires verifying render but not that multi-format renders fail locally without TinyTeX. Self-violation of task-observer's 'verify claims; don't report what didn't happen.'

**Suggested improvement:** When claiming a render succeeded, check process **exit code** (not output-file existence or empty log); for HTML-only verification use `quarto render <file> --to html`; note a book-project single-file render defaults to ALL book formats (PDF needs TinyTeX; CI Book installs it and renders `quarto render book/$lang`); treat an async background-result exit 1 as overriding an earlier 'OK' and correct honestly. Clean generated `_book`/`*_files` artifacts. In task-observer, re-verify before surfacing; restate corrected claim.

**Principle:** Output-file presence ≠ success; verify exit status and which formats ran; correct prior claims when later evidence contradicts; a partial artifact is not a successful render.
