---
id: 4
title: "Complete the book and add French, Italian and Portuguese editions"
status: open
type: internal
skill: []
proposes_skill: []
target_file: ["book/README.md", "tools/make_book_skeleton.py", "tools/check_indices.py", "tools/check_book_parity.py", "tools/check_book_api.py", "tools/check_baselines.py", ".github/workflows/book.yml", "book/index.html"]
siblings_checked: "none — durable project scope, not a skill; no skill-family registry applies"
area: "book editions and multilingual publishing"
date: 2026-11-30
session_context: "After finishing the README entry-point work and committing it, the user stated that the standing goal is to complete the book and add editions in French, Italian and Portuguese."
parked_until:
resolved:
resolution:
reference:
commands_verified: none
---

**Issue:** The Quarto book currently has only Spanish and English editions. The working tree has 69 chapters and appendices A-M in both languages, but the v022 material (chapters 66-69, appendices L/M, indices, metadata) is still uncommitted. The tooling assumes exactly two languages: `tools/make_book_skeleton.py` hardcodes `("es", "en")`, `capNN.qmd` filenames and appendices A-F; the four CI checkers and `qang/qledger.py` also iterate only ES/EN. Running the skeleton generator today would rewrite the current `qjaxNN.qmd` structure incorrectly.

**Suggested improvement:** Land a language-agnostic infrastructure PR first: a single language registry, generalized indices/checkers/CI/landing page, and `qang/measures.py` support for `fr/it/pt` instead of falling back to English. Then add one language at a time, starting with French as a pilot, translating only prose and headings while preserving `## N.M` section numbers, code blocks, status tokens, paths and preregistration hashes. Keep ES/EN checks green before merging each edition.

**Principle:** A multilingual expansion is mostly a configuration and validation problem; centralize the language list before adding content, so translation work cannot silently diverge from chapter numbering, API examples or the evidence ledger.
