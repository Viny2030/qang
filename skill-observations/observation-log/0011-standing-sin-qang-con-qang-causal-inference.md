---
id: 11
title: "Standing acceptance criterion for qang backlog rows: sin-qang/con-qang contrast plus causal inference"
status: open
type: internal
skill: []
proposes_skill: []
target_file: ["AGENTS.md"]
siblings_checked: "checked — no skill-families.md registry in this install and no installed skill owns book-row acceptance; target is the project instruction file"
area: "book backlog closure and chapter acceptance"
date: 2026-12-21
session_context: "User selected the pending '1.6 Decibelio' row and said every finished row must include 'sin qang con qang' and add causal inference, then commit/push the book."
parked_until:
resolved:
resolution:
reference:
commands_verified: none
---

**Issue:** The user restated a standing acceptance criterion while asking to close backlog rows: a row is not “terminado y probado” unless the chapter contains an explicit without-qang vs. with-qang contrast and a causal-inference block/DAG. The repository instructions already require both in spirit (AGENTS.md §5–§7 and the book’s `## Contraste operativo` / `## Inferencia causal` conventions), but the user emphasized “siempre”, i.e. as a per-row gate rather than an optional style choice.

**Suggested improvement:** When closing any row from `book/INDICE_MAESTRO_ES.md`, verify and report: (1) a contrast table with identical inputs in both arms, (2) a causal-inference section with T/Y/Z/M/collider/scope and a generated SVG, (3) targeted tests + verifier smoke, (4) book checks and commit/push. Do not mark a row closed if any of these is missing.

**Principle:** A user-stated “always” about deliverable structure is an acceptance criterion: apply it as a checklist gate to every future unit of work, and keep it visible in the durable project instructions rather than relying on recall from one conversation.
