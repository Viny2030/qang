---
id: 2
title: "Pass the workspace root, not skill-observations, to the session-start scan"
status: open
type: open-source
skill: [task-observer]
proposes_skill: []
target_file: []
siblings_checked: "none — no family registry for task-observer in this install; no sibling skill owns session-start scanning"
area: "session-start scan invocation in WSL-mapped Git Bash"
date: 2026-11-27
session_context: "Resuming a qang research session after compaction; the user had to prompt to continue after two failed scan invocations."
parked_until:
resolved:
resolution:
reference:
commands_verified: "run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /mnt/c/Users/ASUS/PycharmProjects/qang/skill-observations -> find errors: No such file or directory (duplicated skill-observations path); run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /c/Users/ASUS/PycharmProjects/qang/skill-observations -> /bin/bash: No such file or directory; run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /mnt/c/Users/ASUS/PycharmProjects/qang -> files: 1 parsed: 1; run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/new-observation.sh session-start-scan-needs-workspace-root /mnt/c/Users/ASUS/PycharmProjects/qang -> CRLF parse errors, no file created"
---

**Issue:** After compaction, `task-observer` was re-invoked but the start scan was called with `.../skill-observations` as its argument; the script appends `skill-observations/observation-log` itself, so it looked for a duplicated path and emitted find errors. A second attempt with Git Bash `/c/...` also failed because this install maps the drive at `/mnt/c/...`. Only passing the workspace root as `/mnt/c/Users/ASUS/PycharmProjects/qang` worked. The helper `new-observation.sh` then failed to parse because the installed copy has CRLF line endings, so id creation had to fall back to the inline derivation with a manual collision check.

**Suggested improvement:** In `task-observer` session-start documentation, state explicitly that the script argument is the workspace ROOT (the directory containing `skill-observations/`), not the `skill-observations/` directory itself; add a WSL/Git Bash note that `pwd` is `/mnt/c/...` here and `/c/...` will not resolve. Also note that when `scripts/new-observation.sh` emits `$'\r': command not found`, use the inline id derivation from SKILL.md after globbing active/archive IDs and `.id-floor`.

**Principle:** A setup command's argument semantics and environment-specific path mapping are part of the workflow, not incidental noise; capture the exact failing forms and the working form so the next session does not spend turns rediscovering them.
