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
session_context: "Resuming a qang research session after compaction; the user had to prompt to continue after two failed scan invocations. Recurred on 2026-11-30 while starting the v022 preregistration-planning session: the scan was again invoked with the skill-observations directory before the workspace root. Recurred on 2026-11-30 in an opencode session on this Windows host: bash is not on PATH, so the scan was skipped entirely. Recurred again 2026-11-30 in another opencode/PowerShell session: `bash \"C:\\Users\\...\\session-start-scan.sh\"` had its backslashes stripped, and `bash \"C:/Users/.../new-observation.sh\"` gave `/bin/bash: No such file or directory`, so both the scan and the id helper were unreachable on first try; the session proceeded and editing the existing log file directly worked."
parked_until:
resolved:
resolution:
reference:
commands_verified: "run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /mnt/c/Users/ASUS/PycharmProjects/qang/skill-observations -> find errors: No such file or directory (duplicated skill-observations path); run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /c/Users/ASUS/PycharmProjects/qang/skill-observations -> /bin/bash: No such file or directory; run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /mnt/c/Users/ASUS/PycharmProjects/qang -> files: 1 parsed: 1; run: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/new-observation.sh session-start-scan-needs-workspace-root /mnt/c/Users/ASUS/PycharmProjects/qang -> CRLF parse errors, no file created; run on 2026-11-30: bash /mnt/c/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh /mnt/c/Users/ASUS/PycharmProjects/qang/skill-observations -> same duplicated-path find errors; run with /mnt/c/Users/ASUS/PycharmProjects/qang -> files: 3 parsed: 3, id: 1/2/3; run on 2026-12-05 in this OpenCode Windows session: bash C:/Users/ASUS/.claude/skills/task-observer/scripts/session-start-scan.sh C:/Users/ASUS/PycharmProjects/qang/skill-observations -> duplicated-path find errors, files: 0 parsed: 0; run with C:/Users/ASUS/PycharmProjects/qang -> files: 4 parsed: 4"
---

**Issue:** After compaction, `task-observer` was re-invoked but the start scan was called with `.../skill-observations` as its argument; the script appends `skill-observations/observation-log` itself, so it looked for a duplicated path and emitted find errors. A second attempt with Git Bash `/c/...` also failed because this install maps the drive at `/mnt/c/...`. Only passing the workspace root as `/mnt/c/Users/ASUS/PycharmProjects/qang` worked. The helper `new-observation.sh` then failed to parse because the installed copy has CRLF line endings, so id creation had to fall back to the inline derivation with a manual collision check. The same wrong-argument form recurred in a later session (2026-11-30), so the fix belongs in the skill's activation text or a wrapper that rejects arguments ending in `skill-observations`, not only in an observation. In the opencode session on the same host, `bash` was not available at all: the scan and the id helper could not run, and the session proceeded without the session-start scan; the skill needs a documented PowerShell fallback or an explicit no-bash branch instead of assuming Git Bash.

**Suggested improvement:** In `task-observer` session-start documentation, state explicitly that the script argument is the workspace ROOT (the directory containing `skill-observations/`), not the `skill-observations/` directory itself; add a WSL/Git Bash note that `pwd` is `/mnt/c/...` here and `/c/...` will not resolve. Also note that when `scripts/new-observation.sh` emits `$'\r': command not found`, use the inline id derivation from SKILL.md after globbing active/archive IDs and `.id-floor`.

**Instance (2026-12-05):** In this OpenCode Windows session the scan was first invoked with `C:/Users/ASUS/PycharmProjects/qang/skill-observations`, producing duplicated-path `find` errors and `files: 0 parsed: 0`; re-invoking with workspace root `C:/Users/ASUS/PycharmProjects/qang` produced `files: 4 parsed: 4`. `bash` was available; forward-slash `C:/...` paths worked here. Again, reading the existing observation before concluding anything did not prevent the wrong first attempt, which supports moving the workspace-root check into the script itself.

**Instance (2026-12-08):** In this OpenCode Windows session on WSL-mapped `bash`, `C:/...` script and workspace paths failed; `/mnt/c/...` paths were required. Passing `/mnt/c/Users/ASUS/PycharmProjects/qang/skill-observations` produced duplicated-path errors and `files: 0 parsed: 0`; passing workspace root `/mnt/c/Users/ASUS/PycharmProjects/qang` produced `files: 9 parsed: 9`. A side-effect checkpoint line written by the scan was reverted before continuing.

**Principle:** A setup command's argument semantics and environment-specific path mapping are part of the workflow, not incidental noise; capture the exact failing forms and the working form so the next session does not spend turns rediscovering them.
