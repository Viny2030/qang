## Weekly Skill Review — 2026-11-29 — PENDIENTE DE APROBACIÓN INTERACTIVA

> Registro creado en modo solo lectura/investigación. No se aplicó ningún cambio: ni a skills instalados, ni a observaciones, ni a `last-review-date`, ni a código de qang. Las recomendaciones de abajo requieren aprobación interactiva antes de cualquier staged bundle.

Updated skills (0 observations, 0 principles applied): none — no changes applied.

### Decisiones pendientes de aprobación (agrupadas por DECISIÓN, no por skill)

Resumen de clasificación de las 3 entradas existentes: **(a) = 1 (#0001)**, **(b) = 2 (#0002, #0003)**, **(c) = 0**. Observaciones OPEN examinadas: **2 (#0002, #0003)**; se leyó además el cuerpo de #0001 porque fue incluido en la petición, aunque no está OPEN.

1. **DECISIÓN D1 — Mantener #0001 como resuelto / no reabrir.** Entrada: #0001, `(a) ya aplicada`. `status: actioned`, `resolved: 2026-11-27`. La resolución declara que los módulos JAX-only ya están protegidos con `pytest.importorskip('jax')` y que se verificó el límite de dependencias opcionales; `commands_verified` registra `1370 passed, 122 skipped`, simulación sin JAX con `5 skipped`, y `python tools/check_arch.py -> All architecture checks passed`. El skill real `qang-quantum-research` (`SKILL.md:31-34`) recomienda pytest, pero no contiene `importorskip`/`optional-deps`: la regla quedó aplicada en la suite/tests, no como texto del skill. Excluida del top 3 por estar ya actioned. No se archivó el archivo por el alcance de solo lectura.

2. **DECISIÓN D2 — Cómo evitar el fallo de arranque/creación de observaciones en WSL.** Entrada: #0002, `(b) mejora pequeña aditiva proponible`, con escalada de ruta al usuario. `status: open`; target `skill: [task-observer]` se resuelve a `C:\Users\ASUS\.claude\skills\task-observer\SKILL.md` + `scripts/`. Procedencia: `SKILL.md` declara `license: CC-BY-4.0`, `author: Eoghan Henn and contributors`, `source: github.com/rebelytics/one-skill-to-rule-them-all` → foreign-maintained: **no editar in-place**; elegir entre reporte upstream, companion local + routing, o agent instructions del usuario.
   - Comandos/error del observation: `bash .../session-start-scan.sh /mnt/c/Users/ASUS/PycharmProjects/qang/skill-observations -> find errors: No such file or directory (duplicated skill-observations path)`; `bash .../session-start-scan.sh /c/Users/ASUS/PycharmProjects/qang/skill-observations -> /bin/bash: No such file or directory`; con workspace root `/mnt/c/Users/ASUS/PycharmProjects/qang -> files: 1 parsed: 1`; `new-observation.sh ... -> CRLF parse errors, no file created`.
   - Presence check: el header de `scripts/session-start-scan.sh:8-12` ya dice que el argumento es “the directory that holds skill-observations/”, y `SKILL.md:43,159` usa `[workspace folder]`/`[ABSOLUTE PATH]`; falta una frase explícita “pasar el ROOT, no `skill-observations/`” en Session Start. `references/environments.md:486-490` cubre Git Bash/host Windows, pero no `/mnt/c` vs `/c`. `scripts/session-start-scan.sh:49-55` acepta `/*`, por lo que `/c/...` pasa el check absoluto y luego falla en `find`.
   - CRLF live check (byte scan, 2026-11-29): `scripts/new-observation.sh` tiene **CRLF=163 de 163 LF**; `scripts/session-start-scan.sh` tiene CRLF=0 de 153 LF; `SKILL.md` es Markdown CRLF. No hay nota `$'\r': command not found` ni fallback en `SKILL.md`/`references/observation-log.md` (solo menciones genéricas de CRLF en `observation-log.md:994,1032` y `skill-authoring.md:1097-1101,1283`).

3. **DECISIÓN D3 — Añadir pre-flight de estado real y cobertura de hashes al flujo qang.** Entrada: #0003, `(b) mejora pequeña aditiva proponible`, con escalada de ruta al usuario. `status: open`; target `skill: [qang-quantum-research]` se resuelve a `C:\Users\ASUS\.claude\skills\synced\02fbfb0a-26c2-414b-bde2-5922ca0801c6_389af09d-b972-4f8d-8a72-32b82f2178d0\qang-quantum-research\SKILL.md`. `manifest.json:124-129` lo marca `source: plugin`, `skillId: skill_01SyB2gjvnDjPTLYBLbr8ema`, `backingPluginId: plugin_016DgDRdzuQPndauDxE2tnY4` → directorio sincronizado/volátil: **no editar in-place**; usar ruta upstream/plugin o companion + routing.
   - `commands_verified` del observation: `git status --short && git log --oneline -5 -> HEAD d1105c2 'feat: land v0.18 preregistered research fronts'`; `CHANGELOG.md -> 0.18.0 adds qprereg_v018, Caps. 51-56 and eight research modules`; `qang/qprereg_v018.py -> T01-T26 payloads`; `tools/verify_prereg_v018.py -> payload hash plus single-file code hash only`.
   - Presence check: `qang-quantum-research/SKILL.md:11-20` exige inspeccionar repo real/PyPI antes de invocar API y `SKILL.md:31-34` exige pytest, pero no hay pre-flight de `git log`/`CHANGELOG`/caps. 51-56/`qprereg_v018.py`/`verify_prereg_v018.py`, ni regla de hashes para código de experimento, datos, lockfiles o calibración, ni separación explícita entre `expected_status` y ledger observado.
   - Estos comandos no se re-ejecutaron en esta revisión: el código de qang quedó fuera de alcance; verificar de nuevo antes de aprobar/aplicar.

### Observations Actioned
- Ninguna en esta ejecución: 0 observaciones actioned, 0 principios aplicados, 0 bundles creados.
- #0001 ya estaba `actioned` antes de esta revisión y se dejó tal cual (ver D1).

### Family coherence
- No existe `skill-families.md` en `C:\Users\ASUS\PycharmProjects\qang\skill-observations`; no hay registro de familia que auditar en este workspace.
- `siblings_checked` es no vacío en 3 de 3 observaciones (#1, #2, #3): ninguna omisión `assumed`.
- #0001 y #0003: `none — no family registry; qang-quantum-research is the only qang-specific skill in this install`.
- #0002: `none — no family registry and no sibling owns session-start scanning`.
- Observaciones multi-skill: 0; ninguna necesita expansión a hermanos.

### Published skills
- No se publicó ni staged ningún bundle; no hay diff de skill que divulgar y no se escribió en `skill-updates` (la ruta no existe).
- No se creó rama, merge, tag ni release; ninguna publicación queda en hold porque no se propuso ninguna.
- `README` skill-count re-derived: N/A (0 bundles).

### Parked
- Ninguna. No se encontró `status: parked` ni petición explícita de posponer.

### Arrived during this run
- Ninguna nueva observación en el periodo de esta revisión. Listado activo leído: `0001-simulate-optional-deps.md`, `0002-session-start-scan-needs-workspace-root.md`, `0003-audit-head-and-hash-coverage.md`; sin cambios durante la sesión.
- No se ejecutó el re-scan formal de Step 6 porque no se aplicaron writes; el alcance era solo investigación/registro.

### Log integrity
- Duplicate ids/top/floor check: prefijos 1, 2, 3 únicos; `archive/.id-floor` = `3`; mayor ID activo = 3; sin lag. La comprobación fue por enumeración/read-only: no se ejecutó el helper anti-duplicados porque escribe.
- Reconciliación de status: 3 archivos activos = 2 OPEN (#0002, #0003) + 1 actioned (#0001). Coincide con la advertencia del usuario (“OPEN 0001,0002,0003”) salvo que #0001 tiene `status: actioned` y `resolved: 2026-11-27`.
- Normalizaciones realizadas: 0. Ningún nombre root/path se normalizó ni se reescribió.
- Header conformance: 3 de 3 con `id` coherente con el prefijo del filename, `status` válido, `siblings_checked` no vacío, `commands_verified` con comandos citados y prosa entre comillas dobles; sin campos near-miss que reportar.
- Nombres `skill:`: 0 cualificados `plugin:name`, 3 bare (qang-quantum-research ×2, task-observer ×1). Cada uno se resolvió a una ruta real distinta según lo anterior; no hubo colisión de nombres.
- Inbox no leído: no aparece artefacto de inbox en el listado de `skill-observations`; no se barrieron otros ámbitos (usuario/proyecto remoto) por el alcance de solo lectura.
- `review-started.txt` ausente (`File not found: C:\Users\ASUS\PycharmProjects\qang\skill-observations\review-started.txt`); `last-review-date.txt` = `never`. No se creó ni actualizó ninguno de los dos.
- `cross-cutting-principles.md` existe, con `## Active Principles` vacío (0 principios); no se añadió principio transversal, aunque #0001 y #0003 comparten el tema “verificar estado/entorno antes de declarar verde o inédito”.

### Skipped (needs manual review)
- Aplicación de cualquier cambio: prohibida por el usuario en esta pasada; requiere aprobación interactiva.
- Re-ejecución de los comandos de verificación de qang (0.18.0, T01-T26, hash de `verify_prereg_v018.py`): el código/suite de qang quedó fuera de alcance; las afirmaciones se toman de `commands_verified` de #0003 y deben re-check antes de aplicar D3.
- Edición in-place de `task-observer` y del skill plugin-managed `qang-quantum-research`: ambos son foreign/volátiles; decidir upstream vs companion antes de cualquier diff.
- Pasos de branch/release/PR, re-derivación de README, revisión de tiers de activación y feedback pre-flight de upstream: en hold; no se ejecutó nada de esto.
- Archivado de #0001 pese a tener `resolved: 2026-11-27`: omitido para no mutar el log.

### Recommendations (3 next steps, ordered by impact)

1. **D3 / #0003 — Artefacto: skill.** Problema: el skill qang verifica nombres de API pero no el estado real del repo; un plan “0.16.0” duplicaría T01-T08 y trataría `expected_status` como observación. Cambio concreto: añadir una subsección corta “Pre-flight de frente de investigación” al skill (en copia/upstream/companion, nunca en el bucket sincronizado) con las cinco lecturas listadas en #0003, reporte explícito implemented vs outline-only, hashes de código de experimento/data snapshots/lockfiles/calibración y separación de `expected_status` vs ledger observado. Verificación: en un checkout 0.18.0 confirmar T01-T26, caps. 51-56 y `tools/verify_prereg_v018.py`; hacer un plan dry-run y confirmar que no reaparecen T01-T08 como pendientes y que `expected_status` no se cuenta como resultado medido.

2. **D2 / #0002 — Artefacto: tooling.** Problema: `scripts/new-observation.sh` sigue con CRLF=163/163 LF, lo que produce `$'\r': command not found` y bloquea la creación de IDs; no hay fallback documentado. Cambio concreto: normalizar el helper a LF en el bundle propio/upstream y añadir una nota de fallback a la derivación inline de ID cuando aparezca ese error (ver `observation-log.md:1010-1025`). Verificación: byte-count CRLF=0 y `bash -n` OK; ejecutar el helper una vez en una copia desechable de workspace y confirmar que imprime la ruta sin errores `\r`.

3. **D2 / #0002 — Artefacto: skill.** Problema: Session Start no dice explícitamente que el argumento es el workspace ROOT (no `skill-observations/`) y no documenta `/mnt/c` vs `/c` en WSL; quedan **3 decisiones pendientes** en este REVIEW. Cambio concreto: una frase en `SKILL.md` Session Start: “pasar el ROOT del workspace (directorio que contiene `skill-observations/`), p. ej. `/mnt/c/Users/ASUS/PycharmProjects/qang` bajo WSL; `/c/...` no resuelve aquí”, con puntero al fallback de CRLF. Verificación: desde WSL/Git Bash correr el scan con el root y confirmar `files: 3 parsed: 3`; correrlo con `.../skill-observations` y confirmar que el error de ruta duplicada se reconoce de inmediato; releer la sección actualizada.

0 bundles staged, 0 bundles presented
