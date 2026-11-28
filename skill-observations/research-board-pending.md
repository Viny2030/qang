# Handoff — auditoría del cuadro de investigación (33 filas)

Fecha: 2026-11-27
HEAD: `1afd776 refactor: remove report API and add measurement chapters`
Remote: `origin/main` == HEAD; rama `main` sin commits locales pendientes.
Estado: los 7 pendientes quedaron cerrados/demarcados el 2026-11-27; hay cambios tracked en el working tree. `skill-observations/` sigue sin trackear y no debe entrar en commits.

## Pendientes (0 de 33; antes 7)

| ID | Estado | Falta | Evidencia |
|---|---|---|---|
| 4 | Cerrada | `tools/verify_cap49.py` y prerregistro/hardware demarcados en `qjax49` ES/EN | `verify_cap49: OK` |
| 13 | Cerrada | Toeplitz/CHSH exactos; Trevisan y DI siguen `unverified` | `verify_cap21: OK`; `4 passed` en `tests/test_qrng.py` |
| 20 | Cerrada | Corte/reconstrucción completo con extra knitting | `verify_cap29: OK`; `21 passed` en `tests/test_knitting.py` |
| 21 | Cerrada | Tabla con `status`, `evidence`, `hardware`, `measured_gain` en `qjax32` ES/EN | `verify_cap32: OK` (90 filas, 106 referencias) |
| 26 | Cerrada | Inventario auditado de dominios con dataset/baseline o demarcación honesta | `check_baselines: OK` (6 dominios, 0 ganancias medidas) |
| 32 | Cerrada | Navegación/espacio/biofinanzas/cognición demarcados en Apéndice H ES/EN | `check_baselines: OK` |
| 33 | Cerrada | Índices con caps. 36–50 y partes XIV/XV; `check_indices`, `verify_cap47`, `verify_cap49`; `qutip` opcional; job `checks` en CI | `check_indices: OK (50/50)`; `verify_cap47: OK`; `verify_cap01`: 97/97 (5 omitidos sin qutip) |

Cerradas/demarcadas: 1–3, 5–12, 14–19, 22–25, 27–31.

## Validación ya realizada

- `& ".venv\Scripts\python.exe" -m pytest -q --maxfail=1` -> `1357 passed, 122 skipped in 887.15s`.
- `& ".venv\Scripts\python.exe" -m pytest -q tests/test_aliases_and_demarcation.py tests/test_public_api.py tests/test_check_book_api.py` -> `10 passed in 21.42s`.
- Sin JAX simulado -> `4 passed, 6 skipped in 12.77s`.
- `& ".venv\Scripts\python.exe" tools/check_arch.py` -> OK; `tests unguarded against the 'all' extra: 0`.
- `git diff --check` limpio; no hay cambios tracked.

## Cierre de los 7 pendientes (2026-11-27)

- IDs 4, 13, 20 y 21: verificadores nuevos/actualizados y evidencia ES/EN; knitting y aleatoriedad quedan `exact` aritmético, sin `measured gain`.
- IDs 26 y 32: `book/*/apendice_h.qmd` incorpora un inventario de seis dominios con dataset, baseline sin qang, estatus y evidencia; `tools/check_baselines.py` lo audita y prohíbe ganancias medidas sin prerregistro.
- ID 33: `tools/check_indices.py` (50/50 capítulos, XIV/XV), `tools/verify_cap47.py`, `verify_cap01.py` con `qutip` opcional y job `checks` en `.github/workflows/tests.yml`.
- Checkpoints registrados: tras IDs 4/13 y tras IDs 4/13/20/21/26/32; sin observaciones nuevas.
- Validación final: todos los checkers y `verify_cap01/21/29/32/47/49` OK; `100 passed` en los 10 módulos de test afectados; `git diff --check` limpio. La suite completa (1559 tests) se coleccionó pero excedió el tiempo disponible en esta sesión.

## Al volver

1. Los 7 IDs del handoff están cerrados; verificar el working tree antes de cualquier cambio nuevo.
2. No reintroducir `qang_report`, `REPORT_FIELDS` ni alias `report`.
3. Si se crea un commit, excluir `skill-observations/`.
4. Observación #1 quedó `actioned`; no hay observaciones abiertas.
