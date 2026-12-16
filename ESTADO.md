# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-16 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo activo:** **Tierra** — cap. 100 (sismología 1D en `qg`), bloque completado.
- **Clasificación:** simulación física estándar (verificador `exact`; FD deterministas `simulado`). Sin exploratorio.
- **Archivos clave / tocados:**
  - `tools/verify_cap100.py` — corregido: receptor inalcanzable en 400 pasos → `N_STEPS=900` (llegada idx 564); constantes de regresión recalculadas.
  - `book/es/qjax100.qmd`, `book/en/qjax100.qmd` — capítulos nuevos (Parte XXV).
  - `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md` — registro cap. 100.
  - `qang/__init__.py` — exports `qseismo` (y `qocean` previo).
  - Preexistente sin tocar: F401 `qmonitor` en `qang/__init__.py` (ya en HEAD).

## Últimas Métricas Resumen
- **Backend / Seed:** `numpy/exacto` (determinista, sin seed) | `CFL=0.2` | `n_shots=10000`
- **Valores (`verify_cap100`, sesgo c +2 %):** `displacement_error_mqg=-11.031094`, `velocity_error_mqg=-8.423743`, `arrival_error_mqg=-9.847807`, `energy_error_mqg=53.835616`, `max_abs_error_mqg=53.835616`, `shot_sigma_mqg=2.843221` (media/desvío/varianza N/A: corrida única determinista).

## Pendientes y Siguiente Paso
- **Próximo paso exacto:** elegir segundo bloque (Aire cap. 98 ya existe / Agua cap. 99 listo sin commitear / Espacio cap. 97 / Tiempo exploratorio `qtimeloop`), o pedir commit del bloque Tierra.
- **Bloques / Datos faltantes:** sin hardware ni datos reales (etiquetado `sin_verificar`: inversión sísmica, estructura terrestre, predicción). Suite completa: **1939 passed, 31 skipped**.

## Historial Compacto
- `[2026-12-16]`: Bloque Tierra: fix `verify_cap100` + cap. 100 ES/EN + índices/_quarto + export `qseismo`. `pytest -q --tb=short` → 1939 passed/31 skipped; `ruff` limpio en tocados; `check_indices` 100/100, `check_book_parity`, `check_book_api` (0 desajustes) OK. **Commits:** `79cb132` feat(agua) cap99 (trabajo previo separado) y `1f5a887` feat(tierra) cap100. Sin push. Quedan sin commit (ajenos): `ESTADO_SESION.md`, `qarch`, `qintegr`, `verify_cap36/56/exp32_1`.
