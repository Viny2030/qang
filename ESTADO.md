# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-16 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo activo:** **Aire** — cap. 98 ya commiteado; sweep `p2_atmos_qg_sweep` agregado. **Tierra** cap. 100 cerrado y pusheado.
- **Clasificación:** simulación física estándar (ambos). Sin exploratorio.
- **Archivos clave / tocados:**
  - `experiments/p2_atmos_qg_sweep.py` — barrido 5 semillas, ruido declarado (field 1e-3, wind 0.05 m/s, dir 0.005 rad); JSON local en `experiments/results/` (gitignored).
  - `.github/workflows/book.yml` — fix 403 `packages.microsoft.com` en paso de fuentes (Book #232 falló por runner, no por contenido).
  - Commits: `79cb132` (agua), `1f5a887` (tierra), `f91e3c2` (ESTADO), `215d9d0` (CI fix), `5a51015` (aire sweep). Push OK.
  - Preexistente sin tocar: F401 `qmonitor` → resuelto con `noqa` en `1f5a887`.

## Últimas Métricas Resumen
- **Backend / Seed:** `numpy/exacto` (determinista, sin seed) | `CFL=0.2` | `n_shots=10000`
- **Valores (`verify_cap100`, sesgo c +2 %):** `displacement_error_mqg=-11.031094`, `velocity_error_mqg=-8.423743`, `arrival_error_mqg=-9.847807`, `energy_error_mqg=53.835616`, `max_abs_error_mqg=53.835616`, `shot_sigma_mqg=2.843221` (media/desvío/varianza N/A: corrida única determinista).

## Pendientes y Siguiente Paso
- **Próximo paso exacto:** elegir segundo bloque (Aire cap. 98 ya existe / Agua cap. 99 listo sin commitear / Espacio cap. 97 / Tiempo exploratorio `qtimeloop`), o pedir commit del bloque Tierra.
- **Bloques / Datos faltantes:** sin hardware ni datos reales (etiquetado `sin_verificar`: inversión sísmica, estructura terrestre, predicción). Suite completa: **1939 passed, 31 skipped**.

## Historial Compacto
- `[2026-12-16]`: Bloque Tierra: fix `verify_cap100` + cap. 100 ES/EN + índices/_quarto + export `qseismo`. `pytest -q --tb=short` → 1939 passed/31 skipped; `ruff` limpio en tocados; `check_indices` 100/100, `check_book_parity`, `check_book_api` (0 desajustes) OK. **Commits:** `79cb132` feat(agua) cap99 (trabajo previo separado) y `1f5a887` feat(tierra) cap100. Sin push. Quedan sin commit (ajenos): `ESTADO_SESION.md`, `qarch`, `qintegr`, `verify_cap36/56/exp32_1`.
