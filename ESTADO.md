# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-16 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo activo:** **Tiempo** — cap. 101 cerrado: `qang.qchronos`, tests, verificador, cap. ES/EN, Parte XXVI, índices y sweep. Commit `863e1dd`.
- **Clasificación:** simulación física estándar (Ramsey, Fisher, tiempo imaginario y varQTE). `qang.qtimeloop` queda como **modelado teórico exploratorio / `unverified`**, separado y sin consecuencias para los números.
- **Archivos clave / tocados:**
  - `qang/qchronos.py`, `tests/test_qchronos.py` (9 pruebas), `tools/verify_cap101.py`.
  - `book/{es,en}/qjax101.qmd`, `book/{es,en}/_quarto.yml` (Parte XXVI), `book/INDICE_MAESTRO_{ES,EN}.md`.
  - `experiments/p6_chrono_qg_sweep.py` (5 seeds, ruido binomial declarado; JSON en `experiments/results/`, gitignored).
  - `qang/__init__.py` exporta `qchronos`.
- **Verificación:** `pytest -q --tb=short` → **1948 passed, 31 skipped**; `ruff check --output-format=concise` limpio (ruff global 0.9.2; `.venv` sin ruff); `check_indices` 101/101, `check_book_parity` y `check_book_api` (0 desajustes) OK; sin caracteres de control en los `.qmd`.

## Últimas Métricas Resumen
- **Backend / Seed:** `numpy/exacto` (determinista, sin seed en el cap.); sweep `numpy/exacto`, seeds `0..4`, `n_shots=10000`.
- **Verificador (`verify_cap101`, sesgo $\omega$ +2 %):** `contrast=0.854636`, `phase_error_qga=5.000000`, `qg_z_reading_mqg=-26.844765`, `qg_z_error_mqg=-26.844765`, `imag_time_error_mqg=-8.272380`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`, `max_abs_error_mqg=26.844765`.
- **Sweep 5 seeds:** `phase_error_qga` media=4.45524, desvío=1.44920, varianza=2.10017; `qg_z_error_mqg` media=-23.92, desvío=7.77895, varianza=60.512; `shot_sigma_qga` media=1.86247.
- **CI Book:** run `49782470166` (HEAD `5a51015`) **success**; `49781038517` cancelado al pushear el fix. No existe `49782470168`.

## Pendientes y Siguiente Paso
- **Próximo paso exacto (elegir):**
  1. **Sweeps que faltan:** Agua, Espacio, Tierra (patrón `p*_qg_sweep`, 5 seeds, media/desvío/varianza).
  2. Render Quarto completo del libro para validar el PDF del cap. 101 (checkers estructurales ya OK).
- **Bloques / Datos faltantes:** sin hardware ni datos reales (`sin_verificar`: relojes atómicos, estabilidad a largo plazo, ruido 1/f, gravedad medida, CTC físicas). Cambios ajenos **sin tocar**: `ESTADO_SESION.md`, `qang/qarch.py`, `qang/qintegr.py`, `tools/verify_cap36/56.py`, `tools/verify_exp32_1.py`.

## Historial Compacto
- `[2026-12-16]`: Agua cap. 99 (`79cb132`), Tierra cap. 100 (`1f5a887`), Aire cap. 98 + sweep (`5a51015`), fix CI `book.yml` (`215d9d0`), ESTADO (`f91e3c2`, `9bc83ab`, `21e1182`). Suite tras Tierra: 1939 passed/31 skipped.
- `[2026-12-16]`: **Tiempo cap. 101** — módulo, verificador, sweep y capítulos ES/EN con índices. Suite 1948 passed/31 skipped. Commit `863e1dd`.
