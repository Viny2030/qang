# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-16 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo activo:** **Agua** — sweep `p3_ocean_qg_sweep` (5 seeds) agregado y pusheado (`5e88d4a`). **Tiempo** cap. 101 cerrado (`863e1dd`). Restan Espacio y Tierra.
- **Clasificación:** simulación física estándar (Ramsey, Fisher, tiempo imaginario y varQTE). `qang.qtimeloop` queda como **modelado teórico exploratorio / `unverified`**, separado y sin consecuencias para los números.
- **Archivos clave / tocados:**
  - `qang/qchronos.py`, `tests/test_qchronos.py` (9 pruebas), `tools/verify_cap101.py`.
  - `book/{es,en}/qjax101.qmd`, `book/{es,en}/_quarto.yml` (Parte XXVI), `book/INDICE_MAESTRO_{ES,EN}.md`.
  - `experiments/p6_chrono_qg_sweep.py` (5 seeds, ruido binomial declarado; JSON en `experiments/results/`, gitignored).
  - `experiments/p3_ocean_qg_sweep.py` (5 seeds, ruido gaussiano declarado: nivel 1e-3 m, celeridad 0.02 m/s, fase 0.005 rad).
  - `qang/__init__.py` exporta `qchronos`.
- **Verificación:** `pytest -q --tb=short` → **1948 passed, 31 skipped** (tras cap. 101); tras sweep agua: `tests/test_qocean.py` 8 passed, `verify_cap99` OK, `ruff` limpio. Ruff global 0.9.2 (`.venv` sin ruff); `check_indices` 101/101, `check_book_parity`/`check_book_api` (0 desajustes) OK.

## Últimas Métricas Resumen
- **Backend / Seed:** `numpy/exacto` (determinista, sin seed en el cap.); sweep `numpy/exacto`, seeds `0..4`, `n_shots=10000`.
- **Verificador (`verify_cap101`, sesgo $\omega$ +2 %):** `contrast=0.854636`, `phase_error_qga=5.000000`, `qg_z_reading_mqg=-26.844765`, `qg_z_error_mqg=-26.844765`, `imag_time_error_mqg=-8.272380`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`, `max_abs_error_mqg=26.844765`.
- **Sweep Tiempo (5 seeds):** `phase_error_qga` media=4.45524, desvío=1.44920, varianza=2.10017; `qg_z_error_mqg` media=-23.92, desvío=7.77895, varianza=60.512; `shot_sigma_qga` media=1.86247.
- **Sweep Agua (5 seeds):** `phase_error_qga` media=19.2613, desvío=0.595399, varianza=0.3545; `celerity_error_mqg` media=2.14972, desvío=0.820764, varianza=0.673654; `max_abs_error_mqg` media=2.88634; `phase_shot_sigma_mqg` media=3.29757. `backend=numpy/exacto`, seeds `0..4`.
- **CI:** Book `49782470166` (HEAD `5a51015`) **success**; `49781038517` cancelado al pushear el fix. En curso: `49826942545` (Book), `49826942396` y `49828285977` (Tests). No existe `49782470168`.

## Pendientes y Siguiente Paso
- **Próximo paso exacto (elegir):**
  1. **Sweeps que faltan:** Espacio (`qang.qorbit`, cap. 97) y Tierra (`qang.qseismo`, cap. 100), patrón `p*_qg_sweep`, 5 seeds, media/desvío/varianza.
  2. Render Quarto completo del libro para validar el PDF del cap. 101 (checkers estructurales ya OK).
- **Bloques / Datos faltantes:** sin hardware ni datos reales (`sin_verificar`: relojes atómicos, estabilidad a largo plazo, ruido 1/f, gravedad medida, CTC físicas). Cambios ajenos **sin tocar**: `ESTADO_SESION.md`, `qang/qarch.py`, `qang/qintegr.py`, `tools/verify_cap36/56.py`, `tools/verify_exp32_1.py`.

## Historial Compacto
- `[2026-12-16]`: Agua cap. 99 (`79cb132`), Tierra cap. 100 (`1f5a887`), Aire cap. 98 + sweep (`5a51015`), fix CI `book.yml` (`215d9d0`), ESTADO (`f91e3c2`, `9bc83ab`, `21e1182`). Suite tras Tierra: 1939 passed/31 skipped.
- `[2026-12-16]`: **Tiempo cap. 101** — módulo, verificador, sweep y capítulos ES/EN con índices. Suite 1948 passed/31 skipped. Commit `863e1dd` (+ `f1b1881` ESTADO).
- `[2026-12-16]`: **Agua sweep** — `p3_ocean_qg_sweep`, 5 seeds, smoke + barrido; commit `5e88d4a`. `verify_cap99` OK.
