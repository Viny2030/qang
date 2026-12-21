# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-21 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Capítulos 107 (acústica/espectral) y 108 (telemetría/deriva angular) integrados al libro ES/EN; reparación de `qang.qacoustics`, `qang.qtelemetry` y verificadores `tools/verify_cap107.py`/`verify_cap108.py`. Sin física validada nueva: ambos capítulos son `modelado teórico exploratorio / unverified`.
- **Clasificación:** 107 y 108 = `modelado teórico exploratorio / unverified`; sin audio real, telemetría real, hardware ni ventaja demostrada. Se corrige el error previo de `qjax106`: no hay ventaja metrológica; la auditoría/representación no es ganancia física.
- **Archivos tocados:** `qang/{qacoustics,qtelemetry}.py`, `tests/{test_qacoustics,test_qtelemetry}.py`, `tools/verify_cap{107,108}.py`, `experiments/p{8_acoustics,9_telemetry}_qg_smoke.py`, `book/{es,en}/qjax107.qmd`, `book/{es,en}/qjax108.qmd`, `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `book/{es,en}/figuras/causal/dag_qjax10{7,8}.svg`, `ESTADO.md`.
- **Bugs corregidos:** indentation de 4 funciones en `qacoustics`; ausencia de `sys.path.insert(ROOT)` en verificadores; `symmetry_residual` devolvía complemento incorrecto; `telemetry_to_angles` fallaba con arrays vacíos; ausencia de tests para módulos nuevos.

## Verificación (2026-12-21)
- Targeted: `pytest -q --tb=short tests/test_qacoustics.py tests/test_qtelemetry.py` → **7 passed**; `ruff check --output-format=concise` limpio en código/scripts/tests tocados.
- Smoke 107: `python experiments/p8_acoustics_qg_smoke.py --seed 42 --n 1024` → backend `numpy-rng+numpy-fft`, `roundtrip_max_err=1.88353e-30`, `kept_fraction=0.00389864`, `snr_raw_db=33.1732`, `snr_qang_sym_db=35.4406`, `snr_wiener_db=34.0619`, `mean_qg_z_clean=2.66628`. Identidad exacta: `qg_z=1000*p`; filtro = umbral clásico; **sin ventaja**.
- Smoke 108: `python experiments/p9_telemetry_qg_smoke.py --seeds 0 1 2 --n 512` → backend `numpy-rng`, `drift_nominal_rad` media `0.119852` (desvío `0.00815306`, varianza `6.64723e-05`), `drift_fault_rad` media `0.301516` (desvío `0.0108371`, varianza `0.000117443`), `z_fault` media `0.347348`; **sin FPR/TPR**, sin detección superior demostrada.
- Verificadores: `python tools/verify_cap107.py` → `OK (unverified on real hardware/audio datasets)`; `python tools/verify_cap108.py` → `OK (unverified on real telemetry/hardware)`.
- Libro: `check_indices` OK (108/108 cap., 14/14 apéndices); `check_book_parity` OK (102 cap., 2746 refs); `check_book_api` 0 desajustes (316 bloques, 2647 llamadas); `check_book_math` OK; `audit_causal` ES 108 bloques/0 observaciones; EN 108 bloques con 1 observación preexistente (`qjax106:svg-stem`); `check_translation --source es --target en --only qjax107 qjax108` OK (2/2, 0 diferencias). SVG 107/108 ES/EN generados con `marker-end`.
- Suite completa: `pytest -q --tb=short` → **1977 passed, 31 skipped** en 2382.62 s (0:39:42), `PYTEST_EXIT=0`. Render Quarto HTML ES → **125/125**, EN → **125/125**, sin errores; `_book/` git-ignorado.

## Pendientes
- Suite completa `pytest -q --tb=short` y render Quarto ES/EN antes del cierre final del commit/push.
- Revisar observación preexistente `qjax106:svg-stem` en auditoría causal EN (no introducida en este bloque).
- Para reclamar ventaja en 107: PESQ/STOI, corpus real, igualdad de recursos y hardware si el mecanismo llegara a ser cuántico.
- Para reclamar ventaja en 108: series etiquetadas, barrido FPR/TPR, normalización invariante a ganancia y validación en sensor objetivo.
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
- `[2026-12-18]`: Auditoría causal transversal cap. 103 y paridad ES/EN.
- `[2026-12-17]`: Cap. 102 (`qang.qbh`) exploratorio / `unverified`.
