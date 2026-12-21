# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-21 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Cap. 109 (`qjax109`) cierra el renglón «analogía del decibelio» del Cap. 1 con álgebra determinista (`qang.qdecibel`). Caps. 107/108 permanecen integrados como `modelado teórico exploratorio / unverified`.
- **Clasificación:** Cap. 109 = `simulación física estándar / exact`; convención operativa, sin ventaja. 107/108 = `modelado teórico exploratorio / unverified`; sin audio/telemetría real, hardware ni ventaja demostrada.
- **Archivos tocados en este bloque:** `qang/qdecibel.py`, `tests/test_qdecibel.py`, `tools/verify_cap109.py`, `experiments/p10_decibel_qg_smoke.py`, `book/{es,en}/qjax109.qmd`, `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `book/{es,en}/figuras/causal/dag_qjax109.svg`, `ESTADO.md`.
- **Contraste exigido:** toda fila cerrada incluye `sin qang` vs. `con qang` e inferencia causal con DAG; cap. 109 cumple ambos. Renglón 1.1 del índice marcado como cerrado en cap. 109.

## Verificación (2026-12-21)
- Targeted: `pytest -q --tb=short tests/test_qdecibel.py` → **5 passed**; `ruff check --output-format=concise` limpio en módulo, test, verificador y smoke.
- Smoke 109: `python experiments/p10_decibel_qg_smoke.py --p0 0.25 0.5 0.75` → backend `python-math`, `seed=N/A`, `product=0.36`, `db_gain=-4.436975` dB; `delta_m_mqg` media `−640`, desvío `261.279`, varianza `68266.7`; `delta_theta_rad` media `0.711301`; `staged_residual=0.00e+00`. Identidad: dB input-independiente vs. m-qg lineal en `p0` y telescópica; **sin ventaja**.
- Verificador: `python tools/verify_cap109.py` → `OK (exact algebra; no quantum advantage)`; `db_roundtrip_err=5.55e-17`.
- Libro: `check_indices` OK (**109/109** cap., 14/14 apéndices); `check_book_parity` OK (103 cap., 2746 refs); `check_book_api` 0 desajustes (318 bloques, 2657 llamadas); `check_book_math` OK; `audit_causal` ES 109 bloques/0 observaciones, EN 109 bloques con 1 observación preexistente (`qjax106:svg-stem`); `check_translation --source es --target en --only qjax109` OK (1/1, 0 diferencias). SVG 109 ES/EN generados.
- Suite completa y render Quarto ES/EN: en curso en background; se registran al finalizar antes del commit/push.

## Pendientes
- Confirmar suite completa y render Quarto ES/EN del presente bloque; limpiar HTML/`site_libs` generados por el render antes de commitear.
- Revisar observación preexistente `qjax106:svg-stem` en auditoría causal EN (no introducida en este bloque).
- Próximo renglón del backlog: `2.2 U3_qang` y su verificación.
- Para reclamar ventaja en 107: PESQ/STOI, corpus real, igualdad de recursos y hardware si el mecanismo llegara a ser cuántico.
- Para reclamar ventaja en 108: series etiquetadas, barrido FPR/TPR, normalización invariante a ganancia y validación en sensor objetivo.
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-21]`: Caps. 107/108 integrados ES/EN; `1977 passed, 31 skipped`; render 125/125; commit `506dd85`.
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
- `[2026-12-18]`: Auditoría causal transversal cap. 103 y paridad ES/EN.
