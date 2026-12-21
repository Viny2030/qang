# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-21 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Cap. 110 (`qjax110`) cierra los renglones 2.2–2.3 (`U3_qang` y su verificación) con `qang.qu3g`: forma algebraica en $q=qg_Z$ frente a la parametrización $\theta=\arccos q$, e identidad $m_{\mathrm{out}}=q\,m_{\mathrm{in}}$. Cap. 109 (decibelio) quedó cerrado y pusheado en `fb2d894`.
- **Clasificación:** Caps. 109/110 = `simulación física estándar / exact`; identidades algebraicas, sin ventaja. 107/108 = `modelado teórico exploratorio / unverified`; sin audio/telemetría real, hardware ni ventaja demostrada.
- **Archivos tocados en este bloque:** `qang/qu3g.py`, `tests/test_qu3g.py`, `tools/verify_cap110.py`, `experiments/p11_u3_qg_smoke.py`, `book/{es,en}/qjax110.qmd`, `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `book/{es,en}/figuras/causal/dag_qjax110.svg`, `ESTADO.md`.
- **Contraste exigido:** toda fila cerrada incluye `sin qang` vs. `con qang` e inferencia causal con DAG; cap. 110 cumple ambos. Renglones 2.2–2.3 marcados como cerrados en cap. 110.

## Verificación (2026-12-21)
- Targeted: `pytest -q --tb=short tests/test_qu3g.py` → **6 passed**; `ruff check --output-format=concise` limpio en módulo, test, verificador y smoke.
- Smoke 110: `python experiments/p11_u3_qg_smoke.py --q -1 -0.5 0 0.5 1` → backend `python-numpy`, `seed=N/A`, 20 puntos, `gap_mean=3.922047e−17`, `gap_std=5.429493e−17`, `gap_var=2.947939e−33`, `gap_max=1.570092e−16`, `algebra_gap_max=0`; $m_{\mathrm{in}}=500$ → $m_{\mathrm{out}}\in\{-500,-250,0,+250,+500\}$.
- Verificador: `python tools/verify_cap110.py` → `OK (exact algebra; no quantum advantage)`; rejilla 36 puntos, `gap_mean=2.178915e−17`, `gap_std=4.491723e−17`, `gap_var=2.017557e−33`, `gap_max=1.570092e−16`, `m_gap_max=2.56e−13`; compuertas `I=0`, `X=Z=1.22e−16`, `H=1.41e−16`.
- Libro: `check_indices` OK (**110/110** cap., 14/14 apéndices); `check_book_parity` OK (104 cap., 2754 refs); `check_book_api` 0 desajustes (320 bloques, 2665 llamadas); `check_book_math` OK; `audit_causal` ES 110 bloques/0 observaciones, EN 110 bloques con 1 observación preexistente (`qjax106:svg-stem`); `check_translation --source es --target en --only qjax110` OK (1/1, 0 diferencias). SVG 110 ES/EN generados.
- Suite completa (incluye tests nuevos) y render Quarto ES/EN: en curso en background; se registran al finalizar antes del commit/push.

## Pendientes
- Confirmar suite completa y render Quarto ES/EN del presente bloque antes de commitear.
- Revisar observación preexistente `qjax106:svg-stem` en auditoría causal EN (no introducida en este bloque).
- Próximo renglón del backlog: `2.4 U3_qang` generalización a qudits con Gell-Mann (marcado 🔬, sin verificación).
- Para reclamar ventaja en 107: PESQ/STOI, corpus real, igualdad de recursos y hardware si el mecanismo llegara a ser cuántico.
- Para reclamar ventaja en 108: series etiquetadas, barrido FPR/TPR, normalización invariante a ganancia y validación en sensor objetivo.
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-21]`: Cap. 109 (decibelio) integrado ES/EN; commit `fb2d894`; 109/109 capítulos; `verify_cap109` OK.
- `[2026-12-21]`: Caps. 107/108 integrados ES/EN; `1977 passed, 31 skipped`; render 125/125; commit `506dd85`.
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
- `[2026-12-18]`: Auditoría causal transversal cap. 103 y paridad ES/EN.
