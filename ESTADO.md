# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-22 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Auditoría y corrección de la demostración teórica y los DAGs del libro (`book/es` canónico + `book/en`), sin nuevos resultados experimentales.
- **Clasificación:** correcciones sobre `simulación física estándar / exact` (caps. 47, 89, 90, 102, 103, 106, 109–111) y sobre documentación de `F_Q/T` (informe/notas); sin hardware ni datos reales.
- **Archivos tocados en este bloque:** `book/{es,en}/qjax{47,89,90,102,103,106}.qmd`, `book/en/figuras/causal/dag_qjax106.svg`, `reports/Ventaja de qang en cuantimetría.md`, `research_notes/Ventaja de qang en cuantimetría/teoria_cuantimetria.md`, `qang/qarch.py`, `qang/qdynamics.py`, `ESTADO.md`.
- **Correcciones clave:** $T^*_{\rm GHZ}=T_2/(2n)$, $T^*_{\rm prod}=T_2/2$ maximizan $F_Q/T$ con máximo $nT_2/(2e)$ (no $nT_2/(4e)$); $\Delta\varphi_{\mathrm{qga}}$ diferencial en cap. 102; matriz causal extendida a caps. 103–111; `qjax106` rotulado como pre-registro no identificado; SVG EN regenerado; bloques ejecutables corregidos (`sdk=`, `import numpy`/longitud $2^n$, `import torch`+semilla); `utf-8-sig` en `qang.qarch.py` y docstring `θ en radianes` en `qang.qdynamics.py`.

## Verificación (2026-12-22)
- Libro: `audit_causal` ES/EN 111 bloques/0 observaciones; `audit_causal_semantic` 102/111 sin flags (9 exenciones metodológicas); `check_book_api` 322 bloques/2675 llamadas/0 desajustes; `check_book_math`, `check_indices` (111/111 cap., 14/14 apéndices) y `check_book_parity` (105 cap., 2758 refs) OK.
- Bloques Python ES: 73 OK / 0 FAIL / 3 TIMEOUT tras correcciones; targeted `qjax47:20`, `qjax89:227`, `qjax90:24` OK en ES y EN.
- `tools/verify_cap36.py` OK; `pytest -q --tb=short tests/test_qarch.py tests/test_qdynamics.py tests/test_qmetro.py tests/test_qchem.py` → **13 passed**; suite completa en background.
- Render Quarto de los 12 capítulos modificados (ES/EN) → 12/12 OK; `ruff check --output-format=concise qang/qarch.py` limpio (`qang/qdynamics.py` conserva 2 avisos preexistentes).

## Pendientes
- Registrar resultado de la suite completa lanzada en background.
- Confirmar render EN completo del libro y limpiar `.html` huérfanos de intentos previos.
- Próximo renglón del backlog: `3.1–3.4` (Householder, Grover como reflexión y fórmula de transición), marcado 🔬.
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-22]`: Auditoría de demostración teórica/DAGs: corrección $F_Q/T$ y bloques no ejecutables en ES/EN; SVG EN regenerado; BOM tolerado en `qang.qarch.py`.
- `[2026-12-21]`: Cap. 110 (U3_qang) integrado ES/EN; commit `638b8e1`; 110/110 capítulos.
- `[2026-12-21]`: Cap. 109 (decibelio) integrado ES/EN; commit `fb2d894`; 109/109 capítulos.
- `[2026-12-21]`: Caps. 107/108 integrados ES/EN; `1977 passed, 31 skipped`; render 125/125; commit `506dd85`.
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
