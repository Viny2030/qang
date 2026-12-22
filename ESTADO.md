# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-22 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Grupo 1 (áreas sin aplicar `qang`), primer bloque: cap. 55 (`T17–T26`) verificado `sin qang` vs. `con qang` en `book/{es,en}/qjax55.qmd`.
- **Clasificación:** `simulación física estándar / exact` como identidad de reexpresión en `qg_Z`/`m-qg`/`qga`; parámetros físicos declarados siguen `sin_verificar` (sin Hamiltonianos, dataset ni hardware); T20/T22/T24/T26 `no gain`, cero `measured_gain`.
- **Archivos tocados en este bloque:** `tools/verify_cap55.py`, `tests/test_verify_cap55.py`, `book/{es,en}/qjax55.qmd`, `book/INDICE_MAESTRO_{ES,EN}.md`, `ESTADO.md`.
- **Métricas resumen:** `backend=python-math`, `seed=N/A`, 10 frentes, `sin_qang_vs_con_qang_max_gap=0.000e+00`; `qg_Z` media `0.189883`, desvío `0.569624`, varianza `3.244712e−01`; T24 `qg_Z=0.950000`, `sigma_mqg(1e7)=0.098742`; T20 `affine_gap` media `6.939e−17`.
- **Verificación previa (commit `b8a21f4`, `b447107`):** corrección $F_Q/T$ (`nT_2/(2e)`), SVG EN `qjax106`, bloques `qjax47/89/90`, BOM en `qang.qarch.py`; suite completa **1995 passed, 31 skipped** (1922.90s).

## Verificación (2026-12-22)
- `python tools/verify_cap55.py` → `OK (deterministic re-expression; no measured gain)`; `pytest -q --tb=short tests/test_verify_cap55.py` → **6 passed**; `ruff` limpio.
- Libro: `audit_causal` ES/EN 111 bloques/0 observaciones; `audit_causal_semantic` 103/111 sin flags (8 exenciones); `check_book_api` 322 bloques/2675 llamadas/0 desajustes; `check_book_math`, `check_indices` (111/111 cap., 14/14 apéndices), `check_book_parity` (105 cap., 2770 refs), `check_translation --only qjax55` y render Quarto ES/EN `qjax55` 2/2 OK.
- Bloques Python ES: 73 OK / 0 FAIL / 3 TIMEOUT tras correcciones; targeted `qjax47:20`, `qjax89:227`, `qjax90:24` OK en ES y EN.
- `tools/verify_cap36.py` OK; `pytest -q --tb=short tests/test_qarch.py tests/test_qdynamics.py tests/test_qmetro.py tests/test_qchem.py` → **13 passed**; suite completa `pytest -q --tb=short` → **1995 passed, 31 skipped** (1922.90s).
- Render Quarto de los 12 capítulos modificados (ES/EN) → 12/12 OK; `ruff check --output-format=concise qang/qarch.py` limpio (`qang/qdynamics.py` conserva 2 avisos preexistentes).

## Pendientes
- Resto del grupo 1: fluidos F1–F4, ciencias de la Tierra E3, naturaleza N1–N4 (`apendice_h.qmd:146–148`) y SLAM (`qjax43.qmd:150`), con contraste `sin qang`/`con qang`.
- Confirmar render EN completo del libro y limpiar `.html` huérfanos de intentos previos.
- Backlog 🔬 `3.1–3.4` (Householder, Grover como reflexión y fórmula de transición).
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-22]`: Grupo 1 / cap. 55 (`T17–T26`): `verify_cap55.py` + tests, contraste `sin qang`/`con qang`, ES/EN e índices.
- `[2026-12-22]`: Auditoría de demostración teórica/DAGs: corrección $F_Q/T$ y bloques no ejecutables en ES/EN; SVG EN regenerado; BOM tolerado en `qang.qarch.py`.
- `[2026-12-21]`: Cap. 110 (U3_qang) integrado ES/EN; commit `638b8e1`; 110/110 capítulos.
- `[2026-12-21]`: Cap. 109 (decibelio) integrado ES/EN; commit `fb2d894`; 109/109 capítulos.
- `[2026-12-21]`: Caps. 107/108 integrados ES/EN; `1977 passed, 31 skipped`; render 125/125; commit `506dd85`.
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
