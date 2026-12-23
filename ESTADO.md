# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-23 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Grupo 1 (áreas sin aplicar `qang`), cuarto bloque: **ciencias de la Tierra E3** verificado `sin qang` vs. `con qang` sobre `qang.qseismo` en `book/{es,en}/qjax114.qmd` (cap. 114 nuevo; corrige el inventario de `apendice_h`, que declaraba E3 sin API de dominio); bloques previos: naturaleza N1–N4 (cap. 113, commit `555a53e`), fluidos F1–F4 (cap. 112, `4fb3ced`) y cap. 55 (`99cef7b`).
- **Clasificación:** `simulación física estándar / exact` en conversiones $qg_Z$/$m\text{-}qg$ y presupuesto de disparos, `simulado` en diferencias finitas; geofísica real `sin_verificar` (sin inversión, datos ni hardware); `no gain`, cero `measured_gain`.
- **Archivos tocados en este bloque:** `tools/verify_domain_tierra_e3.py`, `tests/test_verify_domain_tierra_e3.py`, `book/{es,en}/qjax114.qmd`, `book/{es,en}/figuras/causal/dag_qjax114.svg`, `book/{es,en}/_{quarto.yml}` (agregado cap. 114), `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`, `book/INDICE_MAESTRO_{ES,EN}.md`, `ESTADO.md`.
- **Métricas resumen:** `backend=python-numpy`, `seed=175004`, `total_max_gap=0.000e+00`, `CFL=0.200000`, `N_delta(10 m-qg, qg=0.5)=7500`; `disp_error_mqg` media `12.558631`/desvío `10.931190`/varianza `1.194909e+02`; `abs_err_disp` media `1.192e−06`/desvío `1.032e−06`/varianza `1.066e−12`; `sigma_mqg` media `8.169785`/desvío `1.804054`/varianza `3.254612e+00`.
- **Verificación previa (commits `b8a21f4`, `b447107`, `99cef7b`, `4fb3ced`, `555a53e`):** cap. 55 `T17–T26`, fluidos F1–F4 (`1.110e−16`), naturaleza N1–N4 (`1.612e−12`); suite completa **1995 passed, 31 skipped** (1922.90s).

## Verificación (2026-12-23)
- `python tools/verify_domain_tierra_e3.py` → `OK (exact re-expression; no measured gain)`; `pytest -q --tb=short tests/test_verify_domain_tierra_e3.py` → **4 passed**; `ruff` limpio.
- Libro: `check_indices` (114/114 cap., 14/14 apéndices), `check_book_api` (322 bloques/2675 llamadas/0 desajustes), `check_book_math`, `check_book_parity` (108 cap., 2847 refs), `check_baselines` (10 dominios/0 ganancias medidas), `check_translation --target en --only qjax114`, `audit_causal` ES/EN 114/114 sin flags, `audit_causal_semantic` 106/114 sin flags (8 exenciones previas), render Quarto ES/EN `qjax114` 2/2 OK.

## Verificación (2026-12-22)
- `python tools/verify_cap55.py` → `OK (deterministic re-expression; no measured gain)`; `pytest -q --tb=short tests/test_verify_cap55.py` → **6 passed**; `ruff` limpio.
- Libro: `audit_causal` ES/EN 111 bloques/0 observaciones; `audit_causal_semantic` 103/111 sin flags (8 exenciones); `check_book_api` 322 bloques/2675 llamadas/0 desajustes; `check_book_math`, `check_indices` (111/111 cap., 14/14 apéndices), `check_book_parity` (105 cap., 2770 refs), `check_translation --only qjax55` y render Quarto ES/EN `qjax55` 2/2 OK.
- Bloques Python ES: 73 OK / 0 FAIL / 3 TIMEOUT tras correcciones; targeted `qjax47:20`, `qjax89:227`, `qjax90:24` OK en ES y EN.
- `tools/verify_cap36.py` OK; `pytest -q --tb=short tests/test_qarch.py tests/test_qdynamics.py tests/test_qmetro.py tests/test_qchem.py` → **13 passed**; suite completa `pytest -q --tb=short` → **1995 passed, 31 skipped** (1922.90s).
- Render Quarto de los 12 capítulos modificados (ES/EN) → 12/12 OK; `ruff check --output-format=concise qang/qarch.py` limpio (`qang/qdynamics.py` conserva 2 avisos preexistentes).

## Pendientes
- Resto del grupo 1: SLAM (`qjax43.qmd:150`, `apendice_h.qmd:143`), con contraste `sin qang`/`con qang`.
- Confirmar render EN completo del libro y limpiar `.html` huérfanos de intentos previos.
- Backlog 🔬 `3.1–3.4` (Householder, Grover como reflexión y fórmula de transición).
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-23]`: Grupo 1 / ciencias de la Tierra E3 (cap. 114): `verify_domain_tierra_e3.py` + tests sobre `qang.qseismo`, corrección de inventario en apéndice H, ES/EN, DAGs e índices; `total_max_gap=0.000e+00`, sin `measured_gain`.
- `[2026-12-23]`: Grupo 1 / naturaleza N1–N4 (cap. 113): `verify_domain_naturaleza.py` + tests, contraste `sin qang`/`con qang`, ES/EN, DAGs e índices; `total_max_gap=1.612e−12`, sin `measured_gain`.
- `[2026-12-23]`: Grupo 1 / fluidos F1–F4 (cap. 112): `verify_domain_fluidos.py` + tests, contraste `sin qang`/`con qang`, ES/EN, DAGs e índices; `total_max_gap=1.110e−16`, sin `measured_gain`.
- `[2026-12-22]`: Grupo 1 / cap. 55 (`T17–T26`): `verify_cap55.py` + tests, contraste `sin qang`/`con qang`, ES/EN e índices.
- `[2026-12-22]`: Auditoría de demostración teórica/DAGs: corrección $F_Q/T$ y bloques no ejecutables en ES/EN; SVG EN regenerado; BOM tolerado en `qang.qarch.py`.
- `[2026-12-21]`: Cap. 110 (U3_qang) integrado ES/EN; commit `638b8e1`; 110/110 capítulos.
- `[2026-12-21]`: Cap. 109 (decibelio) integrado ES/EN; commit `fb2d894`; 109/109 capítulos.
- `[2026-12-21]`: Caps. 107/108 integrados ES/EN; `1977 passed, 31 skipped`; render 125/125; commit `506dd85`.
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
