# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-26 | **Rama:** `main`

## 2026-12-30 — revisión del libro (pausada)
- Hecho y subido a `main` hasta `ef1069bc`: correcciones de `docs/INFORME_REVISION_2026-12-30.md`.
- Sin commit: notas de la lectura 92–108 (informe y este archivo).
- CI de `ef1069bc` confirmado (Tests, Book y Pages).
- 2026-12-31, `main`: `qang.qbh.radius_qg` pasa a `1 − 2·rs/r` (horizonte en −1; `qg_Z(10 rs)=0.8`, `backend=numpy/exacto`, modelado teórico exploratorio / `unverified`); corregidos `qjax92`, `93`, `105` (ES/EN); leídos completos `109`–`125` (EN) sin errores.
- Leídos `1`–`80` (EN, 2026-12-31): errores puntuales corregidos en EN/ES; artefactos de desarrollo y fechas en español quitados; secciones ilegibles de `23`, `49`, `84` y `87` reescritas, igual que las listas densas de `83`, ver `docs/INFORME_REVISION_2026-12-30.md`.

## Pendientes del libro (archivados 2026-12-31)
- `qang.qv021_fronts.t04_drag_free_point_error`: ×1000 sobre un error ya en m-qg (20000 en vez de 20); corregido el 2027-01-02 en `qang.qv028_fronts` con prerregistro v028, no a ciegas (v021 sin cambios).
- `qjax10`: el tramo geodésico (θ,0)→(θ,Δφ) no sale de un pulso resonante de eje ecuatorial; resuelto el 2027-01-02 declarando en el cap. 10 que ese tramo requiere un pulso desintonizado (|Δ|/Ω_R=1.31; cifras sin cambios; simulación, sin hardware).
- Experimentos F: rótulo renombrado a «Prueba de codificación y lectura» (ES/EN, 2027-01-02, PR #12); falsar un modelo físico sigue pidiendo un dato medido independiente.
- Menores: apéndice N: 15 listas reescritas por idioma (2027-01-02); y los párrafos más densos de §N.8–§N.11 reescritos; la columna de integración de la tabla N.3 también quedó limpia (`ruff` E731 y `qang` de `.venv` resueltos el 2027-01-02).
- Ideas sin empezar: campos nuevos (informe §4).
- `qiskit-machine-learning` #1076: corregido en `main` (#1114, 2026-12-31), sin release posterior a 0.9.1; mantener el workaround de `qang_sampler_qnn` y al salir el release probarlo y decidir si se quita. El 2027-01-02 se vio que CI no instalaba `qiskit-machine-learning` (la prueba se omitía): se añade el extra `ml` al trabajo `test` y una prueba sin ruido con `initial_layout=[20..24]` contra `WeightQNN`. Local: 5 passed; sin el workaround fallan las 2 pruebas de dispositivo (backend `FakeSherbrooke`/Aer MPS, `seed=1`, simulación). Con ruido, ese layout retiene 0.42 en peso 1 frente a 0.72 del automático.

## Estado Actual
- **Apéndices (2027-01-02):** `make_appendices.py` → `make_apendice_h.py` → `update_appendices.py` reproduce el texto guardado (texto a mano en `tools/appendix_manual.json`). Quedan guardados tal cual, sin corregir: la tabla del libro de cuentas en H inglés quedó en inglés el 2027-01-02 (251 filas tomadas de los capítulos EN, 12 sin texto que traducir); las filas no salen ya de los capítulos; las tablas de H agregan `p3_shot_grad_qg_local` (las 9 submedidas omitidas se incorporaron el 2027-01-02); `m.decision[0]` en el código inglés quedó corregido a `[1]` el 2027-01-02.
- **Aprendizaje de hamiltonianos (2027-01-02):** prototipo en `experiments/p4_ham_learning_qg_sweep.py` + `tests/test_p4_ham_learning.py` (4 passed), sin capítulo. `simulación física estándar`, `backend=numpy exacto + multinomial`, `seed=176002`, 500 réplicas, J=(1.0, 0.7), N=4000: RMSE máxima verosimilitud 0.0338 (cota 0.0335), momentos `qg` locales 0.0380 (cota 0.0375). Los momentos pierden ~12 %; `no gain`.
- **Óptica (2027-01-02):** prototipo SWAP test / HOM en `experiments/p3_hom_swap_qg_sweep.py` + `tests/test_p3_hom_swap.py` (9 passed); capítulo 126 ES/EN (`book/*/qjax126.qmd`, parte XXXVII). `simulación física estándar`, `backend=numpy binomial`, `seed=176001`, 13000 disparos, e01=0.03, e10=0.02, 2000 réplicas. Con el valle calibrado (M=0.9) la lectura directa da desvío 0.0050 (var 2.5e-05) y el ajuste 0.0148 (var 2.2e-04); con error de posición 0.5 anchuras la directa se sesga -0.199 y el ajuste -0.0006. Con 3 retardos (-0.7, 0, 0.7; 25/50/25 %) el ajuste baja a desvío 0.0073 con valle calibrado y 0.0090 con error 0.5, sin sesgo apreciable (frente a 0.0147 uniforme): la ventaja de la lectura directa es ~1.5x, no 3x. Diseño elegido a mano entre pocos, no óptimo demostrado. No es ganancia de `qang`: sin `measured_gain`.
- **Dominio / Módulo (2026-12-26):** Bloques 5–12 de Transformer cuántico exploratorio en `qang.qtransformer`: `sector_attention_qg`, `multihead_sector_attention_qg`, `positional_phase_qga`, `QTransformerEncoder`, `temporal_q_transformer`, `trainability_diagnostics`, `robust_inference_pipeline`, `preregistered_gain_protocol`. Bloques 1–4 validados en cap. 117 (`72e74a77`). Sin dataset, sensores ni hardware; sectores peso $k$ clásicamente simulables. `modelado teórico exploratorio / unverified`, cero `measured_gain`.
- **Archivos tocados (2026-12-26):** `qang/qtransformer.py`, `tools/verify_qtransformer.py`, `tests/test_qtransformer.py`, `book/{es,en}/qjax118.qmd`, `book/{es,en}/figuras/causal/dag_qjax118.svg`, `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `ESTADO.md`.
- **Métricas resumen (2026-12-26):** `backend=python-numpy`, `seed=175006`, `total_max_gap=4.441e−12`; sector `kept=0.920000`, `leakage=0.080000`, `H=1.496555`; multihead `H=1.036448`, `qg_ZZ=0.178707`, `shot_budget=1.178e+03`; fase `berry_qga(media=700.000)`; encoder `qg(media=0.600000, desvío=0.227870, varianza=5.192485e−02)`, `kept_fraction=0.606355`, `gap_F4=2.220e−16`, `gap_raw=0.279513`; temporal `rmse=1.306890`, `phase_drift_qga=250.039`; entrenabilidad `fd_gap=4.441e−12`, `grad_var=3.737e−06`, `grad_sq_sum=6.130e−05`; robusto `media=0.600000`, `desvío=0.271151`, `varianza=7.352302e−02`, `gap_qang=0.174595`, `gap_raw=0.624743`, `alloc=4000`; protocolo `decision=sin_datos`, `measured_gain=0.0`.
- **Verificación (2026-12-26):** `python tools/verify_qtransformer.py` OK; `pytest -q --tb=short tests/test_qtransformer.py` → **19 passed**; `ruff` limpio; `check_indices` (118/118), `check_book_api` (2476 llamadas/0 desajustes), `check_book_math`, `check_book_parity`, `check_baselines`, `check_translation --only qjax118`, `audit_causal` sin observaciones para qjax118, `quarto render` ES/EN qjax118 OK.
- **Dominio / Módulo (previo):** Grupo 1 cerrado: quinto bloque **SLAM** (`quantum_slam` pre-registrado) con contraste `sin qang` vs. `con qang` sobre juguete en `book/{es,en}/qjax115.qmd` (cap. 115 nuevo; `slam_api=false`); bloques previos: Tierra E3 sobre `qang.qseismo` (cap. 114, `abc8569`), naturaleza N1–N4 (cap. 113, `555a53e`), fluidos F1–F4 (cap. 112, `4fb3ced`) y cap. 55 (`99cef7b`). Corrección CI: `pytest.importorskip` para `jax`/`torch`/`pennylane` en `tests/test_verify_cap55.py`, `test_verify_domain_fluidos.py`, `test_verify_domain_naturaleza.py`, `test_verify_domain_slam.py` (extras `jax`/`torch` fuera de `.[all]`).
- **Clasificación:** `modelado teórico exploratorio / unverified` para SLAM (`exact` solo en identidades del juguete `qang.qrobot`/`qang.qstring`); Tierra E3 `simulación física estándar / exact` (`simulado` en diferencias finitas); sin sensores, dataset ni hardware; `no gain`, cero `measured_gain`.
- **Archivos tocados en este bloque:** `tools/verify_domain_slam.py`, `tests/test_verify_domain_slam.py`, `book/{es,en}/qjax115.qmd`, `book/{es,en}/figuras/causal/dag_qjax115.svg`, `book/{es,en}/_{quarto.yml}` (agregado cap. 115), `book/{es,en}/qjax43.qmd`, `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`, `book/INDICE_MAESTRO_{ES,EN}.md`, `tests/test_verify_cap55.py`, `tests/test_verify_domain_fluidos.py`, `tests/test_verify_domain_naturaleza.py`, `ESTADO.md`.
- **Métricas resumen:** `backend=python-numpy`, `seed=175005`, `total_max_gap=2.220e−16`, `slam_api=false`, `N=256`, $M\in\{1,2,3,4\}$, `k*=(12,8,7,6)`, cociente media `8.694310`/desvío `1.044296`/varianza `1.090555e+00`, `ceguera_exacta=True`. E3 (`seed=175004`): `total_max_gap=0.000e+00`, `N_delta(10 m-qg)=7500`.
- **Verificación previa (commits `b8a21f4`, `b447107`, `99cef7b`, `4fb3ced`, `555a53e`, `abc8569`):** cap. 55, fluidos F1–F4 (`1.110e−16`), naturaleza N1–N4 (`1.612e−12`), Tierra E3 (`0.000e+00`); suite completa **1995 passed, 31 skipped** (1922.90s).

## Verificación (2026-12-23)
- `python tools/verify_domain_slam.py` → `OK (exact toy identities; SLAM unverified; no measured gain)`; `pytest -q --tb=short tests/test_verify_cap55.py tests/test_verify_domain_fluidos.py tests/test_verify_domain_naturaleza.py tests/test_verify_domain_tierra_e3.py tests/test_verify_domain_slam.py` → **28 passed**; recolección simulada sin `jax`/`torch`/`pennylane` → **4 tests** (solo E3); `ruff` limpio.
- Libro: `check_indices` (115/115 cap., 14/14 apéndices), `check_book_api` (322 bloques/2675 llamadas/0 desajustes), `check_book_math`, `check_book_parity` (109 cap., 2871 refs), `check_baselines` (10 dominios/0 ganancias medidas), `check_translation --target en --only qjax115`, `audit_causal` ES/EN 115/115 sin flags, `audit_causal_semantic` 107/115 sin flags (8 exenciones previas), render Quarto ES/EN `qjax115` 2/2 OK.

## Verificación (2026-12-22)
- `python tools/verify_cap55.py` → `OK (deterministic re-expression; no measured gain)`; `pytest -q --tb=short tests/test_verify_cap55.py` → **6 passed**; `ruff` limpio.
- Libro: `audit_causal` ES/EN 111 bloques/0 observaciones; `audit_causal_semantic` 103/111 sin flags (8 exenciones); `check_book_api` 322 bloques/2675 llamadas/0 desajustes; `check_book_math`, `check_indices` (111/111 cap., 14/14 apéndices), `check_book_parity` (105 cap., 2770 refs), `check_translation --only qjax55` y render Quarto ES/EN `qjax55` 2/2 OK.
- Bloques Python ES: 73 OK / 0 FAIL / 3 TIMEOUT tras correcciones; targeted `qjax47:20`, `qjax89:227`, `qjax90:24` OK en ES y EN.
- `tools/verify_cap36.py` OK; `pytest -q --tb=short tests/test_qarch.py tests/test_qdynamics.py tests/test_qmetro.py tests/test_qchem.py` → **13 passed**; suite completa `pytest -q --tb=short` → **1995 passed, 31 skipped** (1922.90s).
- Render Quarto de los 12 capítulos modificados (ES/EN) → 12/12 OK; `ruff check --output-format=concise qang/qarch.py` limpio (`qang/qdynamics.py` conserva 2 avisos preexistentes).

## Revisión 2026-12-30 (sin cambios de código ni de libro)
- Sobre copia del árbol: `pytest` 2212 passed / 30 skipped; 158/158 `verify_*.py`; 145 bloques de `book/en` ejecutan (`simulación`, sin hardware).
- Informe: `docs/INFORME_REVISION_2026-12-30.md` (bug de rango en `algebra.transition_probability`, referencias de capítulo erradas en EN, criterio de experimentos F, campos sin cubrir `unverified`).
- Correcciones aplicadas sin commit: rango en `algebra.transition_probability` (+ prueba), numeración y enlaces del libro, apéndice H, fecha e índice del PDF. PDF EN renderizado (sin figuras SVG): portada e índice bien. Pendiente: criterio de experimentos F, revisión manual desde el cap. 25. Romanos repetidos ya corregidos.

## Pendientes
- Confirmar render EN completo del libro y limpiar `.html` huérfanos de intentos previos.
- Backlog 🔬 `3.1–3.4` (Householder, Grover como reflexión y fórmula de transición).
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-26]`: Transformer cuántico exploratorio bloques 1–12 (`qang.qtransformer`, caps. 117 y 118 ES/EN): embedding qga, QLinearRBS, kernel/QSP attention, sectores Hamming, multi-head, fase posicional, encoder, temporal, entrenabilidad, pipeline robusto y protocolo falsable; 19 passed, `total_max_gap=4.441e−12`, `unverified`, `measured_gain=0`. Próximo: dataset real / ruido de hardware y prerregistro confirmado para cualquier ganancia.
- `[2026-12-23]`: Grupo 1 cerrado / SLAM (cap. 115): `verify_domain_slam.py` + tests, contraste juguete `sin qang`/`con qang`, `slam_api=false`, ES/EN, DAGs e índices; `total_max_gap=2.220e−16`, `unverified`, sin `measured_gain`. Corrección CI `importorskip` en 4 test files.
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
