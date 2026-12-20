# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-20 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Comprobación smoke de áreas 1-9 (órbitas/viajes espaciales, sensores, metrología, satcom/QKD, atmósfera, océano, sismicidad, agujero negro exploratorio, Lindblad abierto) vía `tools/verify_areas_1_9.py`. Sin cambios de física/código de módulos; solo verificación + registro.
- **Clasificación:** 1-7 y 9 = **simulación física estándar**. 8 (`qang.qbh`) = **modelado teórico exploratorio / `unverified`** (sin datos reales/hardware/Kerr/Hawking).
- **Archivos tocados (esta sesión):** `tools/verify_areas_1_9.py` (nuevo), `book/{es,en}/qjax105.qmd` (nuevo), `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `book/{es,en}/figuras/causal/dag_qjax105.svg` (generados), `ESTADO.md`.
- **Cambios ajenos:** no detectados (`git status` limpio antes del cambio). Cap. 105 documenta los 9 areas y los hallazgos de validación; `unverified` sólo en área 8.

## Verificación (2026-12-20)
- Targeted: `pytest -q --tb=no tests/test_qorbit.py test_qsensors.py test_qmetro.py test_qinternet.py test_qtele.py test_qkd.py test_qatmos.py test_qocean.py test_qseismo.py test_qchronos.py test_qbh.py test_qopen.py test_qfluids.py` → **95 passed** (52.99 s).
- Smokes áreas 1-9: `python tools/verify_areas_1_9.py` → `VERIFY_AREAS_1_9: OK`.
  - orbit (std, numpy/exacto, seed=None, n_shots=10000): `max_abs_error_mqg=0.007143`, `phase_err_qga=0.011978`, `phase_shot_sigma_mqg=3.540227`.
  - sensors (std): `nv_radius_qg=0.975961`, `shot_sigma_mqg=3.122499`, `readout_corrected_mqg=936.842105`.
  - metrology (std, jax): `ramsey_fisher_phi=0.81`, `shots_resolve_1m_3sigma=104.042229`.
  - satcom_qkd (std): `bell_fidelity_demo=1.0`, `qber=0.0345`, `key_rate=0.71452`.
  - atmos/ocean/seismo (std, numpy/exacto): `mean_qg=-0.821226`; `eta0_qg=-0.000243,cfl=0.110736`; `cfl=0.1,peak_displacement_qg=-0.999998`.
  - black_hole (**exploratorio/unverified**, numpy/exacto, n_shots=10000): `rs_error_mqg=4.1e-05`, `shot_sigma_mqg=0.199978`.
  - open_lindblad (std, numpy-rk4): `qg_z=1.0`, `qg_s=0.0`.
- Checkers libro (tras cap. 105): `check_indices` OK (105/105 cap., 14/14 apéndices); `check_book_parity` OK (99 cap., 2704 refs); `check_book_api` 0 desajustes (310 bloques, 2647 llamadas); `check_book_math` OK; `audit_causal` 105/105 bloques ES/EN, 0 observaciones; `check_translation --source es --target en` OK (120/120, 0 diferencias); SVG `dag_qjax105.svg` ES/EN con aristas.
- Suite completa ejecutada: `.venv\Scripts\python.exe -m pytest -q --tb=short` → **1970 passed, 31 skipped** en 2000.57 s (0:33:20), `PYTEST_EXIT=0`. Log temporal: `%TEMP%\opencode\qang_pytest_full.log`.
- `ruff`: global `ruff 0.9.2` (no módulo en `.venv`). Archivos tocados: `ruff check --output-format=concise tools/verify_areas_1_9.py scripts/build_causal_dags.py` → **All checks passed** (`RUFF_EXIT=0`). Repo completo: **2044 errores preexistentes** (F401/E402/E701/E702/F841/E741; no corregidos, fuera de alcance).
- Render Quarto HTML local: `quarto render book/es --to html` → **122/122**, `QUARTO_ES_HTML_EXIT=0` → `_book/index.html`; `quarto render book/en --to html` → **122/122**, `QUARTO_EN_HTML_EXIT=0` → `_book/index.html`. Sin render PDF local (`rsvg-convert` ausente; CI instala `librsvg2-bin`).

## Auditoría de inferencia causal (2026-12-19)
- `python tools/audit_causal.py`: ES 120 cap. / 103 bloques / 99 DAG / 98 SVG con `marker-end` y sin LaTeX / **0 observaciones**; EN 120 cap. / **103 bloques** / 98 SVG (traducidos y regenerados) / **0 observaciones**. Paridad cerrada: `tools/translate_causal_en.py` tradujo resumen, 8 etiquetas, prosa y nodos Mermaid; `qjax103` EN alineado a `## Causal inference`. `tools/standardize_causal_labels.py` estandarizó las 8 etiquetas en 15 cap. por edición (`qjax07/09/12/15/19/23/28/29/73/87/97/98/99/100/101`) usando sólo texto ya declarado en el resumen; Mermaid/SVG intactos. Sin resultados empíricos nuevos.
- Chequeos: `ruff check --output-format=concise` limpio en `scripts/{build_causal_dags,link_causal_dags,_link_src}.py` y `tools/audit_causal.py`; `check_indices` 103/103; `check_book_parity`/`check_book_math`/`check_book_api` OK. Sin `pytest` completo: cambio sólo en scripts y SVG generados.
- Auditoría semántica (`tools/audit_causal_semantic.py`, informe git-ignorado): 103 cap. / 94 sin observaciones. 99 DAG acíclicos con Z exógena (`Z→T`, `Z→Y`), vía mediada `T→M→Y` y colisionador con ≥2 padres. Corregidos 5 DAG reales (`qjax24/25/26/27/34`): `C` estaba etiquetado `:::col` con una sola entrada (`Y→C`); se añadió `T→C` y se regeneraron sus SVG. Resto de flags son excepciones declaradas (5 sin DAG, qjax102 sin colisionador empírico) y 3 cap. sin token `qg` en todo el archivo (`qjax55/65/70`, pendiente de revisión de unidad).
- Clasificación: auditoría documental sobre `simulación física estándar`; qjax102 sigue `modelado teórico exploratorio / unverified` y sus aristas punteadas se conservan en el SVG.
- CI Book #243/#244 canceladas por `concurrency` y #245 falló en render PDF: `rsvg-convert` ausente al añadir los 98 SVG. Fix: `.github/workflows/book.yml` instala `librsvg2-bin` junto a `fonts-dejavu`. Book #246 (`50490093198`, commit `ac09f52`) **success** en 13m54s; `gh-pages` `43e947e` publica ES y EN con bloques y SVG (`es/qjax08.html`: Inferencia causal=3, dag=1; `en/qjax08.html`: Causal inference=2, dag=1). `check_translation --source es --target en` OK (118/118, 0 diferencias); `ruff` limpio en 6 scripts. Estandarización publicada: Book #247 (`50492800221`, commit `4233050`) **success** en 15m5s; `gh-pages` `f3b1541` (`en/qjax100.html`: `Collider / selection bias`=1, `internal to the model/simulation`=1, `select traces with clear arrival.`=1, dag=1). `audit_causal` ES/EN 0 observaciones. Próximo: decidir si `audit_causal` entra como gate y revisar `qjax55/65/70` (sin token `qg`).

## Frente nuevo: sistemas abiertos Lindblad (2026-12-19)
- **Dominio / Módulo:** `qang/qopen.py` (master equation RK4 + trayectorias Monte Carlo de 1 qubit) y `experiments/p7_lindblad_qg_smoke.py`. Campo ausente en libro/código (`Lindblad`, `master equation` = 0 hits); primera extensión fuera de los cinco dominios. Capítulo `qjax104` ES/EN + SVG derivados del Mermaid real; sin datos crudos ni hardware.
- **Clasificación:** simulación física estándar. Observable: `qg_Z=Tr(ρZ)`, `qg_S=H((1+qg_Z)/2)`, azimut en qga y `S(ρ)` separada. Amplitude damping cambia `qg_Z`; dephasing la deja intacta y aniquila la longitud transversal. `tests/test_qopen.py` 8 passed; `ruff` limpio. Smoke: seeds `0..2`, `n_shots=10000`, `qg_z=0.596207` (exacto `0.596207`, err `1.38e-12`), `qg_s=0.725705`, shots media `0.594000`, desvío `0.007275`, varianza `5.29e-05`; backend `numpy-rk4 + numpy-rng`. Libro: `audit_causal` 104/104 bloques y 0 observaciones por edición, `check_indices` 104/104, paridad/matemáticas/API y `check_translation` OK, SVG `dag_qjax104.svg` con `marker-end` en ES/EN. Suite completa: `1970 passed, 31 skipped` (1714.49 s). Commit `a1002c6`; vigilar Book tras push.

## Métricas Resumen
- **Backend / seeds:** `numpy/exacto`; verifies deterministas sin seed; sweeps con seeds `0..4`, `n_shots=10000`.
- **Cap. 101 (`verify_cap101`):** `contrast=0.854636`, `phase_error_qga=5.000000`, `qg_z_error_mqg=-26.844765`, `imag_time_error_mqg=-8.272380`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`, `max_abs_error_mqg=26.844765`.
- **Sweep Tiempo:** `phase_error_qga` media=4.45524, desvío=1.44920, varianza=2.10017; `qg_z_error_mqg` media=−23.92.
- **Sweep Agua:** `phase_error_qga` media=19.2613, desvío=0.595399; `celerity_error_mqg` media=2.14972; `max_abs_error_mqg` media=2.88634.
- **Sweep Espacio:** `phase_err_qga` media=103.362, desvío=0.595399; `max_abs_error_mqg` media=0.0580949; `phase_shot_sigma_mqg` media=6.0474.
- **Sweep Tierra:** `displacement_error_mqg` media=−10.9879 (desvío 0.1043), `arrival_error_mqg` −9.8001, `energy_error_mqg` 53.6717, `shot_sigma_mqg` 2.8431.

## Pendientes
- `check_translation`: caps. 7–22 corregidos (qjax08 restauró bloque JAX en EN); quedan 11 fallos preexistentes fuera de rango: cap06, qjax43/45/79/80/81/82/95/97/98, appendix_h. Tool arreglado para stdout UTF-8 en Windows (cp1252).
- Frontera agujeros negros: cap. 102 / `qang.qbh` añadido como `unverified`; sin datos reales, Kerr, Hawking ni hardware.
- Sin hardware ni datos reales: relojes atómicos, estabilidad a largo plazo, ruido 1/f, gravedad medida y CTC físicas quedan `sin_verificar`.
- Libros ES y EN renderizados con cap. 102: `book/es/_book/qang-libro-es.pdf` y `book/en/_book/qang-book-en.pdf` (118/118 cap. c/u, xelatex 3 pases, sin errores); qjax101 y qjax102 validados en PDF. `_book/` git-ignorado, sin archivos nuevos versionados.

## Historial Compacto
- `[2026-12-16]`: Agua cap. 99 (`79cb132`), Tierra cap. 100 (`1f5a887`), Aire cap. 98 + sweep (`5a51015`), fix CI (`215d9d0`), ESTADO (`f91e3c2`, `9bc83ab`, `21e1182`).
- `[2026-12-16]`: Tiempo cap. 101 (`863e1dd` + `f1b1881`); suite 1948 passed/31 skipped.
- `[2026-12-16]`: Sweeps Agua (`5e88d4a`), Espacio (`d0ee76c`), Tierra (`d5946a9`); ESTADO (`df373e0`). CI verde.
- `[2026-12-17]`: Espacio p4_orbit_qg_sweep ejecutado y verificado (semillas 0..4, backend numpy/exacto, n_shots=10000): `phase_err_qga` media=103.362 desvío=0.595399 varianza=0.3545; `max_abs_error_mqg` media=0.0580949; `phase_shot_sigma_mqg` media=6.0474. `tests/test_qorbit.py` 6 passed; `ruff check` limpio. Resultado en `experiments/results/p4_orbit_qg_sweep.json` (git-ignorado).
- `[2026-12-17]`: Render Quarto ES completo, `book/es/_book/qang-libro-es.pdf` (3.9 MB, 117/117 cap., xelatex 3 pases, sin errores); cap. 101 (`qjax101.qmd`) validado en PDF. `_book/` es artefacto git-ignorado, sin archivos nuevos versionados.
- `[2026-12-17]`: Render Quarto EN completo, `book/en/_book/qang-book-en.pdf` (3.7 MB, 117/117 cap., xelatex 3 pases, sin errores); cap. 101 (`qjax101.qmd`) validado en PDF. `_book/` git-ignorado, sin archivos nuevos versionados.
- `[2026-12-17]`: Cap. 102 / `qang.qbh` creado (Schwarzschild en `qg_Z`/`m-qg`/`qga`, `unverified`): `tests/test_qbh.py` 12 passed en 2.94 s; `ruff check` limpio; `rs(1 M☉)=2.953339 km`, `r_ph=1.5 rs`, `r_isco=3 rs`, `qg_Z(10 rs)=0.818182`, `z_inf(10 rs)=0.054093`. `check_indices` 102/102 cap., 14/14 apéndices; `check_book_parity`, `check_book_math` OK; `check_book_api` 0 desajustes; `check_translation` qjax08/qjax102 OK. Libros ES y EN re-renderizados 118/118 cap. sin errores.
- `[2026-12-18]`: Auditoría ES y bloques de inferencia causal (`5dab85c`); cap. 103 de análisis causal transversal + paridad ES/EN (`ea4fc69`). CI Book/Tests/pages verdes. Ediciones `fr/pt/it` sin tocar.
- `[2026-12-18]`: Refinados 19 bloques `## Inferencia causal` en `book/es/` sin commit. Check local: ID, 8 etiquetas, resumen T/Y/Z/C/Alcance, edges Mermaid, `:::col` y `classDef` OK en 19/19; extremos `{qg_Z}`, m-qg y qga sólo del contenido real; estatus `exact`/`mixed`/`against`/`no gain`/`unverified`/`tested on hardware` según capítulo. Sin datos nuevos; cambios ajenos en `book/es/` intactos.
- `[2026-12-19]`: Auditoría causal y fixes: 98 SVG regenerados con aristas desde Mermaid; `scripts/build_causal_dags.py` reescrito, `scripts/link_causal_dags.py` y `scripts/_link_src.py` reparados, `tools/audit_causal.py` añadido. `ruff` limpio; checkers OK. EN sin bloques causales (gap abierto).
