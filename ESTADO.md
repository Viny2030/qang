# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-19 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** **Tiempo cap. 101** cerrado (`863e1dd`) + sweeps de **Agua** (`5e88d4a`), **Espacio** (`d0ee76c`) y **Tierra** (`d5946a9`). Los cinco dominios ya tienen sweep (`p2` Aire, `p3` Agua, `p4` Espacio, `p5` Tierra, `p6` Tiempo). Nuevo **cap. 102 / `qang.qbh`** (agujeros negros Schwarzschild), frontera teórica.
- **Clasificación:** simulación física estándar. `qang.qtimeloop` y `qang.qbh` siguen como **modelado teórico exploratorio / `unverified`**, separados y sin efecto en las métricas estándar.
- **Bloque causal (2026-12-19):** `## Inferencia causal` / `## Causal inference` en 103 capítulos por edición (`cap01–06`, `qjax07–103`) con DAG Mermaid cuando hay cadena no trivial; cap. 103 nuevo (`book/{es,en}/qjax103.qmd`) con marco T/Y/Z/M/C, 4 DAGs transversales y matriz de aplicabilidad. Parte XXVIII en `_quarto.yml` ES/EN; entrada 103 en `INDICE_MAESTRO_{ES,EN}.md`. Sin resultados empíricos nuevos. `qjax102` permanece `unverified`. Refinamiento posterior en 19 capítulos (`qjax08/10/11/13/14/16/17/18/20/21/22/24/25/26/27/30/33/34/35`): T/Y/Z/M/C específicos, ID y 8 etiquetas intactos; sin commit.
- **Archivos propios tocados:** `qang/qchronos.py`, `qang/qbh.py`, `qang/__init__.py`, `tests/test_qchronos.py`, `tests/test_qbh.py`, `tools/verify_cap101.py`, `tools/check_translation.py`, `book/{es,en}/qjax101.qmd`, `book/{es,en}/qjax102.qmd`, `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `experiments/p3_ocean_qg_sweep.py`, `experiments/p4_orbit_qg_sweep.py`, `experiments/p5_seismo_qg_sweep.py`, `experiments/p6_chrono_qg_sweep.py`.
- **Cambios ajenos intactos:** `ESTADO_SESION.md`, `qang/qarch.py`, `qang/qintegr.py`, `tools/verify_cap36.py`, `tools/verify_cap56.py`, `tools/verify_exp32_1.py`.
- **Auditoría causal (2026-12-19):** 103 bloques ES (no 108), 99 con DAG Mermaid, 4 metodológicos exentos + qjax103 marco transversal. Bugs corregidos: los 98 SVG generados no tenían aristas (mostraban 3 cajas sueltas y LaTeX crudo) → `scripts/build_causal_dags.py` ahora dibuja el DAG real leído del Mermaid; `scripts/_link_src.py` daba `NameError: txt` → delegado al enlazador; `ruff` limpio en 4 scripts. Nuevo `tools/audit_causal.py` (no gate). Sin resultados empíricos nuevos.

## Verificación
- Suite completa final (tras cap. 101 y los 5 sweeps): `pytest -q --tb=short` → **1948 passed, 31 skipped** en 1184.40 s (0:19:44).
- Targeted tras sweeps: `test_qocean.py` 8 passed, `test_qorbit.py` 6 passed, `test_qseismo.py` 9 passed; `verify_cap99/100/101` OK; `ruff check --output-format=concise` limpio en todos los archivos nuevos.
- Checkers: `check_indices` 101/101 cap., 14/14 apéndices; `check_book_parity`, `check_book_api` (0 desajustes), `check_book_math` OK. `check_translation` falla por secciones desalineadas preexistentes en caps. 7–22 (no tocados) y además choca con `cp1252` al imprimir.
- CI: Book `49826942545` y Tests `49826942396`, `49828285977`, `49828575272`, `49828843286`, `49829166899` → todos **success**; pages `49828861718` success. Bloque causal: commits `5dab85c` + `ea4fc69`; Book `50293671949` y Tests `50293671931` **success**; pages `50295525969` success. `check_indices` 103/103 cap., 14/14 apéndices; `check_book_math` OK; `check_book_api` 0 desajustes; render ES 120/120 → `_book/index.html`. `check_translation` con desalineaciones preexistentes (no gate de CI); `qjax103` no aparece en ellas.

## Auditoría de inferencia causal (2026-12-19)
- `python tools/audit_causal.py`: ES 120 cap. / 103 bloques / 99 DAG / 98 SVG con `marker-end` y sin LaTeX / 21 con observaciones; EN 120 cap. / **103 bloques** / 98 SVG (traducidos y regenerados) / 21 observaciones equivalentes. Paridad cerrada: `tools/translate_causal_en.py` tradujo resumen, 8 etiquetas, prosa y nodos Mermaid; `qjax103` EN alineado a `## Causal inference`. Sin resultados empíricos nuevos.
- Chequeos: `ruff check --output-format=concise` limpio en `scripts/{build_causal_dags,link_causal_dags,_link_src}.py` y `tools/audit_causal.py`; `check_indices` 103/103; `check_book_parity`/`check_book_math`/`check_book_api` OK. Sin `pytest` completo: cambio sólo en scripts y SVG generados.
- Auditoría semántica (`tools/audit_causal_semantic.py`, informe git-ignorado): 103 cap. / 94 sin observaciones. 99 DAG acíclicos con Z exógena (`Z→T`, `Z→Y`), vía mediada `T→M→Y` y colisionador con ≥2 padres. Corregidos 5 DAG reales (`qjax24/25/26/27/34`): `C` estaba etiquetado `:::col` con una sola entrada (`Y→C`); se añadió `T→C` y se regeneraron sus SVG. Resto de flags son excepciones declaradas (5 sin DAG, qjax102 sin colisionador empírico) y 3 cap. sin token `qg` en todo el archivo (`qjax55/65/70`, pendiente de revisión de unidad).
- Clasificación: auditoría documental sobre `simulación física estándar`; qjax102 sigue `modelado teórico exploratorio / unverified` y sus aristas punteadas se conservan en el SVG.
- CI Book #243/#244 canceladas por `concurrency` y #245 falló en render PDF: `rsvg-convert` ausente al añadir los 98 SVG. Fix: `.github/workflows/book.yml` instala `librsvg2-bin` junto a `fonts-dejavu`. Book #246 (`50490093198`, commit `ac09f52`) **success** en 13m54s; `gh-pages` `43e947e` publica ES y EN con bloques y SVG (`es/qjax08.html`: Inferencia causal=3, dag=1; `en/qjax08.html`: Causal inference=2, dag=1). `check_translation --source es --target en` OK (118/118, 0 diferencias); `ruff` limpio en 6 scripts. Próximo: estandarizar las 8 etiquetas en los 21 capítulos con variantes y decidir si `audit_causal` entra como gate.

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
