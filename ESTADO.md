# ESTADO.md — Registro de Sesión (`qang`)

**Última actualización:** 2026-12-21 | **Rama:** `main`

## Estado Actual
- **Dominio / Módulo:** Cap. 111 (`qjax111`) cierra el renglón 2.4 (qudits/Gell-Mann) con `qang.qqudit`: lecturas de Cartan $m_k=1000c_k$ en m-qg y reconstrucción exacta de poblaciones. Caps. 109/110 cerrados y pusheados (`fb2d894`, `638b8e1`).
- **Clasificación:** Caps. 109/110/111 = `simulación física estándar / exact`; identidades algebraicas, sin ventaja. 107/108 = `modelado teórico exploratorio / unverified`.
- **Archivos tocados en este bloque:** `qang/qqudit.py`, `tests/test_qqudit.py`, `tools/verify_cap111.py`, `experiments/p12_qudit_qg_smoke.py`, `book/{es,en}/qjax111.qmd`, `book/{es,en}/_quarto.yml`, `book/INDICE_MAESTRO_{ES,EN}.md`, `book/{es,en}/figuras/causal/dag_qjax111.svg`, `ESTADO.md`.
- **Contraste exigido:** toda fila cerrada incluye `sin qang` vs. `con qang` e inferencia causal con DAG; cap. 111 cumple ambos. Renglón 2.4 marcado como cerrado como identidad (sin hardware).

## Verificación (2026-12-21)
- Targeted: `pytest -q --tb=short tests/test_qqudit.py` → **7 passed**; `ruff check --output-format=concise` limpio.
- Suite completa anterior a caps. 110/111: `1982 passed, 31 skipped in 2167.41s`; targeted 110 (`6 passed`) y 111 (`7 passed`) cubren los módulos nuevos.
- Smoke 111: `python experiments/p12_qudit_qg_smoke.py --d 2 3 4 6` → backend `python-numpy`, `seed=N/A`, 16 puntos, `gap_mean=2.653585e−17`, `gap_std=2.284310e−17`, `gap_var=5.218071e−34`, `gap_max=5.984796e−17`, `orth_max=6.661338e−16`.
- Verificador 111: `OK (exact coordinate identity; no quantum advantage)`; qubit `qg_Z=0.5`, `m=+500`; qutrit `m=(+500,+404.145188)` m-qg, reconstrucción `(0.7,0.2,0.1)`, brecha `0.00e+00`.
- Libro: `check_indices` OK (**111/111** cap., 14/14 apéndices); `check_book_parity` OK (105 cap., 2754 refs); `check_book_api` 0 desajustes (322 bloques, 2673 llamadas); `check_book_math` OK; `audit_causal` ES 111 bloques/0 observaciones, EN 111 bloques con 1 observación preexistente (`qjax106:svg-stem`); `check_translation --source es --target en --only qjax111` OK (1/1, 0 diferencias). SVG 111 ES/EN generados.
- Render Quarto: ES `127/127` OK. EN falló tres veces por `os error 1224` (bloqueo temporal de archivos `.html` distintos en el postproceso, fallo ambiental de Windows, no de contenido); se reintenta en copia temporal.

## Pendientes
- Confirmar render EN (intentar en directorio temporal para evitar bloqueos); limpiar `.html` huérfanos de los intentos fallidos.
- Suite completa con los 13 tests nuevos de caps. 110/111: lanzar en background y registrar al finalizar.
- Revisar observación preexistente `qjax106:svg-stem` en auditoría causal EN.
- Próximo renglón del backlog: `3.1–3.4` (Householder, Grover como reflexión y fórmula de transición), marcado 🔬.
- Sin hardware ni datos reales: metrología, agujeros negros, CTC y relojes atómicos quedan `sin_verificar`.

## Historial Compacto
- `[2026-12-21]`: Cap. 110 (U3_qang) integrado ES/EN; commit `638b8e1`; 110/110 capítulos.
- `[2026-12-21]`: Cap. 109 (decibelio) integrado ES/EN; commit `fb2d894`; 109/109 capítulos.
- `[2026-12-21]`: Caps. 107/108 integrados ES/EN; `1977 passed, 31 skipped`; render 125/125; commit `506dd85`.
- `[2026-12-20]`: Cap. 105 mapa de 9 áreas y smoke (`verify_areas_1_9.py`); 1970 passed/31 skipped; render ES/EN 122/122.
- `[2026-12-20]`: Cap. 106 (`qjax106`) sobre ventaja en cuantimetría: CRLB/QFI, SQL vs. Heisenberg, sin ganancia demostrada.
- `[2026-12-19]`: Cap. 104 (`qang.qopen`) Lindblad RK4 y trayectorias; 1970 passed/31 skipped.
