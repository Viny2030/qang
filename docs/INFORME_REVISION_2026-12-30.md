# Revisión de `qang` 0.25.0 y del libro en inglés (2026-12-30)

## 1. Alcance

| Qué | Cómo | Resultado |
|---|---|---|
| Suite de pruebas | `pytest`, 8 grupos en paralelo, sobre una copia del repo | 2212 aprobadas, 30 omitidas, 0 fallos |
| Verificadores `tools/verify_*.py` | los 158 | 158 terminan sin error |
| Bloques Python de `book/en` | 145 bloques en 99 capítulos | todos se ejecutan (el único error, `qjax87.qmd:97`, lo causa la captura de salida usada aquí) |
| Teoremas (T1–T12) | recalculados a mano | sin errores matemáticos |
| Capítulos 1–6 | lectura y recálculo de las derivaciones principales | sin errores de cálculo; errores de edición (§3) |
| Capítulos 7 en adelante | solo ejecución automática, teoremas y búsquedas de texto | **no leídos línea por línea** |

No se comparó la salida impresa de cada bloque con la que muestra el libro. No se revisó la edición española. No se usó hardware.

## 2. Fallos de fondo

### 2.1 Los experimentos F no pueden falsar su hipótesis física
`tools/verify_exp_common.py` codifica el número predicho como fase de un qubit, lo muestrea y comprueba que se lee el mismo número. La hipótesis nula es "fase uniforme" (`p0 = 0,0062`), así que basta acertar mucho más que el azar para obtener `confirmada`. En F7 la predicción BCS (352 qga) también sale `confirmada` (590/600).

El libro avisa que se comprueba la codificación y la lectura, no el modelo físico. Aun así, el encabezado "Quantitative falsification criterion" y la palabra `confirmada` sugieren más.

Propuesta: llamarlo "prueba de codificación y lectura". Para falsar un modelo, comparar una predicción con un **dato medido independiente**, con su incertidumbre: `z = (pred − dato) / sqrt(σ_shots² + σ_dato²)`.

### 2.2 `algebra.transition_probability` acepta entradas fuera de rango
`transition_probability(2, 1)` devuelve `1.5` y `(1.5, 1.5)` devuelve `1.625`. Las funciones vecinas (`geodesic_distance`, `chebyshev_trajectory`) sí validan. Cambio propuesto en `qang/algebra.py`:

```python
    for q in (q1, q2):
        if not -1.0 <= q <= 1.0:
            raise ValueError("q1, q2 = qg_Z must be in [-1, 1].")
```

## 3. Errores de edición en la edición inglesa

| Archivo | Dice | Debe decir |
|---|---|---|
| `cap02.qmd:211`, `cap05.qmd:83` | filtro de simetría, "Chapters 20–21" (son BB84 y QRNG) | Chapters 23–24 |
| `cap04.qmd:112` | relojes y corrimiento al rojo, "Chapter 8" | Chapter 11 |
| `cap06.qmd:431-453` | "Chapter 7" con enlace a `qjax10` | Chapter 10 |
| `cap01.qmd:205` | "Part II uses it for the Fisher information" | Part III |
| `cap01.qmd` (5 líneas), `cap06.qmd:453`, `appendix_g.qmd:135` | enlaces a `../es/…` | enlaces a la edición inglesa |
| `qjax08.qmd:81` | "## Verificación —" | "## Verification —" |
| `qjax08.qmd:44` | "## 8.6 JAX block" (sale "8.6 8.6") | quitar el "8.6" manual |
| `appendix_h.qmd:141,144` | finanzas y espacio "not adopted… no chapter or artifact / out of scope" | actualizar: hay finanzas en `qjax89` y capítulos de órbita y enlaces espaciales |
| PDF, índice | los números de sección ≥ x.10 se enciman con el título | ampliar `tocsubsecnumwidth` |
| PDF, portada | fecha "2026-01-01" | fijar la fecha real en `_quarto.yml` |

Precisión menor, `cap05.qmd` §5.3: `CNOT|++⟩ = |++⟩` no crea déficit; el ejemplo `|++⟩` vale para CZ e iSWAP.

`docs/clasificacion_no_aplicacion_qang.md` repite lo desactualizado sobre finanzas y espacio.

**Corrección a una versión previa de este informe:** los subtítulos F9–F12 y los de capítulo en el otro idioma no son un error; las dos ediciones los usan como convención.

**Estado (2026-12-30):** §2.2 y §3 corregidos en ES y EN, sin commit. §2.1 sigue pendiente. PDF inglés renderizado completo (1020 páginas, con las figuras SVG sustituidas porque falta `rsvg-convert`): portada e índice correctos en las páginas revisadas. Sin probar: PDF español. El número romano repetido en los títulos de parte se quitó en ES y EN (PDF EN vuelto a renderizar, correcto). Queda un detalle: en la parte XVIII el número de página toca el título.

## Revisión de capítulos 7 en adelante (en curso)

- **Corregido:** `qjax38` ES/EN citaba "Cap. 9" para una lectura de Stokes (es el Cap. 6).
- **Corregido, `qjax10` ES/EN y `tools/verify_cap10.py`:** la fase de la puerta Z geométrica usaba el casquete de latitud; ahora usa el triángulo geodésico del lazo (0.2403 rad, 38.2 qga, ×9.9). Prueba nueva en `tests/test_qgeom.py`. Queda por decidir: el tramo geodésico entre (θ,0) y (θ,Δφ) no se hace con un pulso resonante de eje ecuatorial.
- **Corregido, `qjax12` ES/EN:** da 1.4·10⁻⁶/evento en φ=π, donde la fórmula del capítulo da 0 (el verificador evalúa junto a π).
- **Corregido, `qjax23` ES/EN:** exactitud con T1 no uniforme 0.967 → 0.972, lo que da `tools/verify_cap23.py` (jax 0.12.1, numpy 2.5.5). No se investigó el origen de la cifra anterior.
- Capítulos 14 a 18: sin errores en lo recalculado. Salidas impresas (64 bloques): comparadas por números; fuera de `qjax23`, las diferencias vistas son redondeos, ruido de máquina o texto que no es salida.
- **Corregido, `qjax09` ES/EN:** tres remisiones a "Cap. 23" (numeración vieja) pasan a Cap. 26.
- **Corregido, `qjax08`:** la tabla de contraste dice "momentos $qg_S$" para los momentos $qg_{Z_S}$; $qg_S$ es la entropía en el resto del libro.
- Capítulos 7 a 9 y 19 a 24: sin otros errores en lo recalculado.
- **Corregido, `qjax34` ES/EN:** el ejemplo de amortiguamiento da ahora el qg_Z medio sin ruido (+86 m-qg, ejecutado) y el γ de +251 y +543.
- Capítulos 25 a 33: sin errores en lo recalculado. Remisiones "Ch. N" cruzadas contra la numeración vieja en todo el libro: no hay más casos.
- **Corregido, `qjax44` §44.6.1 ES/EN:** texto reescrito con las mismas cifras; el título dice que no son reproducibles.
- **Corregido, `qjax40` ES/EN, exp. 40.2:** `1000 qg_Z(t)`.
- Capítulos 35 a 43: sin otros errores en lo recalculado. `tools/verify_cap36.py` confirma los conteos del cap. 36 (139 módulos, 117 sin JAX, 300 pruebas).
- **Corregido, edición inglesa:** comas decimales (`159{,}1549`, `0{,}622`) en 15 capítulos: `qjax37`–`46`, 51, 52, 53, 55 y 101; el que más, `qjax46`.
- **Abierto, a juzgar a mano:** párrafos que son casi solo listas de identificadores, como el antiguo 44.6.1: en `qjax49`, `84`, `87`, `91` y otros (heurística; `appendix_d` y `appendix_n` también salen y pueden ser listas legítimas).
- Capítulos 45 a 56: sin errores en lo recalculado; 53 y 54 siguen siendo esquemas declarados.
- **Corregido, `qjax63`–`65` ES/EN:** las tablas "Results" tienen columna de valor. **Abierto:** `qang.qv021_fronts.t04_drag_free_point_error` multiplica por 1000 un error que ya está en m-qg (da 20000; son 20). El estado no cambia; corregir el código exige un prerregistro nuevo.
- Capítulos 57 a 68: sin errores en lo recalculado; `verify_cap57`, `60`–`68`, `verify_v019` y `verify_v020` pasan, y los digests de los prerregistros v018 y v019 coinciden.
- **Corregido, `qjax75` ES/EN:** dice que la desviación baja de 5,906 a 5,432 qga, "factor de varianza 1,191"; con esas cifras es 1,182. El 1,191 lo calcula `verify_cap75.py` sobre la varianza en qg_Z, no en qga.
- Capítulos 69 a 80: sin otros errores en lo recalculado; `verify_cap69`–`78`, `verify_v023`, `v024` y `v025` pasan (79 y 80 no tienen verificador propio).
- **Abierto, redacción (ES y EN):** líneas que repiten los mismos identificadores sin sentido ("`n`, `n`, `n`"): 20/19 en `qjax91`, 22/17 en `apendice_n`/`appendix_n`, 8 en `qjax87`, 6 en `qjax83`, 5–6 en `qjax23`. Es lo más visible para un lector.
- **Corregido, `qjax85`:** la fila del polo da σ ≈ 0,031 m-qg con "θ→0"; en el polo σ = 0 (0,031 correspondería a θ = 0,001 rad).
- Capítulos 81 a 92: sin otros errores en lo recalculado; `verify_cap84`, `85`, `86` y `92` pasan (el resto del tramo no tiene verificador propio).
- **Corregido, `qjax107` y `qang/qacoustics.py`:** llaman `qg_Z` a `500(1−cos θ) = 1000·p_k` (rango 0 a 1000), contra la convención `qg_Z = 2p0−1` del libro; el docstring dice "escalada en m-qg". Es un problema de nombre, los valores son los que declara.
- Capítulos 93 a 108: sin otros errores en lo recalculado; `verify_cap93`–`96`, `98`–`101`, `107` y `108` pasan. CI `Tests` del commit `a228b0dd`: correcto.
- Capítulos 109 a 125: sin errores en lo recalculado; sus verificadores pasan.
- **Alcance:** la revisión manual cubre los 125 capítulos, pero por muestreo: se recalcularon las cifras derivables a mano; del 81 al 125 se leyeron solo las primeras líneas numéricas de cada capítulo. No equivale a una lectura línea por línea.
- **Corregido en parte, redacción repetida:** reescritos los párrafos densos de `qjax91` y la prosa del apéndice N (ES/EN) y quitados identificadores duplicados en `qjax83` y `qjax87`. Quedan las tablas de catálogo y algunas listas del apéndice N.
- **Lectura completa de `qjax81`–`qjax90` (EN), sin las listas densas ni el código de 83 y 87:**
  - **Corregido, `qjax85` (ES/EN):** la tabla dice `var≤2` para `Δqg_Z` de peso 1. En el estado del modelo z0 = −z1 y la varianza por disparo llega a 4 (4·p(1−p)·4; comprobado con 200 000 muestras). `≤2` solo valdría midiendo los dos qubits por separado.
  - **Corregido, `qjax87` (ES/EN), tabla de Hawking análogo:** `|β|²=e^{-πω/κ}` contradice la fórmula del propio capítulo, `e^{-2πcω/κ}`: falta un factor 2.
  - **Corregido, `qjax88` (ES/EN):** `θ_m=½ arctan(sin2θ/(cos2θ−a))` da un ángulo negativo pasada la resonancia (a > cos2θ); hace falta `arctan2`.
  - **Corregido, `qjax84` (ES/EN), H84.4:** el criterio "si `qg_Z=0` no implica `n=...`" quedó sin completar.
- **Lectura completa de `qjax92`–`qjax108` (EN), sin las listas densas. Pendiente, sin corregir:**
  - **Corregido (2026-12-31), `qjax102` y `qang/qbh.py`:** se adopta horizonte en −1 con `qg_Z = 1 − 2·rs/r` (también `tools/verify_areas_1_9.py` y la tabla de `qjax105`). Antes: `qg_Z=(r−rs)/(r+rs)` vale 0 en el horizonte, pero el capítulo dice −1 y `horizon_qg_z()` devuelve −1 fijo (`radius_qg` cerca de rs da ≈0). Hay que decidir cuál es la convención. La tabla del capítulo no muestra valores medidos.
  - **Corregido (2026-12-31), `qjax105`:** escribe `r=1−2h2(Q)`; `qkd.key_rate_individual` calcula `1−h2(Q)−2Q`, que es lo que da el 0.71452 publicado.
  - **Corregido (2026-12-31), `qjax92`:** `N_δ` está escrito `⌈x/δ⌉²`; el código hace `⌈(x/δ)²⌉`.
  - **Corregido (2026-12-31), `qjax93` y docstring de `surface_d3_logical_z`:** `{0,3,6}` es una columna con la numeración por filas de las plaquetas, no una fila.
- **Lectura completa de `qjax109`–`qjax125` (EN, 2026-12-31):** sin errores en las cifras recalculables a mano; las salidas de código no se volvieron a ejecutar.
- **Lectura de `cap01`–`cap06` y `qjax07`–`qjax80` (EN, 2026-12-31), sin mermaid ni las secciones de inferencia causal; en la lectura no se ejecutó código.** Errores puntuales **corregidos (2026-12-31)**; artefactos y fechas **quitados el mismo día**; las secciones ilegibles de `qjax23`, `49`, `84` y `87` **reescritas en EN y ES** (91 y apéndice N ya lo estaban); `qjax83` también reescrita:
  - Corregido: `cap01`, «Verifiable readings» (EN y ES): da σ_m = 1000/√N como desviación del estado preparado (p0 = 0,75); es 1000·sin θ/√N, la fórmula que el mismo capítulo da antes.
  - Corregido: `qjax08` (EN y ES): define M_k = Σ_{j≤k} C(n,j), que incluye j = 0 (11 para n = 4, k = 2); la tabla y N* usan j = 1..k (10).
  - Corregido: `qjax36` (EN): el bloque de salida pegado dice «116 qang modules»; el texto y el verificador dan 139 (117 + 22).
  - Corregido: `qjax38` (EN y ES): el resumen dice «six others are cited» / «los seis citados» y las reglas de lectura, siete (la lista tiene siete).
  - Corregido: `qjax53` (EN y ES), T12: llama «factor de Lorentz» a `v=0.6c`, que es la velocidad (el factor es 1,25).
  - Corregido: `qjax57` (EN), tabla de payloads: T24 está en «Analytic fronts» y en «Negative fronts»; T10 figura como `unverified`, que no es un valor de `direction`.
  - Corregido: `qjax18` (EN), F1: «An 10-qubit circuit».
  - Corregido: `qjax35`, `37`, `38` (EN y ES): quitadas las etiquetas «(ex-N)». «12/13.1» en `qjax15` no es un error: es el identificador de `tools/verify_exp12_13_1.py`.
  - Corregido: **Artefactos de desarrollo dentro del libro:** bloques «CHANGELOG and commit», mensajes de commit o «attached file» en 39 archivos `qjax` EN; `qjax07` (EN y ES) cita `qan_jax.py`, que no existe (es `qang/qan.py`).
  - Corregido: **Fecha en español en la edición inglesa** («Día de análisis y actualización») en 33 archivos `qjax` EN.
  - Corregido: **Secciones ilegibles** (listas de identificadores sin frases): `qjax23`, desde «Spectral bridge» hasta antes de «Causal inference»; final de `qjax49` («What remains for hardware», «Final unverified test»).
- El `qang` instalado en `.venv` es una copia 0.23.0 y el repositorio es 0.25.0: `tools/verify_cap36.py` falla sin `PYTHONPATH=.` y pasa con él.
- Sin errores en los números recalculados de `qjax11` y `qjax13`. Las menciones "Chapter N" de la edición EN apuntan bien salvo la de arriba.

## 4. Campos que `qang` todavía no cubre

Criterio: la búsqueda del término en `book/en`, `qang/` y `examples/` no muestra un tratamiento del tema. Es una búsqueda por palabras: confirmar cada campo antes de abrir un capítulo. **Todas las métricas son propuestas, `unverified`, sin ganancia medida.**

Notación: `qg = 2p − 1`, `N` disparos.

### Prioridad alta (encajan con lo que ya existe, simulables con pocos qubits)

| Campo | Métrica a aplicar | Línea base sin `qang` |
|---|---|---|
| Computación cuántica ciega / verificada | sesgo de las trampas `qg_trap = 1 − 2·p_fallo`, intervalo de Wilson, `N` para rechazar un servidor | tasa de fallo de trampas |
| Hong-Ou-Mandel / indistinguibilidad | visibilidad `V = 1 − P_coinc/P_dist`; en SWAP test `qg_anc = \|⟨a\|b⟩\|²` | ajuste del valle HOM |
| Complejidad de comunicación y verificación de posición | sesgo del juego `qg_win = 2·p_win − 1`; umbral clásico en m-qg; `N = (z/Δqg)²` | `p_win` con intervalo binomial |
| Recocido cuántico / QUBO con restricciones | fracción retenida del filtro de sector; `p_gs`; `TTS = t·ln(0,01)/ln(1 − p_gs)` | post-selección y TTS estándar |
| Computación de reservorio | rasgos `qg_Z, qg_ZZ`; NMSE; capacidad de memoria frente a `N` | ESN clásica con igual número de rasgos |
| Born machines / QGAN | momentos `qg` k-locales, MMD, distancia de variación total | MMD sobre muestras |
| Aprendizaje de hamiltonianos | `‖Ĵ − J‖` frente a `N`; Fisher en `qga` | máxima verosimilitud sobre conteos |

### Prioridad media

| Campo | Métrica a aplicar | Línea base |
|---|---|---|
| MBQC (hoy solo hay un circuito de estado cluster) | `qg` de cada estabilizador `K_i`; testigo de fidelidad | fidelidad por estabilizadores |
| QSVT / block encoding | error del polinomio; `p` de post-selección leída como `qg_anc` | error y costo en consultas |
| Valuación de opciones (Monte Carlo cuántico) | error relativo frente a consultas, reusando estimación de amplitud (cap. 3) | Monte Carlo clásico |
| Redes tensoriales / DMRG | error de `qg_Z, qg_ZZ` frente a la dimensión de enlace | DMRG exacto |
| Códigos bosónicos (cat, GKP) | `qg_X, qg_Z` lógicos; razón de sesgo de ruido; vida lógica | `T1`, `T2` lógicos |
| Iluminación / radar cuántico | exponente de error, AUC | detector coherente clásico |
| Imagen cuántica / ghost imaging | contraste en m-qg por píxel; `N` por píxel | imagen de correlación clásica |

### Prioridad baja (requieren datos externos o no son de qubits)

| Campo | Métrica a aplicar | Falta |
|---|---|---|
| Boson sampling / GBS | correlaciones por modo | `qg` es binaria; requiere umbral clic/no clic |
| Plegado de proteínas, fármacos | energía filtrada; error frente a 1,6 mHa | hamiltonianos y referencia |
| Ondas gravitacionales (búsqueda de plantillas) | falsa alarma, SNR, consultas | datos y línea base de filtro adaptado |
| Análisis topológico de datos (Betti) | error de QPE, `N` | conjunto de prueba |
| Redes eléctricas, recomendación, texto, imagen, grafos, aprendizaje federado | exactitud, margen, `N = (z/qg)²` | datasets reales y baseline clásico |

## 5. Próximos pasos sugeridos

1. Decidir sobre los puntos marcados como abiertos, incluidos los artefactos que queden.
2. Revisar la numeración de capítulos en los capítulos 7 en adelante.
3. Renombrar el criterio de los experimentos F (§2.1).
4. Primer campo nuevo: verificación ciega o juegos de comunicación (solo conteos binarios, con línea base clara).
