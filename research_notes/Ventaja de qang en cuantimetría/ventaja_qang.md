# Ventaja de `qang` en cuantimetría: ¿notación o ganancia medible?

**Alcance.** Solo repositorio local (`main`, 2026-12-20). Sin hardware, sin datos reales de relojes. Clasificación: todo lo aquí citado es **simulación física estándar** salvo `qang.qbh`/qjax102/qjax41-42 (= **modelado teórico exploratorio / `unverified`**), que no se usa como evidencia de ganancia. `tools/verify_cap104.py` **no existe** (glob `verify_cap10*` → solo `10`, `100`, `101`); el cap. 104 es `qjax104.qmd` con `qang.qopen`.

## 1. ¿Qué añade realmente `qang`: unidad, Fisher, Berry, presupuesto o recurso?

### Takeaway
`qang` añade una **capa de representación y auditoría**: `qg_Z = ⟨Z⟩ = cos θ`, `m-qg = 1000·qg_Z`, `qg_S = H₂(p0)` y `qga = 1000θ/2π` son reparamétrizaciones biyectivas de cantidades estándar. El propio código declara que la información es la misma y que el cambio de unidad no altera gradientes ni mesetas. No introduce recurso físico nuevo.

### Cited Findings
- `qang/core.py:6-9,52-57,60-78`: dos modos sobre el mismo `p0`; `qg_S = H((1+qg_Z)/2)` es identidad branch-free, válida para cualquier qubit puro o mixto. Unidad `m-qg` definida en `core.py:49,122-129`.
- `qang/probability.py:4-18,27-34`: «*Derived quantities of the reading … All are functions of qg_Z … so they carry no information that p0 lacks; they name combinations the book uses*». Ruido `σ = 1000 sinθ/√N` m-qg → `N = (1000 sinθ/δ)²` (`probability.py:139-150`). `qg_κ = 1/(ln2(1-qg_Z²))` = Fisher por disparo `/ln2` (`probability.py:191-197`); `qg_SNR = |cotθ|` (`probability.py:169-178`).
- `qang/qga.py:17-20`: «*Geometry in qga only carries constant factors … Fisher information of one Z shot is 4π²10⁻⁶ qga⁻² everywhere … A change of unit rescales every gradient by the same constant 2π/1000: it does not change barren plateaus*». `FISHER_PER_QGA2` en `qga.py:58-59`; `angle_sigma_qga = (1000/2π)/√N = 159.15/√N qga` (`qga.py:117-125`).
- `qang/qga.py:134-141`: fase cónica (Berry) `= 1000 p0 = 500(1+qg_Z)` qga — fase geométrica estándar en unidades de vuelta. `qga.py:22-24`: tres afirmaciones del documento fuente **no adoptadas**; extensión relativista/antimateria `unverified`.
- `qang/statistics.py:20-39,69-98`: `Var(qg_Ẑ)=sin²θ/N` (exacto); `Var(θ̂)≈1/N` por cancelación del jacobiano (delta-method). QCRB `1/(N r²)` en `statistics.py:379-382`. Bayes-Haar = prior uniforme en `qg_Z` (hat-box de Arquímedes, `statistics.py:204-220`): mejora del estimador, no de la unidad.
- `qang/qfisher.py:15-17,20-36`: QFI y CFI_Z en qga⁻², factor `(2π/1000)²` respecto a rad⁻²; `natural_step` y `psd_gap` (`qfisher.py:39-48`). `circuits_for_metric` (`qfisher.py:59-64`) contabiliza circuitos — es el único sitio con contabilidad de recursos, y es estándar (test de Hadamard/desplazamiento).
- `qang/qmetro.py:5-7,20-42`: Ramsey `I_F(φ)=C²sin²φ/(1−C²cos²φ)` (máx. `C²` a 250 qga); GHZ `n²T²e^{−2nT/T2}` vs producto `nT²e^{−2T/T2}`. Física textbook, escrita en qg/qga.

### Inferences
- Reconciliación: `I_F(qga) = I_F(rad)·(2π/1000)²` y `Var(qga) = Var(rad)·(1000/2π)²`; el producto `I·Var` y el CRB son invariantes. El «Fisher-per-shot» de `qang` es el CRB clásico reescrito, no un aumento de información.
- «Shot-noise budgeting» es una reorganización del CRB (`N = (z/(C·Δφ))²`, `qmetro.py:81-83`; `qchronos.py:128-134`), útil como auditoría, pero predice los mismos disparos que el enfoque estándar.
- La normalización phases/Berry y la escala común `m-qg`/`qga` permiten **comparar errores heterogéneos** (rad, m, s), que es una ventaja de presentación, no de precisión.

### Gaps
- No hay en el repo un teorema que demuestre que la parametrización en `qg_Z` cambie el QFI respecto a `θ` con el mismo generador y el mismo estado; las identidades van en dirección contraria (jacobiano constante).
- No se cuantificó el coste computacional extra de las conversiones/contenedores `Qang`.

## 2. «Sin qang» vs «con qang»: ¿mejora de precisión o escala común?

### Takeaway
Los verificadores **no reducen el error**: el brazo «sin qang» calcula el error en unidades nativas y declara `common_scale = NaN`, `shot_budget = NaN` *por construcción*; el brazo «con qang» reporta la **misma diferencia física** en m-qg/qga y añade Fisher y presupuesto. Es una comparación de **readout**, sin presupuesto igualado en la línea base.

### Cited Findings
- `qang/qchronos.py:198-206`: `compare_without_qang` devuelve `abs_err_*` y fuerza `common_scale=NaN`, `shot_budget_qga=NaN`; `compare_with_qang` (`qchronos.py:209-240`) convierte la diferencia a qga/m-qg y calcula `fisher_phase_per_shot` y `shot_sigma_qga` sobre **los mismos** `truth`/`measured`. Mismo patrón en `qatmos.py:180-193`, `qocean.py:218-231`, `qseismo.py:184-197`, `qorbit.py:202-217`, `qbh.py:121-132`.
- `tools/verify_cap101.py:39-47,53-75`: `phase_error_qga=5.0`, `qg_z_error_mqg=−26.845`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.8625`, `contrast=0.854636`. Docstring: «*Contrasta la lectura sin qang frente a la lectura con qang*» (`verify_cap101.py:3-5`); el error de 5 qga proviene del sesgo `BIAS=0.02` en ω (`verify_cap101.py:23`), no de la lectura.
- `tools/verify_cap98.py:47-60,67-80` y `verify_cap99.py:47-65,71-85` y `verify_cap100.py:64-71,77-93`: mismos `truth`/`measured` para ambos brazos; se comprueba que la línea base da `NaN` y que los valores `con qang` son regresiones deterministas. Ningún script reporta reducción de error ni igualación de `n_shots` entre brazos (el baseline no tiene `n_shots`).
- `book/es/qjax101.qmd:58-67`, tabla «Contraste operativo»: fila «ruido de disparo» etiqueta `**ganancia operativa**: presupuesto cuantificado`, pero `qjax101.qmd:67` concluye: «*`qang` no altera la dinámica ni mejora la precisión del modelo* … *No se afirma ganancia computacional, medida de reloj real ni resultado de hardware*». `qjax101.qmd:9` y `qang/qchronos.py:9-10`: «*no afirma ventaja cuántica ni resultado de hardware*».
- `book/es/qjax104.qmd:71`: «*qang no cambia la ecuación de Lindblad ni mejora el integrador. La utilidad verificada es de lectura y auditoría*». `book/es/qjax105.qmd:9-11,42-56`: mapa de 9 áreas, «*sin afirmación de ventaja*», área 8 `unverified`.
- Misma etiqueta «ganancia operativa» en `qjax98.qmd:73`, `qjax99.qmd:78`, `qjax100.qmd:71`, `qjax102.qmd:72` (esta última **exploratoria/unverified**): siempre es «presupuesto cuantificado» frente a `NaN`.

### Inferences
- El «ganancia operativa» es un **artefacto de la línea base**: se compara contra un brazo definido para no tener presupuesto (`NaN`), no contra un estimador estándar con el mismo `N`. No satisface el criterio de «baseline explícito + contabilidad de recursos».
- Los números `max_abs_error_mqg`, `phase_error_qga` son conversiones exactas del error del modelo (sesgo/parámetro), no mejoras. Cualquier aparente «precisión» es consecuencia del cambio de escala.

### Gaps
- No existe par de ejecuciones con el **mismo** presupuesto de disparos/tiempo/circuitos y distinta parametrización en los verificadores revisados.
- `RESEARCH_NOTES` reporta smokes (`ESTADO.md:13-24`) pero no barrido de precisión con semillas sobre `con/sin qang`.

## 3. Afirmaciones de «ventaja/mejora/gain»: citas y clasificación

### Takeaway
Las afirmaciones metrológicas del repo son **explícitamente «no gain» o «ganancia operativa = auditoría»**. Las pocas ganancias numéricas que existen son de **elección de estimador/filtro/decisión**, no de la unidad; y el propio libro registra **cero `measured gain`** en datos reales.

### Cited Findings
- `RESEARCH_NOTES.md:1879-1901` (§36 Ramsey): «*For V = 1 it is flat (F = 1 everywhere): the 1/(1 − qg²) gain at the poles is exactly cancelled by the Jacobian*»; «*The gain is +0.17 % with the §31 readout*»; «**Honest summary:** … *It gives no gain over it*». → **against / no gain** (exacto en análisis + simulación).
- `RESEARCH_NOTES.md:782-802` (§15.3): cobertura 92.4% Wilson = 92.4% Bayes-Haar cerca del polo; «*the standard Wilson interval achieves the same coverage; the gain over good frequentist practice is in the point estimate, and it is modest. **qg does not reduce the number of shots a given precision requires***». → **simulated / no gain en disparos**.
- `RESEARCH_NOTES.md:1327-1331` (§25 termometría): «*It is not a quantum advantage, and the few-shot gain comes from the prior, not from qg*». → **no gain / against** para la unidad.
- `RESEARCH_NOTES.md:3534-3550` (§65 optimizador): «*qg-space optimization gains nothing over θ-space*». → **against** (relevante para mesetas: confirma `qga.py:20`).
- `RESEARCH_NOTES.md:3012-3057` (§58 GHZ): «*Markovian dephasing: no gain for any N (Huelga et al. 1997)*»; ganancia √N solo para desfase Gaussiano lento (no qang); «*The Markovian, Gaussian and short-window results are textbook*»; contribución propia = cota `N* = 3/(4|ln(1−2e)|)` y separación T1/dephasing. → **no gain (qang) / textbook (física)**; la ganancia es de la estrategia de medición, no de qg.
- `book/es/qjax32.qmd:33,39`: «*zero* `measured gain»; «*ningún capítulo … mide una ganancia frente a un método clásico o estándar en datos reales; las comparaciones «sin qang vs con qang» son de recursos, de exactitud analítica o de simulaciones*». `qjax32.qmd:56-67` lista 8 resultados no positivos: `plateau_unit_rescale` **against**, `ghz_dephasing` **no gain**, `control_quantization_unit` **no gain**, etc.
- `book/es/apendice_h.qmd:155-158`: «*Las ganancias no vienen de la unidad sino de las decisiones que la lectura permite tomar antes de gastar recursos*»; balance 64 submedidas: 13 ganancias en simulación/análisis, 3 en dispositivo (una mixta), 4 equivalentes, 3 por debajo, 5 `sin verificar`.
- `book/es/apendice_e.qmd:12-19`: definiciones/identidades no se falsan; tres corridas en hardware (IQM Garnet), «*sólo una prueba una ventaja: §165, el filtro de peso en neutrinos. §168 y §170 prueban la escala y la lectura, no una ventaja. Es poco para decidir*». → **exact/simulado**, y la única ventaja hardware está fuera de metrología.
- `book/es/qjax66.qmd:3-19` (Fisher química): `con qang=1.333`, `sin qang=1.000`, «*La identidad fisher_qg/fisher_theta = 1/(1−q²) da 4/3 … esa es la ablación de filtro, no una medición de hardware*»; «*La escala no cambia la decisión*». → **simulado; comparison confundida**: el 4/3 es jacobiano de coordenada y el brazo «con qang» también filtra el sector N=3.
- Otros «gain» similares en `qjax67.qmd:7-12` (filtro T1), `qjax68.qmd:7-12,34` (normalización de Gram, con «*la alineación no mejora*»), `qjax70/71/72/74.qmd` (inversión de lectura/compresión): son ganancias de **filtro o estimador**, no de la unidad; `qjax45/76/77/78/79/80/81/82/95/98/99/100/101/104` contienen «sin qang vs con qang» de **escala/auditoría**.

### Inferences
- Clasificación final de las citas: `exact` = conversiones y CRB reescrito; `simulado` = mejoras de estimador/filtro (§15.3, §36, qjax66-74); `against` = §36 (Jacobiano cancela), §65 (qg vs θ), `plateau_unit_rescale`, `control_quantization_unit`; `no gain` = §58 Markov, §25, qjax101/104/105; `unverified` = hardware/relojes reales y todo lo exploratorio.
- Ninguna cita sostiene «qang reduce disparos a igualdad de precisión»: §15.3 lo niega explícitamente.

### Gaps
- No se localizó ninguna afirmación de ventaja metrológica **contrastada con reloj real o hardware**. `ESTADO.md:48` confirma: relojes atómicos, estabilidad a largo plazo y ruido 1/f quedan `sin_verificar`.
- Falta un experimento factorial que separe coordenada de estimador (ver §4).

## 4. Experimento falsable propuesto (resource-normalized, 2×2 factorial)

### Takeaway
Diseño mínimo: estimación de fase/frecuencia Ramsey con **presupuesto físico fijo**, cruzando `parametrización × estimador` para aislar la representación de la decisión. Hipótesis nula: razón de recursos `qang/convencional = 1`.

### Cited Findings (diseño anclado en el repo)
- Modelo ya implementado: `qang/qchronos.py:72-85,97-134` (`contrast_ramsey`, `ramsey_qg_z`, `fisher_phase_per_shot`, `shot_sigma_qga`, `shots_for_phase_qga`); `qang/qmetro.py:20-42`.
- Estimadores disponibles: `qang/statistics.py:288-352` (`bayes_qg_estimate`, `wilson_qg_estimate`, `delta_qg_estimate`).

### Inferences — protocolo concreto
1. **Parámetros (pre-registrados):** `ω_true = 1.0 rad/s`, `T = π/2 s`, `T2 = 10 s` (`C = e^{−T/T2} = 0.854636`), `φ = π/2` (punto óptimo, 250 qga), `N = 1` qubit (y extensión `N∈{2,10}` para GHZ/producto), `e_readout ∈ {0, 0.002, 0.01}`, `δ_target = 1 qga = 1 m-qg` (eligible: fijar uno), `confidence = 0.95` (z=1.96). `n_shots ∈ {50, 100, 1000, 10000}`; `n_trials = 200` por célula; **semillas `0..19`** (20 repeticiones independientes, `seed = s·1000 + trial`, backends `AerSimulator` ideal y con modelo de ruido T1/T2; `numpy/exacto` como control analítico).
2. **Brazos (2×2):** A) `θ` + MLE binomial / media muestral; B) `θ` + estimador qang (Wilson/Bayes-Haar sobre `qg_Z`); C) `qg_Z`/qga (`RQangGate`) + MLE clásico; D) `qg_Z`/qga + `qchronos.shots_for_phase_qga`. **Decisión blindada:** las cuatro brazos consumen exactamente los mismos conteos generados con la misma semilla; solo cambia la etiqueta del parámetro y el estimador. Si A≈C y B≈D, la coordenada es irrelevante; si B/D ganan, gana el estimador.
3. **Métricas (solo resumen):** RMSE de `φ̂` en rad y qga; cobertura del IC 95%; sesgo; `I_F` por disparo en rad⁻² y qga⁻²; **recurso normalizado** `R = N_shots·T·n_qubits` para alcanzar `δ_target` a 3σ; razón `R_qang/R_convencional`. Reportar media, desvío, varianza, `qg`, `backend`, `seed`.
4. **Controles:** (i) comparación a igual `N_shots` (no `NaN` en la línea base, a diferencia de `qchronos.py:204-205`); (ii) control de unidad: mismo `θ` pero expresado en qga, sin cambiar estimador (debe dar razón 1); (iii) control de filtro: con/sin postselección de sector para reproducir y luego eliminar el 4/3 de `qjax66.qmd:19`; (iv) `C=1` (F plano, §36) y `C=0.9` (polo empeora); (v) sin prior informativo en todos los brazos para que el prior no confunda.
5. **Regla de parada:** presupuesto máximo `10⁶` disparos por célula, sin *peeking*; analizar solo al completar 20 semillas. Declarar ventaja solo si el IC 95% de `log(R_qang/R_conv)` está **enteramente por debajo de 0** (razón < 1) con corrección por múltiples comparaciones (Holm sobre 4 configuraciones de ruido × 3 de `n_shots`). Si el IC incluye 1 → `no gain`; si excluye por encima → `against`. Cualquier ganancia debe sobrevivir a los controles (i)-(iii), especialmente al de filtro y al de unidad.

### Gaps
- No se ejecutó (este análisis es solo documental; sin simulación nueva por restricción de alcance).
- Requiere `qiskit-aer` con semillas fijas y un modelo de ruido calibrado; `AerSimulator` ya se usa en `statistics.py:156-180`.

## 5. Veredicto final

### Takeaway
**Veredicto: ventaja de `qang` = representación/auditoría, NO ganancia metrológica demostrada.** No hay en el repo ningún experimento con baseline de recursos igualados que muestre menor varianza, menor CRB o menos disparos a igualdad de precisión atribuibles a la parametrización `qg`. Solo se puede hablar de ganancia cuando la lectura `qg` habilita una **decisión** (punto de operación, reparto de disparos, filtro de sector, inversión de readout) que, con el **mismo** presupuesto físico, supera a un método estándar — y eso debe medirse, no inferirse de la unidad.

| ventaja demostrada | no demostrada |
| :--- | :--- |
| Escala común `m-qg`/`qga` para comparar errores heterogéneos (`qchronos.py:209-239`; `qjax101.qmd:60-65`). | Reducción de error o RMSE frente a `θ`/rad (`qjax101.qmd:67`; `RESEARCH_NOTES.md:3548`). |
| Fisher/QCRB y presupuesto de disparos **calculables en unidades declaradas** (`qga.py:58-59,117-125`; `qchronos.py:97-134`) — `exact`, no medido. | Menos disparos para la misma precisión: «*qg does not reduce the number of shots*» (`RESEARCH_NOTES.md:801-802`). |
| «Ganancia operativa» = presupuesto cuantificado vs `NaN` por construcción de la línea base (`qchronos.py:204-205`; `qjax101.qmd:64`). | Mitigación de mesetas/barren plateaus: «*it does not change barren plateaus*» (`qga.py:20`); `plateau_unit_rescale = against` (`qjax32.qmd:60`). |
| Ganancia √N en desfase Gaussiano y cota de readout `N*` (`RESEARCH_NOTES.md:3040-3047`) — **física estándar/textbook**, no qang. | Ventaja GHZ bajo desfase markoviano: `no gain` (`RESEARCH_NOTES.md:3038`; `qjax32.qmd:62`). |
| Ganancias simuladas de filtro/estimador (`qjax66-74`; §15.3 +0.17% §36; prior Bayes-Haar): decisiones habilitadas por la lectura (`apendice_h.qmd:157-158`). | `measured gain` en datos reales: **cero** (`qjax32.qmd:33,39`); único hardware con ventaja = filtro de peso en neutrinos, fuera de metrología (`apendice_e.qmd:17-19`). |
| Consistencia/auditoría: INFERENCIA causal documentada y smokes deterministas (`qjax105.qmd:42-56`; `ESTADO.md:11-24`). | Relojes atómicos, estabilidad a largo plazo, ruido 1/f, hardware: `sin_verificar` (`ESTADO.md:48`). |

**Condiciones para reclamar ganancia:** (1) brazo convencional con presupuesto real (no `NaN`) e igual `N_shots·T·n_qubits`; (2) estimador y prior idénticos, factorial `parametrización × estimador`; (3) ganancia que sobreviva a los controles de unidad y de filtro (el 4/3 de `qjax66.qmd:19` es jacobiano + postselección); (4) pre-registro de umbral, semillas y regla de parada; (5) validación primero en simulador con ruido y después en hardware/datos de reloj. Sin (1)-(5), cualquier «ventaja» es solo normalización de lectura.

### Gaps
- No se encontró literatura externa nueva (consulta limitada al repositorio, según alcance); las referencias citadas en `RESEARCH_NOTES.md` (Huelga 1997; Matsuzaki 2011; Chin et al. 2012) se reportan tal cual, sin verificación externa.
- **Observación para el controlador (task-observer):** el patrón «`con qang` se compara contra una línea base definida con `NaN` y se etiqueta *ganancia operativa*» (`qchronos.py:204-205`, `qjax98/99/100/101/102`) es una methodology worth logging: una comparación de recursos debería exigir presupuesto igualado en ambos brazos antes de usar la palabra *gain*. Subagente: no escribí al log de observaciones, conforme a `references/environments.md:208-213`.
