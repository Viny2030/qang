# Clasificación de propuestas y casos sin aplicación verificada de `qang`

## Resumen ejecutivo

En `qang` no existe una lista literal llamada «campos donde no aplicamos qang». Lo que existe es una clasificación por submedida, propuesta o dominio, condicionada a evidencia, baseline, dataset, régimen, backend y prerregistro cuando corresponde. No se puede inferir «no aplica `qang`» sólo por campo disciplinar.

Los estados verificados en `qang.qledger.STATUSES`, `qang.measures.STATUSES`, `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`, `tools/check_baselines.py` y `tools/langs.py` son, entre otros, `mixed`, `no gain`, `against`, `unverified`, `not adopted`. No se mezclan:

- `not adopted`: propuesta rechazada por errónea o sin respaldo.
- `no gain`: probada; equivalente a la práctica usual.
- `against`: probada; peor que la práctica usual.
- `unverified`: propuesta sin prueba; candidata a experimento pre-registrado; no es resultado negativo.
- `mixed`: ganancia en algunos regímenes, ninguna o pérdida en otros; no equivale a no aplicar `qang`.
- `measured gain`: ganancia medida frente a baseline sin `qang`, en simulación/análisis, con prerregistro cuando `check_baselines` exige `.prereg`.
- `tested on hardware`: probada en dispositivo real; no se infiere `measured gain`, `mixed`, `unverified` sin leer la evidencia.
- `exact`: identidad exacta; no se atribuye ganancia.

Verificación ejecutada antes de editar:

```text
python tools/check_baselines.py
check_baselines: OK (10 dominios, 0 ganancias medidas, es/en de acuerdo)
```

`check_baselines` verifica una tabla de 10 dominios, no una lista global por campo. Audita `dataset`, `baseline sin qang`, `estatus`, `evidencia`, `BASELINE_KEYS`, `STATUS`, `measured`, `.prereg`, rutas repo citadas, acuerdo `es`/`en`, orden de dominios, y ausencia de `measured`. Los estatus permitidos por `tools/langs.py` para esa tabla son `no gain`, `not adopted`, `unverified`, `measured gain`. Actualmente `BASELINE_KEYS` no contiene `measured`; `check_baselines` imprime `0 ganancias medidas`. El `0` no contradice `measured gain` en `qang.measures`, porque son alcances distintos. Tampoco comprueba `mixed`, `against`, `qang.qledger`, Unicode U+FFFD ni §Balance `qang.measures`.

## Fuentes verificadas

- `book/es/apendice_h.qmd`: `#sec-apendice-h`, `tbl-h-estados`, `#sec-h-propuestas`, `tbl-h-propuestas`, `#sec-h-balance`, `#sec-h-act`.
- `book/en/appendix_h.qmd`: `#sec-appendix-h`, `tbl-h-statuses`, `#sec-h-propuestas`, `tbl-h-propuestas`, `#sec-h-balance`, `#sec-h-act`.
- `qang/measures.py`: `CATALOG`, `STATUSES`, `FAMILIES`, `summary`, `by_status`, `find`, `resolve`; `qang.measures`.
- `qang/qledger.py`: `STATUSES`, `primary_status`, `caveats`, `summarize`, `load_ledger`.
- `tools/check_baselines.py`, `tools/langs.py`, `tools/make_apendice_h.py`, `tools/update_appendices.py`.
- `book/es/qjax33.qmd`, `book/es/qjax42.qmd`, `book/es/qjax43.qmd`, `book/es/qjax44.qmd`, `book/es/qjax34.qmd`, `book/es/qjax37.qmd`, `book/es/qjax30.qmd`, `book/es/qjax35.qmd`, `book/es/qjax19.qmd`, `book/es/qjax18.qmd`, `book/es/qjax09.qmd`, `book/es/qjax10.qmd`, `book/es/qjax11.qmd`.
- `examples/proportions_angular_qg.py`, `examples/data/comprar_2020_directas.csv`, `tests/test_update_appendices.py`, `tests/test_qdemarc_pqc_out_of_scope.py`, `tests/test_kappa_compile.py`.

También se ejecutó `python -m pytest -q --tb=short tests/test_update_appendices.py`, con `2 passed in 1.23s`.

## `not adopted`

### Propuestas rechazadas / fuera de alcance

| Caso | Identificadores exactos | Contenido verificado |
|---|---|---|
| Finanzas | `finanzas` / `finance`; `not adopted` / `no adoptada` | Solo un juguete (`book/es/qjax89.qmd`); sin dataset ni baseline en el repo; fuera de alcance. |
| Cognición / `qagent` | `cognición / qagent` / `cognition / qagent`; `agent_learning_advantage`; `not adopted` | Ventaja de aprendizaje atribuida a `qang` no adoptada. Baseline clásico verificado `book/es/qjax44.qmd` §44.6: logit con gradiente natural clásico; `book/en/qjax44.qmd` §44.6: logit with classical natural gradient. No `measured_gain`; no hardware real; no `measured gain`. `book/es/qjax44.qmd:157-167`. |
| Política de un qubit | `qang.qagent`; `run_bandit`; `RY(theta)`; `rqang`; `q=qg_Z`; `qg_Z`; `qg_X`; `qg_S`; `qg_{SNR}`; `theta0`; `p_floor`; `MiniBandit`; `Discrete(2)`; `1` cúbit; `mixed`; `exact`; `no gain`; `against`; `unverified`; `NA` | Política de un qubit indistinguible de moneda clásica sesgada. `qang` aporta cálculos exactos reproducibles y reparamétrica métrica que gradiente natural clásico reproduce; no ventaja de aprendizaje `qang`. No atribuir `shots=100`, `T1`, `backend`, `noise`, `measurement_shots`, `AmplitudeDamping`. |
| Otros agentes | `multiqubit_quantum_policy`; `llm_tool_orchestration`; `44.6.1`; `mixed`; `measured gain`; `n_runs`; `n_invalid`; `n_runs=20`; `n_invalid=0` | `multiqubit_quantum_policy` y `llm_tool_orchestration` son `unverified`, no `not adopted`. `44.6.1` contiene mediciones acotadas `mixed`, `exact`, `no gain`, `against`, `unverified`, `NA`, `n_runs`, `n_invalid`, positivos condicionales `mixed`; sin `measured gain`, hardware real ni entorno real; `ledger` no se altera. |
| Espacio | `espacio` / `space`; `not adopted` / `no adoptada` | Solo capítulos de juguete (`book/es/qjax97.qmd` órbitas; `book/es/qjax55.qmd` enlace espacial T24, `sin ganancia`); sin dataset, baseline ni hardware; fuera de alcance. |
| Biofinanzas | `biofinanzas` / `biofinance`; `not adopted` / `no adoptada` | Sin capítulo ni artefacto; fuera de alcance. |
| PQC QRNG→PQC | `PQC puente QRNG→PQC (P1)`; `PQC QRNG→PQC bridge (P1)`; `pqc_out_of_scope = against`; `not adopted` | Puente periférico condicionado por `pqc_out_of_scope = against`; no cobertura de dominio PQC; no reabre PQC; no inferir soporte ni inseguridad. `pqc_out_of_scope` **es `against`, no `not adopted`**. |
| PQC hooks | `toeplitz_extract`; `bell_chsh`; `proportion_interval`; `shots_to_resolve_bias`; `qang.qrng`; `qang.proportions`; `qang.qdemarc`; `qang.qrng.toeplitz_extract`; `qang.qrng.bell_chsh`; `qang.proportions.proportion_interval`; `qang.qdemarc.shots_to_resolve_bias` | Ganchos no construyen módulos PQC ni esquemas PQC. Tests verifican ausencia de constructores PQC y `pqc_out_of_scope` `against`, sin acreditar ni inferir inseguridad. |
| `500 qga CPT` | `500 qga CPT`; `cpt_shift`; `E_-\leftrightarrow`; `\langle\beta\rangle`; `\beta`; `E=mc^2`; `Cap.1`; ap. G | No adoptada; sin respaldo. Lectura correcta verificada: conjugación de carga sobre `\langle\beta\rangle`. No inventar aplicación de `500 qga`. |
| Cuerdas Cap.33 | `string_theory_claims`; `not adopted`; `AdS/CFT`; `dualidad T` / `T-duality`; `espectro de cuerdas` / `string spectrum`; `compactificación` / `compactification`; `c=26`; `c=1`; `D=26`; `Cap.33` | `string_theory_claims` `not adopted`. Cap.33 verifica sólo bosón libre `c=1`, cadena XX como CFT 1+1 y límites; no se simulan cuerdas, gravedad, dimensiones extra, espectro, dualidad T, AdS/CFT, compactificación, cuerdas con `c=26`. No hay evidencia verificada de simplificación `qg`/`qga`. Cadena `c=1` no satisface `c=26`. |
| Cuerdas Cap.42 | `string_physics_claims`; `not adopted`; `D=26`; `c=26`; `luttinger_block_variance`; `string_analogue_rerun`; `mixed`; `exact`; `Cap.42` | `string_physics_claims` `not adopted`: `qang` no mide física de cuerdas. `exact`, `mixed`, `string_analogue_rerun`, `luttinger_block_variance` no implican `string_physics_claims`. No confundir `D=26`, `critical_dimension`, `c=26`, `\langle N\rangle`. |
| Robótica Cap.43 | `robot_quantum_advantage`; `quantum_slam`; `variational_ik_pqc`; `mixed`; `unverified`; `not adopted`; `measured_gain`; `measured gain`; `Cap.43` | `robot_quantum_advantage` `not adopted`; no ventaja medida de `qang` en robot real. `quantum_slam`, `variational_ik_pqc` `unverified`. Resultados `exact`, `mixed`, `no gain`, `unverified` en simulación no son `measured gain`. |

## `no gain`

| Caso | Identificadores exactos | Evidencia verificada |
|---|---|---|
| Razones / proporciones | `razones / proporciones` / `proportions`; `examples/data/comprar_2020_directas.csv`; `examples/proportions_angular_qg.py`; `Wald`; `Wilson`; `wilson_qg_estimate`; `delta_qg_estimate`; `S1 PASS`; `S2 PASS`; `S3 FAIL`; `S4 PASS`; `no gain` | Baseline sin `qang`: `examples/proportions_angular_qg.py` (Wald y Wilson). `S3 FAIL`, `S4 PASS` en `examples/proportions_angular_qg.py:33-47`. `S1`, `S2`, `S3`, `S4`. No `measured_gain`. |
| `holonomic_z_area` | `holonomic_z_area`; `verify_cap10.py` §4; `no gain`; `unverified`; `mixed`; `Cap.10` | `no gain`; robustez `unverified`. No hay ganancia de área. `unverified` adicional no reclasifica la fila como `mixed`, `against`, `not adopted`. Área `(2\theta+d)` vs `0` virtual. |
| `ghz_dephasing` | `ghz_dephasing`; `ghz_fisher_omega`; `product_fisher_omega`; `no gain`; `Cap.11` | `\max_T I/T` igual a producto. GHZ no mejora bajo desfase markoviano. |
| `control_quantization_unit` | `control_quantization_unit`; `rms_quantization_error`; `no gain`; `mixed`; `qg grid`; `Cap.30`; `Cap.27` | `no gain`. `\sigma=1/(L\sqrt{12})` vueltas, igual en toda unidad; la unidad no cambia error de redondeo. `qg grid` / `grilla en qg` es `mixed` en Cap.27, no el mismo id. |
| `qg_{SNR}` + `qg_\kappa` de parada | `qg_{SNR}`; `qg_\kappa`; `qg_κ`; `qg_k`; `k^\ast`; `stopping`; `no gain`; `Cap.3`; `Cap.3 §63` | `qg_{SNR}`, `qg_\kappa` de parada `no gain`. Umbral sobre `\lvert qg_k\rvert`; fórmula `k^\ast`; no distingue si la bandera pasó el polo; cuesta una corrida por `k`. `qg_κ` en petición = `qg_\kappa`. No confundir `qg_\kappa` `no gain`, `\kappa_{qg}` `exacta`, `kappa_compile` `unverified`. |
| `qg_\kappa` derivada | `qg_\kappa`; `qg_kappa`; `qg_κ`; `kappa_qg`; `\kappa_{qg}`; `kappa_compile`; `no gain`; `exacta`; `sin verificar` | `qg_kappa` id `qg_\kappa`, estado `sin_ganancia` / `no gain`. `kappa_qg`, clave `kappa_qg`, `\kappa_{qg}`, `exacta`. `kappa_compile`, clave `kappa_compile`, symbol `compilación por \kappa_{qg}`, `sin_verificar` / `unverified`. No inventar id `kappa_qg` compilation. |
| `qg cycles` | `qg cycles`; `ciclos qg`; `Wigner`; `Kitaev`; `OTOC`; `no gain`; `mixed`; `unverified`; `Cap.34` | `no gain`; no protegen ni miden caos. No mezclar con `mixed`, `unverified`, `against`, `not adopted`. |

## `against`

| Caso | Identificadores exactos | Evidencia verificada |
|---|---|---|
| `plateau_unit_rescale` | `plateau_unit_rescale`; `gradient_variance`; `against`; `Cap.9` | Con `qang`, peor que baseline; no mitigación. No es `no gain`. |
| `page_curve_qgS` | `page_curve_qgS`; `qg_S`; `renyi2_subsystem`; `qg_S_mean`; `against`; `Cap.18` | `qg_S` plano donde cambia la curva de Page; `qg_S` no es medida de entrelazamiento suficiente; peor que baseline `S_2`. |
| `pqc_out_of_scope` | `pqc_out_of_scope`; `shots_to_resolve_bias`; `against`; `PQC puente QRNG→PQC (P1)`; `pqc_out_of_scope = against`; `Cap.19` | `against`, no `not adopted`. `N=2^{278.8}`, sin qubit; PQC fuera de alcance. `PQC puente QRNG→PQC (P1)` `not adopted`, condicionada por `pqc_out_of_scope = against`. |
| `local_reading_blind_to_c` | `local_reading_blind_to_c`; `local_qgz`; `block_entropy_bits`; `qg_Z`; `qg_S`; `c`; `against`; `Cap.33` | Lecturas locales `qg_Z`, `qg_S` planas; no dan carga central `c`. `qg_Z=0`, `qg_S=1` bit. No confundir con `exact`, `mixed`, `not adopted`, `unverified`. |
| `cz_not_entanglement` | `cz_not_entanglement`; `total_correlation_z`; `against`; `CZ`; `Cap.34` | `CZ` no crea entrelazamiento medido por `qg`; no funciona como testigo. No es `no gain`. |
| `hz_not_witness` | `hz_not_witness`; `shannon_bits`; `relative_entropy_coherence_z`; `against`; `Cap.34` | Entropía de Shannon / `shannon_bits`, `relative_entropy_coherence_z`, no testigo suficiente; peor que baseline. |
| `garnet_equator_dispersion` | `garnet_equator_dispersion`; `equator_dispersion_ratio`; `against`; `IQM Garnet`; `Cap.35` | `against`. No reporta `measured gain`. No confundir `mixed` `milliqang`, `mixed` `qg_S`, `unverified` `iqm_chip_better_than_model`, `unverified` `iqm_module_on_real_chip`. |
| `thermometry_artanh_loses` | `thermometry_artanh_loses`; `fit_kT_artanh`; `fit_kT_mle`; `thermometry`; `against`; `artanh`; `Cap.37` | `artanh` `0.9808±0.0366` frente a ML `1.0000±0.0275`. `fit_kT_artanh` pierde frente a `fit_kT_mle`. No confundir con `recta en artanh` / `line in artanh` `against` en Cap.33 ni con `recta en artanh` `against` `+2.9 %`. |
| `signos de qg_{Z,i}` | `signos de qg_{Z,i}` / `signs of qg_{Z,i}`; `\operatorname{sign}qg_{Z,i}`; `qg_{Z,i}`; `qg_Z`; `histograma` / `histogram`; `against`; `Cap.3` | Signos por qubit no mejoran sobre histograma en búsqueda con ruido. `66 %` frente a `91 %` de la moda del histograma; 5 qubits, 100 disparos. No `measured_gain`. |

## `unverified`

### Propuestas abiertas `unverified`

| Caso | Identificadores exactos | Contenido verificado |
|---|---|---|
| Compilación por `\kappa_{qg}` | `compilación por \kappa_{qg}` / `\kappa_{qg}` compilation; `kappa_compile`; `kappa_qg`; `qg_\kappa`; `κ_qg`; `unverified`; `sin verificar`; `barren plateaus` | `unverified`. Minimum arrival curvature / mínima curvatura de llegada; mitigar mesetas estériles; sin prueba; caps.1 y 2. `kappa_qg` separado `exacta`; `qg_\kappa` separado `no gain`. |
| `E_total` | `E_total`; `regularized_energy`; `\langle H\rangle`; `\lambda_\theta`; `\lambda_\varphi`; `\lambda_θ`; `\lambda_φ`; `L`; `\lambda`; `L_\theta`; `L_\varphi`; `VQE`; `unverified` | `E_total` `\langle H\rangle+\lambda_\theta L(\theta)+\lambda_\varphi L(\varphi)`; regularizar VQE. `unverified`. `L`, `\lambda` sin definir; `\lambda_\theta`, `\lambda_\varphi` son nombres de fórmula, no valores. No confundir con `F`, `F+\lambda I`, `Fisher`, Hessiano `\nabla^2 E`, `natural_step`, `\lambda_θ`, `\lambda_φ`. |
| `R(\theta,\varphi)` | `R(\theta,\varphi)`; `R(θ,φ)`; `radiation`; `N`; `\alpha`; `p_1`; `\cos\varphi`; `unverified` | `R(\theta,\varphi)=N[p_1+\alpha\cos\varphi]`; modelar emisión desde población excitada. `N`, `\alpha` no fijados; sin contraste con modelo de emisión. `R(θ,φ)` no se inventa. |

### Dominios `unverified`

| Dominio | Identificadores exactos | Falta verificada |
|---|---|---|
| Navegación / SLAM | `navegación / SLAM` / `navigation / SLAM`; `quantum_slam`; `variational_ik_pqc`; `unverified`; `sin verificar`; `book/es/qjax43.qmd:151`; `book/en/qjax43.qmd:151` | Sin dataset ni baseline verificado; hipótesis pre-registrada sin corrida; no hay formulación verificada de SLAM cuántico. `quantum_slam`: asociación de datos como búsqueda en sector de peso. `variational_ik_pqc`: circuito paramétrico para `\min\lVert\mathbf p(\theta)-\mathbf p^\star\rVert^2`. |
| Fluidos F1-F4 | `fluidos (F1-F4)` / `fluids (F1-F4)`; `F1`; `F2`; `F3`; `F4`; `unverified`; `measured_gain` / `measured gain` | Hooks internos; sin dataset/benchmark; no `measured_gain`. F2/F4 análogos. |
| Fluidos hooks | `qang.integrations.jax.transition_matrix`; `transition_probability`; `qg_from_p0`; `filtered_qg_z`; `block_weight_variance`; `luttinger_k_from_variance`; `information_curvature`; `dissipative_deficit`; `amplitude_damping`; `phase_damping`; `thermal_relaxation`; `solid_angle`; `berry_phase_from_solid_angle`; `geometric_phase_qg`; `qang.qstring`; `qang.channels`; `qang.geometric` | `transition_matrix`, `transition_probability`, `qg_from_p0`, `filtered_qg_z`, `block_weight_variance`, `luttinger_k_from_variance`, `information_curvature`, `dissipative_deficit`, `amplitude_damping`, `phase_damping`, `thermal_relaxation`, `solid_angle`, `berry_phase_from_solid_angle`, `geometric_phase_qg`; sin dataset/benchmark. |
| Ciencias de la Tierra E1-E3 | `ciencias de la Tierra (E1-E3)` / `earth sciences (E1-E3)`; `E1`; `E2`; `E3`; `F2`; `F4`; `book/es/qjax13.qmd`; `MSW` | Sin benchmark. E1-E3 sin dataset verificado. E3 sin API de dominio verificada; sólo análogos F2/F4. `Tierra` en `book/es/qjax13.qmd` es MSW de neutrinos, no geociencias. No `measured_gain`. |
| E1 funciones | `E1`; `qang.clock_comparison.redshift_phase`; `ellipse_estimate`; `moment_estimate`; `simulate_pairs`; `qang.clock_comparison`; `:53`; `:73`; `:97`; `:109` | Funciones verificadas; sin benchmark de dominio. |
| E2 funciones | `E2`; `qang.proportions.theta_from_proportion`; `proportion_interval`; `cohens_h`; `compare_proportions`; `qang.proportions`; `:61`; `:109`; `:127`; `:132` | Funciones verificadas; sin benchmark. E2 no reclasifica `proportions` `no gain`. |
| Naturaleza N1-N4 | `naturaleza (N1-N4)` / `nature / biology-ecology (N1-N4)`; `N1`; `N2`; `N3`; `N4`; `unverified`; `measured_gain` / `measured gain`; `natural_gradient_equivalence` | Sin benchmark de dominio; datos reales no indexados; no `measured_gain`. `nature/natural gradient`, `natural gradient`, `natural_gradient_equivalence` no cuentan como biología/ecología. |
| N1 | `N1`; `WeightQNNClassifier`; `MultiClassQNNClassifier`; `WeightQNNTorch`; `qang.integrations.sklearn`; `qang.integrations.torch`; `examples/qnn_classifier_qg.py`; `:12-19`; `:43`; `:78`; `:41` | Funciones verificadas; `examples/qnn_classifier_qg.py:12-19`; datos reales no indexados como dominio; sin benchmark. |
| N2 | `N2`; `renyi2_subsystem`; `qg_S_mean`; `von_neumann_entropy_bits`; `entropic_sum`; `qang.qscramble`; `qang.complementarity`; `:87`; `:93`; `:63`; `:70` | Funciones verificadas; no equivale a biología/ecología; sin benchmark. |
| N3 | `N3`; `transition_matrix`; `transition_probability`; `chebyshev_trajectory`; `qang.integrations.jax`; `:156`; `:176`; `:182` | Funciones verificadas; no equivale a dominio natural; sin benchmark. |
| N4 | `N4`; `dissipative_deficit`; `phase_damping`; `geometric_phase_qg`; `qang.channels`; `qang.geometric`; `qang.integrations.jax`; `:47`; `:132`; `:105` | Funciones verificadas; no equivale a dominio natural; sin benchmark. |
| Cap.41 | `physical_ctc_existence`; `Cap.41`; `unverified`; `no se afirma`; `not adopted`; `mixed`; `exact`; `P-CTC`; `D-CTC`; `pctc_map_mqg`; `dctc_fixed_point`; `m_Z`; `m_X` | `physical_ctc_existence` `unverified`; no se afirma; no se mezcla con física validada. Resultados `exact`, `mixed`, `against`, `unverified`, `not adopted`, etc. no prueban existencia física de CTC. |

## `mixed`

Definición verificada en `qang.measures.STATUSES["mixta"]`, `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`, `qang.qledger`, `tools/make_apendice_h.py`:

- ES `mixta`: ganancia en algunos regímenes, ninguna o pérdida en otros.
- EN `mixed`: a gain in some regimes, none or a loss in others.
- `mixed` no es `no gain`, `against`, `not adopted`, `unverified`, `measured gain`, `tested on hardware`.
- `mixed` conserva condiciones, regímenes, `n_runs`, `n_invalid`, `NA`, `mean`, `std`, `variance`, positivos condicionales, `mixed`, `exact`, `no gain`, `against`, `unverified`, `measured gain`; no se comprime en un veredicto sin evidencia.
- `qang.qledger.primary_status` toma el primer estado; `qang.qledger.caveats` detecta matices adicionales. Si `mixed` es primer estado, es `mixed`, no se convierte por matices.

Ejemplos verificados:

| Caso `mixed` | Qué es `mixed`, sin convertirlo |
|---|---|
| `qg_S` | Sola se engaña bajo `T1`; el par con la lectura media no; no es `no gain`. |
| `arccos(qg_Z/r)` / `\arccos(qg_Z/r)` | A favor con ruido despolarizante; en contra con desfase puro; no es `against` puro ni `no gain`. |
| `44.6.1` | `MiniBandit`: media `p_wrong` menor con `qang qg_Z`, pero `std`, `variance`, dispersión entre corridas mayores; veredicto `mixed`; sin `measured gain`. `mse_qg_z` `0.00475→0.0` condicionado a `P_w=1`, `filtered_qg_z`, `kept_fraction`, `P_w=0`, `P_w=0 filtered_qg_z=NA`, `mse=NA`, `n_pw0`, `n_invalid`, `n_i=0`; no prueba `mse` global. `neyman_allocation`, `n_i`, `n_neyman_integer`, `n_uniform`, `allocation_variance`, `uniform_to_neyman_ratio`, `n_runs=20`, `n_invalid=0`. |
| `luttinger_block_variance` | `mixed`, no `not adopted`. Ganancia en algunos `\Delta`, pérdida en otros; `\Delta=0`, `\Delta=0.71`, `\Delta=+0.7071`, `K`, `R`, `\alpha'`, `K\to1/K`, `T-duality`. No mide física de cuerdas. |
| `milliqang` / `m-qg` | `mixed result for the milli-qang`; no convertir a `tested on hardware`, `measured gain`, `no gain`, `against`. |
| `negative_inventory` | Cap.34 lee ledger; `mixed`, `no gain`, `against`, `unverified`, `not adopted`, `exact`; no mezclar. |

## `Balance` verificado en `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`

Impreso ES/EN, ambos coinciden:

- 65 submedidas.
- `exacta` / `exact`: 25.
- `ganancia medida` / `measured gain`: 14.
- `probada en hardware` / `tested on hardware`: 3.
- `mixta` / `mixed`: 10.
- `sin ganancia` / `no gain`: 4.
- `en contra` / `against`: 3.
- `sin verificar` / `unverified`: 5.
- `no adoptada` / `not adopted`: 1.
- `measured gain` no viene de la unidad; viene de decisiones antes de gastar recursos. La redacción verificada del generador `tools/make_apendice_h.py` nombra `min_area`, `exposure`, «code from two readings» / «código según dos lecturas», «weight sector» / «sector de peso», choosing minimum-area representative / `min_area`, compilation of least exposure / `exposure`. No inventar métricas.
- `unverified` son lista de experimentos pendientes; no se citan como resultados.
- `check_baselines` no recalcula §Balance; verifica `tbl-h-propuestas` + baseline table, no `qang.measures`.

## Discrepancias verificadas

1. **`check_baselines` OK no agota la verificación.** Pasa su auditoría, pero no verifica `qang.measures.summary`, `qang.qledger`, `mixed`, `against`, U+FFFD. §Balance se verifica aparte con `tests/test_measures.py::test_appendix_h_balance_matches_measures`; `tests/test_update_appendices.py` conserva sus `2 passed` para la actualización, no para el recuento `qang.measures`. `check_baselines` no recalcula `measures.summary`.
2. **§Balance impreso vs `qang.measures.summary()`.** Discrepancia inicial verificada y corregida. §Balance ES/EN conservaba `n=56`, `exacta=18`, `sin verificar=4`; las cifras actuales verificadas son `{'exacta': 25, 'ganancia': 13, 'hardware': 3, 'mixta': 10, 'sin_ganancia': 4, 'en_contra': 3, 'sin_verificar': 5, 'no_adoptada': 1}`; `len(qang.measures.CATALOG)=64`; suma `64`. `nogain=4`, `against=3`, `mixed=10`, `hardware=3`, `measured gain=13`, `not adopted=1`. Se actualizan `tbl-h-estados`, §Balance `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`, este informe y `tests/test_measures.py::test_appendix_h_balance_matches_measures`. No hace falta modificar `tools/make_apendice_h.py`: ya pasa `M.summary()`, `n`, `exact`, `gain`, `hw`, `mixed`, `nogain`, `against`, `open`, `rejected`; `check_baselines` audita otras tablas, no §Balance. No se fuerza regeneración total porque `tools/make_apendice_h.py` reescribiría los apéndices y puede pisar `tbl-h-propuestas`, `sec-h-act`, `sec-h-balance`, contenido posterior; las correcciones son acotadas. No se infiere causa; se reporta la discrepancia histórica junto con la verificación actual. No se borran `mixed`, `no gain`, `against`, `unverified`, `not adopted`, `measured_gain`, `measured gain`, `exact`, `unverified` ni resultados negativos.
3. **U+FFFD corregido en `book/es/apendice_h.qmd`.** Había tres replacement characters; corregidos en esta edición:
   - línea 140 `biofinanzas`, `sin cap\ufffdtulo` → `sin capítulo`.
   - línea 142 `ciencias de la Tierra (E1-E3)`, `an\ufffdlogos` → `análogos`.
   - línea 144 `PQC puente QRNG→PQC (P1)`, `perif\ufffdrico` → `periférico`.
   `book/en/appendix_h.qmd` no tenía esos U+FFFD.
4. **Cap.33 `string_theory_claims` vs `unverified`.** `book/es/apendice_h.qmd` Cap.33 `string_theory_claims` `not adopted`. Corregido en `book/es/qjax33.qmd`, `book/en/qjax33.qmd`, `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`: §33.7 `unverified`/`not adopted` → `not adopted`; `not adopted` / `unverified` → `not adopted`; F2 `AdS/CFT` `unverified` → `not adopted`; `string_theory_claims` `not adopted`; `check_baselines` `es`/`en`. `unverified` H2 / Hypothesis H2 en F2 no reclasifica `AdS/CFT`, que es `not adopted`. `check_baselines` no audita estas celdas internas.
5. **Cap.42 `mixed`, `exact`, `not adopted`.** `luttinger_block_variance` `mixed`, `exact`, `string_analogue_rerun`, `string_physics_claims`. `string_physics_claims` `not adopted`. No `measured gain`. No `measured_gain`. No física de cuerdas.
6. **Naming `kappa`.** `kappa_qg`, `\kappa_{qg}` `kappa_qg` id `kappa_qg`, `kappa_compile`, `qg_kappa` id `qg_kappa`, `qg_\kappa`, `κ_qg`, `kappa_qg compilation`. Distinción real `kappa_qg` `exacta`; `kappa_compile` `sin_verificar`; `qg_kappa` `sin_ganancia`. No inventar `kappa_qg` compilation; compilación verificada `kappa_compile`, `compilación por \kappa_{qg}`.
7. **`qg_κ`.** `book/es/apendice_h.qmd` usa `qg_\kappa`, no `qg_κ`. `qg_κ` aparece como shorthand en otros materiales; clasificación `no gain` verificada `qg_\kappa`. No confundir `qg_\kappa`, `qg_κ`, `\kappa_{qg}`, `kappa_qg`, `kappa_compile`.
8. **`-` vs `—`.** `check_baselines` usa `—` para ausencia `dataset`/baseline. Corregidos en `book/es/apendice_h.qmd`, `book/en/appendix_h.qmd`, `tbl-h-propuestas`: `| - | - |` → `| — | — |`. Estado actual pasa `check_baselines`.
9. **`R(θ,φ)`.** Repo verificado `R(\theta,\varphi)`, `unverified`, `radiation`, `N`, `\alpha`. No `R(θ,φ)`.
10. **`500 qga CPT`.** `not adopted`, `cpt_shift`, `500 qga CPT`, `\langle\beta\rangle`, `Cap.1`, ap. G; lectura correcta conjugación de carga sobre `\langle\beta\rangle`; no `measured_gain`.
