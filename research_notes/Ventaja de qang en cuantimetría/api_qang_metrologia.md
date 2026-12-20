# qang — API y evidencia de cuantimetría (inventario)

## ¿Qué módulos/funciones implementan metrología, Fisher, Ramsey/reloj/redshift/termometría y lecturas relacionadas?
### Takeaway
La metrología “de reloj/Fisher” está concentrada en `qang.qmetro` (JAX, fórmulas analíticas de Fisher/Ramsey/GHZ/termometría/redshift) y `qang.qchronos` (NumPy, lectura Ramsey en `qg_Z`/`qga`, presupuesto de disparos y comparación con/sin qang); `qang.qfisher` cubre Fisher clásica(Z)/QFI-Fubini-Study y gradiente natural (QAN/JAX), no relojes. `qang.clock_comparison` estima fase diferencial por elipse/momentos (NumPy) y `qang.statistics`/`qang.probability`/`qang.qga` proveen propagación de ruido de disparo, intervalos y escalas (`m-qg`, `qga`). `qang.qorbit`/`qang.qsensors` aportan lecturas de sensores/órbita con presupuesto de disparo, no metrología de reloj atómico.

### Cited Findings
- `qang.qmetro` (JAX, `jax_enable_x64`, `RAD_PER_QGA=2π/1000`): `ramsey_fisher_phi` (`I_F(φ)=C^2 sin^2 φ/(1-C^2 cos^2 φ)`), `ramsey_fisher_omega` (`T^2*I_F(φ;C=exp(-T/T2))`), `ghz_fisher_omega` (`n^2*T^2*exp(-2n*T/T2)`, paridad óptima), `product_fisher_omega` (`n*T^2*exp(-2*T/T2)`), `optimal_T` (maximiza `I_F(ω)/T` por gradiente en `logT`), `thermal_qz` (`tanh(x/2)`, `x=ħω/kT`), `thermal_fisher_x` (`(∂x qg_Z)^2/(1-qg_Z^2)=¼ sech^2(x/2)`), `thermal_fisher_T` (`x^2*I_F(x)`), `clock_redshift_phase` (`ω*T*g*Δh/c^2`), `shots_to_resolve_height` (`(z/(C*Δφ))^2`). — `qang/qmetro.py:1-84`
- `qang.qchronos` (NumPy, “simulación física estándar”, sin SDK; declara no relojes reales/datos atómicos/ventaja cuántica/hardware): lectura `qg_Z=C*cos(ωT+φ0)`, `C=exp(-T/T2)`; Fisher por disparo `(C^2-qg_Z^2)/(1-qg_Z^2)`; `fisher_omega_per_shot=T^2*I_F(φ)`; `shot_sigma_qga=1000/(2π*sqrt(I_F*N))`; `shots_for_phase_qga`; `imaginary_time_qz=-tanh(ωτ)`; `varqte_ry_trajectory` (Euler McLachlan RY, mismo esquema que `qang.qdynamics.varqte_ry_mclachlan`); `clock_redshift_qga`; `compare_without_qang` (errores en unidades separadas, `common_scale=NaN`, `shot_budget_qga=NaN`); `compare_with_qang` (errores en `qga`/`m-qg`, Fisher, `shot_sigma_qga`, `max_abs_error_*`, `n_shots`). — `qang/qchronos.py:1-240`
- `qang.qfisher` (JAX): métrica Fubini-Study/QFI (`QFI=4g`), Fisher clásica de lectura Z (`Σ_x ∂i p ∂j p / p`), `natural_step` con regularización `λI` obligatoria, `psd_gap`, `gradient_variance` (params uniformes en `[0,1000)` qga), conteo de circuitos QFI vs CFI_Z. Constantes `QFI_1Q_QGA=(2π/1000)^2`, `SIGMA_1Q_QGA=159.15 qga/√N`. — `qang/qfisher.py:1-66`
- `qang.clock_comparison` (NumPy): fase diferencial de dos relojes/interferómetros con fase común aleatoria; ajuste de elipse `x^2+y^2-2xyc=1-c^2`, `c=cos(2δ)`; `ellipse_estimate` (mínimos cuadrados, corrección de sesgo de cuadrados con `n_shots`), `moment_estimate` (solo fase común uniforme), `simulate_pairs` (binomial, `rng`), `redshift_phase` (`2πν (g h/c^2) t`). Asume contraste ideal/sin offset. — `qang/clock_comparison.py:1-119`
- `qang.statistics`: propagación exacta de ruido de disparo `Var(qg_Z_hat)=4*p0*(1-p0)/N=sin^2(θ)/N`; delta-method `Var(θ_hat)≈1/N` (cancela `sin^2`) lejos de polos; `confidence_interval_theta`; `empirical_theta_std` (simula con Qiskit `AerSimulator`+`RQangGate`, semillas). — `qang/statistics.py:1-205`
- `qang.probability`: ecuación de probabilidad/milli-qang (`m=1000*qg_Z`, lineal en `p0`, no ángulo), `shot_noise_milliqang=1000*|sin(θ)|/sqrt(N)`, `shots_for_resolution`, `pulse_error_milliqang`; separa `m-qg` de `qga`. — `qang/probability.py:1-156`
- `qang.qga`: escala angular `1000 qga/vuelta`; Fisher por disparo en qga constante `4π^2*10^-6 qga^-2`; `angle_sigma_qga=(1000/2π)/sqrt(N)`; conversiones qga/rad/p0/m-qg. — `qang/qga.py:1-132`
- Sensores/órbita relacionados (lectura en qg, no reloj): `qang.qsensors` (`nv_vector_reading_qg`, `inertial_phase_to_qg`, `atomic_gradiometer_reading_qg`, corrección afín/eco, `shot_noise_sensor_milliqang`); `qang.qorbit` (`track_error_qg`, `shot_noise_milliqang_orbit`, `compare_without_qang/with_qang`). — `qang/qsensors.py:1-165`, `qang/qorbit.py:156-244`
- Exportación API: `__init__` expone `qga/probability/sectors/formulation/qml/qsp` y módulos opcionales; incluye `qchronos,qorbit,qsensors,qthermo,qshots...` en imports de conveniencia. — `qang/__init__.py:1-181`

### Inferences
- La base metrológica del repo es principalmente analítica/simulada sobre observables de 1 qubit (Ramsey/Z) y estimación por conteos; no hay pipeline de reloj atómico real ni adquisición de hardware en estos módulos.

### Gaps
- No se inspeccionó en detalle `qang/fisher.py` nominal mencionado por docstring de `qmetro` (el archivo presente es `qang/qfisher.py`); tampoco se revisaron todos los módulos `qv*`/fronts no metrológicos. `experiments/p6_chrono_qg_sweep.json` no está en workspace (gitignored/ausente), solo el script y el resumen en `ESTADO.md`.

## ¿Cuáles son las fórmulas, parámetros, unidades/convenciones qg, backend y requisitos de seed/n_shots?
### Takeaway
Las fórmulas son cerradas y locales: Ramsey `qg_Z=C cos φ`, Fisher `I_F=(C^2-qg_Z^2)/(1-qg_Z^2)` (máx `C^2` en ecuador `qg_Z=0`), GHZ/paridad markoviana `I_F=n^2T^2e^{-2nT/T2}` vs producto `n*T^2e^{-2T/T2}`, termometría `qg_Z=tanh(x/2)`, redshift `Δφ=ωTgΔh/c^2`. Convención: `qg_Z∈[-1,1]`, `m-qg=1000*qg_Z`, `qga=1000*φ/(2π)` (1000 por vuelta); `m-qg` no es segundo/metro/rad.

### Cited Findings
| Módulo / función | Fórmula / lectura | Parámetros de entrada | Unidades/convención | Backend | seed / n_shots |
|---|---|---|---|---|---|
| `qmetro.ramsey_fisher_phi` | `I_F(φ)=C^2 sin^2φ/(1-C^2 cos^2φ)` | `phi,C` | φ rad; salida info por disparo | JAX (`jax_enable_x64`) | no aplica |
| `qmetro.ramsey_fisher_omega` | `I_F(ω)=T^2*I_F(φ;C=e^{-T/T2})` | `T,T2,phi=π/2` | T,T2 en mismas unidades físicas del llamador | JAX | no aplica |
| `qmetro.ghz_fisher_omega` | `n^2*T^2*exp(-2n*T/T2)` | `n,T,T2` | desfase markoviano independiente, paridad óptima | JAX | no aplica |
| `qmetro.product_fisher_omega` | `n*T^2*exp(-2*T/T2)` | `n,T,T2` | Ramsey individual producto | JAX | no aplica |
| `qmetro.thermal_qz/fisher_x/fisher_T` | `qg_Z=tanh(x/2)`, `I_F(x)=¼ sech^2(x/2)`, `I_F(lnT)=x^2I_F(x)` | `beta_omega=x` | `x=ħω/kT` adimensional | JAX | no aplica |
| `qmetro.clock_redshift_phase` / `shots_to_resolve_height` | `Δφ=ω*T*g*Δh/c^2`; `N=(z/(C*Δφ))^2` | `omega,T,dh,g,c,z,C` | Δφ rad; dh m; g m/s^2; c m/s | JAX/NumPy scalar | `n_shots` no; devuelve N requerido |
| `qchronos.ramsey_qg_z/contrast` | `C=exp(-T/T2)`, `qg_Z=C*cos(ωT+φ0)` | `omega,T,T2,phi0` | T>=0, T2>0 | NumPy | no |
| `qchronos.fisher_phase/omega_per_shot` | `(C^2-q^2)/(1-q^2)`, `T^2*I_F(φ)` | `qg_z,contrast,T` | `|qg_z|<=C<=1`, `|qg_z|<1` | NumPy | no |
| `qchronos.shot_sigma_qga/shots_for_phase_qga` | `σ_qga=1000/(2π*sqrt(I_F*N))`; `N=ceil((1000/(2π*δ))^2/I_F)` | `qg_z,contrast,n_shots,delta_qga` | qga; N entero | NumPy | requiere `n_shots>0` (o delta>0) |
| `qchronos.compare_without/with_qang` | baseline: errores separados + `NaN`; qang: `phase_error_qga`, `qg_z_*_mqg`, `fisher_phase_per_shot`, `shot_sigma_qga`, `max_abs_error_*` | `truth/measured` dicts, `contrast,n_shots` | `m-qg` y `qga` separados | NumPy | `n_shots` (default 10000) |
| `qfisher.fubini_study_metric` | `g_ij=Re[<∂iψ|∂jψ>-<∂iψ|ψ><ψ|∂jψ>]` | `state_fn, params` | params en qga; métrica `qga^-2` | JAX | no |
| `qfisher.classical_fisher_z` | `Σ_x ∂i p ∂j p / p` (Z) | `state_fn,params,eps` | `qga^-2` | JAX | no |
| `qfisher.gradient_variance` | `Var[∂θ0 L]` sobre params uniformes `[0,1000)` qga | `loss_fn,P,key,samples=200` | qga | JAX | requiere `key` PRNG JAX |
| `clock_comparison.ellipse_estimate` | LS sobre `A-2Bc+c^2=0`, `c=cos(2δ)`; corrección sesgo cuadrados | `x,y,n_shots=None` | `qg_Z` pares; δ en rad | NumPy | `n_shots>=2` opcional para unbiased |
| `clock_comparison.simulate_pairs` | binomial sobre `p=(1+cos(φ±δ))/2` | `delta,n_runs,n_shots,rng,phase_spread` | qg_Z simulados | NumPy | requiere `n_shots` y `rng` |
| `statistics.propagated_theta_std` / `empirical_theta_std` | delta: `~1/sqrt(N)`; empírico bootstrap por corridas Aer | `theta,n_shots,n_trials,seed` | rad | NumPy + Qiskit Aer | `n_shots>0`, `n_trials`, `seed` opcional |
| `probability.shot_noise_milliqang` | `1000*|sin(θ)|/sqrt(N)` | `theta,n_shots` | m-qg | stdlib | `n_shots>=1` |

Evidencia: `qang/qmetro.py:16-84`; `qang/qchronos.py:22-240`; `qang/qfisher.py:15-65`; `qang/clock_comparison.py:30-119`; `qang/statistics.py:69-201`; `qang/probability.py:139-151`; `qang/qga.py:52-132`.

### Inferences
- `qmetro`/`qfisher` son JAX (apto para `jax.grad/jit`), mientras `qchronos`/`clock_comparison`/`statistics`/`probability`/`qga` son NumPy/stdlib; por eso los smokes/verificadores separan backend (`jax` vs `numpy/exacto`).

### Gaps
- No hay en estos módulos un contrato de “backend de hardware real” para metrología (solo `statistics.empirical_theta_std` usa `AerSimulator`); no se observaron parámetros de calibración de reloj real (T1/T2 experimentales, Allan deviation) en API.

## ¿Qué resultados están registrados en ESTADO/experiments/tools/book y qué comparan?
### Takeaway
Hay resultados registrados para verificación analítica/simulada: Cap. 101 (`qchronos`) compara baseline sin qang vs con qang y registra métricas exactas/consistentes; Cap. 9/11 registran Fisher/operación Ramsey/GHZ “no gain”/termometría/redshift planificado; smoke áreas 1-9 registra metrología con JAX (`ramsey_fisher_phi=0.81`, `shots_resolve_1m_3sigma=104.042229`). No se encontró resultado registrado que muestre mejor precisión de qang frente a baseline; qang aporta escala común y presupuesto de disparo.

### Cited Findings
- `ESTADO.md` (2026-12-20): suite `1970 passed, 31 skipped`; smoke áreas 1-9 OK. Metrología smoke: `ramsey_fisher_phi=0.81`, `shots_resolve_1m_3sigma=104.042229`, backend `jax`, seed `None`. Cap. 101: `contrast=0.854636`, `phase_error_qga=5.000000`, `qg_z_error_mqg=-26.844765`, `imag_time_error_mqg=-8.272380`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`, `max_abs_error_mqg=26.844765`. Sweep tiempo (5 semillas, `n_shots=10000`): `phase_error_qga` media 4.45524/desvío 1.44920/varianza 2.10017; `qg_z_error_mqg` media -23.92. — `ESTADO.md:12-23,38-44`
- `tools/verify_cap101.py`: fija `OMEGA=1, T=π/2, T2=10, BIAS=0.02, TAU=1, DH=1, N_SHOTS=10000`; compara `compare_without_qang` vs `compare_with_qang`; asserta `common_scale/shot_budget_qga` NaN en baseline y valores esperados de fase/Fisher/presupuesto/errores `m-qg`/`qga`; chequea varQTE≈analítica. — `tools/verify_cap101.py:20-88`
- `tools/verify_areas_1_9.py`: metrología ejecuta `qmetro.ramsey_fisher_phi(π/2,0.9)` y `qmetro.shots_to_resolve_height(2π*429e12,1.0,1.0)`; reporta backend `jax`, seed `None`. — `tools/verify_areas_1_9.py:55-68`
- `tools/verify_cap09.py`: valida `CFI_Z=QFI=QFI_1Q_QGA` (4 ángulos), `QFI-CFI_Z>=0` (5 muestras n=3), NG regularizado mediana 22 vs euclidiano 58 (8 semillas, convergencia 8/8), varianza de gradiente escala por `(2π/1000)^2` (n=2..6). — `tools/verify_cap09.py:8-77`
- `tools/verify_cap11.py`: Ramsey máximo en `qg_Z=0` (`I_F=C^2`), pérdidas 90/95% en `φ=0.2` para `C=0.8/0.5`; `T*=T2/2`; GHZ/producto iguales por tiempo (`no gain`, n=2,5,10) y GHZ 0.0916× a `T=T2/2` fijo n=5; termometría `x*=2.399`, `qg_Z*=0.834`, `I_F*=0.439`; redshift Sr `Δφ=2.943e-3 rad=0.468 qga`, `N(3σ,C=1)=1.039e6`, `C=0.5=4.157e6`. — `tools/verify_cap11.py:1-55`
- `tools/verify_exp11_1.py`: reproduce Exp. 11.1 (máximos/pérdidas/T*, `σ_m=7.0711 m-qg` en `N=20000`, escala `159.15/sqrt(N)` qga). — `tools/verify_exp11_1.py:16-42`
- Tests: `test_qmetro.py` (3) cubre óptimo ecuador, no ganancia GHZ por tiempo, Fisher térmica cerrada. `test_qchronos.py` (9) cubre unidades, Ramsey/Fisher/presupuesto, trayectorias+varQTE, comparación sin/con qang (NaN baseline + valores qga/mqg), inválidos y ejecuta `verify_cap101.check()`. `test_qfisher.py` cubre CFI=QFI 1q, CFI<=QFI, conteo circuitos. `test_clock_complementarity.py` cubre elipse/momento/redshift/simulación. — `tests/test_qmetro.py:1-14`; `tests/test_qchronos.py:1-105`; `tests/test_qfisher.py:1-18`; `tests/test_clock_complementarity.py:1-75`
- Libro `qjax101`: tabla sin qang vs con qang (mismas magnitudes medidas): baseline `abs_err_phase_rad=0.031415927`, `common_scale=NaN`, `shot_budget_qga=NaN`; con qang `phase_error_qga=5.000000`, `qg_z_reading_mqg=-26.844765`, `qg_z_error_mqg=-26.844765`, `imag_time_error_mqg=-8.272380`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`, `max_abs_error_mqg=26.844765`, `max_abs_error_qga=5.000000`; texto afirma “no altera la dinámica ni mejora la precisión del modelo” y limita ganancia a escala/presupuesto. — `book/es/qjax101.qmd:9,35,58-68,71`
- Libro `qjax09`: contrasta baseline estándar vs qg/m-qg/qga; marca Fisher/cota `exact`, precondicionamiento `mixed`, meseta “Ninguna ganancia / against”; ventaja QNN `unverified`. — `book/es/qjax09.qmd:52-73,133-138`
- Libro `qjax11`: registra “no gain” GHZ bajo desfase markoviano (Huelga) y redshift como planificación exacta/no reproducida aquí; hardware `unverified`. — `book/es/qjax11.qmd:6,26-36,53-60,104,166`
- Libro `qjax105`: mapea área 4 metrología a `qang.qmetro/qchronos` y reporta smoke `ramsey_fisher_phi=0.81`, `shots_resolve_1m_3sigma=104.042229` (jax). — `book/es/qjax105.qmd:20,48`

### Inferences
- Las comparaciones “con/sin qang” registradas son de representación/contabilidad (unidad común, presupuesto de disparo, Fisher explícita), no de mejora de precisión física del estimador ni de ventaja cuántica experimental.

### Gaps
- No se halló en repo un experimento con resultado guardado que compare precisión empírica de un estimador qang vs estimador no-qang sobre los mismos datos reales/hardware. `p6_chrono_qg_sweep.json` no está presente para inspección directa (solo resumen en `ESTADO.md` y script existente). No se revisaron `.qmd` EN línea por línea, pero `ESTADO.md` indica paridad/índices chequeados tras cap.105.

## ¿Hay evidencia en repo de ventaja metrológica de qang (mejor precisión) o solo escala de lectura/auditoría común?
### Takeaway
No hay evidencia registrada de mejor precisión metrológica debida a qang. La evidencia sí muestra una ganancia operativa de representación: escala común (`qga`/`m-qg`) y presupuesto de disparo/Fisher explícito donde el baseline reporta `NaN`; la precisión/errores físicos de la simulación no mejoran.

### Cited Findings
- `qchronos.compare_without_qang` devuelve errores en unidades separadas y `common_scale=NaN`, `shot_budget_qga=NaN`; `compare_with_qang` devuelve errores convertidos a qga/m-qg más `fisher_phase_per_shot`, `shot_sigma_qga`, `n_shots`. — `qang/qchronos.py:198-240`
- `tests/test_qchronos.py` confirma el contrato: baseline NaN en escala/presupuesto; qang produce `phase_error_qga`, `qg_z_error_mqg`, `imag_time_error_mqg`, `max_abs_error_*`, `n_shots=10000` para el mismo sesgo. — `tests/test_qchronos.py:62-76`
- `tools/verify_cap101.py` usa el mismo estado verdadero/medido (sesgo +2% en ω) y solo cambia la lectura: con qang calcula métricas en qga/m-qg y Fisher/presupuesto; no hay métrica de “precisión mejorada”. — `tools/verify_cap101.py:29-88`
- `book/es/qjax101.qmd` declara explícitamente: “`qang` no altera la dinámica ni mejora la precisión del modelo…” y clasifica la ganancia como escala declarada + presupuesto de disparo. Tabla: baseline `abs_err_phase_rad=0.031415927`, `common_scale=NaN`, `shot_budget_qga=NaN`; qang `phase_error_qga=5.0`, `qg_z_error_mqg=-26.844765`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`. — `book/es/qjax101.qmd:58-68`
- GHZ en metrología markoviana: `qmetro`/`verify_cap11`/`qjax11` registran `no gain` en Fisher por tiempo óptimo (GHZ=producto) y 0.0916× a `T=T2/2` fijo n=5. — `qang/qmetro.py:33-43`; `tools/verify_cap11.py:26-37`; `book/es/qjax11.qmd:24-28,57`
- Barren plateaus: `qfisher`/`verify_cap09`/`qjax09` registran reescalado constante de varianza por cambio de unidad (`qga`), no mitigación (“no gain/against”). — `qang/qfisher.py:52-58`; `tools/verify_cap09.py:59-77`; `book/es/qjax09.qmd:32,72,137`

### Inferences
- La “ventaja” demostrada en artefactos inspeccionados es semántica/operativa (auditoría de unidades, comparación en escala común, presupuesto de shots) y depende de supuestos/modelo declarados; no es una ventaja metrológica empírica sobre baseline físico.

### Gaps
- No se encontró benchmark pre-registrado con datos reales comparando error de estimación (RMSE/bias/coverage) de protocolo qang vs no-qang bajo el mismo hardware/ruido real.

## Separación de estatus: simulación física estándar vs modelado teórico exploratorio / unverified
### Takeaway
Metrología/Fisher/Ramsey/termometría/redshift de `qmetro`/`qchronos`/`qfisher` y comparaciones asociadas están tratadas como simulación/identidades analíticas estándar (sin hardware ni datos reales). `qang.qtimeloop` y `qang.qbh` están explícitamente fuera de esa validación: exploratorio/`unverified`.

### Cited Findings
- `qchronos`: docstring lo marca “simulación física estándar”, sin relojes reales/datos atómicos/ventaja cuántica/hardware; advierte que CTCs de `qang.qtimeloop` son “modelado teórico exploratorio” y no forman parte del módulo. — `qang/qchronos.py:1-14`
- `qbh`: docstring marca “modelado teórico exploratorio / `unverified`”; solo Schwarzschild simplificado, sin datos reales/hardware/observaciones; separado de `qchronos`/`qtimeloop`. — `qang/qbh.py:1-14`
- `qtimeloop`: simulación de mapas CTC/postselección/Deutsch; declara “Se simulan mapas; la existencia física de CTC es `unverified`”. — `qang/qtimeloop.py:1-4`
- `ESTADO.md`: áreas 1-7 y 9 = simulación física estándar; área 8 (`qang.qbh`) = modelado teórico exploratorio/`unverified`; sin hardware/datos reales para relojes atómicos, estabilidad largo plazo, ruido 1/f, gravedad medida y CTC físicas. — `ESTADO.md:7,48`
- `qjax101`: estándar, no relojes reales/datos atómicos/ventaja cuántica/hardware; marca `qang.qtimeloop` como exploratorio/`unverified`. — `book/es/qjax101.qmd:9,71`
- `qjax105`: separa área 4 metrología (estándar) de área 8 `qbh` (exploratorio/`unverified`). — `book/es/qjax105.qmd:9-11,24,53,66-78`
- `qjax11`: resultados metrológicos marcados `exact`/`no gain`/planificación; hardware `unverified`. — `book/es/qjax11.qmd:55-59,104,160,166`

### Inferences
- Para cualquier afirmación metrológica en este repo, el límite de evidencia es: identidad analítica o simulación NumPy/JAX/Aer; no evidencia experimental de hardware real.

### Gaps
- No se revisaron resultados de hardware para otros frentes (p. ej. IQM/Garnet) más allá de metrología; existen módulos (`qgarnet`) pero no responden a la ventaja metrológica preguntada.

### Veredicto corto
**Sin evidencia de ventaja metrológica (mejor precisión) atribuible a qang en los artefactos inspeccionados.** Evidencia registrada: `qang` estandariza lectura/escala (`m-qg`, `qga`) y hace explícito presupuesto/Fisher (ej. `compare_without_qang` da `common_scale/shot_budget_qga=NaN`, `compare_with_qang` da `phase_error_qga=5.0`, `qg_z_error_mqg=-26.844765`, `fisher_phase_per_shot=0.730208`, `shot_sigma_qga=1.862502`, `n_shots=10000` en `verify_cap101`/`qjax101`). Metrología/Ramsey/Fisher: **simulación física estándar**; `qang.qtimeloop` y `qang.qbh`: **modelado teórico exploratorio / unverified**.
