# BOOK_OUTLINE.md - Mapa Maestro del Tratado Bilingüe (96 Capítulos + Apéndices A-N)

**Título ES**: *Computación, información y física cuántica en el espacio qang* (`qang-libro-es.pdf` / `book/es/`)
**Título EN**: *Quantum Computing, Information and Physics in qang Space* (`qang-book-en.pdf` / `book/en/`)
**Web**: `https://viny2030.github.io/qang/` ([`/es/`](https://viny2030.github.io/qang/es/) · [`/en/`](https://viny2030.github.io/qang/en/))

**Nota de alcance:** este mapa conserva el detalle histórico hasta el cap. 56; los capítulos 57–96 y los apéndices A–N se listan al final, y `CHANGELOG.md` fija la versión vigente.

## Estructura por Partes, Capítulos, Módulos y Scripts de Verificación

### Parte I. Fundamentos: la métrica angular-probabilística (la unidad qang)
- **Cap. 1**: La unidad qang: definición, mili-qang y la ecuación de probabilidad (`qang.probability`, `qang.qga`)
  - *Scripts*: `tools/make_cap01_figures.py`, `tools/verify_cap01.py`, `tools/verify_qga_lecturas.py`, `examples/unit_circle_qg.py`, `examples/iqm_milliqang_qg.py` (§168).
- **Cap. 2**: Compuertas nativas, álgebra cerrada y el operador universal (`qang.algebra`, `qang.pulse_area`, `qang.sectors`, `qang.interop`)
  - *Scripts*: `tools/make_cap02_04_figures.py`, `tools/verify_cap02.py`, `examples/pulse_area_qg.py` (§160), `examples/sector_exposure_qg.py` (§68).
- **Cap. 3**: Reflexiones, Householder y la dinámica de Grover (`qang.algebra`, `qang.probability`)
  - *Scripts*: `tools/make_cap02_04_figures.py`, `tools/verify_cap03.py`, `examples/grover_noise_qg.py` (§63), `examples/amplitude_estimation_chebyshev_qg.py` (§37).
- **Cap. 4**: Estadística de muestreo, inferencia bayesiana y la distribución de Haar (`qang.statistics`, `qang.proportions`)
  - *Scripts*: `tools/make_cap02_04_figures.py`, `tools/verify_cap04.py`, `examples/few_shot_tomography_qg.py` (§35), `examples/shadows_vs_direct_qg.py` (§62).

### Parte II. Geometría local y óptica cuántica
- **Cap. 5**: El radio local de Bloch como medida de pureza y entrelazamiento (`qang.formulation`, `qang.complementarity`)
  - *Scripts*: `tools/make_cap05_figures.py`, `tools/verify_cap05.py`, `examples/qg_radius_witness_qg.py` (§98), `examples/complementarity_qg.py` (§127).
- **Cap. 6**: Polarización óptica y parámetros de Stokes en unidades qg (`qang.polarization`)
  - *Scripts*: `tools/make_cap06_figures.py`, `tools/verify_cap06.py`, `notebooks/qang_optics[_es].ipynb` (§83).

### Parte III. QAN, información y geometría de la información (`qang.qan`, `qang.qdist`, `qang.qfisher`)
- **Cap. 7**: Redes angulares cuánticas (QAN), información mutua en espacio qang e inversión regularizada (IQAN)
  - *Scripts*: `tools/verify_cap07.py`, `tests/test_qan.py`, `book/cap07_qan_mi_iqan.md`.
- **Cap. 8**: Acoplamiento QAN ↔ distribuciones de probabilidad
  - *Scripts*: `tools/verify_cap08.py`, `tests/test_qdist.py`, `book/cap08_qan_distribuciones.md`.
- **Cap. 9**: Información de Fisher en qga
  - *Scripts*: `tools/verify_cap09.py`, `tests/test_qfisher.py`, `book/cap09_fisher_qng.md`.

### Parte IV. Fases geométricas y metrología
- **Cap. 10**: Fases geométricas y el teorema de Stokes en la esfera (`qang.geometric`, `qang.phase`)
  - *Scripts*: `tools/make_cap07_figures.py`, `tools/verify_cap07.py`, `notebooks/qang_optics[_es].ipynb` (§84).
- **Cap. 11**: Metrología en qga (`qang.fisher`, `qang.clock_comparison`)
  - *Scripts*: `tools/verify_cap08.py`, `examples/fisher_natural_gradient_qg.py` (§159), `examples/clock_redshift_qg.py` (§126), `examples/ramsey_qg_operating_point.py` (§36), `examples/ghz_metrology_qg.py` (§58), `examples/thermal_states_qg_tanh.py` (§25).

### Parte V. Neutrinos: oscilación, materia y Majorana
- **Cap. 12**: Oscilación de sabor en el vacío
- **Cap. 13**: Efectos de materia (MSW)
- **Cap. 14**: Fases de Majorana, 0νββ, neutrinos estériles en el sector |11⟩ y proyecciones angulares (`qang.angular`, §155, §163)
  - *Notebooks*: `notebooks/qang_neutrinos[_es].ipynb`, `notebooks/qang_quantum_numbers[_es].ipynb`.

### Parte VI. Teleportación, bucles temporales y agujeros negros
- **Cap. 15**: Teleportación óptica y el límite del par de Bell
- **Cap. 16**: Doble carril, pérdida como borrado anunciado y fidelidad a larga distancia
  - *Notebooks*: `notebooks/qang_qpon_teleport[_es].ipynb`.
- **Cap. 17**: Curvas temporales cerradas por postselección (P-CTC) frente a D-CTC
- **Cap. 18**: Agujeros negros como scramblers
  - *Notebooks*: `notebooks/qang_methods[_es].ipynb`.

### Parte VII. Criptografía y números aleatorios certificados
- **Cap. 19**: Demarcación
- **Cap. 20**: BB84 en espacio qg
- **Cap. 21**: Números aleatorios certificados y auditoría de canal

### Parte VIII. Baterías, aprendizaje cuántico y filtro de simetría
- **Cap. 22**: Baterías cuánticas y redes
  - *Notebooks*: `notebooks/qang_criptografia_colab.ipynb`.
- **Cap. 23**: Redes neuronales cuánticas que conservan el peso (`WeightQNN`, `MultiClassQNN`, `qang.qsp`)
- **Cap. 24**: El filtro de simetría con matrices densidad
- **Cap. 25**: Calibración por eco y el sesgo de ruido
- **Cap. 26**: Geometría de la información aplicada
  - *Notebooks*: `notebooks/qang_qml[_es].ipynb` (§75–§123).

### Parte IX. Dinámica de muchos cuerpos, química y corrección de errores
- **Cap. 27**: Dinámica de muchos cuerpos en el sector de peso 1
- **Cap. 28**: Química y optimización en el sector de peso
  - *Reescritura*: `book/cap28_quimica_qaoa.md`, `qang.qchem`, `tools/verify_cap28.py`, `tests/test_qchem.py` (modelo: dímero de Hubbard de 4 qubits; H$_2$/LiH siguen en `RESEARCH_NOTES.md`).
- **Cap. 29**: Corrección de errores
  - *Reescritura*: `book/cap29_correccion_errores.md`, `qang.qecc`, `tools/verify_cap29.py`, `tests/test_qecc.py` (cubre código AD, borrado vs bit, rango de Schmidt del corte y coste ZNE; superficie $T_1$-aware, qutrits y RB sin verificar).

### Parte X. Caracterización, método y libro de cuentas
- **Cap. 30**: Caracterización de hardware en m-qg
  - *Reescritura*: `book/cap30_caracterizacion.md`, `qang.qchar`, `tools/verify_cap30.py`, `tests/test_qchar.py` (simulación; hardware sin verificar).
- **Cap. 31**: Metodología
  - *Reescritura*: `book/cap31_falsacion.md`, `qang.qfalsify`, `tools/verify_cap31.py`, `tests/test_qfalsify.py` (maquinaria del registro; el registro histórico sigue en el Apéndice E).
- **Cap. 32**: Qué se confirmó y qué no
  - *Reescritura*: `book/cap32_libro_de_cuentas.md`, `qang.qledger`, `tools/verify_cap32.py`, `tests/test_qledger.py` (auditoría de 90 submedidas de Cap. 7–31; las ventajas medidas en dispositivos siguen en `RESEARCH_NOTES.md`).

### Parte XI. Alcance, límites, hardware real y arquitectura
- **Cap. 33**: Teoría de cuerdas
  - *Scripts*: `tools/verify_cap33.py`, `tests/test_qcft.py`, `book/cap33_cuerdas_cft.md`.
- **Cap. 34**: Límites estructurales, equivalencias y resultados negativos
  - *Reescritura*: `book/cap34_limites_resultados_negativos.md`, `qang.qlimits`, `tools/verify_cap34.py`, `tests/test_qlimits.py` (límites exactos; fallos de §157–§164 y LiH citados, `unverified` en el capítulo).
- **Cap. 35**: Primeras corridas en hardware real (`qang.iqm`, §165, §168, §170)
  - *Reescritura*: `book/cap35_hardware_garnet.md`, `qang.qgarnet`, `tools/verify_cap35.py`, `tests/test_qgarnet.py` (`tested on hardware`; recalculado de `examples/data/iqm_*`; pre-registros comprobados contra git; sin réplica).
- **Cap. 36**: Arquitectura de software y ecosistema multi-SDK
  - *Reescritura*: `book/cap36_arquitectura_software.md`, `qang.qarch`, `tools/verify_cap36.py`, `tests/test_qarch.py` (auditoría del repositorio; cifras de IBM §137–§150 citadas, `unverified`).

### Parte XII. Nanocuántica, aplicaciones transversales e integraciones
- **Cap. 37**: Nanocuántica
  - Reescritura (16-nov-2026, Cap. 37): `qang.qnano`, `tools/verify_cap37.py`; túnel, Landauer, ruido binomial estabilizado, Fermi, NV/ODMR (exact; NV con fotones `unverified` en hardware).
- **Cap. 38**: Aplicaciones transversales leídas con qang
  - Reescritura (16-nov-2026, Cap. 38): `qang.qtransv`, `tools/verify_cap38.py`; Jordan–Wigner, eco de Hahn, TFIM, Aharonov–Bohm, Wigner, Fresnel, Unruh (exact).
- **Cap. 39**: `qang.integrations` (`qang.integrations`: mitiq, qiskit-experiments, QuTiP, Stim, sklearn, JAX, PyTorch, Qiskit Dynamics, Qibo, pytket, Braket, CUDA-Q)
  - Reescritura (16-nov-2026, Cap. 39): `qang.qintegr`, `tools/verify_cap39.py`; auditoría de `qang.integrations` (12/12 guardas, extras y tests) y filtro T1 sin SDK (exact); cifras con SDK `unverified`.

### Parte XIII. Física extendida: materia y antimateria, viajes en el tiempo y cuerdas
- **Cap. 40**: Materia y antimateria leídas con qang
  - *Scripts*: `tools/verify_cap40.py`, `tests/test_qanti.py`, `book/cap40_materia_antimateria.md` (exact; sin hardware; complementa el Apéndice G).
- **Cap. 41**: Viajes en el tiempo leídos con qang
  - *Scripts*: `tools/verify_cap41.py`, `tests/test_qtimeloop.py`, `book/cap41_viajes_en_el_tiempo.md` (exact para los mapas; CTC físicas `unverified`; continúa el Cap. 17).
- **Cap. 42**: La teoría de cuerdas leída con qang
  - *Scripts*: `tools/verify_cap42.py`, `tests/test_qstring.py`, `book/cap42_teoria_de_cuerdas.md` (exact para el modelo; XXZ de tamaño finito `mixed`; física de cuerdas `not adopted`; continúa el Cap. 33).

### Parte XIV. Sistemas autónomos: robótica e IA agéntica cuánticas
- **Cap. 43**: Robótica cuántica y control autónomo leídos con qang (`qang.qrobot`)
  - *Scripts*: `tools/verify_cap43.py`, `tests/test_qrobot.py`, `book/cap43_robotica_cuantica.md` (exact; IK variacional y SLAM `unverified`; ventaja en robot real `not adopted`).
- **Cap. 44**: IA agéntica cuántica leída con qang (`qang.qagent`)
  - *Scripts*: `tools/verify_cap44.py`, `tests/test_qagent.py`, `book/cap44_ia_agentica_cuantica.md` (exact; orquestación por LLM y políticas multiqubit `unverified`; ventaja de aprendizaje `not adopted`).

### Parte XV. Medición, ruido y protocolos de entrenamiento en qga
- **Cap. 45**: Benchmark de ruido entre cinco stacks (`tools/verify_cap45.py`; fase qga estable tras `qecho` y filtro de sector; `exact` / `sin_verificar` según la comparación).
- **Cap. 46**: Auditoría metrológica de compatibilidad y anatomía de las métricas (`tools/verify_cap46.py`; covarianza y límites de estimación).
- **Cap. 47**: Lecturas auditables: conteos, estimadores y covarianzas (`tools/verify_cap47.py`).
- **Cap. 48**: Amplitudes y fase azimutal: lo que una lectura $Z$ no puede estimar (`tools/verify_cap48.py`; resultado `against`).
- **Cap. 49**: Filtro de simetría y presupuesto de disparos: exposición, eco y desmezcla (`tools/verify_cap49.py`).
- **Cap. 50**: Métodos de calibración y mitigación (`tools/verify_cap50.py`).

### Parte XVI. Frentes de investigación prerregistrados (v0.18)
- **Cap. 51**: Inferencia no i.i.d., estimación no lineal, geometría de sectores y concentración (`qang.qbayes_noniid`, `qang.qestim_nonlinear`, `qang.qgeom_sector`, `qang.qconcentration`; T01–T04; 4 filas `exact`).
  - *Scripts*: `tools/verify_cap51.py`, `tests/test_qresearch_v018_ch51.py`, `book/{en,es}/qjax51.qmd`.
- **Cap. 52**: Mitigación con asignación óptima, curvatura de pulsos, fuga heterogénea y auditoría por lotes (`qang.qmitigation_alloc`, `qang.qcurvature`, `qang.qleakage_hetero`, `qang.qaudit`; T05–T08; 4 filas `exact`).
  - *Scripts*: `tools/verify_cap52.py`, `tests/test_qresearch_v018_ch52.py`, `book/{en,es}/qjax52.qmd`.
- **Cap. 53**: Neutrinos colectivos, química más allá de PySCF, metrología no markoviana y demarcación relativista (T09–T12; esquema sin filas en el libro de v0.18).
- **Cap. 54**: Retroalimentación robótica, bandidos cuánticos, mezcladores de sector y detección de cambios (T13–T16; esquema sin filas en el libro de v0.18).
- **Cap. 55**: Bioexcitones, radicales, atmósfera, dos corrientes, geofísica, gravitación, polarimetría, enlaces espaciales, scrambling y neutrinos de ultraalta energía (T17–T26; esquema sin filas en el libro de v0.18).
- **Cap. 56**: Auditoría del libro v0.18 sobre capítulos 7–52 (`tools/verify_cap56.py`; 221 filas, referencia heredada `H39` sin resolver y matiz `simulado` en `H45` documentados; sin `measured gain`).

### Cierre y frentes v0.19–v0.24 (capítulos 57–76)
- **Cap. 57**: Libro de v0.19: 26 payloads con dirección y verificación reproducible (`book/{en,es}/qjax57.qmd`).
- **Cap. 58**: Veinte frentes analíticos con helpers auditables (`book/{en,es}/qjax58.qmd`).
- **Cap. 59**: Frentes negativos, versión 0.19.0 y cierre de gates (`book/{en,es}/qjax59.qmd`).
- **Caps. 60–62**: Metrología Ramsey/NISQ con contraste polar, auditoría binaria preregistrada y polarimetría dual-rail (`book/{en,es}/qjax60.qmd`–`qjax62.qmd`).
- **Caps. 63–65**: Readout afín, sector y punto drag-free; QKD QBER y clave conservadora; QRNG, deriva y extractor (v0.21; `book/{en,es}/qjax63.qmd`–`qjax65.qmd`).
- **Caps. 66–69**: Fisher química, VQE con T1, calibración de kernels y meseta estéril (v0.22; `book/{en,es}/qjax66.qmd`–`qjax69.qmd`).
- **Caps. 70–72**: Máscara espectral antes de Born, codificación Fourier frente a qg y sesgo de lectura frente a truncación (v0.23; `book/{en,es}/qjax70.qmd`–`qjax72.qmd`).
- **Cap. 73**: Compilación consciente de ruido: decaimiento, crosstalk y lectura en Rydberg e iones atrapados (`book/{en,es}/qjax73.qmd`).
- **Cap. 74**: Metrología de lectura con disparos: qga, m-qg y corrección afín (`qang.qshots`, `tools/verify_cap74.py`, `book/{en,es}/qjax74.qmd`; 8192 disparos Aer, sin hardware).
- **Cap. 75**: Mitigación ZNE con disparos y presupuesto óptimo (`qang.qshots`, `qang.qmitigation_alloc`, `tools/verify_cap75.py`, `book/{en,es}/qjax75.qmd`; 60000 disparos Aer por nivel, sin hardware).
- **Cap. 76**: Compilación qang-aware validada con disparos: T1, lectura y selección (`qang.qcompile`, `qang.qshots`, `tools/verify_cap76.py`, `book/{en,es}/qjax76.qmd`; 40000 disparos Aer por candidata, sin hardware).
- **Cap. 77**: QML/encoding con disparos finitos: sesgo de lectura y presupuesto (`qang.qshots`, `qang.qcompile`, `tools/verify_cap77.py`, `book/{en,es}/qjax77.qmd`; barrido `N=256..8192` en Aer, sin hardware).
- **Cap. 78**: Prerregistro y hook IQM Garnet: ejecución auditable (`qang.qfalsify`, `qang.iqm`, `tools/verify_cap78.py --fake`, `book/{en,es}/qjax78.qmd`; ruta real parametrizada, sin hardware).

### Apéndices (Generados por `tools/make_appendices.py` y `tools/make_apendice_h.py`)
- **Apéndice A**: Catálogo de las 15 compuertas fundamentales en representación qg.
- **Apéndice B**: Fórmulas de transición, matrices de Gell-Mann y polinomios de Chebyshev.
- **Apéndice C**: Protocolo de calibración por eco e inversión en sectores de Hamming (§105–§108).
- **Apéndice D**: Referencia rápida de la API de `qang` (toma `qang.__version__` automáticamente).
- **Apéndice E**: Registro de falsación: predicciones pre-registradas verificables (commits y sha256).
- **Apéndice F**: Fundamento de análisis funcional: teorema de representación de Riesz-Fréchet.
- **Apéndice G**: Energía relativista y antimateria como lecturas qg (propuesta sin verificar + test §170).
- **Apéndice H**: Catálogo de submedidas qang (64 entradas en 7 familias desde `qang.measures`, generado por `tools/make_apendice_h.py`).
- **Apéndice I**: Registro de prerregistro v0.18 (`book/en/appendix_i.qmd`, `book/es/apendice_i.qmd`): 26 cargas T01–T26 con SHA-256, hash de código y control +50 qga (`tools/verify_prereg_v018.py`).
- **Apéndice J**: Registro de prerregistro v0.19 (`book/en/appendix_j.qmd`, `book/es/apendice_j.qmd`; capítulos 57–59).
- **Apéndice K**: Registro de prerregistro v0.20 (`book/en/appendix_k.qmd`, `book/es/apendice_k.qmd`).
- **Apéndice L**: Prerregistro v021 (`book/en/appendix_l.qmd`, `book/es/apendice_l.qmd`; capítulos 63–65).
- **Apéndice M**: Prerregistro v022 (`book/en/appendix_m.qmd`, `book/es/apendice_m.qmd`; capítulos 66–69).
- **Apéndice N**: Matriz `Measure12` construida desde `qang` (`book/en/appendix_n.qmd`, `book/es/apendice_n.qmd`).

### Nuevos capítulos 92–96 (dominios no investigados previamente)

- **Cap. 92**: Fluidos cuánticos e hidrodinámica leídos en unidades qg (`qang.qfluids`; `book/{en,es}/qjax92.qmd`; NumPy exacto; sin afirmación de física de fluidos).
- **Cap. 93**: Computación cuántica tolerante a fallos leída en unidades qg (`qang.qftqc`; `book/{en,es}/qjax93.qmd`; código de bit-flip, superficie d=3, decodero T1-aware; sin afirmación de umbral).
- **Cap. 94**: Internet cuántico y repetidores leídos en unidades qg (`qang.qinternet`; `book/{en,es}/qjax94.qmd`; entanglement swapping, fidelidad swapada; sin afirmación de ventaja de repetidor).
- **Cap. 95**: Sensores cuánticos leídos en unidades qg (`qang.qsensors`; `book/{en,es}/qjax95.qmd`; NV, inercial, grávimetro, inversión afín; sin afirmación de ventaja de sensor).
- **Cap. 96**: Termodinámica cuántica leída en unidades qg (prerregistro v0.27) (`qang.qthermo`, `qang.qprereg_v027`, `qang.qv027_fronts`; `book/{en,es}/qjax96.qmd`; Jarzynski T01, Otto/Carnot, ergotropía; sin afirmación de ventaja termodinámica).
