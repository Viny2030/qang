# Computación, información y física cuántica en el espacio qang (qg)

**Tratado integral — índice maestro consolidado (versión en español).**
Une los dos índices de octubre de 2026 (*Tratado… Índice Maestro Consolidado* e *Índice Maestro… Experimental*)
sin recortar ninguna propuesta, y agrega lo que el repositorio ya tiene y ninguno de los dos índices recogía.
Base: qang 0.12.0, `RESEARCH_NOTES.md` §1–§164 y Apéndice A.

## Cómo leer las marcas

| marca | significado |
|---|---|
| **§N** | respaldado: sección de `RESEARCH_NOTES.md` con código, test y, cuando corresponde, predicciones pre-registradas |
| ⚠️ | está en el repo, pero el índice original lo decía distinto: el texto ya va corregido |
| 🔬 | propuesta del índice original sin respaldo en el repo todavía: hay que demostrarla (o sacarla) antes de escribir el capítulo |
| 🆕 | propuesta nueva para desarrollar dentro del libro |
| 🧪 | candidato a medición en hardware real (IQM Resonance) |

Regla general del libro: todo lo que diga "en dispositivo" es sobre **modelos de ruido simulados** de IBM o IonQ
hasta que exista una corrida real (Parte X).

---

## PARTE I. Fundamentos: la métrica angular-probabilística (la unidad qang)

### Capítulo 1. La unidad qang: definición, mili-qang y la ecuación de probabilidad ✅ escrito
1.1 Definición del qang: regla de Born p₀ = cos²(θ/2), sesgo polar qg_Z = ⟨σ_z⟩ = 2p₀ − 1 = cos θ, ángulo qang y qg_S; el qang como unidad de ingeniería (analogía del decibelio) — §7; figura: el círculo qang con escala en m-qg; **analogía cerrada y probada en cap. 109**
1.2 Teoría del mili-qang: definición y escala (−1000 a +1000 m-qg); lineal en probabilidad (1 m-qg = Δp₀ = 0,0005), no lineal en ángulo (1 mrad en el ecuador, 2,56° junto al polo); resolución por disparos σ_m = 1000 sin θ/√N y N = (1000 sin θ/δ)²; presupuesto de error de compuerta en m-qg; gradiente polar ∇_qg = dm/dθ y curvatura κ_qg = |d²m/dθ²| — §160, §167; figuras: regla del mili-qang, resolución por disparos, presupuesto de pulso
1.3 La ecuación de probabilidad del qang y del mili-qang: θ, qg_Z, qg_S y m como funciones exactas de p₀; tabla de anclajes; generalización a varios resultados por la distancia estadística de Wootters (ángulo de Bhattacharyya) — §167; figura: las lecturas de una misma probabilidad
1.3b 🆕 La escala angular qga de la Fundamentación geométrica (1000 qga por vuelta, distinta del m-qg, que es una lectura): Born en qga, coordenada azimutal qg_φ, Fubini–Study e información de Fisher en qga, curvatura de Berry; tres errores del documento fuente corregidos; propuesta sin verificar de energía relativista y antimateria con su tabla de nombres — `tools/verify_cap01.py`
1.4 Por qué medir en qg: la brecha geometría–probabilidad (singularidad del gradiente y varianza dependiente del estado) — §1, §5
1.5 Inversión θ = arccos(qg_Z) y el signo de rama — §65
1.6 La entropía del resultado qg_S, su invertibilidad por mitades y sus barras de error — §2, §7, §51
1.7 El ángulo qang como transformación arcoseno de una proporción (Bartlett, Anscombe, Freeman–Tukey) — §125
1.8 Estados mixtos y registros de varios qubits — §3, §4, §45
1.9 En código: `qang.probability` como herramienta de análisis (`analyze`) — §167
1.10 Alcance y límites de la base: no es física nueva sino una escala de trabajo; primera prueba en hardware (§168, IQM Garnet): 1,64 m-qg por compuerta X, errores de ángulo de 16–55 m-qg, M2 falló; figura de hardware; propuestas abiertas sin verificar (energía regularizada, función de radiación, mesetas estériles) — §168

### Capítulo 2. Compuertas nativas, álgebra cerrada y el operador universal
2.1 La compuerta elemental RQangGate(qg_Z) y su descomposición nativa en Ry(θ) — §6
2.2 El operador universal U3_qang(qg_Z, φ, λ): matriz algebraica cerrada y desacople de fases — **cerrado y probado en cap. 110**
2.3 Verificación de U3_qang contra librerías estándar a precisión de máquina (I, H, X, Z) — **cerrado y probado en cap. 110**
2.4 Generalización a qudits (d ≥ 3) por la subálgebra de Cartan de su(d) y matrices de Gell-Mann — **cerrado y probado como identidad en cap. 111** (sin ventaja; sin hardware)
2.5 El principio de área de pulso mínima (`qang.pulse_area`) y el amortiguamiento cos θ·e^(−θ²σ²/2) — §160
2.6 La compuerta qg con signo y la pantalla sin ruido de cuánto T1 deja pasar el filtro — §68
2.7 Un único orden de qubits para todos los SDK (Qiskit, Cirq, PennyLane, Braket, pytket) — §130
2.8 Sobre la base del capítulo 1: preparar desde p₀ o m-qg; la compuerta como ecuación de probabilidad (un número en m-qg fija su acción, capacidad 1 − qg_S); el área de pulso en m-qg — §160, §167; figura: error de R_x en m-qg, ángulo pedido frente a representante de área mínima
2.9 🆕 Ángulos de compuerta en la escala qga del capítulo 1 (X = 500 qga, H en 250 qga, R_X(324°) = R_X(900 qga), período de R_ZZ = 500 qga); el corrimiento aleatorio como ½θ²σ²κ_qg; propuestas sin verificar contra las mesetas — `tools/verify_cap02.py`

### Capítulo 3. Reflexiones, Householder y la dinámica de Grover
3.1 🔬 Matrices uniestocásticas y estocásticas de rotación cerrada sin funciones trascendentes
3.2 🔬 El reflector de Householder en espacio qang: H(qg_Z) = −qg_Z·σ_z − √(1−qg_Z²)·σ_x
3.3 🔬 El difusor de Grover como reflexión qg pura: D(qg_Z) = −H(qg_Z)
3.4 🔬 Probabilidad de transición entre dos estados qg: P(q1→q2) = [1 + q1q2 + √((1−q1²)(1−q2²))]/2
3.5 La trayectoria de Grover como polinomio de Chebyshev: qg_Z(θ_k) = cos((2k+1)θ_0) — §37
3.6 Límites analíticos, ángulo grueso y sobreoscilación cuando M/N no es despreciable; Grover con ruido: la lectura qg pierde contra el histograma — §37, §63
3.7 Estimación de amplitud de Grover en el simulador ruidoso de IonQ — §39
3.8 Sobre la base del capítulo 1: la probabilidad de transición tiene ángulo qang γ (el ángulo entre los estados) y lectura 1000·r₁·r₂ m-qg; la trayectoria de Grover y la resolución por profundidad en m-qg — §37, §166, §167; figura: trayectoria de Grover en m-qg (a = 0,1 y 0,3)
3.9 🆕 Reflexiones y Grover en la escala qga: composición aditiva en qga (no en m-qg), arco de Fubini–Study constante por iteración, bandera de Grover en qga (paso 4t, k* = round(125/t_qga − ½)), información m²·4π²·10⁻⁶ qga⁻²; propuestas sin verificar de energía y radiación — `tools/verify_cap03.py`

### Capítulo 4. Estadística de muestreo, inferencia bayesiana y la distribución de Haar
4.1 Propagación del ruido de disparo por el método delta: Var(θ̂) ≈ 1/N — §5, §125
4.2 La distribución de Haar en espacio qg: teorema de la caja de sombrero de Arquímedes, qg_Z ~ U(−1, 1) — §15
4.3 Estimador bayesiano Beta-Binomial: intervalos exactos cerca de los polos frente al colapso del método delta — §5, §125
4.4 Estimadores insesgados de segundo orden para qg² y el radio local r² (`qg2_unbiased`) — §97, §126
4.5 ⚠️ Presupuesto adaptativo de disparos — §143 (planificar disparos para una precisión qg dada). 🔬 La cifra "33,9 % de disparos ahorrados" no está en el repo: medirla o sacarla
4.6 Tomografía de un qubit con pocos disparos; sombras clásicas contra medición directa — §35, §62
4.7 Fundamento de análisis funcional: Riesz–Fréchet, por qué qg_Z es la lectura lineal canónica y qg_S no — Apéndice A
4.8 Sobre la base del capítulo 1: Haar es uniforme en m-qg y en p₀ (½ sin θ en el ángulo); intervalos en m-qg (el método delta colapsa o se sale de la escala); planificar disparos en m-qg; el mili-qang como funcional lineal (Riesz–Fréchet) — §15, §143, §167; figuras: Haar en m-qg y en ángulo, ancho de intervalos con 50 disparos
4.9 🆕 La fase azimutal: Var(atan2) = [1 − ½ sin²θ sin²2φ]/(N sin²θ), con la cota 1/(N sin²θ) de la versión de trabajo (exacta sólo sobre los ejes); el ángulo qga no es lineal en ρ; κ_qg como explicación del 1,4–1,6× (sin probar) y propuestas abiertas sin verificar — `tools/verify_cap04.py`

---

## PARTE II. Geometría local, óptica cuántica y fases geométricas

### Capítulo 5. El radio local de Bloch como medida de pureza y entrelazamiento ✅ escrito
5.0 La ecuación de probabilidad con radio: p₀ = (1 + r cos θ)/2 y r² = (m_X² + m_Y² + m_Z²)/10⁶; en peso definido, 1 − r² = 4p₀(1 − p₀) — §167; figuras: déficit en m-qg, dirección separada del radio, dualidad P² + V² = r²
5.1 r² = qg_X² + qg_Y² + qg_Z² = 2·Tr(ρ²) − 1 y el déficit superficial D = 1 − r² — §97
5.2 Correspondencia con el one-tangle de Coffman–Kundu–Wootters y la medida de Meyer–Wallach — §98
5.3 El radio ante compuertas elementales (rotaciones, CNOT, CZ, iSWAP, Fredkin) — §97
5.4 Desacople de dirección polar y radio: θ = atan2(√(qg_X²+qg_Y²), qg_Z) = arccos(qg_Z/r) bajo ruido despolarizante — §102, §103
5.5 El colapso r = |qg_Z| en estados de peso de Hamming fijo y la lectura de entrelazamiento en base Z — §98, §100, §104
5.6 Dualidad onda–partícula como radio de Bloch e incertidumbre entrópica con qg_S — §127
5.7 🆕 La fase azimutal no depende del radio bajo despolarizante, desfase y T1 (sí bajo canales que tratan distinto X e Y); el ejemplo de 30° en qga; propuestas sin verificar (penalización de pureza, radiación atenuada, mesetas inducidas por ruido) — `tools/verify_cap05.py`

### Capítulo 6. Polarización óptica y parámetros de Stokes en unidades qg
6.0 La ley de Malus como ecuación de probabilidad: la transmisión de un polarizador es p_0=cos ²Δ, de modo que el ángulo qang es 2Δ y cada parámetro de Stokes normalizado se lee en m-qg (S_1/S_0=qg_Z) — §167
6.0b ✅ escrito: Malus como p₀ = cos²Δ (θ = 2Δ, m = 1000·r·a), Stokes como valores qg, grado de polarización = radio, Mueller = regla de compuertas, polarimetría por conteo con el sesgo de P̂ — §83, §167; figuras: duplicación de ángulos, Malus en m-qg, sesgo del grado de polarización
6.1 Equivalencia Poincaré–Bloch: qg_Z = S1/S0, qg_X = S2/S0, qg_Y = S3/S0 — §83
6.2 Grado de polarización como norma del vector qg y pureza de estados mixtos — §83
6.3 Matrices de Mueller sin pérdidas y la regla qg_P′ = qg{U†PU} — §83
6.4 Ley de Malus unificada: I(θ) = (I0/2)(1 + qg_Z cos 2θ + qg_X sin 2θ) — §83
6.5 Polarimetría de fotón único a partir de conteos e intervalos de credibilidad — §83
6.6 🆕 El ángulo bajo despolarización (ingenuo 53,1° → 65,2°, separado 26,57° = 73,8 qga), complementariedad P_Z² + V² = P² y cota entrópica con pureza; propuestas sin verificar de energía y radiación polarimétricas — `tools/verify_cap06.py`

### Capítulo 7. Fases geométricas y el teorema de Stokes en la esfera
7.0 La fase geométrica en la ecuación de probabilidad: un bucle a qg_Z constante acumula (qg_Z-1)/2=-p_1 vueltas, es decir, (m-1000)/2000 vueltas en mili-qang — §167
7.0b ✅ escrito: la fase de un bucle a altura constante es p₀ vueltas (mód. 1); el interferómetro convierte la fase en cos²(γ/2) y su ángulo qang es la fase, con 1/√N para cualquier valor; octante de Pancharatnam — §84, §167; figuras: fase contra m-qg con tres cálculos, medición interferométrica
7.1 La conexión de Berry A = i⟨ψ|∇ψ⟩ y su curvatura como campo monopolar — §84
7.2 Stokes en la esfera: γ(C) = −Ω(C)/2 como flujo de curvatura — §84
7.3 Bucles a qg_Z constante: fase φ = (qg_Z − 1)/2 vueltas (mod 1) — §84
7.4 Tres cálculos independientes (producto de solapamientos invariante de gauge, abanico esférico, flujo numérico) — §84
7.5 La fase de Pancharatnam y el octante canónico H → D → R → H — §84
7.6 🆕 La fase geométrica en la escala qga: un bucle a altura constante acumula 1000·p₀ qga = (1000 + m)/2 qga (750 qga a +500 m-qg; octante −125 qga) — `tools/verify_cap07.py`

### Capítulo 8. Información de Fisher, relojes, gravedad y metrología 🆕 (no figuraba en los índices)
8.0 Desde la base: el ángulo qang es la coordenada plana de Fisher (información 1 por disparo) y qg_Z la curva (1/(1-qg_Z²)); la resolución en m-qg del capítulo 1 es su cota de Cramér–Rao — §167
8.0b Geometría de la información en qg: información de Fisher, métrica de Fubini–Study (g_ii=1/4 en el ansatz real R_Y+CZ) y el bloque de correladores qg_Y; ⚠️ el gradiente natural en coordenadas qg equivale al descenso euclidiano en θ: la ganancia de 1,3× viene de la métrica de bloque (4,6× con la completa), no de la coordenada — §159
8.1 Dos relojes y la gravedad: la fase diferencial leída de la elipse (corrimiento al rojo gravitatorio a 1 m) — §126
8.2 Sensado Ramsey: dónde operar — §36
8.3 Metrología GHZ: cuándo el entrelazamiento le gana a N qubits independientes — §58
8.4 Estados térmicos: qg_Z = tanh(βh) — §25
8.5 🆕 La información de Fisher en qga (4π²·10⁻⁶ qga⁻², la Q-Fisher; 159,15/√N qga) y el punto de Schottky como lectura y ángulo (+833,6 m-qg, 33,53° = 93,2 qga) — `tools/verify_cap08.py`

---

## PARTE III. Física de neutrinos, oscilaciones y simulación cuántica (`qang.neutrino`)

### Capítulo 9. Cinemática cuántica de la oscilación de sabor en el vacío
9.0 La probabilidad de oscilación P(ν_α→ν_β) como probabilidad qang: su ángulo 2 arcsin √P, su lectura m = 1000(1 − 2P) m-qg y su barra de error en la escala del capítulo 1 — §167
9.1 La oscilación ν_e ↔ ν_μ ↔ ν_τ como rotación geométrica unitaria en la esfera qg — §151
9.2 Probabilidad en el vacío: qg_Z = cos²2θ + sin²2θ·cos Δ (ley de cosenos esférica) y P(ν_α → ν_β) — §151
9.3 El ángulo de mezcla en el máximo de oscilación es un cuarto del ángulo qang: θ_mezcla = θ_qg/4; para θ > π/4 devuelve π/2 − θ (degeneración de octante) — §151
9.4 Barras de error que no dependen de θ: σ = 1/(4√(N+½)) — §151
9.5 Tres sabores en el sector de peso 1 (|100⟩, |010⟩, |001⟩) sobre 3 qubits; PMNS como tres RBS y dos fases — §151
9.6 ⚠️ Supresión del ruido con el filtro qg: el error baja ~3× (3,0–3,8×) **en modelos de ruido simulados** — §151; en hardware real (IQM Garnet) 1,6× y el máximo de oscilación vuelve a 2,6 GeV — §165; figuras: cono de precesión, espectro de tres sabores, corrida en Garnet
9.7 La asimetría CP en el vacío y por qué sobrevive incluso sin filtro — §151
9.8 🆕 El ángulo de mezcla en qga: θ_mezcla = ϑ_qga/4, σ = 1,26 qga con 1000 disparos, θ ≤ 125 qga

### Capítulo 10. Efectos de materia, neutrinos solares y oscilaciones colectivas
10.0 Las probabilidades de sabor en materia, en el Sol y en oscilaciones colectivas leídas en m-qg: los efectos de materia como corrimientos medidos en la misma escala que el ruido de disparo — §167
10.1 Efecto MSW en la Tierra como circuito de Trotter que conserva el peso; la materia imita violación CP — §152
10.2 Neutrinos solares: conversión MSW adiabática y por qué el Sol entero es una sola rotación (`solar_circuit`) — §156
10.3 Oscilaciones colectivas: el número conservado es el número de masa, no el de sabor (`reweight_sectors`) — §154
10.4 Ordenamiento de masas (normal frente a invertido) leído a través de la materia (NUFIT_IO) — §163
10.5 🔬 Densidades variables y comparación con el Modelo Solar Estándar (perfil de densidad realista; hoy §156 usa un perfil simplificado)

### Capítulo 11. Fases de Majorana, doble beta sin neutrinos y neutrinos estériles
11.0 Las fases de Majorana y el neutrino estéril vistos desde la ecuación de probabilidad: lo que no cambia ninguna probabilidad no cambia ninguna lectura qang — §167
11.1 ⚠️ Invisibilidad de las fases de Majorana en oscilaciones: son fases diagonales que el transpilador elimina (`majorana_invisible`); no es una "eliminación analítica" deliberada — §163
11.2 Las fases de Majorana en la masa efectiva m_ββ de la doble beta sin neutrinos — §163
11.3 El neutrino estéril ν_s como cuarto qubit en el sector de peso 1 (`sterile_circuit`) — §163
11.4 ⚠️ Ganancia de 5,5× del filtro con 4 sabores (3+1) **en modelos de ruido simulados** — §163 🧪
11.5 🔬 Límites fenomenológicos y comparación de modelos 3+1 con datos de experimentos de línea corta
11.6 Los cuatro números cuánticos en términos qg — §155

---

## PARTE IV. Teleportación cuántica en redes ópticas y distribución de entrelazamiento (`qang.qpon`)

### Capítulo 12. Teleportación óptica y el límite del par de Bell
12.1 Fundamentos de Bennett et al. (1993) y el papel de los estados de Bell — §157
12.2 Canales con pérdidas asimétricas en fibra: por qué el par de Bell deja de ser el recurso óptimo — §157
12.3 ⚠️ La regla de diseño polar de una red óptica pasiva (QPON): **tan α* = √η / κ** (el índice original decía √(η/κ)) — §157
12.4 Fidelidad óptima F* = (2 + η/κ)/3; con asistencia F* = 1 en tan α* = √N > 1: un recurso "más que maximalmente entrelazado" — §157
12.5 El estado recurso óptimo leído en su polarización polar: qg_Z* = cos 2α* = (κ² − η)/(κ² + η) — §157
12.6 Pares de Bell en una red cuántica, leídos en qg — §57
12.7 🆕 El par de Bell en qga: α = 125 qga, su qubit en el ecuador (250 qga) — `tools/verify_qga_lecturas.py`

### Capítulo 13. Doble carril, filtro de sector y fidelidad a larga distancia
13.1 La fidelidad de teleportación como lectura lineal de tres correladores qg: F = (3 + qg_XX − qg_YY + qg_ZZ)/6 — §158
13.2 El anuncio de pérdidas (heralding) por los usuarios de la red como proyector de filtro de sector — §158
13.3 Codificación en doble carril: detección y descarte de toda pérdida fotónica — §158
13.4 ⚠️ A 20 km el doble carril con filtro supera al óptimo sin ruido de carril simple en Torino y Fez (2 de 3 modelos simulados; hallazgo post hoc, no pre-registrado) — §158
13.5 🔬 Enrutamiento y conmutación cuántica pasiva en topologías metropolitanas multiportadora
13.6 🆕 Repetidores cuánticos e intercambio de entrelazamiento (entanglement swapping) en cadena, leídos con qg_ZZ y el filtro de doble carril: en el libro, álgebra exacta (los correladores de pares diagonales en Bell se multiplican; F = (1 + w^n)/2); la cadena con doble carril en dispositivos sigue pendiente
13.7 🆕 Teleportación de compuertas (gate teleportation) y su lectura en correladores qg

---

## PARTE V. Relatividad, bucles temporales y evaporación de agujeros negros (`qang.postselection`)

> Son **modelos de teoría de la información**, no afirmaciones sobre el espacio-tiempo (§164). Los dos son
> teleportación con posselección sobre un resultado de Bell, es decir, un filtro sobre el sector de Bell.

### Capítulo 14. Curvas temporales cerradas posseleccionadas (P-CTC) y resolución de paradojas
14.1 Modelado cuántico relativista: el formalismo D-CTC de Deutsch frente al P-CTC de Bennett–Svetlichny / Lloyd et al. (2011) — §164 (P-CTC); 🆕 D-CTC a desarrollar
14.2 La teleportación hacia el pasado como proyección de Bell con posselección estricta — §164
14.3 La probabilidad de éxito como ley trigonométrica pura: P_éxito = cos²(φ/2), y su ángulo qang arccos(2P − 1) = φ — §164
14.4 La paradoja del abuelo: P(paradoja) = 0 en φ = π; suprimida hasta el piso de ruido en Brisbane y Fez — §164
14.5 La rotación controlada por un sistema: Tr_C(U) = diag(1, cos(φ/2)) y qg_Z(S) = (1 − c²)/(1 + c²) — §164
14.6 Efectos no lineales de las P-CTC y límites en la discriminación de estados no ortogonales — 🔬 (pendiente: circuito y predicción)
14.7 🆕 D-CTC de Deutsch como punto fijo: comparación numérica con P-CTC en el mismo circuito, y qué ve qg en cada una: en el libro, álgebra exacta (P-CTC mueve m_Z de S, D-CTC no y baja m_X; el radio local separa los puntos fijos de Deutsch); la corrida en dispositivos sigue pendiente
14.8 🆕 El costo de la posselección como tasa (cos²(φ/2)): cuántos disparos cuesta "viajar en el tiempo" en un dispositivo: en el libro, 1/P disparos por disparo útil (2 en π/2, 4 en 2π/3, 400 a 0,1 rad de la paradoja; nunca más de 2 con control) 🧪
14.9 🆕 La ley de éxito en qga, cos²(πφ_qga/1000), con la paradoja en 500 qga; los errores polares de 34–138 m-qg son 41,6–84,6 qga — `tools/verify_qga_lecturas.py`

### Capítulo 15. Termodinámica de agujeros negros, caos cuántico y el decodificador de Yoshida–Kitaev
15.1 La paradoja de la pérdida de información de Hawking y la complementariedad de agujeros negros — §164 (contexto)
15.2 Caos cuántico y dispersión de información (scrambling): un micro-agujero negro de 3 qubits con un Clifford que esparce todo Pauli — §164
15.3 El protocolo de Hayden–Preskill con el decodificador de Yoshida–Kitaev: reconstrucción del mensaje arrojado al horizonte usando la radiación de Hawking — §164
15.4 Formulación en unidades qg y posselección asistida por el filtro de simetría: éxito 1/4 (m = −500), fidelidad 1 sin ruido; decodificar es cruzar el ecuador (F > 1/2 ↔ m_F > 0); la ley exacta P·F = 1/4 como hipérbola (1000 + m_P)(1000 + m_F) = 10⁶, y 4PF como diagnóstico (el éxito 1/4 también lo da el ruido total) — §164; en el libro, verificada en Cliffords y Haar
15.5 ⚠️ Fidelidad recuperada 0,55–0,74 (> 1/2) **en modelos de ruido de IBM** (Brisbane, Torino, Fez); sin scrambling, 0,25. El índice original citaba IonQ: no hay corrida IonQ de este experimento — §164 🧪
15.6 🆕 Agujeros negros más grandes: scramblers de 5–7 qubits, el costo en compuertas y hasta dónde llega el filtro: en el libro, exacto (Haar con un qubit radiado da F ≈ 4/7; con 2 y 3, 0,84 y 0,95) y en el modelo de FakeFez (Clifford: 35, 126 y 252 compuertas; F 0,80–0,89 pero el éxito cae a 0,105 y 4PF a 0,37); el scrambler de §164 como Clifford baja de 90 a 35 compuertas; sin corrida en dispositivos
15.7 🆕 La curva de Page en juguete: entropía de la radiación frente al tiempo de evaporación, leída con qg_S: en el libro, ⚠️ qg_S no ve la curva (la lectura en Z sigue subiendo); la Rényi-2 desde la suma de qg_P² sí, al costo de 4^k − 1 correladores
15.8 🆕 Agujeros de gusano atravesables como teleportación (protocolo tipo ER = EPR) y la fidelidad leída en correladores qg: en el libro, F = (1 + qg_XX − qg_YY + qg_ZZ)/4 exacta, (1, −1, 1) con scrambler y (0, 0, 0) sin él; el experimento tipo Jafferis 2022 queda 🔬

---

## PARTE VI. Ciberseguridad cuántica, generación aleatoria y fronteras post-cuánticas

### Capítulo 16. Demarcación: criptografía cuántica frente a criptografía post-cuántica (PQC)
16.0 ✅ escrito sobre la base del capítulo 1: la QBER de BB84 está en el centro de la escala (umbral de Shor–Preskill en 780 m-qg), la falla de descifrado de ML-KEM pegada al polo (≤ 2^−138,8, a 3·10⁻³⁹ m-qg: se demuestra, no se mide); esquema de juguete contado y exacto — figuras: frontera BB84/PQC, Grover, Shor por qubit
16.1 La naturaleza de la PQC: ML-KEM (FIPS 203), ML-DSA (FIPS 204), SLH-DSA (FIPS 205) y HQC (códigos, 2025) — §13, §14 (contexto)
16.2 Por qué qg no se aplica a la PQC: no hay operadores hermíticos, qubits ni esfera de Bloch; la única probabilidad, δ, se cuenta y no se puede contar — §13, §14
16.3 El vector de ataque cuántico: Grover avanza el ángulo qang 4·arcsin 2^(−n/2) por iteración (verificado a 10⁻¹⁰ rad, n = 4–10); en la QPE de un autoestado el registro objetivo queda en qg_Z = −1 y cada qubit de conteo lleva un bit en m_X; en Shor las lecturas por qubit sólo ven el orden si es potencia de 2 (N = 15 sí, N = 21 con r = 6 no) — §13; en el libro, estado exacto
16.4 Conclusión: qang es una herramienta de capa física y cuántica, no de criptografía algebraica clásica — §14
16.5 ⚠️ No existe un módulo `qang.crypto`: la criptografía vive en `examples/` (bb84_*, qrng_qg_certified, ionq_sim_*) y en `manuscript/crypto*`
16.6 🆕 El umbral de Shor–Preskill como ángulo: 0,676 rad (38,7°) = 107,6 qga — `tools/verify_qga_lecturas.py`

### Capítulo 17. Distribución cuántica de claves (QKD) y BB84 en espacio qg
17.0 ✅ escrito sobre la base del capítulo 1: las cuatro lecturas de BB84 dan el centro y el semieje de la imagen de la esfera en cada base; T1 corre el centro y encoge igual, el espía encoge sin moverlo, un canal de Pauli encoge ejes — figuras: elipse y monitor, clave finita, tres familias e IonQ
17.1 QBER en observables qg: exactamente Q = (1 − r/1000)/2 con r el semieje en m-qg; (1 − |qg|)/2 es el caso simétrico — §40
17.2 El testigo de asimetría A_Z = qg(0) + qg(1) = 2c_Z: relajación T1 del instrumento o espía (Eve) — §40
17.3 Reducción de falsas alarmas ante degradación del hardware manteniendo la detección de intrusión — §40, §43, §44. Cifras reales (N = 2000): el monitor QBER salta en 48 % y 96 % de las ventanas con deriva T1 a 0,04 y 0,06, el qg en 0,9 % y 0,6 %; el ataque que imita T1 pasa por el monitor qg (0,6 %) por construcción
17.4 Bloques finitos (cota de Tomamichel–Lim–Gisin–Renner): detección temprana de deriva sin acortar la clave — §43
17.5 Ataques combinados (deriva T1 con intercepción activa), clonación parcial, ataques en una base y deriva T2 — §49
17.6 BB84 en el simulador ruidoso de IonQ — §44

### Capítulo 18. Números aleatorios certificados (QRNG) y auditoría de canales
18.0 ✅ escrito sobre la base del capítulo 1: la salida es m_Z, la privacidad es el radio transversal m_⊥, y lo que sabe Eve es una lectura más, m_E = √(1000² − m_⊥²) — figuras: aleatoriedad privada y estimadores, polo y calibración, IonQ con fuga
18.1 El fallo del análisis por sesgo de salida: 50/50 oculta la pérdida de aleatoriedad privada por decoherencia (100 % de corridas inseguras con desfase o mezcla térmica) — §41
18.2 Cota cerrada de entropía mínima por coherencia transversal: H_min = −log₂[(1 + √(1 − qg_X² − qg_Y²))/2] — §41
18.3 Seguridad en el 100 % de las corridas con el estimador de pares ± (un solo giro: 7 % inseguras con V = 0,2) frente al 0 % del estimador por sesgo — §41
18.4 Calibración de lectura asimétrica (protocolo §31): población térmica frente a error del detector; calibrar con la suite estándar vuelve inseguro al certificador (100 % de corridas con p ≥ 0,03) — §31, §41
18.5 QRNG en el simulador ruidoso de IonQ (aria-1/forte-1) con una fuga MS diseñada: qg seguro en 24 de 24 celdas, 81–90 % de la verdad — §42

### Capítulo 19. Baterías cuánticas y redes 🆕 (no figuraba en los índices)
19.0 ✅ escrito sobre la base del capítulo 1: energía (1000 − m_Z)/2000, ergotropía (m_r − m_Z)/2000 y carga atrapada por la mezcla (1000 − m_r)/2000; para un estado puro la ergotropía es ω p₁ — figuras: reparto y almacenamiento, certificación y registro, par de Bell guardado
19.1 Baterías de qubits en qg: almacenamiento (la inversión muere al cruzar el ecuador, t = T1 ln 2; cruce cerrado ln(4/3), ln(3/2)), certificación (la estimación directa ve carga en una batería pasiva en 99–100 % de las corridas) y carga bloqueada (Dicke D(4,2): radio local cero, suma de ergotropías locales 0) — §56
19.2 Redes: un par de Bell guardado en dos memorias; corte BBM92 0,05–0,18 T1, una ronda DEJMPS casi lo duplica y conviene sólo después de 0,03–0,09 T1 — §57 (parte C; las partes A y B están en 12.6)
19.3 🆕 La ergotropía en qga: W = ω sin²(πθ_qga/1000) — `tools/verify_qga_lecturas.py`

---

## PARTE VII. Aprendizaje automático cuántico (QML) y el filtro de simetría

### Capítulo 20. Redes neuronales cuánticas que conservan el peso (WeightQNN)
20.0 ✅ escrito sobre la base del capítulo 1: en el sector de peso 1 cada qubit lee m_Z = 1000(1 − 2u_q²); bajo T1 igual el filtro qg da la lectura sin ruido exacta (≤ 10⁻¹² m-qg) a un costo K = (1 − γ)^{kd} conocido antes; sin él las lecturas corren hacia el polo norte. Verificado con código: exactitud, ley de K, rangos de lectura (qg_Z 5 de 10 en peso 2, qg_ZZ 10), gemelo cuadrático (9·10⁻¹⁶) y gradiente filtrado en PennyLane; precisiones citadas de las notas (sin scikit-learn en el entorno). Encontró un NaN de PennyLane 0.45.1 (default.mixed + backprop + SingleExcitation) — figuras: filtro y costo, escala §111 y gradiente
20.1 Compuertas RBS (Reconfigurable Beam Splitter) como rotaciones de Givens que conservan el peso — §76
20.2 Arquitecturas en peso 1 (modelo E) y peso 2 (modelo W) sobre 5, 6 y 8 qubits — §75, §79, §90, §111, §114
20.3 Codificación de datos: normalización unaria, productos de pares, anillo y codificación dual — §16, §87, §101
20.4 Lecturas: qubit directo, cabezal lineal y correladores ⟨Z_iZ_j⟩; lectura de dos canales — §81, §95
20.5 Simulabilidad clásica y límites de la ventaja cuántica — §75, §80
20.6 La QNN multiclase: cada qubit una clase; 3, 5 y 8 clases a 8 qubits — §110, §114
20.7 QNN dentro de qiskit-machine-learning; filtro diferenciable en PennyLane — §131, §140
20.8 Activaciones QSP ponderadas en una KAN de una capa; procesamiento cuántico de señales en qg — §134, §135, §136

### Capítulo 21. El filtro de simetría qg y la exactitud bajo relajación T1
21.0 ✅ escrito sobre la base del capítulo 1: el salto lleva las lecturas al polo norte y la evolución sin salto es un escalar (1 − γ)^{k/2} sobre el sector. Verificado con código: el teorema en los sectores de peso 1 a 5 de 6 qubits (≤ 10⁻¹² m-qg), F5 (sólo cuentan los cocientes de las tasas), F6 (T1 + desfase → desfase solo), la regla del ECM de §94 contra disparos simulados (1,00–1,05) y ZNE de las lecturas filtradas (45 % lineal, 20 % Richardson); clasificación citada de las notas — figuras: teorema y regla, S* y ZNE
21.1 Operadores de Kraus del amortiguamiento de amplitud y el decaimiento sin saltos (1 − γ)^(k/2) — §77
21.2 Teorema: la posselección en el sector de peso k restaura exactamente el estado sin ruido bajo T1 homogéneo — §77
21.3 Fracción de disparos conservados: K = (1 − γ)^(k·d); cómo escala con qubits, peso, profundidad y disparos — §94
21.4 Gradiente idéntico: entrenar con ruido filtrado equivale a entrenar sin ruido; entrenar desde disparos — §77, §109, §112
21.5 La propiedad F5: invariancia ante derivas homogéneas; dependencia solo de los cocientes (1 − γ_q)/(1 − γ_r); T1 desigual corregido — §78, §82, §117
21.6 Techo analítico y regla de decisión: MSE ≈ (1 − z²)/(K·S) frente a la lectura cruda; fracción conservada baja — §96
21.7 Desfase (dephasing): el filtro más ZNE, a 5 y 8 qubits; el desfase dentro de las compuertas — §118, §122, §132, §133
21.8 Errores de compuerta y de lectura en el simulador de qang — §124, §129

### Capítulo 22. Calibración por eco y el sesgo de ruido (pull effect)
22.0 ✅ escrito sobre la base del capítulo 1: un salto T1 lleva todos los qubits al polo norte (se descarta); un error dentro del sector mueve la excitación (se mide con ecos y se invierte con M^(1/2)). Verificado con código: el eco con un error de intercambio controlado (M^(1/2) quita 53–62 %, M completa corrige de más), F7 exacta (7·10⁻¹⁵) con 0–60 % de decisiones arrastradas y Spearman 0,60 con el índice de arrastre, y la lectura sin arrastre (ninguna decisión cambia); resultados en dispositivos simulados citados de las notas — figuras: eco y arrastre
22.1 Fugas dentro del sector: errores que conservan el peso pero permutan la excitación — §105
22.2 Matrices de transferencia por eco M (5×5, 10×10, 28×28) y desmezcla con M^(−1/2) — §105, §107, §115
22.3 Supresión de errores de clasificación en backends simulados de IBM e IonQ — §106, §113. Cifra verificada: el eco reduce 43–56 % el error del valor de decisión que deja el filtro (§106)
22.4 El sesgo por ruido (pull effect) en clasificadores multiclase: el término K·L + (1 − K)·v_c — §121
22.5 Lecturas sin arrastre (pull-free): robustas incluso sin filtro — §123
22.6 Calibrar con el propio dispositivo; toda la cadena sobre modelos de ruido — §119, §120

### Capítulo 23. Geometría de la información, gradiente natural (QNG) y núcleos
23.0 ✅ escrito sobre la base del capítulo 1: se optimiza en el ángulo qang y se lee en qg (dE/dqg = −(1/sin θ)·dE/dθ). Verificado con código: el descenso desde el polo (qg crudo salta de polo a polo; recorte y Tikhonov convergen más lento), Fisher 1 en θ y 1/(1 − qg_Z²) en qg (Monte Carlo 0,98–1,05), dos evaluaciones por parámetro como mínimo, diagonal de la métrica 1/4 y bloques qg_YY exactos (1,7·10⁻¹⁶), las 20 semillas del QNG de §159 reproducidas (103 / nunca / 79,5 / 22,5 pasos), el amortiguado (2,3–13× desde tasa 2), arccos(2K − 1) = 2φ y la varianza del gradiente (local qg 470× la global en n = 10, L = 2); núcleos en dispositivos simulados citados de §161 — figuras: Fisher, QNG y mesetas
23.1 La singularidad dE/dqg = −(1/sin θ)·dE/dθ y sus regularizaciones (Tikhonov, recorte) — §1
23.2 Información de Fisher cuántica en qg: F_Q = 1/(1 − qg_Z²); el ángulo qang es la coordenada plana de Fisher — §159
23.3 ⚠️ El QNG en coordenadas qg equivale al descenso euclidiano en θ: la ganancia 1,3× viene de la métrica de bloques qg_YY (4,6× con la métrica completa), no de la coordenada — §159
23.4 Descenso amortiguado en los polos: robustez ante tasas de aprendizaje agresivas en VQE — §9
23.5 Núcleos cuánticos filtrados: reparación de la matriz de Gram 2,4–6× — §161
23.6 Mesetas estériles (barren plateaus) en espacio qg; costo global frente a costo local qg — §12, §23
23.7 🆕 Tres mesetas y lo que qang hace con cada una (2026-11-02): expresividad → sector de peso (varianza sin ruido ∝ n^−2,8 en peso 1, simulable; ∝ 1/C(n, n/2) con media ocupación; exploratorio, tools/make_cap23_figures.py --sector, figura cap23_sector); costo global → costo local qg; ruido T1 → filtro (gradiente exacto, disparos de 1/K² a 1/K; T5 de §112 falló con K ≤ 0,14); la unidad no cambia ninguna — §12, §23, §112
23.7 🆕 La escala qga es una coordenada plana de Fisher (4π²·10⁻⁶ qga⁻²); medir en qga no cambia la meseta (§12) — `tools/verify_qga_lecturas.py`

---

## PARTE VIII. Dinámica de muchos cuerpos, canales abiertos, materia y química

### Capítulo 24. Simulación hamiltoniana, caminatas cuánticas y VarQTE
24.0 ✅ escrito sobre la base del capítulo 1: conservar N convierte el peso de cada disparo en un testigo y el filtro alcanza todos los observables en Z. Verificado con código: el error de Trotter sin ruido y σ² de la caminata (cuántica exacta 1,96, Trotter 1,94, clásica 0,86), los canales como r′ = M r + c (2,8·10⁻¹⁶), la fidelidad de los ángulos guardados de VarQTE (0,934 en t = 2), la parte del error que quita el filtro en XXZ (T1: 48,5 % con CNOT, 99,5 % con compuertas que conservan N), los testigos de Gauss y de espín sin ruido, la cota qg de coherencia en Ising (92–100 %) y las cotas de la RBM; resultados en dispositivos simulados leídos de los JSON guardados (§147, §162) o citados (§22, §29, §60, §61, §66, §148) — figuras: caminata y filtros
24.1 Trotter de cadenas XY en el sector de peso 1 — §147
24.2 Caminatas cuánticas continuas: propagación balística recuperada (exponente 1,84 frente a 1,94) contra difusión por ruido (0,87) — §147
24.3 Cadenas XXZ con varias excitaciones: el filtro en pesos k = 1, 2, 3 — §60, §61, §148
24.4 Canales cuánticos como transformaciones afines de (qg_X, qg_Y, qg_Z) — §162
24.5 Evolución temporal variacional (VarQTE) a profundidad fija por el principio de McLachlan — §162
24.6 Ecuaciones diferenciales — §22
24.7 Dinámica de Hubbard 1D con filtros N y espín; testigos de la ley de Gauss en una teoría de gauge en red — §29, §66
24.8 Ising en campo transversal: ¿la brecha de entropía es un testigo de coherencia? — §34
24.9 Estados RBM: el plano I–η barrido por los marginales qg — §47

### Capítulo 25. Espectroscopía cuántica, PCA y química molecular
25.0 ✅ escrito sobre la base del capítulo 1: la lectura media del registro cuenta los electrones (testigo sin referencia y filtro). Verificado con código: el circuito PCA deja λ_k en el qubit k (2,2·10⁻¹⁶), H2 conmuta con N, N↑ y N↓ y su ansatz llega a FCI (5·10⁻¹¹ mHa), los tests de inversión y swap (3–6·10⁻¹⁶) y el mezclador XY 100 % factible; resultados en dispositivos simulados leídos de los JSON guardados (§146, §149, §153) o citados (§21, §28, §30, §38, §50, §52–§55, §69) — figuras: PCA y verificaciones
25.1 PCA cuántico de datos en el sector unario de peso 1 — §146
25.2 Rotaciones RBS adyacentes para aislar autovalores en qubits físicos — §146
25.3 Testigo de simetría molecular y número de ocupación: N_e = Σ(1 − qg_Z,i)/2 — §21, §52
25.4 H2 y LiH: precisión recuperada bajo T1 y el límite de los circuitos profundos; por qué el filtro ayuda a H2 y no a LiH — §21, §50, §53, §54
25.5 Filtros resueltos en espín (N↑, N↓), S² total y Λ (el m_l molecular) como tercer filtro — §28, §55, §69, §153
25.6 Solapamientos: inversion test unario con filtro frente al costo en ancillas del swap test — §149
25.7 Optimización con restricciones: QAOA con "exactamente K" — §30, §38

---

## PARTE IX. Corrección de errores, síndromes continuos y caracterización

### Capítulo 26. Corrección de errores y síndromes continuos
26.0 ✅ escrito sobre la base del capítulo 1: cada síndrome es la lectura qg de una paridad. Verificado con código: las infidelidades lógicas de §27 y §32 y sus fronteras (p = γ; p = γ/4, es decir T2 = T1), la regla T2/T1 y la política con testigos qg (costo 6,4 %, 79 % de aciertos), las formas cerradas de los síndromes de Leung, el código de superficie d = 3 (pseudo-umbral 0,0753; síndromes ciegos al T1; decodificador consciente del T1 2,1–2,5×), la elección de cortes (§26, sin qiskit-addon-cutting) y RB/ZNE; resultados de circuito, qutrits, borrado y dispositivos citados (§64, §70–§74, §88–§99) — figuras: códigos y corte
26.1 El código de 4 qubits de Leung para canales dominados por T1 y el criterio T2 > T1 — §27, §32
26.2 El síndrome como testigo qg continuo: seguir la deriva y cambiar de código — §33, §88, §92, §93, §99
26.3 Decodificador consciente de T1 con ruido a nivel de circuito; el código de superficie d = 3 en qg — §59, §64
26.4 Qutrits y qubits de borrado: la bandera |2⟩, la regla (1 − h) — §70, §70b, §71, §72, §73, §74
26.5 Corte de circuitos (circuit knitting): multiplicador de disparos γ = 1 + 2√(1 − qg²) para RZZ — §26
26.6 Benchmarking aleatorizado y ZNE en unidades qg; qg_S como señal de benchmarking — §10, §11

### Capítulo 27. Caracterización de hardware en qg
27.0 ✅ escrito sobre la base del capítulo 1: la lectura de equilibrio es un termómetro y la lectura del aparato es afín en qg. Verificado con código: el barrido con heraldo contra la calibración estándar (e01 sin sesgo; temperatura a 1 mK; la estándar ve 0), la detección de T1 contra ruido unital (lectura media 0,88–0,91 contra XEB/HOP 0,70–0,76 con ruido fuerte; azar con ruido realista) y las grillas de control (π/2 exacto; 43 de 45 cargas mejores con qg); resultados en modelos IBM citados (§86, §145, §150) — figuras: caracterización y ruido/control
27.1 T1, T2, temperatura efectiva y lectura en un solo barrido — §31, §86
27.2 ¿Qué ruido es? qg_Z medio frente a XEB/HOP — §18. Cifra verificada: 88 % con 100 disparos y 91 % con 1000–10 000 (ruido fuerte); con ruido realista todas las medidas quedan en el azar
27.3 Errores coherentes de fase condicional y el crosstalk ZZ siempre activo — §145, §150
27.4 Cuantización del control: la grilla pareja en qg baja el error en 43 de 45 distribuciones (mediana 1,56×) — §17

---

## PARTE X. Evidencia experimental, hardware real y auditoría de falsación

### Capítulo 28. Metodología: el protocolo de falsación pre-registrada
28.0 ✅ escrito: auditoría del repositorio con código (tools/make_cap28_figures.py). 34 corridas guardan veredictos: 148 predicciones, 94 cumplidas y 54 falladas (actualizado 2026-11-02 con §170); las 54 predicciones fijadas por commit (§71–§165) son anteriores a sus resultados; de los 16 pre-registros por sha256, 8 se comprueban en git y 8 sólo tienen su propia fecha. Hardware real: IQM Garnet, neutrinos (4 de 4, 1,59×) y milli-qang (3 de 4, 1,64 m-qg por X) — figura: auditoría
28.1 La disciplina del pre-registro: hipótesis y predicciones comprometidas (commit o sha256) antes de correr — §46, §75–§164
28.2 Balance de aciertos y fallos: 94/54 en las 34 corridas con veredictos guardados; "123 / 53" es sólo la línea QML (§75–§123, README). El recuento total de §1–§170 queda a mano
28.3 Bancos de prueba: modelos de ruido calibrados de IBM (Brisbane, Sherbrooke, Torino, Fez, flota de 21) e IonQ (Aria-1, Forte-1) — §20, §137, §144
28.4 Ejecución en hardware real: IonQ Forte-1 (§128) rechazado antes de aceptar el trabajo; IQM Garnet (§165, §168) da los dos primeros datos reales. QuTech/Quantum Inspire no aparece en el repo y no se usa
28.5 El criterio Var_θ(F_eco) no está definido en el repo: el capítulo lo deja fuera como propuesta sin escribir
28.6 🆕 🧪 Primera corrida en hardware real: IQM Resonance (Garnet/Emerald) — ver Capítulo 31

### Capítulo 29. Las ventajas empíricas confirmadas (dónde qg aporta un beneficio medible)
29.0 ✅ escrito: factores recalculados dispositivo por dispositivo de las corridas guardadas (tools/make_cap29_figures.py): el filtro baja el error 1,6–11× en 74 casos simulados, nunca peor; 1,59× en IQM Garnet (hardware real); BB84 de la caché del capítulo 17 — figuras: factores y BB84
29.1 Restauración exacta bajo T1: precisión ideal recuperada en corridas pareadas — §80. Cifras verificadas en §80: +2,5 puntos en peso 1 y +16,5 en peso 2, 60 corridas
29.2 Reducción del error de observables polares en backends ruidosos simulados de IBM e IonQ — §85, §144. Cifras: 2,9–3,6× (§85) y 2,4–9,0× en la flota (§144); el "2,7–3,6×" no estaba en las notas
29.3 Fugas dentro del sector mitigadas por eco: decisiones erróneas de 15 a 3 en 945 lecturas — §106–§108 (verificado: 15 / 7 / 3)
29.4 Cuantización del control (ver 27.4) — §17
29.5 Diagnóstico de T1 sin simulación clásica (ver 27.2) — §18
29.6 Mitigación sin circuitos extra: 3,4× en neutrinos de 3 sabores y 5,6× con estériles (simulado), 1,59× en IQM Garnet — §151, §163, §165
29.7 Ciberseguridad operativa: supresión de falsas alarmas en BB84 ante derivas térmicas — §40, §43

### Capítulo 30. Límites estructurales, equivalencias y resultados negativos
30.0 ✅ escrito (tools/make_cap30_figures.py): estado de grafo de 6 qubits idéntico en Z a |+⟩^6 (diferencia 0); qg_S no monótona bajo T1 en 24 de 24 circuitos de volumen cuántico, qg_Z medio monótono en 21 de 24 (las notas: 23 de 24 con su modelo); la red de peso 1 es una forma cuadrática (7,8·10⁻¹⁶); el analizador de qang rechaza QFT, QPE, GHZ y QV; §157–§164: 26 de 45 predicciones cumplidas — figuras: T1 y fallos
30.1 Ceguera a fases relativas y entrelazamiento multipartito en base Z: los estados de grafo — §8
30.2 La no monotonía de qg_S bajo amortiguamiento puro y la solución con el par (qg_S, qg_Z medio) — §10, §14
30.3 La equivalencia del QNG: no hay aceleración intrínseca por cambiar de coordenada — §159
30.4 Fallo del filtro en circuitos profundos: LiH con 60 compuertas entrelazantes y Hubbard con L ≥ 4 — §29, §50
30.5 WeightQNN no es supremacía cuántica frente a modelos cuadráticos clásicos — §75
30.6 Inaplicabilidad en estimación de fase pura (QPE, Shor, HHL) y en PQC — §13
30.7 La paradoja de las P-CTC en Torino, la fidelidad del decodificador y los demás fallos pre-registrados de §157–§164 — §157–§164
30.8 Lista consolidada de limitaciones conocidas — §14
30.9 🆕 La escala angular qga da unidad a las fases pero no las vuelve visibles en Z

### Capítulo 31. 🆕 🧪 Primer experimento en hardware real: IQM Resonance
31.0 ✅ escrito (tools/make_cap31_figures.py): corrida de §165 recalculada del archivo guardado (1,59×, máximo en 2,6 GeV contra 0,8 crudo); 12 contra 18 compuertas de dos qubits es del nivel de optimización (1 contra 3), no de IQM; créditos 30 → 12,50 (pruebas 3,3 %, corridas 55 %); el módulo `qang.iqm` se escribió el 2026-10-25, después de las corridas — figuras: neutrinos en Garnet y créditos
31.1 Por qué IQM: compuertas nativas PRX y CZ, red cuadrada; cómo se compilan RBS y XX+YY
31.2 ✅ Módulo `qang.iqm` (análogo a `qang.ibm`; escrito 2026-10-25, después de las corridas, que usaron `examples/iqm_*.py` con `qang.interop`): errores de lectura del perfil o de los polos, elección de cadena, filtro qg; ensayo en `examples/iqm_readout_chain_qg.py`
31.3 Ensayo gratis con los backends simulados de IQM antes de gastar créditos
31.4 Presupuesto: trabajo de prueba mínimo (≈10 %), experimento principal (≈60 %), reserva (≈30 %); el token solo en variable de entorno
31.5 Experimento principal pre-registrado: neutrinos de 3 sabores (§151) — 3 qubits, 12 CZ (18 con el nivel de optimización 1, en cualquier juego nativo)
31.6 Candidatos siguientes: P-CTC con un qubit (§164), decodificador de Yoshida–Kitaev (§164), H2 (§20/§128)
31.7 Resultado, aciertos y fallos, comparación con los modelos simulados

### Capítulo 32. Arquitectura de software, ecosistema multi-SDK y ejecución física
32.0 ✅ escrito (tools/make_cap32_figures.py): orden de bits de Qiskit y PennyLane comprobado; observables filtrados exactos (3,3·10⁻¹⁶, 2^(n−1) cadenas Z); §137, §138, §141, §142, §143 y §150 recalculados de los archivos guardados; ZZ estático: el filtro quita 32–60 % de lo agregado, 3,6–5,1× bajo el crudo (las notas: 4–5×) — figuras: métodos y ZZ
32.1 El orden unificado `qang.interop` (Qiskit, Cirq, PennyLane, Braket, pytket) — §130
32.2 Primitivas V2 de Qiskit (SamplerV2, EstimatorV2) con observables filtrados — §131
32.3 Compilación consciente de sectores en IBM Runtime y elección de cadenas (`best_chain`); predecir la fracción conservada desde la calibración — §137, §138, §141
32.4 ⚠️ El ZZ estático: `ibm.add_static_zz` **simula** el crosstalk para medir cuánto ve el filtro; no lo mitiga — §150
32.5 ZNE con el filtro y planificación de disparos — §142, §143
32.6 Directrices para hardware superconductor (IBM, IQM) y de iones (IonQ Cloud / AWS Braket) — §128, §137, Cap. 31

## PARTE XI. Nanocuántica 🆕

### Capítulo 33. Nanocuántica: transmisión, ruido de partición y qubits a escala nanométrica
⚠️ Sin módulo ni sección de las notas todavía: cada punto parte de la ecuación de probabilidad del capítulo 1 y requiere desarrollo y verificación propios.
33.0 ✅ escrito (tools/make_cap33_figures.py, ~7 s; sólo cálculo y Monte Carlo, ninguna cifra experimental): cos(θ_T/2) = |t| a 10⁻¹⁶; G/G0 = N/2 + Σqg/2 y dos canales recuperados de conductancia y ruido; el ángulo estabiliza el ruido de partición (√N·σ entre 0,985 y 1,009); termometría de Coulomb: la recta en artanh tiene +2,9 % de sesgo, el ajuste de Fermi no (qang pierde); lectura de espín y presupuesto NV en m-qg (444 000 fotones para 10 m-qg con C = 0,3); ODMR en la cota de Cramér–Rao — figuras: QPC, ruido y Coulomb
33.1 La probabilidad de transmisión por túnel T como probabilidad qang: θ_T = 2 arccos √T y su lectura en m-qg
33.2 La fórmula de Landauer G = (2e²/h) Σ T_n: cada canal de un contacto puntual cuántico es una lectura qang
33.3 Ruido de partición S = 2eI(1 − T) y factor de Fano F = 1 − T: la varianza binomial T(1 − T), estabilizada por el ángulo qang
33.4 Bloqueo de Coulomb y transistor de un electrón: la ocupación de un nivel como p₀ y qg_Z = −tanh(x/2)
33.5 Puntos cuánticos como qubits de carga y de espín: Rabi y lectura por sensor de carga en qg; fidelidad de lectura en m-qg
33.6 Centros NV en nanodiamante: contraste de ODMR como qg_Z y magnetometría nanométrica en m-qg
33.7 🆕 El desvío del ángulo en qga: 159,15/√N qga para cualquier p₀ — `tools/verify_qga_lecturas.py`

## PARTE XII. Aplicaciones transversales 🆕

### Capítulo 34. Arquitectura angular: química, materia condensada, óptica relativista, termodinámica y geometría
⚠️ Sin módulo ni sección de notas: responde a una propuesta de trece pruebas; cada una se corre en tools/make_cap34_figures.py (~25 s; cálculo exacto y Monte Carlo, ninguna cifra experimental).
34.0 ✅ escrito: los "ciclos qg" de la propuesta se traducen a lecturas; se cumplen UCC/H₂ (FCI a 5·10⁻¹⁴, HF en +975,1 m-qg), Aharonov–Bohm (desvío 1/2π√N constante), Wigner (18,92°), Brewster, Bogoliubov (θ/2 = gd r), Jarzynski, QFI GHZ (la paridad alcanza N²) y Fubini–Study (K = 4, d = θ/2); se corrigen Jordan–Wigner (−1000 m-qg en un test de Hadamard), Hahn (F = 1 sólo estático) y Goos–Hänchen (desplazamiento, 0,64 λ); fallan el Ising con 2–4 espines (pico en g/J = 0,33–0,65) y el trenzado como compuerta protegida; el OTOC con 8 espines no permite el test de la cota MSS — figuras: Ising, Aharonov–Bohm y OTOC
34.1 Química cuántica: Jordan–Wigner, UCC para H₂, Larmor y eco de Hahn
34.2 Materia condensada: Ising transverso, cadena de Kitaev, Aharonov–Bohm
34.3 Relatividad y óptica: rotación de Wigner, Fresnel y Goos–Hänchen, Bogoliubov y Unruh
34.4 Termodinámica y metrología: Jarzynski, información de Fisher de GHZ
34.5 Geometría y caos: Fubini–Study, OTOC
34.6 🆕 La escala qga sí es periódica (π = 500 qga) pero sigue siendo un ángulo, no una lectura; Ω_W = 52,6 qga; enlace a la propuesta de energía del capítulo 1 — `tools/verify_qga_lecturas.py`

## PARTE XIII. Ecosistema: qang dentro de otras librerías 🆕

### Capítulo 35. qang como módulo: modificaciones a las librerías cuánticas y de aprendizaje
35.0 ✅ escrito (qang 0.13.0, `qang.integrations`; tests/test_integrations.py; cifras de tools/make_cap35_numbers.py en tres entornos: .venv-int, .venv-dyn para Qiskit Dynamics y WSL para CUDA-Q): mitiq (filtro + ZNE: 55,9 → 1,1 m-qg con T1 y desfase; post_select ya existía), qiskit-experiments (HeraldedReadout: e01, p y T_eff sin sesgo, la estándar ve el qubit frío), QuTiP, Stim, scikit-learn (API completa, exactitud igual 0,833 vs 0,842), JAX (grad a 2·10⁻¹⁰; PennyLane 0.45 pide JAX < 0.9), PyTorch, Qiskit Dynamics (pide qiskit ≤ 1.3), Qibo, pytket (medias vueltas), Braket y CUDA-Q 0.16 (CPU; la GPU pide un controlador de NVIDIA más nuevo); tabla de propuestas para cada proyecto

### Capítulo 36. Arquitectura de software y ecosistema multi-SDK
36.0 ✅ escrito: requisitos de importación por módulo, instalación en CI y costo de leer con el orden de qubits equivocado; `tests/test_public_api.py`

### Capítulo 37. Nanocuántica: túnel, Landauer, ruido de partición y centros NV
37.0 ✅ escrito: la ecuación de qang aplicada a transmisión, conductancia, ruido de partición, ocupación, espines y ODMR

### Capítulo 38. Aplicaciones transversales leídas con qang
38.0 ✅ escrito: fermiones y Jordan–Wigner, eco de Hahn, Ising, Aharonov–Bohm, Wigner, Fresnel y vacío de Unruh

### Capítulo 39. `qang.integrations`: doce librerías, un solo contrato de lectura
39.0 ✅ escrito: auditoría con código de las integraciones y su contrato común

### Capítulo 40. Materia y antimateria leídas con qang
40.0 ✅ escrito: conjugación de carga, Zitterbewegung, creación de pares y el par invisible

### Capítulo 41. Viajes en el tiempo leídos con qang
41.0 ✅ escrito: balance de información de la postselección, paradoja del abuelo y puntos fijos por ángulo

### Capítulo 42. La teoría de cuerdas leída con qang
42.0 ✅ escrito: conteo exacto, nivel como lectura $Z$, T-dualidad y radio de un análogo de red

## PARTE XIV. Sistemas autónomos: robótica e IA agéntica cuánticas 🆕

### Capítulo 43. Robótica cuántica y control autónomo leídos con qang: un qubit por articulación, el presupuesto de disparos, el tiempo real y Grover para elegir trayectorias
43.0 ✅ escrito: presupuesto $N=\lceil z^2\,\mathrm{tr}(JJ^{\mathsf T})/\varepsilon^2\rceil$, correlación exacta de lecturas, límite de tiempo real y ahorro de consultas de Grover; `tools/verify_cap43.py`, `tests/test_qrobot.py`

### Capítulo 44. IA agéntica cuántica leída con qang: políticas de Born, el ángulo como gradiente natural, la lectura de decisión y el reparto de disparos entre herramientas
44.0 ✅ escrito: $I(\theta)=1$, flujo $\phi_t=\phi_0+\eta\Delta t$, polo y piso de exploración, $qg_Z$ de decisión y reparto $n_i\propto\sin\theta_i$; `tools/verify_cap44.py`, `tests/test_qagent.py`; sin `measured gain`

### Capítulo 45. Benchmark de ruido en cinco stacks: la fase qga sobrevive al qecho y al filtro de sector
45.0 ✅ escrito: $\sigma=0{,}621699$ qga, inversión afín $250{,}0$ qga y MSE $1615{,}2\to19{,}4$ m-qg² ($83{,}39\times$); `tools/verify_exp_f13.py`; sin QPU

### Capítulo 46. Auditoría metrológica: compatibilidad y anatomía de las métricas
46.0 ✅ escrito: matriz de compatibilidad y anatomía de métricas, addendum del Bloque B3; `tools/verify_exp_a.py`

## PARTE XV. Protocolos de medición, ruido y entrenamiento en qga 🆕

### Capítulo 47. Lecturas auditables: conteos, estimadores y covarianzas
47.0 ✅ escrito: prerregistro de cinco campos, `canonical_counts`, `analyze`, `qg_estimate`, covarianzas y radio/dirección en tres bases; `tools/verify_cap47.py`

### Capítulo 48. Amplitudes y fase azimutal: lo que una lectura $Z$ no puede estimar
48.0 ✅ escrito: separación depolar, azimut y fase de cono; asignar un azimut a una muestra sigue `unverified` sin medir $X$ e $Y$

### Capítulo 49. Filtro de simetría y presupuesto de disparos: exposición, eco y desenmarañado
49.0 ✅ escrito: filtro, reweight, exposición por sector, matriz de eco y mochila de estabilizadores cotejada con fuerza bruta; `tools/verify_cap49.py`; sin prerregistro ni hardware

### Capítulo 50. Mesetas planas y límites de entrenamiento: jacobiano, Fisher y cotas de disparos
50.0 escrito: diagnóstico de meseta y cotas de disparos `exact`; extrapolación a hardware `sin_verificar`

### Capítulo 51. Bayes no IID, estimadores no lineales, geometría de sector y concentración
51.0 escrito: ocho submedidas implementadas; `book/es/qjax51.qmd`, `tools/verify_cap51.py`

### Capítulo 52. Asignación de mitigación, apareamiento por curvatura, fuga heterogénea y auditoría metrológica
52.0 escrito: ocho submedidas implementadas; `book/es/qjax52.qmd`, `tools/verify_cap52.py`

### Capítulo 53. Neutrinos colectivos, química más allá de PySCF, metrología no markoviana y demarcación relativista
53.0 escrito: esquemas de frentes y tres módulos negativos; `book/es/qjax53.qmd`

### Capítulo 54. Retroalimentación robótica, bandidos cuánticos, mezcladores de sector y detección de cambios
54.0 escrito: esquemas de frentes sin resultados medidos; `book/es/qjax54.qmd`

### Capítulo 55. Bioexcitones, radicales, atmósfera, dos corrientes, geofísica, gravitación, polarimetría, enlaces espaciales, scrambling y neutrinos de ultraalta energía
55.0 escrito: esquemas de frentes sin resultados medidos; `book/es/qjax55.qmd`
55.1 verificado: T17–T26 reexpresados `sin_qang` vs. `con_qang`, brecha máx. `0.000e+00`, `qg_Z` media `0.189883`/desvío `0.569624`/varianza `3.244712e−01`, `exact`, sin `measured_gain`, parámetros físicos `sin_verificar`; `tools/verify_cap55.py`, `tests/test_verify_cap55.py`

### Capítulo 56. Libro de v0.18: 26 frentes prerregistrados, ocho submedidas implementadas
56.0 escrito: `load_ledger(book,7,52)`, 26 cargas y hash congelado; `book/es/qjax56.qmd`, `tools/verify_cap56.py`

### Capítulo 57. Libro de v0.19: 26 payloads con dirección y verificación reproducible
57.0 escrito: 26 cargas con `direction`, 12 artefactos y v018 congelado; `book/es/qjax57.qmd`, `tools/verify_cap57.py`

### Capítulo 58. Veinte frentes analíticos con helpers auditables
58.0 escrito: `qv019_fronts.FRONT_FUNCS` y reutilización de módulos v018; `book/es/qjax58.qmd`

### Capítulo 59. Frentes negativos, versión 0.19.0 y cierre de gates
59.0 escrito: T12, T20, T24 y T26 sin ventaja; `book/es/qjax59.qmd`, `tools/verify_cap57.py`

---


### Capítulo 60. Metrología Ramsey/NISQ con contraste polar
60.0 escrito: estimador polar aware vs naive en qga, MSE/bias bajo despolarización; `book/es/qjax60.qmd`, `tools/verify_cap60.py`

### Capítulo 61. Auditoría binaria preregistrada y conteos en mqg
61.0 escrito: FPR exacta, detección de drift, cobertura Wilson vs normal; `book/es/qjax61.qmd`, `tools/verify_cap61.py`

### Capítulo 62. Polarimetría dual-rail con pérdida y lectura Stokes
62.0 escrito: filtro de sector vs no filtrado, inversión depol-aware, cobertura CI; `book/es/qjax62.qmd`, `tools/verify_cap62.py`


### Capítulo 63. Readout afín, sector y punto drag-free (v021)
63.0 escrito: corrección afín, filtro de sector, punto drag-free; `book/es/qjax63.qmd`, `tools/verify_cap63.py`

### Capítulo 64. QKD QBER, clave conservadora y cobertura (v021)
64.0 escrito: clipping físico, decisión conservadora, cobertura Wilson, alarma; `book/es/qjax64.qmd`, `tools/verify_cap64.py`

### Capítulo 65. QRNG entropía, deriva y extractor (v021)
65.0 escrito: entropía certificada, deriva por bloques, Toeplitz, CHSH; `book/es/qjax65.qmd`, `tools/verify_cap65.py`

### Capítulo 66. Fisher química: coordenada qg frente a θ (v022)
66.0 escrito: razón 4/3, filtro de fuga N=3, control N=2; `book/es/qjax66.qmd`, `tools/verify_cap66.py`

### Capítulo 67. VQE con T1: sesgo de energía y filtro de sector (v022)
67.0 escrito: dímero de Hubbard, sector N=2, ganancia 0.120517 Ha; `book/es/qjax67.qmd`, `tools/verify_cap67.py`

### Capítulo 68. Calibración de kernels: reparación de Gram (v022)
68.0 escrito: conteos categóricos, Gram crudo frente a filtrado-normalizado; `book/es/qjax68.qmd`, `tools/verify_cap68.py`

### Capítulo 69. Meseta estéril: razón de varianza qg frente a global (v022)
69.0 escrito: n=8, L=2, razón 40.917, control n=4; `book/es/qjax69.qmd`, `tools/verify_cap69.py`

### Capítulo 70. Máscara espectral antes de Born frente a truncación Walsh (v023, F01)
70.0 escrito: contraste preregistrado con qang y sin qang; `book/es/qjax70.qmd`, `tools/verify_cap70.py`
70.1 escrito: distribución de banda limitada en 4 qubits y 5 coeficientes retenidos; `qang.qspectral`
70.2 escrito: TV 0.133980 con qang frente a 0.208468 sin qang, ganancia 0.074489
70.3 escrito: ablación con n=2 y ganancia de control 0.037072
70.4 escrito: evidencia simulada, sin medición en hardware

### Capítulo 71. Codificación Fourier frente a qg en frecuencia alta (v023, F02)
71.0 escrito: contraste preregistrado entre Fourier clásico y codificación qg; `book/es/qjax71.qmd`, `tools/verify_cap71.py`
71.1 escrito: objetivo cos(8 pi x), base coseno y base de Chebyshev con 9 funciones; `qang.qspectral`
71.2 escrito: MSE 0.456257 con qang frente a 0.000000 sin qang; ganancia de Fourier 0.456257
71.3 escrito: control en cos(2 pi x) con ganancia 0.000184; proxies `moment_ratio` y `tail_exponent`
71.4 escrito: evidencia simulada; la codificación qg pierde en frecuencia alta

### Capítulo 72. Sesgo de lectura frente a sesgo de truncación (v023, F03)
72.0 escrito: contraste preregistrado entre inversión de lectura y truncación Walsh; `book/es/qjax72.qmd`, `tools/verify_cap72.py`
72.1 escrito: canal afín asimétrico e01=0.03, e10=0.01, N=4096 y N_cal=65536; `qang.qecho`
72.2 escrito: MSE 184.276104 con qang frente a 2104.667969 sin qang, ganancia 1920.391865
72.3 escrito: TV 0.003000 tras inversión; control simétrico con ganancia 1272.702026
72.4 escrito: evidencia simulada; no se reporta ganancia en hardware

### Capítulo 73. Compilación consciente de ruido: decaimiento, crosstalk y lectura en Rydberg e iones atrapados
73.0 escrito: contraste "sin qang vs con qang" para decaimiento, ZZ always-on, bloqueo Rydberg y lectura en iones; `book/es/qjax73.qmd`, `tools/verify_cap73.py`
73.1 escrito: lectura afín $m_{raw}=k m+1000(e10-e01)$, inversión, decaimiento/dephasing y penalidad ZZ $2\pi\nu t$; `qang.qcompile`
73.2 escrito: Rydberg con bloqueo duro $r<R_b$, $e_{gr},e_{rg},p_{loss}$; iones con $e_{bd},e_{db}$, $\chi_{ij}$ y heating opcional
73.3 escrito: tabla de verificación con $qg_Z$, $m\text{-}qg$, $qga$ y selección naive vs qang
73.4 escrito: evidencia simulada/determinista; sin ganancia medida en hardware

### Capítulo 74. Metrología de lectura con disparos: qga, m-qg y corrección afín
74.0 escrito: contraste crudo vs corregido para `RY(80 qga)` con lectura afín; `book/es/qjax74.qmd`, `tools/verify_cap74.py`
74.1 escrito: mapa afín `m_raw=(1-e01-e10)m+1000(e10-e01)`, inversión, intervalo Wilson y `sigma_theta(N)`; `qang.qecho`, `qang.statistics`
74.2 escrito: 8192 disparos en Qiskit Aer con semillas fijas y bootstrap; `qang.qshots`
74.3 escrito: sesgo angular `+30.306` qga crudo frente a `-1.115` qga corregido; varianza bootstrap `1.721` frente a `2.423` qga
74.4 escrito: evidencia simulada con disparos; sin ganancia medida en hardware

### Capítulo 75. Mitigación ZNE con disparos y presupuesto óptimo
75.0 escrito: contraste naive vs ZNE óptimo para `RY(80 qga)` con ruido depolarizante; `book/es/qjax75.qmd`, `tools/verify_cap75.py`
75.1 escrito: pesos de Richardson `(3,-3,1)`, varianza extrapolada y asignación de Neyman; `qang.qmitigation_alloc`
75.2 escrito: 60000 disparos Aer por nivel de ruido con semillas fijas y bootstrap de 400 réplicas; `qang.qshots`
75.3 escrito: sesgo angular `+13.130` qga naive frente a `+0.161` qga ZNE; desviación `0.675` frente a `5.432` qga; MSE `172.860` frente a `29.460`
75.4 escrito: evidencia simulada con disparos; sin ganancia medida en hardware

### Capítulo 76. Compilación qang-aware validada con disparos
76.0 escrito: contraste naive vs qang para `fast_bad_t1` frente a `slow_good_t1` con relajación térmica; `book/es/qjax76.qmd`, `tools/verify_cap76.py`
76.1 escrito: coste compuesto, decaimiento `gamma1=1-exp(-t/T1)`, lectura afín y conversión qga; `qang.qcompile`
76.2 escrito: 40000 disparos Aer por candidata, `T2=2T1`, confusión de lectura y bootstrap de 400 réplicas; `qang.qshots`
76.3 escrito: sesgo angular `-58.046` qga naive frente a `-1.472` qga qang; desviación bootstrap `0.777` frente a `0.840` qga
76.4 escrito: evidencia simulada con disparos; sin ganancia medida en hardware

### Capítulo 77. QML/encoding con disparos finitos: sesgo de lectura y presupuesto
77.0 escrito: contraste sin qang vs con qang para score `qg_Z` bajo readout afín y selección de circuito; `book/es/qjax77.qmd`, `tools/verify_cap77.py`
77.1 escrito: score ideal/crudo/corregido, sesgo y MSE con disparos finitos; `qang.qshots`
77.2 escrito: `RY(80 qga)`, `N ∈ {256,1024,4096,8192}`, `e01=0.06,e10=0.02`, bootstrap 200 réplicas, seed fija
77.3 escrito: sesgo corregido `0.006` frente a `0.106` crudo en `N=8192`; MSE corregido `0.000106` frente a `0.011285`; selección `fast_bad_t1 -> slow_good_t1` (cost ratio `410.65`)
77.4 escrito: evidencia simulada con disparos; sin ganancia medida en hardware; gradiente SPSA/parameter-shift queda como extensión preregistrada

### Capítulo 78. Prerregistro y hook IQM Garnet: ejecución auditable
78.0 escrito: contraste ad hoc vs prerregistro con hash SHA-256 y regla de decisión; `book/es/qjax78.qmd`, `tools/verify_cap78.py`
78.1 escrito: payload canónico con hipótesis, umbral `delta_qg=0.05`, `alpha=0.05`, exclusiones y baselines; `qang.qfalsify`
78.2 escrito: hook fake por defecto; ruta real IQM parametrizada (`IQM_URL/IQM_TOKEN/calibration_set_id/layout`) `[PARÁMETRO A VERIFICAR EN BACKEND]`; usa `qang.iqm` pole/readout
78.3 escrito: corrida fake confirma reducción de sesgo `0.1224 -> 0.002496` con digest SHA-256
78.4 escrito: sin corrida IQM real; no se reporta ganancia medida en hardware

### Capítulo 79. QEC estabilizador + surface code (payload v025)
79.0 propuesta: QEC avanzada, `qg_Z` por qubit + decodificador T1-aware vs MW; `book/es/qjax79.qmd`
79.1 propuesta: `S01`, `surface_d3_t1_logical_gain`, `logical_error_gain_mw_minus_t1aware`, `n_total=4096`, `n_control=4096`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v025`
79.2 propuesta: `qang.qv025_fronts.s01_surface_d3_t1_logical_gain`, `qang.qfalsify`, `tools/verify_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`, `examples/data/v025.prereg`, `examples/data/v025.manifest`
79.3 propuesta: `d=3`, `3x3`, Z-stabilizers, MW vs T1-aware, control, ablación, Holm, SHA-256, `exact/simulado`
79.4 límite: sin hardware; surface/toric/color, MWPM, umbral, lattice surgery, magic state distillation no implementados en frente mínimo

### Capítulo 80. QFT/QPE/Shor y lectura qang (payload v025)
80.0 propuesta: QFT estándar + lectura qang; histograma naive vs marginal `qg`; `book/es/qjax80.qmd`
80.1 propuesta: `S02`, `qpe_phase_qg_readout_gain`, `phase_mse_gain_naive_minus_qg`, `n_total=4096`, `n_control=4096`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v025`
80.2 propuesta: `qang.qv025_fronts.s02_qpe_phase_qg_readout_gain`, `qang.qfalsify`, `tools/verify_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`, `examples/data/v025.prereg`, `examples/data/v025.manifest`
80.3 propuesta: QPE 3 bits, `argmax` vs `qg`, control, ablación, Holm, SHA-256, `exact/simulado`
80.4 límite: sin factorización, sin hardware; Shor completo no reclamado

### Capítulo 81. Benchmarking formal: RB/GST/sombras (payload v025)
81.0 propuesta: caracterización vs estimación de observables con disparos finitos; `book/es/qjax81.qmd`
81.1 propuesta: `S03`, `rb_shadow_estimation_gain`, `error_estimation_gain_naive_minus_qg`, `n_total=2048`, `n_control=2048`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v025`
81.2 propuesta: `qang.qv025_fronts.s03_rb_shadow_estimation_gain`, `qang.qfalsify`, `tools/verify_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`, `examples/data/v025.prereg`, `examples/data/v025.manifest`
81.3 propuesta: RB 1-qubit `use_qg`, sombras vs directa, control, ablación, Holm, SHA-256, `exact/simulado`
81.4 límite: sin hardware; RB interleaved/GST/cycle benchmarking completos no implementados en frente mínimo

### Capítulo 82. Quantum internet: redes y repetidores (payload v026)
82.0 propuesta: entanglement swapping, heralding, memoria, distillation, transductores, routing, sincronización; `book/es/qjax82.qmd`
82.1 propuesta: `R01`, `repeater_entanglement_swapping_fidelity`, `swapped_bell_fidelity`, `n_total=654`, `n_control=654`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v026`
82.2 propuesta: `qang.qv026_fronts.r01_repeater_entanglement_swapping_fidelity`, `qang.qfalsify`, `tools/verify_v026.py`, `tests/test_qprereg_v026.py`, `tests/test_qv026_fronts.py`, `tests/test_verify_v026.py`, `examples/data/v026.prereg`, `examples/data/v026.manifest`
82.3 propuesta: swapping ideal sobre dos pares Bell, control, ablación, Holm, SHA-256, `exact/simulado`
82.4 límite: sin ventaja de repetidor, memoria, distillation, transducción, routing, sincronización física ni hardware

### Capítulo 83. Termodinámica cuántica (payload v027)
83.0 propuesta: Jarzynski/Crooks, Szilard, demonio de Maxwell, máquinas térmicas/refrigeradores, baterías más allá de Cap. 22; `book/es/qjax83.qmd`
83.1 propuesta: `T01`, `jarzynski_two_point_measurement`, `jarzynski_residual`, `n_total=654`, `n_control=654`, `control_offset_qga=50`, `alpha=0.05`, `ε=1e-3` exacto, `1e-2` ruido declarado; no `gain` sin `W`
83.2 propuesta: `qang.qthermo`, `qang.qthermo_geom`, `qang.qbattery`, `qang.qmetro`, `qang.qfalsify`, `tests/test_qthermo.py`, `tests/test_qbattery.py`, `tests/test_battery_ergotropy_qg.py`, `docs/propuestas/cap83_termodinamica_cuantica_v027.md`; no `qang.qv027_fronts`, no tools.verify_v027
83.3 propuesta: dos medidas puntuales, estado térmico inicial, `ΔF`, `W`, `β`, `qg_Z`, control, ablación, Holm, SHA-256, `exact/simulado`
83.4 extensiones no desarrolladas: Crooks, Szilard, Landauer, `η_C`, `COP`, `η_II`, `σ`, `Q_h`, `Q_c`, `W_out`, `power`, `ergotropy`, `capacity`, `dissipated work`, `correlated batteries`; sin hardware; **simulación física estándar** vs **modelado teórico exploratorio**

### Capítulo 84. Fases topológicas, anyones de Majorana, superconductividad no convencional y cQED en unidades `qg`
### Capítulo 85. Dinámica fotoquímica no adiabática, catálisis multireferencia, sólidos periódicos y espectroscopía en unidades `qg`
85.1 mapeo fermiónico/vibrónico a `qg`; intersecciones cónicas; Jordan–Wigner; FeMoco multireferencia; sólidos periódicos; RMN/2D-ES; `book/es/qjax85.qmd`
85.2 dinámica no adiabática; Landau–Zener; Fubini–Study; Berry; `qang.qgeom`, `qang.qfisher`, `qang.qgeom_sector`
85.3 sesgo T1 y rescate por filtro de peso conservado; `qang.qchem.apply_t1_all`, `qang.interop.filtered_qg_z_profile`, `qang.qchem.filtered_energy`
85.4 costes de disparos; `m-qg` no es `mHa`; precisión química 1.6 mHa separada; código Qiskit + `qang`; `tools/verify_cap85.py`
### Capítulo 86. Orden causal indefinido (Interruptor Cuántico / Quantum Switch), formalismo de dos vectores de estado (TSVF / valores débiles) y relojes cuánticos emergentes de Page–Wootters en unidades qg. Verificación 	ools/verify_cap86.py; 	ests/test_qjax86.py.
### Capítulo 87. Sensores cuánticos inerciales, redes de relojes ópticos orbitales, materia oscura ultraligera, radiación de Hawking análoga y degradación por rayos cósmicos en unidades qg.
### Capítulo 88. Geofísica cuántica profunda: gravimetría, materia densa, tomografía de neutrinos y paleomagnetismo NV en unidades `qg`. `book/es/qjax88.qmd`
### Capítulo 89. Transversalidad `qang`: finanzas cuantitativas, teoría de juegos cuántica y magnetorrecepción aviar. `book/es/qjax89.qmd`
84.1 fases topológicas, trenzado de anyones de Majorana en estado sólido, Kitaev/SSH, superconductividad no convencional, transición BCS–BEC, cQED; `book/es/qjax84.qmd`
84.2 transición `qg`: `qg_Z`, `m-qg`, `qga`, `qg_S`, `qg_P`, `qg_\tau`, `qg_\kappa`, `q_fisher`, canales afines, Fisher; no `qang.qtop`
84.3 invariantes no ocultos `qg`: `C`, `ν_Zak`, `iγ_Lγ_R`, `P_total`, `Δ`, `Δ_k`, `k_Fa_s`, `χ`, `g`, `κ`, `γ`; separación **simulación física estándar** vs **modelado teórico exploratorio**; `unverified`
84.4 verificación reproducible: `tools/verify_cap84.py`, `tests/test_qjax84.py`, `python tools/check_book_api.py`, `pytest -q --tb=short`, `ruff check --output-format=concise`; `quarto render book/es --to html`

### Capítulo 90. Integración `qang` + PyTorch probada: `WeightQNNTorch`, `QangFewShotTorch`, `QangPrototypeTorch`
90.0 `qang.integrations.torch.WeightQNNTorch`: `torch.nn.Module`; PennyLane `TorchLayer`; `qml.SingleExcitation` RBS de peso 1; `unary_state`; `qml.probs`; `filtered_qg_z` vs `qg_z_from_probs`; `t1` amortiguamiento de amplitud; `torch.autograd`; cabeza `torch.nn.Linear(n,1)`. `book/es/qjax90.qmd`
90.1 `qang.integrations.torch_hybrid.QangFewShotTorch`: `WeightQNNTorch.readout` + `torch.nn.Linear(n_features+1, output_dim)`; `forward`, `readout`, `milliqang`. `book/es/qjax90.qmd`
90.2 `QangPrototypeTorch`: prototipos clásicos; `prototypes(support_x, support_y)`, `forward(x[,support_x,support_y]) -> -dist`. Sin metric-learning nativo; separación externa de soporte/consulta. `book/es/qjax90.qmd`

### Capítulo 91. Autoencoders cuánticos de compresión para detección temprana de anomalías en PWR. `book/es/qjax91.qmd`
91.1 Puntaje `D=1-P(0000_trash)`, lecturas `qg_Z`, `m-qg`, `qg_S`, `m-qg^a`, `qg_Z^a`, `qg_S^a`, `σ_D`, `σ_m`, `Q95`, `k=3`.
91.2 Esqueleto `QuantumAutoencoderAudit` + `run_fair_benchmark`; `P_q=30`; `classical_dense`; `n`, `n_shots`, `n_invalid`, `n_kept`, `n_total`, `n_control`, `n_runs`, `n`, `n`, `NA`, `k`, `Q95`, `dt`, `event`, `Holm`, `SHA-256`.
91.3 Tabla sin qang vs. con qang; `m-qg=1000qg_Z`; no `m-qg=mHa`; no `mHa`, `V_0`, `h_pqrs`, `m-qg→mHa`, Fisher, `QFI`, `CFI`, `gradient_variance`.
91.4 Falsación FPR/FPR_event + event_recall + detection_latency + cost; falsas alarmas normales; `k=3`; leakage; shot noise; NPPAD/PCTRAN; LOCA; no hardware; no reactor safety; no `measured gain`, `mixed`, `no gain`, `against`, `not adopted`, `tested on hardware`, `unverified`, `simulado`, `exact`, `NA` sin resultados.

### Capítulo 92. Fluidos cuánticos e hidrodinámica leídos en unidades qg. `book/es/qjax92.qmd`
92.1 Unidades, `qg_Z`, `m-qg`, `qga`, `kinetic_energy_qg`, `enstrophy_qg`, `temperature_reading_qg`, `pressure_reading_qg`, ruido de disparo; sin afirmación de física de fluidos. `exact` modelo; `simulado`; hardware `sin_verificar`.
### Capítulo 93. Computación cuántica tolerante a fallos leída en unidades qg. `book/es/qjax93.qmd`
93.1 Código de bit-flip, código de superficie d=3, decodero T1-aware soft, ganancia de error lógico; sin afirmación de umbral. `exact` modelo; `simulado`; hardware `sin_verificar`.
### Capítulo 94. Internet cuántico y repetidores leídos en unidades qg. `book/es/qjax94.qmd`
94.1 Par de Bell, intercambio de entanglemento, fidelidad swapada, `qg_ZZ`, fracción mantenida; sin afirmación de ventaja de repetidor. `exact` modelo; `simulado`; hardware `sin_verificar`.
### Capítulo 95. Sensores cuánticos leídos en unidades qg. `book/es/qjax95.qmd`
95.1 Magnetómetro NV vectorial, fase inercial, grávimetro, inversión afín de lectura, ruido de disparo, fracción mantenida T1; sin afirmación de ventaja de sensor. `exact` modelo; `simulado`; hardware `sin_verificar`.
### Capítulo 96. Termodinámica cuántica leída en unidades qg (prerregistro v0.27). `book/es/qjax96.qmd`
96.1 Varianza de trabajo, calor/entropía, Otto/Carnot, ergotropía, frente Jarzynski T01; sin afirmación de ventaja termodinámica. `exact` modelo; `simulado`; hardware `sin_verificar`.

### Capítulo 97. Propagación orbital y maniobras simplificadas leídas en unidades `qg`. `book/es/qjax97.qmd`
97.1 Dos cuerpos circulares y J2 secular; lecturas `qg_Z`, `m-qg`, `qga`; contraste sin qang vs. con qang; presupuesto de disparo; `exact`/`simulado`; sin datos de misión ni hardware.

### Capítulo 98. Dinámica atmosférica simplificada leída en unidades `qg`. `book/es/qjax98.qmd`
98.1 Advección-difusión 2D, CFL/difusión, lecturas `qg_Z`/`m-qg`/`qga`; contraste sin qang vs. con qang; presupuesto de disparo; `tools/verify_cap98.py`; `exact`/`simulado`; sin NWP, asimilación ni hardware.

### Capítulo 99. Hidrodinámica costera simplificada leída en unidades `qg`. `book/es/qjax99.qmd`
99.1 Agua somera lineal 1D, batimetría y CFL, lecturas `qg_Z`/`m-qg`/`qga`; contraste sin qang vs. con qang; presupuesto de disparo; `tools/verify_cap99.py`; `exact`/`simulado`; sin mareas reales, asimilación ni hardware.

### Capítulo 100. Sismología de ondas 1D simplificada leída en unidades `qg`. `book/es/qjax100.qmd`
100.1 Onda elástica 1D explícita, CFL y fuente Ricker, lecturas `qg_Z`/`m-qg` de desplazamiento, velocidad, llegada y energía; contraste sin qang vs. con qang; presupuesto de disparo; `tools/verify_cap100.py`; `exact`/`simulado`; sin inversión sismológica, predicción de terremotos ni hardware.

### Capítulo 101. Metrología temporal y evolución leída en unidades `qg`. `book/es/qjax101.qmd`
101.1 Ramsey con desfase markoviano, Fisher en qg_Z, presupuesto en `qga`, tiempo imaginario y varQTE; contraste sin qang vs. con qang; `tools/verify_cap101.py`; `exact`/`simulado`; `qang.qtimeloop` como modelado teórico exploratorio / `unverified`; sin relojes reales ni hardware.

### Capítulo 102. Agujeros negros Schwarzschild: lectura en unidades `qg` (frontera teórica). `book/es/qjax102.qmd`
102.1 Geometría Schwarzschild estándar (rs, esfera de fotones, ISCO, z_inf, marea) leída en `qg_Z`/`m-qg`/`qga`; contraste sin qang vs. con qang; presupuesto de disparo; `qang.qbh`; **modelado teórico exploratorio / `unverified`**; sin datos reales, Kerr, Hawking ni hardware.

### Capítulo 103. Análisis causal transversal del libro. `book/es/qjax103.qmd`
103.1 Marco T/Y/Z/M/C, cuatro DAGs transversales, matriz de aplicabilidad por bloques y amenazas; sin resultados nuevos; clasificación `simulación física estándar`, `metodológico` y `modelado teórico exploratorio / unverified`.

### Capítulo 104. Sistemas abiertos Lindblad leídos en observables `qg`. `book/es/qjax104.qmd`
104.1 Master equation RK4 de 1 qubit, amplitude damping/dephasing/precesión, trayectorias con seed, lecturas `qg_Z`/`qg_S`/azimut qga y `S(ρ)` separada; contraste sin qang vs. con qang; `tests/test_qopen.py`; `exact`/`simulado`; sin hardware ni datos reales.

### Capítulo 105. Mapa operativo de nueve áreas de aplicación `qang` y smoke de verificación. `book/es/qjax105.qmd`
105.1 Areas 1-9: órbitas/viajes, sensores, metrología, satcom/QKD, atmósfera, océano, sismicidad, agujero negro exploratorio y Lindblad; parámetros físicos y métricas `qg`; `tools/verify_areas_1_9.py`; `95 passed`; `estándar` salvo área 8 (`unverified`); sin hardware ni datos reales.

### Capítulo 106. ¿Hay ventaja de `qang` en cuantimetría? `book/es/qjax106.qmd`
106.1 CRLB/QFI, SQL vs. Heisenberg y desfase markoviano sin ventaja GHZ; API `qang.qmetro`/`qchronos`/`qfisher`/`statistics`; `tools/verify_cap101.py`, `verify_cap11.py`, `verify_cap09.py`; `qang` aporta representación/auditoría, no ganancia metrológica demostrada; `qang.qtimeloop`/`qang.qbh` exploratorios / `unverified`; sin hardware ni datos reales.

### Capítulo 107. Acústica y procesamiento de señales de audio en espacio `qang`. `book/es/qjax107.qmd`
107.1 Mapeo espectral $\theta_k=\arccos(1-2p_k)$ e identidad exacta `qg_z_from_spectrum=1000*p_k`; `symmetry_filter` como umbral clásico; `tools/verify_cap107.py`, `experiments/p8_acoustics_qg_smoke.py`, `tests/test_qacoustics.py`; `roundtrip_max_err=1.88353e-30`, `snr_raw_db=33.1732`, `snr_qang_sym_db=35.4406`, `snr_wiener_db=34.0619`; `modelado teórico exploratorio / unverified`; sin audio real, hardware ni ventaja demostrada.

### Capítulo 108. Auditoría angular de deriva en telemetría industrial. `book/es/qjax108.qmd`
108.1 Mapeo $\theta_i=\arccos(-\mathrm{clip}(s_i/\max|s|,-1,1))$, deriva angular media y residuo de simetría; `tools/verify_cap108.py`, `experiments/p9_telemetry_qg_smoke.py`, `tests/test_qtelemetry.py`; seeds `0,1,2`, `drift_nominal_rad` media `0.119852`, `drift_fault_rad` media `0.301516`, `z_fault` media `0.347348`; `modelado teórico exploratorio / unverified`; sin telemetría real, hardware ni detección superior demostrada.

### Capítulo 109. Analogía del decibelio: qué añade y qué no añade la escala `qang`. `book/es/qjax109.qmd`
109.1 Cierre algebraico del renglón «analogía del decibelio» del Cap. 1: $G_{\mathrm{dB}}=\sum 10\log_{10}\tau_i$ input-independiente frente a $\Delta m=2000p_0(\prod\tau_i-1)$ lineal en $p_0$ y telescópica; `qang.qdecibel`, `tools/verify_cap109.py`, `experiments/p10_decibel_qg_smoke.py`, `tests/test_qdecibel.py`; `db_gain=-4.436975` dB, `delta_m_mqg` media `−640`, desvío `261.279`, varianza `68266.7`, `staged_residual=0.00e+00`; `simulación física estándar / exact`; convención operativa, sin ventaja.

### Capítulo 110. Operador universal `U3_qang`: verificación y lectura en m-qg. `book/es/qjax110.qmd`
110.1 Cierre de los renglones 2.2–2.3: $U_3^{qg}(q,\varphi,\lambda)$ con $c=\sqrt{(1+q)/2}$, $s=\sqrt{(1-q)/2}$ frente a la parametrización $\theta=\arccos q$; identidad $m_{\mathrm{out}}=q\,m_{\mathrm{in}}$; `qang.qu3g`, `tools/verify_cap110.py`, `experiments/p11_u3_qg_smoke.py`, `tests/test_qu3g.py`; rejilla 36 puntos, `gap_mean=2.178915e−17`, `gap_std=4.491723e−17`, `gap_var=2.017557e−33`, `gap_max=1.570092e−16`, `algebra_gap_max=0`; `simulación física estándar / exact`; identidad algebraica, sin ventaja.

### Capítulo 111. Qudits: lecturas de Cartan en m-qg. `book/es/qjax111.qmd`
111.1 Cierre del renglón 2.4: lecturas $m_k=1000\,c_k$ de la subálgebra de Cartan y reconstrucción $p_j=1/d+\tfrac12\sum_k(m_k/1000)(\lambda_k)_j$; caso $d=2$ → $qg_Z$; `qang.qqudit`, `tools/verify_cap111.py`, `experiments/p12_qudit_qg_smoke.py`, `tests/test_qqudit.py`; 16 puntos en $d\in\{2,3,4,6\}$, `gap_mean=2.653585e−17`, `gap_std=2.284310e−17`, `gap_var=5.218071e−34`, `gap_max=5.984796e−17`, `orth_max=6.661338e−16`; qutrit `m=(+500,+404.145188)` m-qg; `simulación física estándar / exact`; cambio de coordenadas, sin ventaja ni hardware.

### Capítulo 112. Fluidos F1–F4: contraste sin qang vs. con qang. `book/es/qjax112.qmd`
112.1 Cierre del renglón `fluidos (F1-F4)`: identidades de reexpresión sobre `qang.qfluids`, `qang.integrations.jax`, `qang.qstring`, `qang.channels` y `qang.geometric`; `tools/verify_domain_fluidos.py`, `tests/test_verify_domain_fluidos.py`, `book/es/qjax112.qmd`; `backend=python-numpy`, `seed=175002`, `total_max_gap=1.110e−16`, `qg_Z(T)=0.125081`, `m-qg=125.080678`, `sigma_mqg=9.921466`, `N_delta(10 m-qg)=9844`, `qg_Phi=0.840778`; `simulación física estándar / exact`, sin `measured_gain`, parámetros físicos `sin_verificar`, sin dataset ni hardware.

### Capítulo 113. Naturaleza N1–N4: contraste sin qang vs. con qang. `book/es/qjax113.qmd`
113.1 Cierre del renglón `naturaleza (N1-N4)`: identidades sobre `qang.integrations.sklearn`, `qang.integrations.torch`, `qang.qscramble`, `qang.complementarity`, `qang.integrations.jax`, `qang.channels` y `qang.geometric`; `tools/verify_domain_naturaleza.py`, `tests/test_verify_domain_naturaleza.py`, `book/es/qjax113.qmd`; `backend=python-numpy+torch`, `seed=175003`, `total_max_gap=1.612e−12`, N1 `binary_gap=5.986e−13`, `multiclass_gap=1.612e−12`, `torch_gap=2.220e−16`, N2 `renyi2_max=0.000e+00`, `vn_gap=6.044e−15`, `entropic_sum_gap=1.209e−14`, N3 `prob_gap=4.441e−16`, `chebyshev_gap=1.554e−15`, N4 `kraus_cp=1.110e−16`, `qg_Phi=0.840778`; `simulación física estándar / exact` (`simulado` en el smoke sintético N1), sin `measured_gain`, validez biológica/ecológica `sin_verificar`, sin dataset ni hardware.

### Capítulo 114. Ciencias de la Tierra E3: contraste sin qang vs. con qang en `qang.qseismo`. `book/es/qjax114.qmd`
114.1 Cierre del renglón `ciencias de la Tierra (E1-E3)` y corrección de inventario (`qang.qseismo` existe, cap. 100); `tools/verify_domain_tierra_e3.py`, `tests/test_verify_domain_tierra_e3.py`, `book/es/qjax114.qmd`; `backend=python-numpy`, `seed=175004`, `CFL=0.200000`, `total_max_gap=0.000e+00`, `baseline_gap=0.000e+00`, `readings_y_mqg_gap=0.000e+00`, `shot_sigma_gap=0.000e+00`; `disp_error_mqg` media `12.558631`/desvío `10.931190`/varianza `1.194909e+02`; `sigma_mqg` media `8.169785`/desvío `1.804054`/varianza `3.254612e+00`; `N_delta(10 m-qg)=7500`; `simulación física estándar / exact` (`simulado` en las diferencias finitas), sin `measured_gain`, geofísica real `sin_verificar`, sin dataset ni hardware.

### Capítulo 115. SLAM: cierre de la hipótesis pre-registrada `quantum_slam`. `book/es/qjax115.qmd`
115.1 Cierre del renglón `navegación / SLAM` y de `qjax43:150`: `slam_api=false`; contraste juguete `sin qang` (`(N+1)/(M+1)`) vs. `con qang` (`qang.qrobot`, `qang.qstring`, `filtered_qg_z`) con `tools/verify_domain_slam.py`, `tests/test_verify_domain_slam.py`, `book/es/qjax115.qmd`; `backend=python-numpy`, `seed=175005`, `total_max_gap=2.220e−16`, `N=256`, $M\in\{1,2,3,4\}$, `k*=(12,8,7,6)`, cociente media `8.694310`/desvío `1.044296`/varianza `1.090555e+00`, `ceguera_exacta=True`; `modelado teórico exploratorio / unverified` para SLAM (`exact` solo en identidades del juguete), sin sensores ni dataset, `no gain`, cero `measured_gain`.

### Capítulo 116. Inferencia causal cuántica en `qang`: resultados, fallas y límites. `book/es/qjax116.qmd`
116.1 Auditoría de `qang.causal` v0.18 (falsos positivos con efecto nulo, límites de identificación) y criterio de dos qubits con umbral calibrado para disparos finitos; `tools/verify_cap116.py`, `tests/test_verify_cap116.py`, `book/es/qjax116.qmd`; `simulación física estándar`, hardware `unverified`, `no gain`.

### Capítulo 117. Bloques exploratorios de Transformer cuántico: embedding `qga`, RBS, atención por kernel y QSP. `book/es/qjax117.qmd`
117.1 Bloques 1–4 en `qang.qtransformer` (embedding unario en `qga`, `QLinearRBS`, `kernel_attention_qg`, `qsp_attention_qg`) contrastados con `qang.qml.WeightQNN` y `qang.qsp`; `tools/verify_qtransformer.py`, `tests/test_qtransformer.py`, `book/es/qjax117.qmd`; `backend=python-numpy`, `seed=175006`, `total_max_gap=7.772e−16`, `qg(media=0.600000, desvío=0.312888, varianza=9.789900e−02)`, `m_qg(media=600.000, desvío=312.888)`, `kept_fraction=0.606355`, `H(kernel)=1.319635`, `H(qsp)=1.384194`, `shot_error=0.063414`; `modelado teórico exploratorio / unverified` (`exact` solo en identidades del juguete), sin dataset ni hardware, `no gain`, cero `measured_gain`.
### Capítulo 118. Extensión del Transformer cuántico: sectores de Hamming, multi-head, fase posicional, encoder, temporalidad y protocolo falsable. `book/es/qjax118.qmd`
118.1 Bloques 5-12 en `qang.qtransformer` (`sector_attention_qg`, `multihead_sector_attention_qg`, `positional_phase_qga`, `QTransformerEncoder`, `temporal_q_transformer`, `trainability_diagnostics`, `robust_inference_pipeline`, `preregistered_gain_protocol`) contrastados con `qang.sectors`, `qang.qga`, `qang.qmitigation_alloc`, `qang.qshots` y `qang.qfalsify`; `tools/verify_qtransformer.py`, `tests/test_qtransformer.py` (119 pruebas), `book/es/qjax118.qmd`; `backend=python-numpy`, `seed=175006`, `total_max_gap=4.441e-12`, `kept=0.920000`, `leakage=0.080000`, `qg_ZZ=0.178707`, `berry_qga(media=700.000)`, `qg(media=0.600000, desvío=0.227870, varianza=5.192485e-02)`, `gap_F4=2.220e-16`, `gap_raw=0.624743`, `alloc=4000`, `decision=sin_datos`, `measured_gain=0`; `modelado teórico exploratorio / unverified`, sin dataset ni hardware, `no gain`, cero `measured_gain`.
### Capítulo 119. El cuadrado mágico de Mermin-Peres en unidades `qg`: umbral de ruido y presupuesto de rondas. `book/es/qjax119.qmd`
119.1 `qang.qmagic`: límite clásico 8/9, valor cuántico 1, umbrales de visibilidad, lectura y T1, y rondas; `tools/verify_qmagic.py`, `tests/test_qmagic.py`; simulado, sin hardware ni ventaja atribuible a qang.
### Capítulo 120. Coloreado de grafos en one-hot: filtro por nodo, sesgo por T1 y presupuesto de disparos. `book/es/qjax120.qmd`
120.1 `qang.qcolor`: QAOA con mezclador XY, filtro por nodo, fracción conservada `(1-γ)^(nL)`, sesgo de conflictos sin filtro, desfase y errores de lectura; `tools/verify_qcolor.py`, `tests/test_qcolor.py`; simulado, sin hardware, `no gain`.
### Capítulo 121. Estimación de fase en qga: las mismas métricas sin qang y con qang. `book/es/qjax121.qmd`
121.1 `qang.qpe`: QFT inversa e iterativa con `azimuth_qga`, visibilidad y errores de lectura, comparación sin/con qang; `tools/verify_qpe.py`, `tests/test_qpe.py`; simulado, `no gain`.
### Capítulo 122. Código de acceso aleatorio en qg: umbral de ruido y rondas. `book/es/qjax122.qmd`
122.1 `qang.qrac`; `tools/verify_qrac.py`, `tests/test_qrac.py`; `no gain`.
### Capítulo 123. Huellas cuánticas: comparar dos cadenas bajo ruido. `book/es/qjax123.qmd`
123.1 `qang.qfingerprint`; `tools/verify_qfingerprint.py`, `tests/test_qfingerprint.py`; `no gain`.
### Capítulo 124. MaxSAT con QAOA: cláusulas satisfechas bajo error de lectura. `book/es/qjax124.qmd`
124.1 `qang.qsat`; `tools/verify_qsat.py`, `tests/test_qsat.py`; `no gain`.
### Capítulo 125. Detección de anomalías con núcleo de fidelidad: contra líneas base clásicas. `book/es/qjax125.qmd`
125.1 `qang.qanomaly`; `tools/verify_qanomaly.py`, `tests/test_qanomaly.py`; `no gain`.
### Capítulo 126. Indistinguibilidad por SWAP test y Hong-Ou-Mandel. `book/es/qjax126.qmd`
126.1–126.4 `experiments/p3_hom_swap_qg_sweep.py`, `tests/test_p3_hom_swap.py`; `seed=176001`; simulado, `no gain`.


---

## Apéndices
A. Catálogo de las 15 compuertas fundamentales en representación qg ✅ (generado por tools/make_appendices.py); ángulos de compuerta en qga (R_X(500 qga) = X salvo fase)
B. Fórmulas de transición, matrices de Gell-Mann 🔬 y polinomios de Chebyshev en circuitos paramétricos — §37; estado y sesgo con el ángulo en qga
C. Protocolo de calibración por eco e inversión matricial en sectores de Hamming — §105–§108
D. Referencia rápida de la API de qang 0.13.0 ✅ (generada por tools/make_appendices.py)
E. Declaración de falsación y registro pre-registrado de predicciones (recuento completo §1–§164)
F. Fundamento de análisis funcional: Riesz–Fréchet — Apéndice A de las notas
G. La energía relativista y la antimateria como lecturas qang: el ángulo relativista (cos θ_r = 1/γ) en qga; ⟨β⟩ = mc²/E como qg_Z (p₁ = T/2E, m = 1000/γ m-qg); la rama negativa y la conjugación de carga, que invierte la lectura; el qubit de Pitágoras (p₀ = 1/γ², doble ángulo); el ruido de disparo del ángulo — `tools/verify_apendice_g.py`
H. Catálogo de submedidas qang — `book/es/apendice_h.qmd`
I. Registro de prerregistro de v0.18 — `book/es/apendice_i.qmd`
J. Registro de prerregistro de v0.19 — `book/es/apendice_j.qmd`
K. Registro de prerregistro de v0.20 — `book/es/apendice_k.qmd`
L. Prerregistro v021 (capítulos 63-65) — `book/es/apendice_l.qmd`
M. Prerregistro v022 (capítulos 66-69) — `book/es/apendice_m.qmd`
N. Matriz `Measure12` construida desde `qang` — `book/es/apendice_n.qmd`

Bibliografía general y registro DOI de Zenodo (10.5281/zenodo.22832150 y preprints asociados).

---

## Dominios en evaluación (sin `measured_gain`) ??

- **FLUIDOS (F1-F4):** ganchos verificados `qang.integrations.jax.transition_matrix` (:156), `transition_probability` (:176), `qg_from_p0` (:54), `filtered_qg_z` (:79), `block_weight_variance` (`qang/qstring.py:234`), `luttinger_k_from_variance` (:243), `information_curvature` (`qang/integrations/jax.py:127`), `dissipative_deficit` (:132), `amplitude_damping` (`qang/channels.py:43`), `phase_damping` (:47), `thermal_relaxation` (:55), `solid_angle` (`qang/geometric.py:71`), `berry_phase_from_solid_angle` (:83), `geometric_phase_qg` (:105). Estado: identidad de reexpresión verificada `exact` en `book/es/qjax112.qmd` (`tools/verify_domain_fluidos.py`, `total_max_gap=1.110e−16`, `seed=175002`); sin dataset/benchmark ni hardware; física `sin_verificar`; no `measured_gain`, no listado como cobertura medida.
- **CIENCIAS DE LA TIERRA (E1-E3):** E1 `qang.clock_comparison.redshift_phase` (:53), `ellipse_estimate` (:73), `moment_estimate` (:97), `simulate_pairs` (:109); E2 `qang.proportions.theta_from_proportion` (:61), `proportion_interval` (:109), `cohens_h` (:127), `compare_proportions` (:132); E3 sin API de dominio verificada (análogos F2/F4). Descarte: "Tierra" en `book/es/qjax13.qmd:1,13,17` es MSW de neutrinos, no geociencias.
- **NATURALEZA (N1-N4, biológico/ecológico):** N1 `WeightQNNClassifier` (`qang/integrations/sklearn.py:43`), `MultiClassQNNClassifier` (:78), `WeightQNNTorch` (`qang/integrations/torch.py:41`), datos `examples/qnn_classifier_qg.py:12-19`; N2 `renyi2_subsystem` (`qang/qscramble.py:87`), `qg_S_mean` (:93), `von_neumann_entropy_bits` (`qang/complementarity.py:63`), `entropic_sum` (:70); N3 `transition_matrix` (:156), `transition_probability` (:176), `chebyshev_trajectory` (:182); N4 `dissipative_deficit` (:132), `phase_damping` (`qang/channels.py:47`), `geometric_phase_qg` (`qang/geometric.py:105`). Descarte: "nature/natural gradient" o citas a *Nature* no cuentan como dominio natural.
- **P1 (puente QRNG→PQC, periférico):** `toeplitz_extract` (`qang/qrng.py:65`), `bell_chsh` (:76), `proportion_interval` (`qang/proportions.py:109`), `shots_to_resolve_bias` (`qang/qdemarc.py:57`). Condicionado por `pqc_out_of_scope = against` (`book/INDICE_MAESTRO_ES.md:198,200-206`, `book/es/apendice_h.qmd` fila `pqc_out_of_scope`); no reabre PQC como dominio.

## Resumen de pendientes antes de escribir

**Por demostrar o sacar (🔬):** Householder, Grover como reflexión y la fórmula de transición (3.1–3.4); cifra del 33,9 % (4.5); Modelo Solar
Estándar (10.5); fenomenología 3+1 (11.5); enrutamiento metropolitano (13.5); P-CTC no lineales (14.6); Quantum
Inspire (28.4, fuera del repo); Var_θ(F_eco) (28.5, sin definir); recuento total a mano (28.2).

**Propuestas nuevas (🆕):** relojes y metrología (Cap. 8); repetidores y teleportación de compuertas (13.6–13.7);
D-CTC (14.7) y costo de la posselección (14.8); agujeros negros más grandes, curva de Page y agujeros de gusano
atravesables (15.6–15.8); baterías (Cap. 19).

**Libro en inglés:** `book/INDICE_MAESTRO_EN.md`, con la misma numeración punto por punto.
