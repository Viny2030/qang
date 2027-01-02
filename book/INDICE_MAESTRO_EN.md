# Quantum Computing, Information and Physics in qang Space (qg)

**A comprehensive treatise — consolidated master index (English edition).**
Merges the two October 2026 indices (*Treatise… Consolidated Master Index* and *Master Index… Experimental*)
without dropping any proposal, and adds what the repository already contains that neither index covered.
Basis: qang 0.12.0, `RESEARCH_NOTES.md` §1–§164 and Appendix A. Spanish edition: `book/INDICE_MAESTRO_ES.md`
(same numbering, item by item).

## How to read the marks

| mark | meaning |
|---|---|
| **§N** | backed: a section of `RESEARCH_NOTES.md` with code, tests and, where relevant, pre-registered predictions |
| ⚠️ | in the repository, but the original index stated it differently: the wording here is already corrected |
| 🔬 | proposal from the original index with no backing in the repository yet: prove it (or drop it) before writing the chapter |
| 🆕 | new proposal to develop within the book |
| 🧪 | candidate for a measurement on real hardware (IQM Resonance) |

General rule of the book: anything said to happen "on a device" refers to **simulated noise models** of IBM or IonQ
devices until a real run exists (Part X).

---

## PART I. Foundations: the angular–probabilistic metric (the qang unit)

### Chapter 1. The qang unit: definition, milli-qang and the probability equation ✅ written
1.1 Definition of the qang: Born's rule p₀ = cos²(θ/2), polar bias qg_Z = ⟨σ_z⟩ = 2p₀ − 1 = cos θ, qang angle and qg_S; the qang as an engineering unit (decibel analogy) — §7; figure: the qang circle with an m-qg scale; **analogy closed and tested in ch. 109**
1.2 Theory of the milli-qang: definition and scale (−1000 to +1000 m-qg); linear in probability (1 m-qg = Δp₀ = 0.0005), not linear in angle (1 mrad on the equator, 2.56° next to the pole); resolution from shots σ_m = 1000 sin θ/√N and N = (1000 sin θ/δ)²; gate error budget in m-qg; polar gradient ∇_qg = dm/dθ and curvature κ_qg = |d²m/dθ²| — §160, §167; figures: milli-qang ruler, resolution from shots, pulse budget
1.3 The probability equation of the qang and the milli-qang: θ, qg_Z, qg_S and m as exact functions of p₀; anchor table; generalization to several outcomes through Wootters' statistical distance (Bhattacharyya angle) — §167; figure: the readings of one probability
1.3b 🆕 The angular qga scale of the geometric Foundation (1000 qga per turn, distinct from m-qg, which is a reading): Born rule in qga, azimuthal coordinate qg_φ, Fubini–Study metric and Fisher information in qga, Berry curvature; three errors of the source document corrected; unverified proposal on relativistic energy and antimatter with its table of names — `tools/verify_cap01.py`
1.4 Why measure in qg: the geometry–probability gap (gradient singularity and state-dependent variance) — §1, §5
1.5 Inversion θ = arccos(qg_Z) and the branch sign — §65
1.6 The outcome entropy qg_S, its invertibility by halves and its error bars — §2, §7, §51
1.7 The qang angle as the arcsine transformation of a proportion (Bartlett, Anscombe, Freeman–Tukey) — §125
1.8 Mixed states and multi-qubit registers — §3, §4, §45
1.9 In code: `qang.probability` as the analysis tool (`analyze`) — §167
1.10 Scope and limits of the base: not new physics but a working scale; first hardware test (§168, IQM Garnet): 1.64 m-qg per X gate, angle errors of 16–55 m-qg, M2 failed; hardware figure; open unverified proposals (regularized energy, radiation function, barren plateaus) — §168

### Chapter 2. Native gates, closed algebra and the universal operator
2.1 The elementary gate RQangGate(qg_Z) and its native decomposition into Ry(θ) — §6
2.2 The universal operator U3_qang(qg_Z, φ, λ): a closed algebraic matrix with decoupled phases — **closed and tested in ch. 110**
2.3 Verification of U3_qang against standard libraries to machine precision (I, H, X, Z) — **closed and tested in ch. 110**
2.4 Generalization to qudits (d ≥ 3) through the Cartan subalgebra of su(d) and the Gell-Mann matrices — **closed and tested as an identity in ch. 111** (no advantage; no hardware)
2.5 The minimal pulse-area principle (`qang.pulse_area`) and the damping cos θ·e^(−θ²σ²/2) — §160
2.6 The signed qg gate and the noise-free screen for how much T1 the filter lets through — §68
2.7 One qubit order for every SDK (Qiskit, Cirq, PennyLane, Braket, pytket) — §130
2.8 On the base of Chapter 1: preparing from p₀ or m-qg; the gate as a probability equation (one m-qg number fixes its action, capacity 1 − qg_S); pulse area in m-qg — §160, §167; figure: m-qg error of R_x, requested angle against the minimal-area representative
2.9 🆕 Gate angles on the qga scale of Chapter 1 (X = 500 qga, H at 250 qga, R_X(324°) = R_X(900 qga), R_ZZ period = 500 qga); the random shift as ½θ²σ²κ_qg; unverified proposals against plateaus — `tools/verify_cap02.py`

### Chapter 3. Reflections, Householder and Grover dynamics
3.1 🔬 Unistochastic and stochastic closed-rotation matrices without transcendental functions
3.2 🔬 The Householder reflector in qang space: H(qg_Z) = −qg_Z·σ_z − √(1−qg_Z²)·σ_x
3.3 🔬 The Grover diffuser as a pure qg reflection: D(qg_Z) = −H(qg_Z)
3.4 🔬 Transition probability between two qg states: P(q1→q2) = [1 + q1q2 + √((1−q1²)(1−q2²))]/2
3.5 The Grover trajectory as a Chebyshev polynomial: qg_Z(θ_k) = cos((2k+1)θ_0) — §37
3.6 Analytic limits, coarse angles and overshoot when M/N is not negligible; Grover with noise: the qg reading loses to the histogram — §37, §63
3.7 Grover amplitude estimation on IonQ's noisy simulator — §39
3.8 On the base of Chapter 1: the transition probability has qang angle γ (the angle between the states) and reading 1000·r₁·r₂ m-qg; the Grover trajectory and depth resolution in m-qg — §37, §166, §167; figure: Grover trajectory in m-qg (a = 0.1 and 0.3)
3.9 🆕 Reflections and Grover on the qga scale: composition additive in qga (not in m-qg), constant Fubini–Study arc per iteration, Grover flag in qga (step 4t, k* = round(125/t_qga − ½)), information m²·4π²·10⁻⁶ qga⁻²; unverified energy and radiation proposals — `tools/verify_cap03.py`

### Chapter 4. Sampling statistics, Bayesian inference and the Haar distribution
4.1 Shot-noise propagation by the delta method: Var(θ̂) ≈ 1/N — §5, §125
4.2 The Haar distribution in qg space: Archimedes' hat-box theorem, qg_Z ~ U(−1, 1) — §15
4.3 The Beta-Binomial Bayesian estimator: exact intervals near the poles where the delta method collapses — §5, §125
4.4 Second-order unbiased estimators for qg² and the local radius r² (`qg2_unbiased`) — §97, §126
4.5 ⚠️ Adaptive shot budgeting — §143 (planning shots for a target qg precision). 🔬 The figure "33.9% of shots saved" is not in the repository: measure it or drop it
4.6 Few-shot single-qubit tomography; classical shadows against direct measurement — §35, §62
4.7 Functional-analysis foundation: Riesz–Fréchet, why qg_Z is the canonical linear readout and qg_S is not — Appendix A
4.8 On the base of Chapter 1: Haar is uniform in m-qg and in p₀ (½ sin θ in angle); intervals in m-qg (the delta method collapses or runs off the scale); planning shots in m-qg; the milli-qang as a linear functional (Riesz–Fréchet) — §15, §143, §167; figures: Haar in m-qg and in angle, interval widths with 50 shots
4.9 🆕 The azimuthal phase: Var(atan2) = [1 − ½ sin²θ sin²2φ]/(N sin²θ), with the working version's bound 1/(N sin²θ) (exact only on the axes); the qga angle is not linear in ρ; κ_qg as an explanation of the 1.4–1.6× (untested) and unverified open proposals — `tools/verify_cap04.py`

---

## PART II. Local geometry, quantum optics and geometric phases

### Chapter 5. The local Bloch radius as a measure of purity and entanglement ✅ written
5.0 The probability equation with a radius: p₀ = (1 + r cos θ)/2 and r² = (m_X² + m_Y² + m_Z²)/10⁶; at definite weight, 1 − r² = 4p₀(1 − p₀) — §167; figures: deficit in m-qg, direction separated from the radius, duality P² + V² = r²
5.1 r² = qg_X² + qg_Y² + qg_Z² = 2·Tr(ρ²) − 1 and the surface deficit D = 1 − r² — §97
5.2 Correspondence with the Coffman–Kundu–Wootters one-tangle and the Meyer–Wallach measure — §98
5.3 The radius under elementary gates (rotations, CNOT, CZ, iSWAP, Fredkin) — §97
5.4 Separating polar direction from radius: θ = atan2(√(qg_X²+qg_Y²), qg_Z) = arccos(qg_Z/r) under depolarizing noise — §102, §103
5.5 The collapse r = |qg_Z| in fixed-Hamming-weight states and reading entanglement in the Z basis — §98, §100, §104
5.6 Wave–particle duality as the Bloch radius, and entropic uncertainty with qg_S — §127
5.7 🆕 The azimuthal phase does not depend on the radius under depolarizing noise, dephasing and T1 (it does under channels that treat X and Y differently); the 30° example in qga; unverified proposals (purity penalty, damped radiation, noise-induced plateaus) — `tools/verify_cap05.py`

### Chapter 6. Optical polarization and Stokes parameters in qg units
6.0 Malus's law as a probability equation: the transmission of a polarizer is p_0=cos ²Δ, so the qang angle is 2Δ and each normalized Stokes parameter reads in m-qg (S_1/S_0=qg_Z) — §167
6.0b ✅ written: Malus as p₀ = cos²Δ (θ = 2Δ, m = 1000·r·a), Stokes as qg values, degree of polarization = radius, Mueller = gate rule, photon-counting polarimetry with the bias of P̂ — §83, §167; figures: angle doubling, Malus in m-qg, bias of the degree of polarization
6.1 The Poincaré–Bloch equivalence: qg_Z = S1/S0, qg_X = S2/S0, qg_Y = S3/S0 — §83
6.2 Degree of polarization as the norm of the qg vector, and the purity of mixed states — §83
6.3 Lossless Mueller matrices and the rule qg_P′ = qg{U†PU} — §83
6.4 Malus's law unified: I(θ) = (I0/2)(1 + qg_Z cos 2θ + qg_X sin 2θ) — §83
6.5 Single-photon polarimetry from counts, with credible intervals — §83
6.6 🆕 The angle under depolarization (naive 53.1° → 65.2°, separated 26.57° = 73.8 qga), complementarity P_Z² + V² = P² and the purity-corrected entropic bound; unverified polarimetric energy and radiation proposals — `tools/verify_cap06.py`

### Chapter 7. Geometric phases and Stokes' theorem on the sphere
7.0 The geometric phase in the probability equation: a loop at constant qg_Z picks up (qg_Z-1)/2=-p_1 turns, that is, (m-1000)/2000 turns in milli-qang — §167
7.0b ✅ written: the phase of a loop at constant height is p₀ turns (mod 1); the interferometer turns the phase into cos²(γ/2) and its qang angle is the phase, with 1/√N for any value; Pancharatnam's octant — §84, §167; figures: phase against m-qg with three computations, interferometric measurement
7.1 The Berry connection A = i⟨ψ|∇ψ⟩ and its curvature as a monopole field — §84
7.2 Stokes on the sphere: γ(C) = −Ω(C)/2 as a curvature flux — §84
7.3 Loops at constant qg_Z: phase φ = (qg_Z − 1)/2 turns (mod 1) — §84
7.4 Three independent computations (gauge-invariant overlap product, spherical fan, numerical flux) — §84
7.5 The Pancharatnam phase and the canonical octant H → D → R → H — §84
7.6 🆕 The geometric phase on the qga scale: a loop at constant height picks up 1000·p₀ qga = (1000 + m)/2 qga (750 qga at +500 m-qg; octant −125 qga) — `tools/verify_cap07.py`

### Chapter 8. Fisher information, clocks, gravity and metrology 🆕 (not in either index)
8.0 From the base: the qang angle is the Fisher-flat coordinate (information 1 per shot) and qg_Z the curved one (1/(1-qg_Z²)); Chapter 1's m-qg resolution is its Cramér–Rao bound — §167
8.0b Information geometry in qg: Fisher information, the Fubini–Study metric (g_ii=1/4 in the real R_Y+CZ ansatz) and the block of qg_Y correlators; ⚠️ natural gradient in qg coordinates equals Euclidean descent in θ: the 1.3× gain comes from the block metric (4.6× with the full one), not from the coordinate — §159
8.1 Two clocks and gravity: the differential phase read from the ellipse (gravitational redshift over 1 m) — §126
8.2 Ramsey sensing: where to operate — §36
8.3 GHZ metrology: when entanglement beats N independent qubits — §58
8.4 Thermal states: qg_Z = tanh(βh) — §25
8.5 🆕 The Fisher information in qga (4π²·10⁻⁶ qga⁻², the Q-Fisher; 159.15/√N qga) and the Schottky point as a reading and an angle (+833.6 m-qg, 33.53° = 93.2 qga) — `tools/verify_cap08.py`

---

## PART III. Neutrino physics, oscillations and quantum simulation (`qang.neutrino`)

### Chapter 9. Quantum kinematics of flavour oscillation in vacuum
9.0 The oscillation probability P(ν_α→ν_β) as a qang probability: its angle 2 arcsin √P, its reading m = 1000(1 − 2P) m-qg and its error bar on the scale of Chapter 1 — §167
9.1 ν_e ↔ ν_μ ↔ ν_τ oscillation as a unitary geometric rotation on the qg sphere — §151
9.2 Vacuum probability: qg_Z = cos²2θ + sin²2θ·cos Δ (the spherical law of cosines) and P(ν_α → ν_β) — §151
9.3 At the oscillation maximum the mixing angle is a quarter of the qang angle: θ_mix = θ_qg/4; for θ > π/4 it returns π/2 − θ (octant degeneracy) — §151
9.4 Error bars independent of θ: σ = 1/(4√(N+½)) — §151
9.5 Three flavours in the weight-1 sector (|100⟩, |010⟩, |001⟩) on 3 qubits; PMNS as three RBS gates and two phases — §151
9.6 ⚠️ Noise suppression with the qg filter: the error falls ~3× (3.0–3.8×) **on simulated noise models** — §151; on real hardware (IQM Garnet) 1.6× and the oscillation maximum returns to 2.6 GeV — §165; figures: precession cone, three-flavour spectrum, Garnet run
9.7 The CP asymmetry in vacuum, and why it survives even without the filter — §151
9.8 🆕 The mixing angle in qga: θ_mix = ϑ_qga/4, σ = 1.26 qga with 1000 shots, θ ≤ 125 qga

### Chapter 10. Matter effects, solar neutrinos and collective oscillations
10.0 Flavour probabilities in matter, in the Sun and in collective oscillations read in m-qg: matter effects as shifts measured on the same scale as shot noise — §167
10.1 The MSW effect in the Earth as a weight-preserving Trotter circuit; matter mimics CP violation — §152
10.2 Solar neutrinos: the adiabatic MSW conversion and why the whole Sun is one rotation (`solar_circuit`) — §156
10.3 Collective oscillations: the conserved number is the mass number, not the flavour number (`reweight_sectors`) — §154
10.4 Mass ordering (normal against inverted) read through matter (NUFIT_IO) — §163
10.5 🔬 Varying densities and comparison with the Standard Solar Model (a realistic density profile; §156 uses a simplified one today)

### Chapter 11. Majorana phases, neutrinoless double beta decay and sterile neutrinos
11.0 Majorana phases and the sterile neutrino seen from the probability equation: what changes no probability changes no qang reading — §167
11.1 ⚠️ Majorana phases are invisible to oscillations: they are diagonal phases that the transpiler deletes (`majorana_invisible`); not a deliberate "analytic elimination" — §163
11.2 Majorana phases in the effective mass m_ββ of neutrinoless double beta decay — §163
11.3 The sterile neutrino ν_s as a fourth qubit in the weight-1 sector (`sterile_circuit`) — §163
11.4 ⚠️ A 5.5× filter gain with 4 flavours (3+1) **on simulated noise models** — §163 🧪
11.5 🔬 Phenomenological limits and comparison of 3+1 models with short-baseline experimental data
11.6 The four quantum numbers in qg terms — §155

---

## PART IV. Quantum teleportation in optical networks and entanglement distribution (`qang.qpon`)

### Chapter 12. Optical teleportation and the limit of the Bell pair
12.1 Foundations of Bennett et al. (1993) and the role of Bell states — §157
12.2 Asymmetric lossy fibre channels: why the Bell pair stops being the optimal resource — §157
12.3 ⚠️ The polar design rule of a quantum passive optical network (QPON): **tan α* = √η / κ** (the original index said √(η/κ)) — §157
12.4 Optimal fidelity F* = (2 + η/κ)/3; with assistance F* = 1 at tan α* = √N > 1: a "more than maximally entangled" resource — §157
12.5 The optimal resource state read in its polar polarization: qg_Z* = cos 2α* = (κ² − η)/(κ² + η) — §157
12.6 Bell pairs in a quantum network, read in qg — §57
12.7 🆕 The Bell pair in qga: α = 125 qga, its qubit on the equator (250 qga) — `tools/verify_qga_lecturas.py`

### Chapter 13. Dual rail, sector filtering and long-distance fidelity
13.1 Teleportation fidelity as a linear readout of three qg correlators: F = (3 + qg_XX − qg_YY + qg_ZZ)/6 — §158
13.2 Loss heralding by the network users as a sector-filter projector — §158
13.3 Dual-rail encoding: detecting and discarding every photon loss — §158
13.4 ⚠️ At 20 km, dual rail with the filter beats the noiseless single-rail optimum on Torino and Fez (2 of 3 simulated models; a post hoc finding, not pre-registered) — §158
13.5 🔬 Passive quantum routing and switching in metropolitan multi-carrier topologies
13.6 🆕 Quantum repeaters and chained entanglement swapping, read with qg_ZZ and the dual-rail filter: in the book, exact algebra (the correlators of Bell-diagonal pairs multiply; F = (1 + w^n)/2); the dual-rail chain on devices is still open
13.7 🆕 Gate teleportation and its readout in qg correlators

---

## PART V. Relativity, time loops and black-hole evaporation (`qang.postselection`)

> These are **information-theoretic models**, not statements about spacetime (§164). Both are teleportation
> with postselection on a Bell outcome, that is, a filter on the Bell sector.

### Chapter 14. Postselected closed timelike curves (P-CTC) and the resolution of paradoxes
14.1 Relativistic quantum modelling: Deutsch's D-CTC formalism against the P-CTC of Bennett–Svetlichny / Lloyd et al. (2011) — §164 (P-CTC); 🆕 D-CTC to be developed
14.2 Teleportation into the past as a Bell projection with strict postselection — §164
14.3 The success probability as a pure trigonometric law: P_success = cos²(φ/2), whose qang angle arccos(2P − 1) = φ — §164
14.4 The grandfather paradox: P(paradox) = 0 at φ = π; suppressed to the noise floor on Brisbane and Fez — §164
14.5 A rotation controlled by a system: Tr_C(U) = diag(1, cos(φ/2)) and qg_Z(S) = (1 − c²)/(1 + c²) — §164
14.6 Non-linear effects of P-CTCs and limits on discriminating non-orthogonal states — 🔬 (pending: circuit and prediction)
14.7 🆕 Deutsch's D-CTC as a fixed point: a numerical comparison with P-CTC on the same circuit, and what qg sees in each: in the book, exact algebra (P-CTC moves m_Z of S, D-CTC does not and lowers m_X; the local radius separates Deutsch's fixed points); the device run is still open
14.8 🆕 The cost of postselection as a rate (cos²(φ/2)): how many shots "time travel" costs on a device: in the book, 1/P shots per useful shot (2 at π/2, 4 at 2π/3, 400 at 0.1 rad from the paradox; never above 2 when controlled) 🧪
14.9 🆕 The success law in qga, cos²(πφ_qga/1000), with the paradox at 500 qga; the polar errors of 34–138 m-qg are 41.6–84.6 qga — `tools/verify_qga_lecturas.py`

### Chapter 15. Black-hole thermodynamics, quantum chaos and the Yoshida–Kitaev decoder
15.1 Hawking's information-loss paradox and black-hole complementarity — §164 (context)
15.2 Quantum chaos and information scrambling: a 3-qubit micro black hole with a Clifford that spreads every Pauli — §164
15.3 The Hayden–Preskill protocol with the Yoshida–Kitaev decoder: recovering the message thrown into the horizon from the Hawking radiation — §164
15.4 Formulation in qg units and postselection assisted by the symmetry filter: success 1/4 (m = −500), fidelity 1 without noise; decoding is crossing the equator (F > 1/2 ↔ m_F > 0); the exact law P·F = 1/4 as a hyperbola (1000 + m_P)(1000 + m_F) = 10⁶, and 4PF as a diagnostic (full noise also gives success 1/4) — §164; in the book, checked on Cliffords and Haar
15.5 ⚠️ Recovered fidelity 0.55–0.74 (> 1/2) **on IBM noise models** (Brisbane, Torino, Fez); without scrambling, 0.25. The original index cited IonQ: there is no IonQ run of this experiment — §164 🧪
15.6 🆕 Larger black holes: 5–7-qubit scramblers, the gate cost and how far the filter reaches: in the book, exact (Haar with one radiated qubit gives F ≈ 4/7; with 2 and 3, 0.84 and 0.95) and on the FakeFez model (Clifford: 35, 126 and 252 gates; F 0.80–0.89 but the success falls to 0.105 and 4PF to 0.37); the §164 scrambler as a Clifford drops from 90 to 35 gates; no device run
15.7 🆕 A toy Page curve: entropy of the radiation against evaporation time, read with qg_S: in the book, ⚠️ qg_S does not see the curve (the Z reading keeps rising); the Rényi-2 entropy from the sum of qg_P² does, at the cost of 4^k − 1 correlators
15.8 🆕 Traversable wormholes as teleportation (an ER = EPR-type protocol) with the fidelity read in qg correlators: in the book, F = (1 + qg_XX − qg_YY + qg_ZZ)/4 exact, (1, −1, 1) with the scrambler and (0, 0, 0) without; a Jafferis-2022-type experiment stays 🔬

---

## PART VI. Quantum cybersecurity, random-number generation and post-quantum frontiers

### Chapter 16. Demarcation: quantum cryptography against post-quantum cryptography (PQC)
16.0 ✅ written on the chapter 1 base: BB84's QBER sits in the middle of the scale (Shor–Preskill threshold at 780 m-qg), ML-KEM's decryption failure against the pole (≤ 2^−138.8, 3·10⁻³⁹ m-qg away: proved, not measured); toy scheme counted and exact — figures: BB84/PQC frontier, Grover, Shor per qubit
16.1 The nature of PQC: ML-KEM (FIPS 203), ML-DSA (FIPS 204), SLH-DSA (FIPS 205) and HQC (codes, 2025) — §13, §14 (context)
16.2 Why qg does not apply to PQC: no Hermitian operators, qubits or Bloch sphere; the only probability, δ, is counted and cannot be — §13, §14
16.3 The quantum attack vector: Grover advances the qang angle by 4·arcsin 2^(−n/2) per iteration (checked to 10⁻¹⁰ rad, n = 4–10); in the QPE of an eigenstate the target register stays at qg_Z = −1 and each counting qubit carries one bit in m_X; in Shor single-qubit readings see the order only for a power of 2 (N = 15 yes, N = 21 with r = 6 no) — §13; in the book, exact state
16.4 Conclusion: qang is a physical- and quantum-layer tool, not classical algebraic cryptography — §14
16.5 ⚠️ There is no `qang.crypto` module: the cryptography lives in `examples/` (bb84_*, qrng_qg_certified, ionq_sim_*) and in `manuscript/crypto*`
16.6 🆕 The Shor–Preskill threshold as an angle: 0.676 rad (38.7°) = 107.6 qga — `tools/verify_qga_lecturas.py`

### Chapter 17. Quantum key distribution (QKD) and BB84 in qg space
17.0 ✅ written on the chapter 1 base: the four BB84 readings give the centre and semi-axis of the image of the sphere in each basis; T1 shifts the centre and shrinks by the same amount, the eavesdropper shrinks without moving it, a Pauli channel shrinks axes — figures: ellipse and monitor, finite key, three families and IonQ
17.1 QBER in qg observables: exactly Q = (1 − r/1000)/2 with r the semi-axis in m-qg; (1 − |qg|)/2 is the symmetric case — §40
17.2 The asymmetry witness A_Z = qg(0) + qg(1) = 2c_Z: instrumental T1 relaxation or an eavesdropper (Eve) — §40
17.3 Fewer false alarms under hardware degradation while keeping intrusion detection — §40, §43, §44. Real figures (N = 2000): the QBER monitor fires in 48% and 96% of windows with T1 drift to 0.04 and 0.06, the qg monitor in 0.9% and 0.6%; the T1-mimicking attack gets past the qg monitor (0.6%) by construction
17.4 Finite blocks (the Tomamichel–Lim–Gisin–Renner bound): early drift detection without shortening the key — §43
17.5 Combined attacks (T1 drift with active interception), partial cloning, one-basis attacks and T2 drift — §49
17.6 BB84 on IonQ's noisy simulator — §44

### Chapter 18. Certified quantum random numbers (QRNG) and channel auditing
18.0 ✅ written on the chapter 1 base: the output is m_Z, privacy is the transverse radius m_⊥, and what Eve knows is one more reading, m_E = √(1000² − m_⊥²) — figures: private randomness and estimators, pole and calibration, IonQ with a leak
18.1 Why output-bias analysis fails: 50/50 hides the loss of private randomness to decoherence (100% of runs unsafe under dephasing or thermal mixing) — §41
18.2 A closed min-entropy bound from transverse coherence: H_min = −log₂[(1 + √(1 − qg_X² − qg_Y²))/2] — §41
18.3 Safety in 100% of runs with the ± pair estimator (one rotation: 7% unsafe at V = 0.2) against 0% for the bias estimator — §41
18.4 Asymmetric readout calibration (the §31 protocol): thermal population against detector error; calibrating with the standard suite makes the certifier unsafe (100% of runs with p ≥ 0.03) — §31, §41
18.5 QRNG on IonQ's noisy simulator (aria-1/forte-1) with a designed MS leak: qg safe in 24 of 24 cells, 81–90% of the truth — §42

### Chapter 19. Quantum batteries and networks 🆕 (not in either index)
19.0 ✅ written on the chapter 1 base: energy (1000 − m_Z)/2000, ergotropy (m_r − m_Z)/2000 and charge locked by mixing (1000 − m_r)/2000; for a pure state the ergotropy is ω p₁ — figures: split and storage, certification and register, stored Bell pair
19.1 Qubit batteries in qg: storage (inversion dies at the equator crossing, t = T1 ln 2; closed crossover ln(4/3), ln(3/2)), certification (the plug-in estimate sees charge in a passive battery in 99–100% of runs) and locked charge (Dicke D(4,2): local radius zero, sum of local ergotropies 0) — §56
19.2 Networks: a Bell pair stored in two memories; BBM92 cutoff 0.05–0.18 T1, one DEJMPS round almost doubles it and pays only after 0.03–0.09 T1 — §57 (part C; parts A and B are in 12.6)
19.3 🆕 Ergotropy in qga: W = ω sin²(πθ_qga/1000) — `tools/verify_qga_lecturas.py`

---

## PART VII. Quantum machine learning (QML) and the symmetry filter

### Chapter 20. Weight-conserving quantum neural networks (WeightQNN)
20.0 ✅ written on the chapter 1 base: in the weight-1 sector each qubit reads m_Z = 1000(1 − 2u_q²); under equal T1 the qg filter gives the exact noiseless readout (≤ 10⁻¹² m-qg) at a cost K = (1 − γ)^{kd} known beforehand; without it the readings drift to the north pole. Checked with code: exactness, the K law, readout ranks (qg_Z 5 of 10 at weight 2, qg_ZZ 10), the quadratic twin (9·10⁻¹⁶) and the filtered gradient in PennyLane; accuracies quoted from the notes (no scikit-learn in the environment). Found a PennyLane 0.45.1 NaN (default.mixed + backprop + SingleExcitation) — figures: filter and cost, §111 scaling and gradient
20.1 RBS (Reconfigurable Beam Splitter) gates as weight-conserving Givens rotations — §76
20.2 Architectures in weight 1 (model E) and weight 2 (model W) on 5, 6 and 8 qubits — §75, §79, §90, §111, §114
20.3 Data encoding: unary normalization, pair products, ring and dual encoding — §16, §87, §101
20.4 Readouts: direct qubit, linear head and ⟨Z_iZ_j⟩ correlators; a two-channel readout — §81, §95
20.5 Classical simulability and the limits of quantum advantage — §75, §80
20.6 The multiclass QNN: each qubit a class; 3, 5 and 8 classes on 8 qubits — §110, §114
20.7 QNN inside qiskit-machine-learning; a differentiable filter in PennyLane — §131, §140
20.8 Weighted-QSP activations in a one-layer KAN; quantum signal processing in qg — §134, §135, §136

### Chapter 21. The qg symmetry filter and exactness under T1 relaxation
21.0 ✅ written on the chapter 1 base: the jump takes the readings to the north pole and the no-jump evolution is a scalar (1 − γ)^{k/2} on the sector. Checked with code: the theorem in the weight 1 to 5 sectors of 6 qubits (≤ 10⁻¹² m-qg), F5 (only the ratios of the rates count), F6 (T1 + dephasing → dephasing alone), the §94 MSE rule against simulated shots (1.00–1.05) and ZNE of the filtered readings (45% linear, 20% Richardson); classification quoted from the notes — figures: theorem and rule, S* and ZNE
21.1 Kraus operators of amplitude damping and the no-jump decay (1 − γ)^(k/2) — §77
21.2 Theorem: postselecting the weight-k sector exactly restores the noiseless state under homogeneous T1 — §77
21.3 Fraction of shots kept: K = (1 − γ)^(k·d); how it scales with qubits, weight, depth and shots — §94
21.4 Identical gradient: training on filtered noise equals noiseless training; training from shots — §77, §109, §112
21.5 Property F5: invariance under homogeneous drift; dependence only on the ratios (1 − γ_q)/(1 − γ_r); unequal T1 corrected — §78, §82, §117
21.6 Analytic ceiling and decision rule: MSE ≈ (1 − z²)/(K·S) against the raw readout; low kept fractions — §96
21.7 Dephasing: the filter plus ZNE, at 5 and 8 qubits; dephasing inside the gates — §118, §122, §132, §133
21.8 Gate and readout errors in qang's simulator — §124, §129

### Chapter 22. Echo calibration and the noise bias (pull effect)
22.0 ✅ written on the chapter 1 base: a T1 jump takes every qubit to the north pole (discarded); an in-sector error moves the excitation (measured with echoes and inverted with M^(1/2)). Checked with code: the echo with a controlled swap error (M^(1/2) removes 53–62%, the full M over-corrects), F7 exact (7·10⁻¹⁵) with 0–60% of decisions pulled and Spearman 0.60 with the pull index, and the pull-free readout (no decision flips); simulated-device results quoted from the notes — figures: echo and pull
22.1 In-sector leakage: errors that keep the weight but permute the excitation — §105
22.2 Echo transfer matrices M (5×5, 10×10, 28×28) and unmixing with M^(−1/2) — §105, §107, §115
22.3 Fewer classification errors on simulated IBM and IonQ backends — §106, §113. Figure checked: the echo cuts the decision-value error left by the filter by 43–56% (§106)
22.4 The noise bias (pull effect) in multiclass classifiers: the term K·L + (1 − K)·v_c — §121
22.5 Pull-free readouts: robust even without the filter — §123
22.6 Calibrating with the device itself; the whole pipeline on noise models — §119, §120

### Chapter 23. Information geometry, the natural gradient (QNG) and kernels
23.0 ✅ written on the chapter 1 base: optimize in the qang angle, read out in qg (dE/dqg = −(1/sin θ)·dE/dθ). Checked with code: descent from the pole (raw qg jumps pole to pole; clipping and Tikhonov converge more slowly), Fisher 1 in θ and 1/(1 − qg_Z²) in qg (Monte Carlo 0.98–1.05), two evaluations per parameter at least, metric diagonal 1/4 and exact qg_YY blocks (1.7·10⁻¹⁶), the 20 §159 QNG seeds reproduced (103 / never / 79.5 / 22.5 steps), pole damping (2.3–13× from rate 2), arccos(2K − 1) = 2φ and the gradient variance (qg local 470× the global at n = 10, L = 2); kernels on simulated devices quoted from §161 — figures: Fisher, QNG and plateaus
23.1 The singularity dE/dqg = −(1/sin θ)·dE/dθ and its regularizations (Tikhonov, clipping) — §1
23.2 Quantum Fisher information in qg: F_Q = 1/(1 − qg_Z²); the qang angle is the Fisher-flat coordinate — §159
23.3 ⚠️ QNG in qg coordinates equals Euclidean descent in θ: the 1.3× gain comes from the qg_YY block metric (4.6× with the full metric), not from the coordinate — §159
23.4 Pole-damped descent: robustness to aggressive learning rates in VQE — §9
23.5 Filtered quantum kernels: Gram-matrix repair 2.4–6× — §161
23.6 Barren plateaus in qg space; global cost against the local qg cost — §12, §23
23.7 🆕 Three plateaus and what qang does with each (2026-11-02): expressivity → weight sector (noiseless variance ∝ n^−2.8 at weight 1, simulable; ∝ 1/C(n, n/2) at half filling; exploratory, tools/make_cap23_figures.py --sector, figure cap23_sector); global cost → qg local cost; T1 noise → filter (exact gradient, shots from 1/K² to 1/K; §112 T5 failed with K ≤ 0.14); the unit changes none — §12, §23, §112
23.7 🆕 The qga scale is a flat Fisher coordinate (4π²·10⁻⁶ qga⁻²); measuring in qga does not change the plateau (§12) — `tools/verify_qga_lecturas.py`

---

## PART VIII. Many-body dynamics, open channels, matter and chemistry

### Chapter 24. Hamiltonian simulation, quantum walks and VarQTE
24.0 ✅ written on the chapter 1 base: conserving N turns each shot's weight into a witness and the filter reaches every Z observable. Checked with code: the noiseless Trotter error and the walk's σ² (exact quantum 1.96, Trotter 1.94, classical 0.86), channels as r′ = M r + c (2.8·10⁻¹⁶), the fidelity of the stored VarQTE angles (0.934 at t = 2), the share of the error the filter removes on XXZ (T1: 48.5% with CNOTs, 99.5% with N-conserving gates), the noiseless Gauss and spin witnesses, the qg coherence bound in Ising (92–100%) and the RBM bounds; simulated-device results read from the stored JSON (§147, §162) or quoted (§22, §29, §60, §61, §66, §148) — figures: walk and filters
24.1 Trotterized XY chains in the weight-1 sector — §147
24.2 Continuous-time quantum walks: ballistic spreading recovered (exponent 1.84 against 1.94) against noise-driven diffusion (0.87) — §147
24.3 XXZ chains with several excitations: the filter at weights k = 1, 2, 3 — §60, §61, §148
24.4 Quantum channels as affine maps of (qg_X, qg_Y, qg_Z) — §162
24.5 Variational time evolution (VarQTE) at fixed depth by McLachlan's principle — §162
24.6 Differential equations — §22
24.7 1D Hubbard dynamics with N and spin filters; Gauss-law witnesses in a lattice gauge theory — §29, §66
24.8 Transverse-field Ising: is the entropy gap a coherence witness? — §34
24.9 RBM states: the I–η plane swept by the qg marginals — §47

### Chapter 25. Quantum spectroscopy, PCA and molecular chemistry
25.0 ✅ written on the chapter 1 base: the register's mean readout counts the electrons (reference-free witness and filter). Checked with code: the PCA circuit leaves λ_k on qubit k (2.2·10⁻¹⁶), H2 commutes with N, N↑ and N↓ and its ansatz reaches FCI (5·10⁻¹¹ mHa), the inversion and swap tests (3–6·10⁻¹⁶) and the XY mixer 100% feasible; simulated-device results read from the stored JSON (§146, §149, §153) or quoted (§21, §28, §30, §38, §50, §52–§55, §69) — figures: PCA and checks
25.1 Quantum PCA of data in the unary weight-1 sector — §146
25.2 Adjacent RBS rotations to isolate eigenvalues on physical qubits — §146
25.3 The molecular symmetry witness and occupation number: N_e = Σ(1 − qg_Z,i)/2 — §21, §52
25.4 H2 and LiH: accuracy recovered under T1 and the limit of deep circuits; why the filter helps H2 and not LiH — §21, §50, §53, §54
25.5 Spin-resolved filters (N↑, N↓), total S² and Λ (the molecular m_l) as a third filter — §28, §55, §69, §153
25.6 Overlaps: the filtered unary inversion test against the ancilla cost of the swap test — §149
25.7 Constrained optimization: QAOA with "exactly K" — §30, §38

---

## PART IX. Error correction, continuous syndromes and characterization

### Chapter 26. Error correction and continuous syndromes
26.0 ✅ written on the chapter 1 base: each syndrome is the qg readout of a parity. Checked with code: the §27 and §32 logical infidelities and their boundaries (p = γ; p = γ/4, i.e. T2 = T1), the T2/T1 rule and the qg-witness policy (6.4% cost, 79% right), the Leung syndromes' closed forms, the d = 3 surface code (pseudo-threshold 0.0753; syndromes blind to T1; T1-aware decoder 2.1–2.5×), cut selection (§26, without qiskit-addon-cutting) and RB/ZNE; circuit-level, qutrit, erasure and device results quoted (§64, §70–§74, §88–§99) — figures: codes and cutting
26.1 Leung's 4-qubit code for T1-dominated channels and the T2 > T1 criterion — §27, §32
26.2 The syndrome as a continuous qg witness: tracking drift and switching codes — §33, §88, §92, §93, §99
26.3 A T1-aware decoder under circuit-level noise; the d = 3 surface code in qg — §59, §64
26.4 Qutrits and erasure qubits: the |2⟩ flag, the (1 − h) rule — §70, §70b, §71, §72, §73, §74
26.5 Circuit knitting: the shot multiplier γ = 1 + 2√(1 − qg²) for RZZ — §26
26.6 Randomized benchmarking and ZNE in qg units; qg_S as a benchmarking signal — §10, §11

### Chapter 27. Hardware characterization in qg
27.0 ✅ written on the chapter 1 base: the equilibrium readout is a thermometer and the instrument's readout is affine in qg. Checked with code: the heralded sweep against the standard calibration (unbiased e01; temperature to 1 mK; the standard one sees 0), T1 against unital-noise detection (mean readout 0.88–0.91 against XEB/HOP 0.70–0.76 with strong noise; chance with realistic noise) and the control grids (π/2 exact; 43 of 45 loads better with qg); IBM-model results quoted (§86, §145, §150) — figures: characterization and noise/control
27.1 T1, T2, effective temperature and readout in a single sweep — §31, §86
27.2 Which noise is it? Mean qg_Z against XEB/HOP — §18. Figure checked: 88% with 100 shots and 91% with 1000–10,000 (strong noise); with realistic noise every measure is at chance
27.3 Coherent conditional-phase errors and always-on ZZ crosstalk — §145, §150
27.4 Control quantization: the even qg grid lowers the error in 43 of 45 distributions (median 1.56×) — §17

---

## PART X. Experimental evidence, real hardware and the falsification audit

### Chapter 28. Methodology: the pre-registered falsification protocol
28.0 ✅ written: an audit of the repository in code (tools/make_cap28_figures.py). 34 runs store verdicts: 148 predictions, 94 passed and 54 failed (updated 2026-11-02 with §170); the 54 predictions pinned by commit (§71–§165) precede their results; of the 16 sha256 pre-registrations, 8 are checkable in git and 8 only have their own timestamp. Real hardware: IQM Garnet, neutrinos (4 of 4, 1.59×) and milli-qang (3 of 4, 1.64 m-qg per X) — figure: audit
28.1 The discipline of pre-registration: hypotheses and predictions committed (commit or sha256) before running — §46, §75–§164
28.2 Passes and failures: 94/54 over the 34 runs with stored verdicts; "123 / 53" is only the QML line (§75–§123, README). The full count of §1–§170 is left to be done by hand
28.3 Test beds: calibrated noise models of IBM (Brisbane, Sherbrooke, Torino, Fez, a fleet of 21) and IonQ (Aria-1, Forte-1) — §20, §137, §144
28.4 Runs on real hardware: IonQ Forte-1 (§128) refused before the job was accepted; IQM Garnet (§165, §168) gives the first two real data points. QuTech/Quantum Inspire does not appear in the repository and is not used
28.5 The Var_θ(F_echo) criterion is not defined in the repository: the chapter leaves it out as an unwritten proposal
28.6 🆕 🧪 First run on real hardware: IQM Resonance (Garnet/Emerald) — see Chapter 31

### Chapter 29. The confirmed empirical advantages (where qg brings a measurable benefit)
29.0 ✅ written: factors recomputed device by device from the stored runs (tools/make_cap29_figures.py): the filter cuts the error 1.6–11× in 74 simulated cases, never worse; 1.59× on IQM Garnet (real hardware); BB84 from the Chapter 17 cache — figures: factors and BB84
29.1 Exact restoration under T1: ideal accuracy recovered in paired runs — §80. Figures checked in §80: +2.5 points at weight 1 and +16.5 at weight 2, 60 runs
29.2 Lower error of polar observables on simulated noisy IBM and IonQ backends — §85, §144. Figures: 2.9–3.6× (§85) and 2.4–9.0× on the fleet (§144); the "2.7–3.6×" was not in the notes
29.3 In-sector leakage mitigated by echo: wrong decisions from 15 to 3 in 945 readings — §106–§108 (checked: 15 / 7 / 3)
29.4 Control quantization (see 27.4) — §17
29.5 T1 diagnosis without classical simulation (see 27.2) — §18
29.6 Mitigation without extra circuits: 3.4× for 3-flavour neutrinos and 5.6× with a sterile neutrino (simulated), 1.59× on IQM Garnet — §151, §163, §165
29.7 Operational cybersecurity: fewer BB84 false alarms under thermal drift — §40, §43

### Chapter 30. Structural limits, equivalences and negative results
30.0 ✅ written (tools/make_cap30_figures.py): a 6-qubit graph state identical in Z to |+⟩^6 (difference 0); qg_S non-monotonic under T1 in 24 of 24 quantum-volume circuits, mean qg_Z monotone in 21 of 24 (the notes: 23 of 24 with their model); the weight-1 network is a quadratic form (7.8·10⁻¹⁶); qang's pass rejects QFT, QPE, GHZ and QV; §157–§164: 26 of 45 predictions passed — figures: T1 and failures
30.1 Blindness to relative phases and multipartite entanglement in the Z basis: graph states — §8
30.2 The non-monotonicity of qg_S under pure amplitude damping, and the fix with the pair (qg_S, mean qg_Z) — §10, §14
30.3 The QNG equivalence: no intrinsic speed-up from a change of coordinate — §159
30.4 The filter fails in deep circuits: LiH with 60 entangling gates and Hubbard at L ≥ 4 — §29, §50
30.5 WeightQNN is not quantum supremacy against classical quadratic models — §75
30.6 Inapplicability to pure phase estimation (QPE, Shor, HHL) and to PQC — §13
30.7 The P-CTC paradox on Torino, the decoder fidelity and the other pre-registered failures of §157–§164 — §157–§164
30.8 The consolidated list of known limitations — §14
30.9 🆕 The angular qga scale gives phases a unit but does not make them visible in Z

### Chapter 31. 🆕 🧪 First experiment on real hardware: IQM Resonance
31.0 ✅ written (tools/make_cap31_figures.py): the §165 run rescored from its stored file (1.59×, maximum at 2.6 GeV against 0.8 raw); 12 against 18 two-qubit gates comes from the optimization level (3 against 1), not from IQM; credits 30 → 12.50 (probes 3.3 %, runs 55 %); the `qang.iqm` module was written on 2026-10-25, after the runs — figures: neutrinos on Garnet and credits
31.1 Why IQM: native PRX and CZ gates, a square lattice; how RBS and XX+YY gates compile
31.2 ✅ The `qang.iqm` module (analogous to `qang.ibm`; written 2026-10-25, after the runs, which used `examples/iqm_*.py` with `qang.interop`): readout errors from the profile or the poles, chain choice, the qg filter; rehearsal in `examples/iqm_readout_chain_qg.py`
31.3 A free rehearsal on IQM's simulated backends before spending credits
31.4 Budget: a minimal probe job (≈10%), the main experiment (≈60%), a reserve (≈30%); the token only in an environment variable
31.5 The pre-registered main experiment: 3-flavour neutrinos (§151) — 3 qubits, 12 CZ (18 at optimization level 1, on any native set)
31.6 Next candidates: single-qubit P-CTC (§164), the Yoshida–Kitaev decoder (§164), H2 (§20/§128)
31.7 Result, passes and failures, and comparison with the simulated models

### Chapter 32. Software architecture, the multi-SDK ecosystem and physical execution
32.0 ✅ written (tools/make_cap32_figures.py): Qiskit and PennyLane bit order checked; filtered observables exact (3.3·10⁻¹⁶, 2^(n−1) Z strings); §137, §138, §141, §142, §143 and §150 rescored from their stored files; static ZZ: the filter removes 32–60 % of what is added, 3.6–5.1× below raw (the notes: 4–5×) — figures: methods and ZZ
32.1 The unified `qang.interop` order (Qiskit, Cirq, PennyLane, Braket, pytket) — §130
32.2 Qiskit V2 primitives (SamplerV2, EstimatorV2) with filtered observables — §131
32.3 Sector-aware compilation on IBM Runtime and chain selection (`best_chain`); predicting the kept fraction from calibration — §137, §138, §141
32.4 ⚠️ Static ZZ: `ibm.add_static_zz` **simulates** the crosstalk to measure how much the filter sees; it does not mitigate it — §150
32.5 ZNE with the filter, and shot planning — §142, §143
32.6 Guidelines for superconducting (IBM, IQM) and trapped-ion (IonQ Cloud / AWS Braket) hardware — §128, §137, Ch. 31

## PART XI. Nanoquantum 🆕

### Chapter 33. Nanoquantum: transmission, partition noise and qubits at the nanoscale
⚠️ No module or research-notes section yet: each item starts from the probability equation of chapter 1 and needs its own development and verification.
33.0 ✅ written (tools/make_cap33_figures.py, ~7 s; calculation and Monte Carlo only, no experimental figure): cos(θ_T/2) = |t| to 10⁻¹⁶; G/G0 = N/2 + Σqg/2 and two channels recovered from conductance and noise; the angle stabilizes partition noise (√N·σ between 0.985 and 1.009); Coulomb thermometry: the artanh line is biased +2.9 %, the Fermi fit is not (qang loses); spin readout and NV budget in m-qg (444,000 photons for 10 m-qg at C = 0.3); ODMR at the Cramér–Rao bound — figures: QPC, noise and Coulomb
33.1 The tunnelling transmission probability T as a qang probability: θ_T = 2 arccos √T and its reading in m-qg
33.2 The Landauer formula G = (2e²/h) Σ T_n: each channel of a quantum point contact is a qang reading
33.3 Partition noise S = 2eI(1 − T) and the Fano factor F = 1 − T: the binomial variance T(1 − T), stabilized by the qang angle
33.4 Coulomb blockade and the single-electron transistor: the occupation of a level as p₀ and qg_Z = −tanh(x/2)
33.5 Quantum dots as charge and spin qubits: Rabi and charge-sensor read-out in qg; read-out fidelity in m-qg
33.6 NV centres in nanodiamond: the ODMR contrast as qg_Z and nanoscale magnetometry in m-qg
33.7 🆕 The angle's spread in qga: 159.15/√N qga for any p₀ — `tools/verify_qga_lecturas.py`

## PART XII. Cross-domain applications 🆕

### Chapter 34. Angular architecture: chemistry, condensed matter, relativistic optics, thermodynamics and geometry
⚠️ No module or research-notes section: it answers a proposal of thirteen tests; each is run in tools/make_cap34_figures.py (~25 s; exact computation and Monte Carlo, no experimental figure).
34.0 ✅ written: the proposal's "qg cycles" are translated into readings; UCC/H₂ (FCI to 5·10⁻¹⁴, HF at +975.1 m-qg), Aharonov–Bohm (constant 1/2π√N spread), Wigner (18.92°), Brewster, Bogoliubov (θ/2 = gd r), Jarzynski, GHZ QFI (parity reaches N²) and Fubini–Study (K = 4, d = θ/2) hold; Jordan–Wigner (−1000 m-qg in a Hadamard test), Hahn (F = 1 only static) and Goos–Hänchen (a displacement, 0.64 λ) are corrected; Ising with 2–4 spins (peak at g/J = 0.33–0.65) and the braid as a protected gate fail; the OTOC with 8 spins does not allow the MSS-bound test — figures: Ising, Aharonov–Bohm and OTOC
34.1 Quantum chemistry: Jordan–Wigner, UCC for H₂, Larmor and the Hahn echo
34.2 Condensed matter: transverse Ising, Kitaev chain, Aharonov–Bohm
34.3 Relativity and optics: Wigner rotation, Fresnel and Goos–Hänchen, Bogoliubov and Unruh
34.4 Thermodynamics and metrology: Jarzynski, Fisher information of GHZ
34.5 Geometry and chaos: Fubini–Study, OTOC
34.6 🆕 The qga scale is periodic (π = 500 qga) but is still an angle, not a reading; Ω_W = 52.6 qga; link to the Chapter 1 energy proposal — `tools/verify_qga_lecturas.py`

## PART XIII. Ecosystem: qang inside other libraries 🆕

### Chapter 35. qang as a module: changes to quantum and machine-learning libraries
35.0 ✅ written (qang 0.13.0, `qang.integrations`; tests/test_integrations.py; figures from tools/make_cap35_numbers.py in three environments: .venv-int, .venv-dyn for Qiskit Dynamics and WSL for CUDA-Q): mitiq (filter + ZNE: 55.9 → 1.1 m-qg under T1 and dephasing; post_select already existed), qiskit-experiments (HeraldedReadout: unbiased e01, p and T_eff, the standard one sees the qubit cold), QuTiP, Stim, scikit-learn (full API, same accuracy 0.833 vs 0.842), JAX (grad to 2·10⁻¹⁰; PennyLane 0.45 needs JAX < 0.9), PyTorch, Qiskit Dynamics (needs qiskit ≤ 1.3), Qibo, pytket (half-turns), Braket and CUDA-Q 0.16 (CPU; the GPU needs a newer NVIDIA driver); table of proposals for each project

### Chapter 36. Software Architecture and the Multi-SDK Ecosystem
36.0 ✅ written: import requirements per module, CI installation and the cost of a wrong qubit order; `tests/test_public_api.py`

### Chapter 37. Nanoquantum Systems: Tunnelling, Landauer, Partition Noise and NV Centres
37.0 ✅ written: the qang equation applied to transmission, conductance, partition noise, occupation, spins and ODMR

### Chapter 38. Cross-Cutting Applications Read with qang
38.0 ✅ written: fermions and Jordan–Wigner, Hahn echo, Ising, Aharonov–Bohm, Wigner, Fresnel and the Unruh vacuum

### Chapter 39. `qang.integrations`: Twelve Libraries, One Reading Contract
39.0 ✅ written: code audit of the integrations and their common contract

### Chapter 40. Matter and Antimatter Read with qang
40.0 ✅ written: charge conjugation, Zitterbewegung, pair creation and the invisible pair

### Chapter 41. Time Travel Read with qang
41.0 ✅ written: information balance of postselection, the grandfather paradox and fixed points by angle

### Chapter 42. String Theory Read with qang
42.0 ✅ written: exact counting, the level as a $Z$ reading, T-duality and the radius of a lattice analogue

## PART XIV. Autonomous systems: quantum robotics and agentic AI 🆕

### Chapter 43. Quantum Robotics and Autonomous Control Read with qang: One Qubit per Joint, the Shot Budget, Real Time and Grover for Trajectory Selection
43.0 ✅ written: budget $N=\lceil z^2\,\mathrm{tr}(JJ^{\mathsf T})/\varepsilon^2\rceil$, exact correlation of readings, real-time limit and Grover query saving; `tools/verify_cap43.py`, `tests/test_qrobot.py`

### Chapter 44. Quantum Agentic AI Read with qang: Born Policies, the Angle as Natural Gradient, the Decision Reading and Shot Allocation Across Tools
44.0 ✅ written: $I(\theta)=1$, flow $\phi_t=\phi_0+\eta\Delta t$, pole and exploration floor, decision $qg_Z$ and allocation $n_i\propto\sin\theta_i$; `tools/verify_cap44.py`, `tests/test_qagent.py`; no `measured gain`

### Chapter 45. Noise Benchmark Across Five Stacks: the qga Phase Survives qecho and Sector Filtering
45.0 ✅ written: $\sigma=0.621699$ qga, affine inversion $250.0$ qga and MSE $1615.2\to19.4$ m-qg² ($83.39\times$); `tools/verify_exp_f13.py`; no QPU

### Chapter 46. Metrological audit: compatibility and anatomy of the metrics
46.0 ✅ written: compatibility matrix and anatomy of metrics, B3 block addendum; `tools/verify_exp_a.py`

## PART XV. Measurement, noise and training protocols in qga 🆕

### Chapter 47. Auditable readings: counts, estimators and covariances
47.0 ✅ written: five-field preregistration, `canonical_counts`, `analyze`, `qg_estimate`, covariances and radius/direction in three bases; `tools/verify_cap47.py`

### Chapter 48. Amplitudes and azimuthal phase: what a $Z$ readout cannot estimate
48.0 ✅ written: polar, azimuth and cone phase separated; assigning an azimuth to a real sample remains `unverified` without $X$ and $Y$

### Chapter 49. Symmetry filter and shot budget: exposure, echo and unmixing
49.0 ✅ written: filter, reweight, sector exposure, echo matrix and stabilizer knapsack checked by brute force; `tools/verify_cap49.py`; no preregistration or hardware

### Chapter 50. Barren plateaus and training limits: Jacobian, Fisher and shot bounds
50.0 ✅ written: plateau diagnosis and shot bounds `exact`; hardware extrapolation `unverified`

### Chapter 51. Non-IID Bayes, nonlinear estimators, sector geometry and concentration
51.0 written: eight implemented submeasures; `book/en/qjax51.qmd`, `tools/verify_cap51.py`

### Chapter 52. Mitigation allocation, curvature pairing, heterogeneous leakage and metrological audit
52.0 written: eight implemented submeasures; `book/en/qjax52.qmd`, `tools/verify_cap52.py`

### Chapter 53. Collective neutrinos, beyond-PySCF chemistry, non-Markov metrology and relativistic demarcation
53.0 written: front outlines and three negative-front modules; `book/en/qjax53.qmd`

### Chapter 54. Robotic feedback, quantum bandits, sector mixers and changepoint detection
54.0 written: front outlines with no measured results; `book/en/qjax54.qmd`

### Chapter 55. Bioexcitons, radicals, atmosphere, two-stream, geophysics, gravitation, polarimetry, space links, scrambling and UHE neutrinos
55.0 written: front outlines with no measured results; `book/en/qjax55.qmd`
55.1 verified: T17–T26 re-expressed `without qang` vs. `with qang`, max gap `0.000e+00`, `qg_Z` mean `0.189883`/std `0.569624`/variance `3.244712e−01`, `exact`, no `measured_gain`, physical parameters `sin_verificar`; `tools/verify_cap55.py`, `tests/test_verify_cap55.py`

### Chapter 56. v0.18 ledger: 26 preregistered fronts, eight implemented submeasures
56.0 written: `load_ledger(book,7,52)`, 26 payloads and frozen digest; `book/en/qjax56.qmd`, `tools/verify_cap56.py`

### Chapter 57. v0.19 ledger: 26 directed payloads and reproducible verification
57.0 written: 26 payloads with `direction`, 12 artifacts and v018 frozen; `book/en/qjax57.qmd`, `tools/verify_cap57.py`

### Chapter 58. Twenty analytic fronts with auditable helpers
58.0 written: `qv019_fronts.FRONT_FUNCS` and reuse of v018 modules; `book/en/qjax58.qmd`

### Chapter 59. Negative fronts, version 0.19.0 and gate closure
59.0 written: T12, T20, T24 and T26 without gain; `book/en/qjax59.qmd`, `tools/verify_cap57.py`

---


### Chapter 60. Ramsey/NISQ metrology with polar contrast
60.0 written: aware vs naive polar estimator in qga, MSE/bias under depolarization; `book/en/qjax60.qmd`, `tools/verify_cap60.py`

### Chapter 61. Preregistered binary audit and mqg counts
61.0 written: exact FPR, drift detection, Wilson vs normal coverage; `book/en/qjax61.qmd`, `tools/verify_cap61.py`

### Chapter 62. Dual-rail polarimetry with loss and Stokes readout
62.0 written: sector filter vs unfiltered, depol-aware inversion, CI coverage; `book/en/qjax62.qmd`, `tools/verify_cap62.py`


### Chapter 63. Affine readout, sector, and drag-free point (v021)
63.0 written: affine correction, sector filter, drag-free point; `book/en/qjax63.qmd`, `tools/verify_cap63.py`

### Chapter 64. QKD QBER, conservative key, and coverage (v021)
64.0 written: physical clipping, conservative decision, Wilson coverage, alarm; `book/en/qjax64.qmd`, `tools/verify_cap64.py`

### Chapter 65. QRNG entropy, drift, and extractor (v021)
65.0 written: certified entropy, block drift, Toeplitz, CHSH; `book/en/qjax65.qmd`, `tools/verify_cap65.py`

### Chapter 66. Chemistry Fisher: qg coordinate against θ (v022)
66.0 written: 4/3 ratio, N=3 leakage filter, N=2 control; `book/en/qjax66.qmd`, `tools/verify_cap66.py`

### Chapter 67. VQE under T1: energy bias and sector filter (v022)
67.0 written: Hubbard dimer, N=2 sector, 0.120517 Ha gain; `book/en/qjax67.qmd`, `tools/verify_cap67.py`

### Chapter 68. Kernel calibration: Gram repair (v022)
68.0 written: categorical counts, raw against filtered-normalized Gram; `book/en/qjax68.qmd`, `tools/verify_cap68.py`

### Chapter 69. Barren plateau: qg against global variance ratio (v022)
69.0 written: n=8, L=2, ratio 40.917, n=4 control; `book/en/qjax69.qmd`, `tools/verify_cap69.py`

### Chapter 70. Spectral mask before Born against Walsh truncation (v023, F01)
70.0 written: preregistered contrast with qang and without qang; `book/en/qjax70.qmd`, `tools/verify_cap70.py`
70.1 written: bandlimited 4-qubit distribution and 5 retained coefficients; `qang.qspectral`
70.2 written: TV 0.133980 with qang versus 0.208468 without qang, gain 0.074489
70.3 written: n=2 ablation with control gain 0.037072
70.4 written: simulated evidence, no hardware measurement

### Chapter 71. Fourier against qg encoding at high frequency (v023, F02)
71.0 written: preregistered contrast between classical Fourier and qg encoding; `book/en/qjax71.qmd`, `tools/verify_cap71.py`
71.1 written: cos(8 pi x) target, cosine basis and Chebyshev basis with 9 functions; `qang.qspectral`
71.2 written: MSE 0.456257 with qang versus 0.000000 without qang; Fourier gain 0.456257
71.3 written: cos(2 pi x) control with gain 0.000184; proxies `moment_ratio` and `tail_exponent`
71.4 written: simulated evidence; qg encoding loses at high frequency

### Chapter 72. Readout bias against truncation bias (v023, F03)
72.0 written: preregistered contrast between readout inversion and Walsh truncation; `book/en/qjax72.qmd`, `tools/verify_cap72.py`
72.1 written: asymmetric affine channel e01=0.03, e10=0.01, N=4096 and N_cal=65536; `qang.qecho`
72.2 written: MSE 184.276104 with qang versus 2104.667969 without qang, gain 1920.391865
72.3 written: TV 0.003000 after inversion; symmetric control gain 1272.702026
72.4 written: simulated evidence; no hardware gain reported

### Chapter 73. Noise-aware compilation: decay, crosstalk, and readout in Rydberg and trapped-ion systems
73.0 written: "without qang vs with qang" contrast for decay, always-on ZZ, Rydberg blockade and trapped-ion readout; `book/en/qjax73.qmd`, `tools/verify_cap73.py`
73.1 written: affine readout $m_{raw}=k m+1000(e10-e01)$, inversion, decay/dephasing and ZZ penalty $2\pi\nu t$; `qang.qcompile`
73.2 written: Rydberg with hard blockade $r<R_b$, $e_{gr},e_{rg},p_{loss}$; trapped ions with $e_{bd},e_{db}$, $\chi_{ij}$ and optional heating
73.3 written: verification table with $qg_Z$, $m\text{-}qg$, $qga$ and naive vs qang selection
73.4 written: simulated/deterministic evidence; no measured hardware gain

### Chapter 74. Shot-based readout metrology: qga, m-qg, and affine correction
74.0 written: raw vs corrected contrast for `RY(80 qga)` with affine readout; `book/en/qjax74.qmd`, `tools/verify_cap74.py`
74.1 written: affine map `m_raw=(1-e01-e10)m+1000(e10-e01)`, inversion, Wilson interval and `sigma_theta(N)`; `qang.qecho`, `qang.statistics`
74.2 written: 8192 Qiskit Aer shots with fixed seeds and bootstrap; `qang.qshots`
74.3 written: angular bias `+30.306` qga raw vs `-1.115` qga corrected; bootstrap variance `1.721` vs `2.423` qga
74.4 written: simulated shot evidence; no measured hardware gain

### Chapter 75. Shot-based ZNE and optimal shot budgeting
75.0 written: naive vs optimal-ZNE contrast for `RY(80 qga)` under depolarizing noise; `book/en/qjax75.qmd`, `tools/verify_cap75.py`
75.1 written: Richardson weights `(3,-3,1)`, extrapolated variance and Neyman allocation; `qang.qmitigation_alloc`
75.2 written: 60000 Aer shots per noise level with fixed seeds and a 400-replica bootstrap; `qang.qshots`
75.3 written: angular bias `+13.130` qga naive vs `+0.161` qga ZNE; deviation `0.675` vs `5.432` qga; MSE `172.860` vs `29.460`
75.4 written: simulated shot evidence; no measured hardware gain

### Chapter 76. qang-aware compilation validated with shots
76.0 written: naive vs qang contrast for `fast_bad_t1` versus `slow_good_t1` under thermal relaxation; `book/en/qjax76.qmd`, `tools/verify_cap76.py`
76.1 written: composite cost, decay `gamma1=1-exp(-t/T1)`, affine readout and qga conversion; `qang.qcompile`
76.2 written: 40000 Aer shots per candidate, `T2=2T1`, readout confusion and a 400-replica bootstrap; `qang.qshots`
76.3 written: angular bias `-58.046` qga naive vs `-1.472` qga qang; bootstrap deviation `0.777` vs `0.840` qga
76.4 written: simulated shot evidence; no measured hardware gain

### Chapter 77. Finite-shot QML/encoding: readout bias and budget
77.0 written: without-qang vs with-qang contrast for `qg_Z` score under affine readout and circuit selection; `book/en/qjax77.qmd`, `tools/verify_cap77.py`
77.1 written: ideal/raw/corrected score, bias and MSE with finite shots; `qang.qshots`
77.2 written: `RY(80 qga)`, `N ∈ {256,1024,4096,8192}`, `e01=0.06,e10=0.02`, 200 bootstrap replicas, fixed seed
77.3 written: corrected bias `0.006` vs raw `0.106` at `N=8192`; corrected MSE `0.000106` vs `0.011285`; selection `fast_bad_t1 -> slow_good_t1` (cost ratio `410.65`)
77.4 written: simulated shot evidence; no measured hardware gain; SPSA/parameter-shift gradient sweep left as preregistered extension

### Chapter 78. Preregistration and IQM Garnet hook: auditable execution
78.0 written: ad hoc vs preregistration contrast with SHA-256 hash and decision rule; `book/en/qjax78.qmd`, `tools/verify_cap78.py`
78.1 written: canonical payload with hypothesis, `delta_qg=0.05` threshold, `alpha=0.05`, exclusions and baselines; `qang.qfalsify`
78.2 written: fake default hook; real IQM path parameterized (`IQM_URL/IQM_TOKEN/calibration_set_id/layout`) `[PARAMETER TO VERIFY ON BACKEND]`; uses `qang.iqm` pole/readout
78.3 written: fake run confirms bias reduction `0.1224 -> 0.002496` with SHA-256 digest
78.4 written: no real IQM run; no measured hardware gain reported

### Chapter 79. QEC stabilizer + surface code (payload v025)
79.0 proposal: advanced QEC, per-qubit `qg_Z` + T1-aware decoder vs MW; `book/en/qjax79.qmd`
79.1 proposal: `S01`, `surface_d3_t1_logical_gain`, `logical_error_gain_mw_minus_t1aware`, `n_total=4096`, `n_control=4096`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v025`
79.2 proposal: `qang.qv025_fronts.s01_surface_d3_t1_logical_gain`, `qang.qfalsify`, `tools/verify_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`, `examples/data/v025.prereg`, `examples/data/v025.manifest`
79.3 proposal: `d=3`, `3x3`, Z-stabilizers, MW vs T1-aware, control, ablation, Holm, SHA-256, `exact/simulated`
79.4 scope: no hardware; surface/toric/color, MWPM, threshold, lattice surgery, magic-state distillation not in minimal front

### Chapter 80. QFT/QPE/Shor and qang readout (payload v025)
80.0 proposal: standard QFT + qang readout; naive histogram vs marginal `qg`; `book/en/qjax80.qmd`
80.1 proposal: `S02`, `qpe_phase_qg_readout_gain`, `phase_mse_gain_naive_minus_qg`, `n_total=4096`, `n_control=4096`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v025`
80.2 proposal: `qang.qv025_fronts.s02_qpe_phase_qg_readout_gain`, `qang.qfalsify`, `tools/verify_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`, `examples/data/v025.prereg`, `examples/data/v025.manifest`
80.3 proposal: 3-bit QPE, `argmax` vs `qg`, control, ablation, Holm, SHA-256, `exact/simulated`
80.4 scope: no factorization, no hardware; complete Shor not claimed

### Chapter 81. Formal benchmarking: RB/GST/shadows (payload v025)
81.0 proposal: characterization vs finite-shot observable estimation; `book/en/qjax81.qmd`
81.1 proposal: `S03`, `rb_shadow_estimation_gain`, `error_estimation_gain_naive_minus_qg`, `n_total=2048`, `n_control=2048`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v025`
81.2 proposal: `qang.qv025_fronts.s03_rb_shadow_estimation_gain`, `qang.qfalsify`, `tools/verify_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`, `examples/data/v025.prereg`, `examples/data/v025.manifest`
81.3 proposal: 1-qubit RB `use_qg`, shadows vs direct, control, ablation, Holm, SHA-256, `exact/simulated`
81.4 scope: no hardware; interleaved RB/GST/cycle benchmarking not in minimal front

### Chapter 82. Quantum internet: networks and repeaters (payload v026)
82.0 proposal: entanglement swapping, heralding, memory, distillation, transductors, routing, synchronization; `book/en/qjax82.qmd`
82.1 proposal: `R01`, `repeater_entanglement_swapping_fidelity`, `swapped_bell_fidelity`, `n_total=654`, `n_control=654`, `control_offset_qga=50`, `alpha=0.05`; `qang.qprereg_v026`
82.2 proposal: `qang.qv026_fronts.r01_repeater_entanglement_swapping_fidelity`, `qang.qfalsify`, `tools/verify_v026.py`, `tests/test_qprereg_v026.py`, `tests/test_qv026_fronts.py`, `tests/test_verify_v026.py`, `examples/data/v026.prereg`, `examples/data/v026.manifest`
82.3 proposal: ideal swapping over two Bell pairs, control, ablation, Holm, SHA-256, `exact/simulated`
82.4 scope: no repeater/memory/distillation/transduction/routing/synchronization advantage, no hardware

### Chapter 83. Quantum thermodynamics (payload v027)
83.0 proposal: Jarzynski/Crooks, Szilard, Maxwell demon, thermal machines/refrigerators, batteries beyond Chapter 22; `book/en/qjax83.qmd`
83.1 proposal: `T01`, `jarzynski_two_point_measurement`, `jarzynski_residual`, `n_total=654`, `n_control=654`, `control_offset_qga=50`, `alpha=0.05`, `ε=1e-3` exact, `1e-2` declared noise; no `gain` without `W`
83.2 proposal: `qang.qthermo`, `qang.qthermo_geom`, `qang.qbattery`, `qang.qmetro`, `qang.qfalsify`, `tests/test_qthermo.py`, `tests/test_qbattery.py`, `tests/test_battery_ergotropy_qg.py`, `docs/propuestas/cap83_termodinamica_cuantica_v027.md`; no `qang.qv027_fronts`, no tools.verify_v027
83.3 proposal: two point measurements, thermal initial state, `ΔF`, `W`, `β`, `qg_Z`, control, ablation, Holm, SHA-256, `exact/simulated`
83.4 undeveloped extensions: Crooks, Szilard, Landauer, `η_C`, `COP`, `η_II`, `σ`, `Q_h`, `Q_c`, `W_out`, `power`, `ergotropy`, `capacity`, `dissipated work`, `correlated batteries`; no hardware; standard physical simulation vs exploratory modeling

### Chapter 84. Topological phases, Majorana anyons, non-conventional superconductivity and cQED in `qg` units
### Chapter 85. Non-adiabatic photochemistry, multireference catalysis, periodic solids and spectroscopy in `qg` units
85.1 fermionic/vibronic mapping to `qg`; conical intersections; Jordan–Wigner; multireference FeMoco; periodic solids; NMR/2D-ES; `book/en/qjax85.qmd`, full source `book/es/qjax85.qmd`
85.2 non-adiabatic dynamics; Landau–Zener; Fubini–Study; Berry; `qang.qgeom`, `qang.qfisher`, `qang.qgeom_sector`
85.3 T1 bias and conserved-weight sector filter rescue; `qang.qchem.apply_t1_all`, `qang.interop.filtered_qg_z_profile`, `qang.qchem.filtered_energy`
85.4 shot cost; `m-qg` is not `mHa`; chemical accuracy 1.6 mHa separate; Qiskit + `qang` code; `tools/verify_cap85.py`
### Chapter 86. Indefinite causal order (Quantum Switch), two-state-vector formalism (TSVF / weak values) and emergent Page–Wootters quantum clocks in qg units. Verification 	ools/verify_cap86.py; 	ests/test_qjax86.py.
### Chapter 87. Quantum inertial sensors, orbital optical-clock networks, ultralight dark matter, analog Hawking radiation and cosmic-ray degradation in qg units.
### Chapter 88. Deep quantum geophysics: gravimetry, dense matter, neutrino tomography and NV paleomagnetism in `qg` units. `book/en/qjax88.qmd`
### Chapter 89. `qang` transversality: quantitative finance, quantum game theory and avian magnetoreception. `book/en/qjax89.qmd`
84.1 topological phases, braiding of solid-state Majorana anyons, Kitaev/SSH, non-conventional superconductivity, BCS–BEC transition, cQED; `book/en/qjax84.qmd`, full source `book/es/qjax84.qmd`
84.2 `qg` transition: `qg_Z`, `m-qg`, `qga`, `qg_S`, `qg_P`, `qg_\tau`, `qg_\kappa`, `q_fisher`, affine channels, Fisher; no `qang.qtop`
84.3 invariants not hidden by `qg`: `C`, `ν_Zak`, `iγ_Lγ_R`, `P_total`, `Δ`, `Δ_k`, `k_Fa_s`, `χ`, `g`, `κ`, `γ`; separation standard physical simulation vs exploratory modeling; `unverified`
84.4 reproducible verification: `tools/verify_cap84.py`, `tests/test_qjax84.py`, `python tools/check_book_api.py`, `pytest -q --tb=short`, `ruff check --output-format=concise`; `quarto render book/es --to html`

### Chapter 90. Tested `qang` + PyTorch integration: `WeightQNNTorch`, `QangFewShotTorch`, `QangPrototypeTorch`
90.0 `qang.integrations.torch.WeightQNNTorch`: `torch.nn.Module`; PennyLane `TorchLayer`; `qml.SingleExcitation` weight-1 RBS; `unary_state`; `qml.probs`; `filtered_qg_z` vs `qg_z_from_probs`; `t1` amplitude damping; `torch.autograd`; head `torch.nn.Linear(n,1)`. `book/en/qjax90.qmd`
90.1 `qang.integrations.torch_hybrid.QangFewShotTorch`: `WeightQNNTorch.readout` + `torch.nn.Linear(n_features+1, output_dim)`; `forward`, `readout`, `milliqang`. `book/en/qjax90.qmd`
90.2 `QangPrototypeTorch`: classical prototypes; `prototypes(support_x, support_y)`, `forward(x[,support_x,support_y]) -> -dist`. No native metric-learning; external split/support/query. `book/en/qjax90.qmd`

### Chapter 91. Quantum compression autoencoders for early anomaly detection in PWRs. `book/en/qjax91.qmd`
91.1 Discard score `D=1-P(0000_trash)`; `qg_Z`, `m-qg`, `qg_S`, `m-qg^a`, `qg_Z^a`, `qg_S^a`, `σ_D`, `σ_m`, `Q95`, `k=3`.
91.2 `QuantumAutoencoderAudit` + `run_fair_benchmark`; `P_q=30`; `classical_dense`; `n`, `n_shots`, `n_invalid`, `n_kept`, `n_total`, `n_control`, `n_runs`, `n`, `n`, `NA`, `k`, `Q95`, `dt`, `event`, `Holm`, `SHA-256`.
91.3 Without qang vs. with qang; `m-qg=1000qg_Z`; no `m-qg=mHa`; no `mHa`, `V_0`, `h_pqrs`, `m-qg→mHa`, Fisher, `QFI`, `CFI`, `gradient_variance`.
91.4 Falsification FPR/FPR_event + event_recall + detection_latency + cost; normal false alarms; `k=3`; leakage; shot noise; NPPAD/PCTRAN; LOCA; no hardware; no reactor safety; no `measured gain`, `mixed`, `no gain`, `against`, `not adopted`, `tested on hardware`, `unverified`, `simulated`, `exact`, `NA` without results.

### Chapter 92. Quantum fluids and hydrodynamics read in `qg` units. `book/en/qjax92.qmd`
92.1 Units, `qg_Z`, `m-qg`, `qga`, `kinetic_energy_qg`, `enstrophy_qg`, `temperature_reading_qg`, `pressure_reading_qg`, shot noise; no fluid-physics claim. `exact` model; `simulated`; hardware `unverified`.
### Chapter 93. Fault-tolerant quantum computation read in `qg` units. `book/en/qjax93.qmd`
93.1 Bit-flip code, surface code d=3, T1-aware soft decoder, logical-error gain; no threshold claim. `exact` model; `simulated`; hardware `unverified`.
### Chapter 94. Quantum internet and repeaters read in `qg` units. `book/en/qjax94.qmd`
94.1 Bell pair, entanglement swapping, swapped fidelity, `qg_ZZ`, kept fraction; no repeater-advantage claim. `exact` model; `simulated`; hardware `unverified`.
### Chapter 95. Quantum sensors read in `qg` units. `book/en/qjax95.qmd`
95.1 NV vector magnetometer, inertial phase, gradiometer, readout affine inversion, shot noise, T1 kept fraction; no sensor-advantage claim. `exact` model; `simulated`; hardware `unverified`.
### Chapter 96. Quantum thermodynamics read in `qg` units (preregistered v0.27). `book/en/qjax96.qmd`
96.1 Work variance, heat/entropy, Otto/Carnot, ergotropy, Jarzynski T01 front; no thermodynamic-advantage claim. `exact` model; `simulated`; hardware `unverified`.

### Chapter 97. Simplified orbital propagation and maneuvers read in `qg` units. `book/en/qjax97.qmd`
97.1 Two-body circular propagation and secular J2; `qg_Z`, `m-qg`, `qga` readings; without-qang vs. with-qang contrast; shot budget; `exact`/`simulated`; no mission data or hardware.

### Chapter 98. Simplified atmospheric dynamics read in `qg` units. `book/en/qjax98.qmd`
98.1 2-D advection-diffusion, CFL/diffusion, `qg_Z`/`m-qg`/`qga` readings; without-qang vs. with-qang contrast; shot budget; `tools/verify_cap98.py`; `exact`/`simulated`; no NWP, assimilation or hardware.

### Chapter 99. Simplified coastal hydrodynamics read in `qg` units. `book/en/qjax99.qmd`
99.1 1-D linear shallow water, bathymetry and CFL, `qg_Z`/`m-qg`/`qga` readings; without-qang vs. with-qang contrast; shot budget; `tools/verify_cap99.py`; `exact`/`simulated`; no real tides, assimilation or hardware.

### Chapter 100. Simplified 1-D wave seismology read in `qg` units. `book/en/qjax100.qmd`
100.1 Explicit elastic wave equation, CFL and Ricker source, `qg_Z`/`m-qg` readings for displacement, velocity, arrival and energy; without-qang vs. with-qang contrast; shot budget; `tools/verify_cap100.py`; `exact`/`simulated`; no seismic inversion, earthquake prediction or hardware.

### Chapter 101. Time metrology and evolution read in `qg` units. `book/en/qjax101.qmd`
101.1 Ramsey with Markovian dephasing, Fisher from qg_Z, `qga` shot budget, imaginary time and varQTE; without-qang vs. with-qang contrast; `tools/verify_cap101.py`; `exact`/`simulated`; `qang.qtimeloop` as exploratory theoretical modeling / `unverified`; no real clocks or hardware.

### Chapter 102. Schwarzschild black holes: reading in `qg` units (theoretical frontier). `book/en/qjax102.qmd`
102.1 Standard Schwarzschild geometry (rs, photon sphere, ISCO, z_inf, tide) read in `qg_Z`/`m-qg`/`qga`; without-qang vs. with-qang contrast; shot budget; `qang.qbh`; **theoretical exploratory modeling / `unverified`**; no real data, Kerr, Hawking or hardware.

### Chapter 103. Cross-chapter causal analysis of the book. `book/en/qjax103.qmd`
103.1 T/Y/Z/M/C framework, four transversal DAGs, applicability matrix by block and threats; no new results; classification `standard physical simulation`, `methodological` and `exploratory theoretical modeling / unverified`.

### Chapter 104. Lindblad open systems read in `qg` observables. `book/en/qjax104.qmd`
104.1 RK4 master equation of 1 qubit, amplitude damping/dephasing/precession, seeded trajectories, `qg_Z`/`qg_S`/azimuth in qga and separate `S(rho)`; without-qang vs. with-qang contrast; `tests/test_qopen.py`; `exact`/`simulated`; no hardware or real data.

### Chapter 105. Operational map of nine `qang` application areas and verification smoke test. `book/en/qjax105.qmd`
105.1 Areas 1-9: orbits/spaceflight, sensors, metrology, satcom/QKD, atmosphere, ocean, seismology, exploratory black hole and Lindblad; physical parameters and `qg` metrics; `tools/verify_areas_1_9.py`; `95 passed`; `standard` except area 8 (`unverified`); no hardware or real data.
### Chapter 118. Quantum Transformer extension: Hamming sectors, multi-head, positional phase, encoder, temporality and falsifiable protocol. `book/en/qjax118.qmd`
118.1 Blocks 5-12 in `qang.qtransformer` (`sector_attention_qg`, `multihead_sector_attention_qg`, `positional_phase_qga`, `QTransformerEncoder`, `temporal_q_transformer`, `trainability_diagnostics`, `robust_inference_pipeline`, `preregistered_gain_protocol`) contrasted with `qang.sectors`, `qang.qga`, `qang.qmitigation_alloc`, `qang.qshots` and `qang.qfalsify`; `tools/verify_qtransformer.py`, `tests/test_qtransformer.py` (119 tests), `book/en/qjax118.qmd`; `backend=python-numpy`, `seed=175006`, `total_max_gap=4.441e-12`, `kept=0.920000`, `leakage=0.080000`, `qg_ZZ=0.178707`, `berry_qga(mean=700.000)`, `qg(mean=0.600000, std=0.227870, variance=5.192485e-02)`, `gap_F4=2.220e-16`, `gap_raw=0.624743`, `alloc=4000`, `decision=sin_datos`, `measured_gain=0`; `exploratory theoretical modelling / unverified`, no dataset or hardware, `no gain`, zero `measured_gain`.
### Chapter 119. The Mermin-Peres magic square in `qg` units: noise threshold and round budget. `book/en/qjax119.qmd`
119.1 `qang.qmagic`: classical bound 8/9, quantum value 1, visibility, readout and T1 thresholds, and rounds; `tools/verify_qmagic.py`, `tests/test_qmagic.py`; simulated, no hardware and no advantage attributable to qang.
### Chapter 120. One-hot graph colouring: per-node filter, T1 bias and shot budget. `book/en/qjax120.qmd`
120.1 `qang.qcolor`: QAOA with XY mixer, per-node filter, kept fraction `(1-γ)^(nL)`, conflict bias without the filter, dephasing and readout errors; `tools/verify_qcolor.py`, `tests/test_qcolor.py`; simulated, no hardware, `no gain`.
### Chapter 121. Phase estimation in qga: the same metrics without and with qang. `book/en/qjax121.qmd`
121.1 `qang.qpe`: inverse-QFT and iterative estimation with `azimuth_qga`, visibility and readout errors, comparison without/with qang; `tools/verify_qpe.py`, `tests/test_qpe.py`; simulated, `no gain`.
### Chapter 122. Random access codes in qg: noise threshold and rounds. `book/en/qjax122.qmd`
122.1 `qang.qrac`; `tools/verify_qrac.py`, `tests/test_qrac.py`; `no gain`.
### Chapter 123. Quantum fingerprinting: comparing two strings under noise. `book/en/qjax123.qmd`
123.1 `qang.qfingerprint`; `tools/verify_qfingerprint.py`, `tests/test_qfingerprint.py`; `no gain`.
### Chapter 124. MaxSAT with QAOA: satisfied clauses under readout error. `book/en/qjax124.qmd`
124.1 `qang.qsat`; `tools/verify_qsat.py`, `tests/test_qsat.py`; `no gain`.
### Chapter 125. Anomaly detection with a fidelity kernel against classical baselines. `book/en/qjax125.qmd`
125.1 `qang.qanomaly`; `tools/verify_qanomaly.py`, `tests/test_qanomaly.py`; `no gain`.
### Chapter 126. Indistinguishability from the SWAP test and Hong-Ou-Mandel interference. `book/en/qjax126.qmd`
126.1–126.4 `experiments/p3_hom_swap_qg_sweep.py`, `tests/test_p3_hom_swap.py`; `seed=176001`; simulated, `no gain`.


---

## Appendices
A. Catalogue of the 15 fundamental gates in qg representation; gate angles in qga (R_X(500 qga) = X up to a phase)
B. Transition formulas, Gell-Mann matrices 🔬 and Chebyshev polynomials in parametric circuits — §37; state and bias with the angle in qga
C. The echo-calibration protocol and matrix inversion in Hamming sectors — §105–§108
D. Quick reference to the qang 0.12.0 API: core, formulation, sectors, qml, ibm, interop, pulse_area, neutrino, postselection, qpon, fisher, kernels, varqte, channels, angular, qsp, knitting, qec, statistics, polarization, geometric, clock_comparison, complementarity, proportions (⚠️ no `crypto`; ⚠️ `iqm` not written yet, see 31.2)
E. Falsification statement and the register of pre-registered predictions (full count §1–§164)
F. Functional-analysis foundation: Riesz–Fréchet — Appendix A of the notes
G. Relativistic energy and antimatter as qang readings: the relativistic angle (cos θ_r = 1/γ) in qga; ⟨β⟩ = mc²/E as a qg_Z (p₁ = T/2E, m = 1000/γ m-qg); the negative branch and charge conjugation, which inverts the reading; the Pythagoras qubit (p₀ = 1/γ², double angle); the shot noise of the angle — `tools/verify_apendice_g.py`
H. Catalogue of qang sub-measures — `book/en/appendix_h.qmd`
I. v0.18 preregistration register — `book/en/appendix_i.qmd`
J. v0.19 preregistration register — `book/en/appendix_j.qmd`
K. v0.20 preregistration register — `book/en/appendix_k.qmd`
L. v021 preregistration (chapters 63-65) — `book/en/appendix_l.qmd`
M. v022 preregistration (chapters 66-69) — `book/en/appendix_m.qmd`
N. `Measure12` matrix built from `qang` — `book/en/appendix_n.qmd`

General bibliography and Zenodo DOI record (10.5281/zenodo.22832150 and associated preprints).

---

## Domains under evaluation (no `measured_gain`) ??

- **FLUIDS (F1-F4):** verified hooks `qang.integrations.jax.transition_matrix` (:156), `transition_probability` (:176), `qg_from_p0` (:54), `filtered_qg_z` (:79), `block_weight_variance` (`qang/qstring.py:234`), `luttinger_k_from_variance` (:243), `information_curvature` (`qang/integrations/jax.py:127`), `dissipative_deficit` (:132), `amplitude_damping` (`qang/channels.py:43`), `phase_damping` (:47), `thermal_relaxation` (:55), `solid_angle` (`qang/geometric.py:71`), `berry_phase_from_solid_angle` (:83), `geometric_phase_qg` (:105). Status: `exact` re-expression identity verified in `book/en/qjax112.qmd` (`tools/verify_domain_fluidos.py`, `total_max_gap=1.110e−16`, `seed=175002`); no dataset/benchmark or hardware; physics `sin_verificar`; no `measured_gain`, not measured coverage.
- **EARTH SCIENCES (E1-E3):** E1 `qang.clock_comparison.redshift_phase` (:53), `ellipse_estimate` (:73), `moment_estimate` (:97), `simulate_pairs` (:109); E2 `qang.proportions.theta_from_proportion` (:61), `proportion_interval` (:109), `cohens_h` (:127), `compare_proportions` (:132); E3 no verified domain API (F2/F4 analogues). Discard: "Earth/Tierra" in `book/es/qjax13.qmd:1,13,17` is neutrino MSW, not geoscience.
- **NATURE (N1-N4, biological/ecological):** N1 `WeightQNNClassifier` (`qang/integrations/sklearn.py:43`), `MultiClassQNNClassifier` (:78), `WeightQNNTorch` (`qang/integrations/torch.py:41`), data `examples/qnn_classifier_qg.py:12-19`; N2 `renyi2_subsystem` (`qang/qscramble.py:87`), `qg_S_mean` (:93), `von_neumann_entropy_bits` (`qang/complementarity.py:63`), `entropic_sum` (:70); N3 `transition_matrix` (:156), `transition_probability` (:176), `chebyshev_trajectory` (:182); N4 `dissipative_deficit` (:132), `phase_damping` (`qang/channels.py:47`), `geometric_phase_qg` (:105). Discard: "nature/natural gradient" or *Nature* citations do not count as natural domain.
- **P1 (QRNG→PQC bridge, peripheral):** `toeplitz_extract` (`qang/qrng.py:65`), `bell_chsh` (:76), `proportion_interval` (`qang/proportions.py:109`), `shots_to_resolve_bias` (`qang/qdemarc.py:57`). Conditioned by `pqc_out_of_scope = against`; does not reopen PQC domain.

## Open items before writing

**To prove or drop (🔬):** Householder, Grover as a reflection and the transition formula (3.1–3.4); the 33.9% figure (4.5); the Standard
Solar Model (10.5); 3+1 phenomenology (11.5); metropolitan routing (13.5); non-linear P-CTCs (14.6); Quantum
Inspire (28.4, outside the repository); Var_θ(F_echo) (28.5, undefined); the full count by hand (28.2).

**New proposals (🆕):** clocks and metrology (Ch. 8); repeaters and gate teleportation (13.6–13.7);
D-CTC (14.7) and the cost of postselection (14.8); larger black holes, the Page curve and traversable wormholes
(15.6–15.8); batteries (Ch. 19).

### Chapter 106. Is there a `qang` advantage in quantum metrology? `book/en/qjax106.qmd`
106.1 CRLB/QFI, SQL vs. Heisenberg and Markovian dephasing with no GHZ advantage; API `qang.qmetro`/`qchronos`/`qfisher`/`statistics`; `tools/verify_cap101.py`, `verify_cap11.py`, `verify_cap09.py`; `qang` provides representation/auditing, not a demonstrated metrological gain; `qang.qtimeloop`/`qang.qbh` exploratory / `unverified`; no hardware or real data.

### Chapter 107. Acoustics and audio signal processing in `qang` space. `book/en/qjax107.qmd`
107.1 Spectral mapping $\theta_k=\arccos(1-2p_k)$ and exact identity `qg_z_from_spectrum=1000*p_k`; `symmetry_filter` as a classical threshold; `tools/verify_cap107.py`, `experiments/p8_acoustics_qg_smoke.py`, `tests/test_qacoustics.py`; `roundtrip_max_err=1.88353e-30`, `snr_raw_db=33.1732`, `snr_qang_sym_db=35.4406`, `snr_wiener_db=34.0619`; `exploratory theoretical modeling / unverified`; no real audio, hardware or demonstrated advantage.

### Chapter 108. Angular drift audit for industrial telemetry. `book/en/qjax108.qmd`
108.1 Mapping $\theta_i=\arccos(-\mathrm{clip}(s_i/\max|s|,-1,1))$, mean angular drift and symmetry residual; `tools/verify_cap108.py`, `experiments/p9_telemetry_qg_smoke.py`, `tests/test_qtelemetry.py`; seeds `0,1,2`, `drift_nominal_rad` mean `0.119852`, `drift_fault_rad` mean `0.301516`, `z_fault` mean `0.347348`; `exploratory theoretical modeling / unverified`; no real telemetry, hardware or superior detection demonstrated.

### Chapter 109. The decibel analogy: what the `qang` scale adds and what it does not. `book/en/qjax109.qmd`
109.1 Algebraic closure of the Chapter 1 “decibel analogy” row: $G_{\mathrm{dB}}=\sum 10\log_{10}\tau_i$ input-independent vs. $\Delta m=2000p_0(\prod\tau_i-1)$ linear in $p_0$ and telescoping; `qang.qdecibel`, `tools/verify_cap109.py`, `experiments/p10_decibel_qg_smoke.py`, `tests/test_qdecibel.py`; `db_gain=-4.436975` dB, `delta_m_mqg` mean `−640`, std `261.279`, variance `68266.7`, `staged_residual=0.00e+00`; `standard physical simulation / exact`; operational convention, no advantage.

### Chapter 110. The universal operator `U3_qang`: verification and the m-qg reading. `book/en/qjax110.qmd`
110.1 Closure of rows 2.2–2.3: $U_3^{qg}(q,\varphi,\lambda)$ with $c=\sqrt{(1+q)/2}$, $s=\sqrt{(1-q)/2}$ vs. the $\theta=\arccos q$ parametrization; identity $m_{\mathrm{out}}=q\,m_{\mathrm{in}}$; `qang.qu3g`, `tools/verify_cap110.py`, `experiments/p11_u3_qg_smoke.py`, `tests/test_qu3g.py`; 36-point grid, `gap_mean=2.178915e−17`, `gap_std=4.491723e−17`, `gap_var=2.017557e−33`, `gap_max=1.570092e−16`, `algebra_gap_max=0`; `standard physical simulation / exact`; algebraic identity, no advantage.

### Chapter 111. Qudits: Cartan readings in m-qg. `book/en/qjax111.qmd`
111.1 Closure of row 2.4: readings $m_k=1000\,c_k$ of the Cartan subalgebra and reconstruction $p_j=1/d+\tfrac12\sum_k(m_k/1000)(\lambda_k)_j$; $d=2$ → $qg_Z$; `qang.qqudit`, `tools/verify_cap111.py`, `experiments/p12_qudit_qg_smoke.py`, `tests/test_qqudit.py`; 16 points in $d\in\{2,3,4,6\}$, `gap_mean=2.653585e−17`, `gap_std=2.284310e−17`, `gap_var=5.218071e−34`, `gap_max=5.984796e−17`, `orth_max=6.661338e−16`; qutrit `m=(+500,+404.145188)` m-qg; `standard physical simulation / exact`; change of coordinates, no advantage or hardware.

### Chapter 112. Fluids F1–F4: without-qang vs. with-qang contrast. `book/en/qjax112.qmd`
112.1 Closure of the `fluids (F1-F4)` row: re-expression identities on `qang.qfluids`, `qang.integrations.jax`, `qang.qstring`, `qang.channels` and `qang.geometric`; `tools/verify_domain_fluidos.py`, `tests/test_verify_domain_fluidos.py`, `book/en/qjax112.qmd`; `backend=python-numpy`, `seed=175002`, `total_max_gap=1.110e−16`, `qg_Z(T)=0.125081`, `m-qg=125.080678`, `sigma_mqg=9.921466`, `N_delta(10 m-qg)=9844`, `qg_Phi=0.840778`; `standard physical simulation / exact`, no `measured_gain`, physical parameters `sin_verificar`, no dataset or hardware.

### Chapter 113. Nature N1–N4: without-qang vs. with-qang contrast. `book/en/qjax113.qmd`
113.1 Closure of the `nature / biology-ecology (N1-N4)` row: identities on `qang.integrations.sklearn`, `qang.integrations.torch`, `qang.qscramble`, `qang.complementarity`, `qang.integrations.jax`, `qang.channels` and `qang.geometric`; `tools/verify_domain_naturaleza.py`, `tests/test_verify_domain_naturaleza.py`, `book/en/qjax113.qmd`; `backend=python-numpy+torch`, `seed=175003`, `total_max_gap=1.612e−12`, N1 `binary_gap=5.986e−13`, `multiclass_gap=1.612e−12`, `torch_gap=2.220e−16`, N2 `renyi2_max=0.000e+00`, `vn_gap=6.044e−15`, `entropic_sum_gap=1.209e−14`, N3 `prob_gap=4.441e−16`, `chebyshev_gap=1.554e−15`, N4 `kraus_cp=1.110e−16`, `qg_Phi=0.840778`; `standard physical simulation / exact` (`simulado` in the N1 synthetic smoke), no `measured_gain`, biological/ecological validity `sin_verificar`, no dataset or hardware.

### Chapter 114. Earth sciences E3: without-qang vs. with-qang contrast in `qang.qseismo`. `book/en/qjax114.qmd`
114.1 Closure of the `earth sciences (E1-E3)` row and inventory correction (`qang.qseismo` exists, ch. 100); `tools/verify_domain_tierra_e3.py`, `tests/test_verify_domain_tierra_e3.py`, `book/en/qjax114.qmd`; `backend=python-numpy`, `seed=175004`, `CFL=0.200000`, `total_max_gap=0.000e+00`, `baseline_gap=0.000e+00`, `readings_y_mqg_gap=0.000e+00`, `shot_sigma_gap=0.000e+00`; `disp_error_mqg` mean `12.558631`/std `10.931190`/variance `1.194909e+02`; `sigma_mqg` mean `8.169785`/std `1.804054`/variance `3.254612e+00`; `N_delta(10 m-qg)=7500`; `standard physical simulation / exact` (`simulado` in finite differences), no `measured_gain`, real geophysics `sin_verificar`, no dataset or hardware.

### Chapter 115. SLAM: closure of the pre-registered `quantum_slam` hypothesis. `book/en/qjax115.qmd`
115.1 Closure of the `navigation / SLAM` row and `qjax43:150`: `slam_api=false`; toy contrast `without qang` (`(N+1)/(M+1)`) vs. `with qang` (`qang.qrobot`, `qang.qstring`, `filtered_qg_z`) with `tools/verify_domain_slam.py`, `tests/test_verify_domain_slam.py`, `book/en/qjax115.qmd`; `backend=python-numpy`, `seed=175005`, `total_max_gap=2.220e−16`, `N=256`, $M\in\{1,2,3,4\}$, `k*=(12,8,7,6)`, ratio mean `8.694310`/std `1.044296`/variance `1.090555e+00`, `ceguera_exacta=True`; `exploratory theoretical modelling / unverified` for SLAM (`exact` only on toy identities), no sensors or dataset, `no gain`, zero `measured_gain`.

### Chapter 116. Quantum causal inference in `qang`: results, failures and limits. `book/en/qjax116.qmd`
116.1 Audit of `qang.causal` v0.18 (false positives under a null effect, identification limits) and a two-qubit rule with a finite-shot calibrated threshold; `tools/verify_cap116.py`, `tests/test_verify_cap116.py`, `book/en/qjax116.qmd`; `standard physics simulation`, hardware `unverified`, `no gain`.

### Chapter 117. Exploratory quantum Transformer blocks: `qga` embedding, RBS, kernel attention and QSP. `book/en/qjax117.qmd`
117.1 Blocks 1–4 in `qang.qtransformer` (unary `qga` embedding, `QLinearRBS`, `kernel_attention_qg`, `qsp_attention_qg`) contrasted with `qang.qml.WeightQNN` and `qang.qsp`; `tools/verify_qtransformer.py`, `tests/test_qtransformer.py`, `book/en/qjax117.qmd`; `backend=python-numpy`, `seed=175006`, `total_max_gap=7.772e−16`, `qg(mean=0.600000, std=0.312888, variance=9.789900e−02)`, `m_qg(mean=600.000, std=312.888)`, `kept_fraction=0.606355`, `H(kernel)=1.319635`, `H(qsp)=1.384194`, `shot_error=0.063414`; `exploratory theoretical modelling / unverified` (`exact` only on toy identities), no dataset or hardware, `no gain`, zero `measured_gain`.