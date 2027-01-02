## [0.24.0] - 2026-12-17

- Added `qang/qwillow_sim.py`, `tests/test_qwillow_sim.py`, and `tools/verify_qwillow_sim.py` for calibrated superconducting simulation and symmetry sector filtering (simulated / unverified on hardware).
- Refined mandatory vs. optional import detection in `qang/qarch.py` and SDK integration filtering in `qang/qintegr.py`.
- Verified `verify_qwillow_sim.py` (2026-12-17, simulated / unverified on hardware): T1 damping shift `-4.326 m-qg` (`qg_Z=0.30`, `t=0.25 us`, `T1=75 us`); out-of-sector leakage filter (`kept_fraction = 0.8420`) reduced `abs_err` from `0.0200` (`280.00 m-qg` without `qang`) to `0.0159` (`315.91 m-qg` with `qang`); intra-sector limit case (`kept_fraction = 1.0000`) showed no improvement (`0.3000` vs. `0.3000`).
# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

- `qang.qv028_fronts.t01_drag_free_point_error`: drag-free bias gain in m-qg (20), correcting the units of v021/T04 (`qv021_fronts` unchanged). New preregistration `examples/data/v028.prereg`, not blind.

### Fixed

- `qang.qbh.radius_qg` is now `1 - 2*rs/r` (it was `(r-rs)/(r+rs)`, which gave 0 at the horizon, not -1). **Returned values change.** Chapter 102 and the table in chapter 105 updated.
- Chapters 92, 93 and 105 (ES/EN): placement of the square in `N_delta`, logical Z is a column, and the key-rate formula.
- Chapter 10 (ES/EN) and `verify_cap10.py`: the geometric Z gate phase is the solid angle of the geodesic loop (38.2 qga, not 39.4). Chapter 38: Stokes reading cites chapter 6.
- Chapter 23 (ES/EN): accuracy under non-uniform T1 is 0.972, as `verify_cap23.py` prints (was 0.967).
- Chapter 9 (ES/EN): three references to old chapter 23 now point to chapter 26. Chapter 8: moment symbol `qg_{Z_S}`.
- Chapters 84, 85, 87 and 88 (ES/EN): incomplete cQED criterion, one-shot variance bound (4, not 2), Hawking exponent and atan2 for the matter angle.
- Chapter 91 and appendix N (ES/EN): identifier dumps rewritten as prose; duplicated identifiers removed in chapters 83 and 87.
- Chapters 75, 85 and 107 (ES/EN): variance-factor basis, noiseless pole sigma, and the name `qg_z_from_spectrum` (returns 1000*p).
- English edition: 89 decimal commas written as decimal points.
- Chapter 40 (ES/EN), experiment 40.2: the reading is written as `1000 qg_Z(t)` (m-qg).
- Chapter 44 (ES/EN), §44.6.1: prose rewritten with the same figures; the heading now says the runs are not reproducible.
- Chapter 34 (ES/EN): the damping example states the noiseless mean qg_Z (+86 m-qg) and the gamma of +251 and +543.
- `qang.algebra.transition_probability` rejects `q1`, `q2` outside [-1, 1] (it returned values above 1).
- Book (ES/EN): stale chapter numbers in chapters 1, 2, 4, 5 and 6; EN links to the ES edition; `qjax08` headings;
  finance and space rows of appendix H; PDF date and contents widths.

### Added
- `qang.qmagic` and chapter 119 (ES/EN): Mermin-Peres magic square game, exhaustive classical bound, noise
  thresholds and round budget. Simulation only; the advantage belongs to the protocol, not to qang.
- `qang.qcolor` and chapter 120 (ES/EN): one-hot graph colouring, per-node symmetry filter, T1 bias of the raw
  conflict estimate and shot budget. Density-matrix simulation only; no gain over classical colouring.
- `qang.qpe` and chapter 121 (ES/EN): QFT and iterative phase estimation read in qga, with every metric computed
  without and with qang on the same data. Simulation only; no gain due to qang.
- Chapters 122-125 (ES/EN) with `qang.qrac`, `qang.qfingerprint`, `qang.qsat` and `qang.qanomaly`: every metric
  computed without and with qang; numeric comparison added to chapter 120. No gain due to qang.

## [0.25.0] - 2026-12-26

### Added (highlights)
- `qang.causal` (**experimental**): two-qubit causal diagnostics in qang coordinates (CSI, Bures distance, correlator
  matrix, CHSH maximum, shot simulation). Stress tests give false positives; do not use it as causal evidence.
- `qang.qtransformer` (**exploratory**): qga token embedding, weight-conserving RBS layer, kernel and QSP attention,
  Hamming-sector and multi-head attention, positional phase, encoder, temporal model, gradient diagnostics, noise
  pipeline and gain protocol; chapters 117 and 118. Classically simulable toy: no dataset, hardware or measured gain.
- New modules: `qacoustics`, `qdecibel`, `qopen`, `qqudit`, `qtelemetry`, `qu3g`, `theorems_lab` (exploratory; its
  with/without qang comparisons show no advantage).
- Banner image in the README.


### Fixed

- Experiment verifiers F1-F4, F6 and F7: the "cone" phase was computed on a four-point loop (a square on the sphere). The exact cone phase is 1000*p0: 625, 750 and 875 qga instead of 655.96, 795.17 and 909.67.
- Chapter 2 (Spanish): sign of d^2C/dq^2, which is +qg_kappa.
- F8: the described circuit started in an eigenstate of the drive and could not alternate. It is now simulated, and hypothesis H8 is rejected for J0*t2 = 0.02 (alternation breaks at period 8).
- F1: P*F is computed from the Yoshida-Kitaev decoder (10 qubits, not 8) instead of being assigned.

### Changed
- `qorbit`, `qocean`, `qseismo`, `qatmos`: the shot-noise and shot-budget functions now raise `ValueError` for `qg_z`
  outside [-1, 1] instead of returning zero uncertainty. `compare_with_qang` in `qseismo` can raise for a displacement
  reading out of range (e.g. a negative peak displacement).
- `qang.causal` is marked experimental.
- `qang.qconcentration.levy_tail` returns P(X > x), and the readout bias bound in `qang.qleakage_hetero` is now the
  exact worst case.

### Added
- `examples/qg_classical_gating_comparison.py` + `tests/test_qg_classical_gating_comparison.py`: paired `tanh`, `sigmoid`, `cos_sigmoid_qg` (`cos(pi*sigmoid(x))`) classic gating; accuracy, saturation, gradient variance/norm, runtime; Chapter 23 ES/EN includes reproducible `n=3` pilot. No advantage for `cos_sigmoid_qg` is confirmed; optional PennyLane/PyTorch tests skip when unavailable.
- `examples/qang_embedding_comparison.py` + `tests/test_qang_embedding_comparison.py`: minimal scalar `RY` embedding comparison (`baseline_angle`, `qg_tanh`, `hybrid_qg_tanh`) vs. classical Euclidean input; `qg_Z`, `qg_S`, `m-qg`, saturation, shot-noise and registered falsification; Chapter 23 ES/EN includes unverified contrast. No empirical advantage is claimed.
- `tests/test_qdemarc_pqc_out_of_scope.py`: executable checks that PQC constructors/modules are absent, named classical/non-applicable families remain `against`, `pqc_out_of_scope` resolves in `qledger`, and no isogenia/PQC security support is inferred. Chapter 19 verification sections reference the test in Spanish and English.
- `qang.qshots`: finite-shot audit helpers for Qiskit Aer memory, asymmetric readout confusion, qg_Z/m-qg/qga conversion, Wilson intervals and bootstrap.
- v024 chapter 74 (ES/EN): shot-based readout metrology with affine correction, verifier `tools/verify_cap74.py` and tests `tests/test_qshots.py`. Evidence is 8192 simulated Aer shots; no hardware gain is claimed.
- v024 chapter 75 (ES/EN): shot-based zero-noise extrapolation, bootstrap variance and optimal shot allocation, verifier `tools/verify_cap75.py` and tests in `tests/test_qshots.py`. Evidence is 60000 simulated Aer shots per noise level; no hardware gain is claimed.
- v024 chapter 76 (ES/EN): qang-aware compilation validated with thermal-relaxation Aer shots, readout confusion and selection against a naive duration-only compiler, verifier `tools/verify_cap76.py` and tests in `tests/test_qshots.py`. Evidence is 40000 simulated shots per candidate; no hardware gain is claimed.

## [0.23.0] - 2026-12-01

### Added (package/API)
- `qang.qspectral`: Walsh matrices and moments, `k`-local truncation, spectral masks before Born, Fourier/Chebyshev features, least-squares fitting and readout matrices.
- v023 preregistered validation program (F01-F03, chapters 70-72): spectral mask before Born against Walsh truncation after Born, Fourier against qg encoding at high frequency, and readout inversion against truncation bias.
- Artifacts: `qang/qprereg_v023.py`, `qang/qv023_fronts.py`, `examples/data/v023.prereg`, `examples/data/v023.manifest`, `tools/verify_v023.py`, `tools/verify_cap70-72.py`, tests and ES/EN chapters. Payloads freeze thresholds, seeds 176001-176003 and SHA-256 digests; all three decisions use measured ablations and negative controls.

### Changed (package/API)
- `qang.__version__`, `pyproject.toml`, `.zenodo.json` and `CITATION.cff` move to 0.23.0.
- Appendix H catalogues the new readings with explicit status: two measured gains and one `en_contra` result for qg encoding at high frequency.

### Book/docs summary
- Chapters 70-72 report contrast, delta, decision and three-level ablations with only `exact/simulado` evidence; no hardware gain is claimed.

## [0.22.0] - 2026-11-30

### Added (package/API)
- v022 preregistered validation program (chapters 66-69, T01-T04): Fisher qg/θ ratio with a sector-preserving leakage filter (T01), Hubbard-dimer T1 energy bias repaired by `sector_projector` (T02), unary-kernel Gram repair from categorical readout counts (T03), and qg-local against global gradient-variance ratio with concentration proxies (T04).
- Artifacts: `qang/qprereg_v022.py`, `qang/qv022_fronts.py`, `examples/data/v022.prereg`, `examples/data/v022.manifest`, `tools/verify_v022.py`, `tools/verify_cap66-69.py`, tests, ES/EN chapters and Appendix M. Payloads freeze `null`, `null_value`, thresholds and seeds 175001-175004; decisions use `qang.qaudit.effect_decision` with measured negative-control deltas.
- Appendix L is now published in both editions together with Appendix M; indices and `_quarto.yml` cover 69/69 chapters.

### Changed (package/API)
- `qang.__version__`, `pyproject.toml`, `.zenodo.json` and `CITATION.cff` move to 0.22.0.

### Book/docs summary
- Chapters 66-69 report contrast, `delta`, decision and three-level ablations with only `exact/simulado` evidence; no hardware gain is claimed.

## [0.21.0] - 2026-11-29

### Added
- v021 preregistered validation program (chapters 63-65, T01-T12): readout affine/sector/drag-free (qecho), QKD QBER/conservative key/Wilson coverage/intercept-resend alarm (qkd, statistics), QRNG certified entropy/block drift/Toeplitz/CHSH reporting (qrng).
- Artifacts: `qang/qprereg_v021.py`, `qang/qv021_fronts.py`, `examples/data/v021.prereg`, `examples/data/v021.manifest`, `tools/verify_v021.py`, `tools/verify_cap63-65.py`, tests, ES/EN chapters and Appendix L.
- Appendix H updated with v021 row; indices/quarto cover 65/65.

## [0.20.0] - 2026-11-29

### Added (package/API)
- `qang.qprereg_v020` and `examples/data/v020.prereg`: 12 preregistered v020 payloads T01-T12 with `direction`, `alpha=0.05`, +50 qga control, seeds and SHA-256 digests. Manifest: `examples/data/v020.manifest`; verifier: `tools/verify_v020.py`.
- `qang.qv020_fronts`: simulation fronts for Ramsey/NISQ polar metrology (T01-T04), preregistered binary audit/counts (T05-T08), and dual-rail loss/Stokes polarimetry (T09-T12). Tests: `tests/test_qprereg_v020.py`, `tests/test_qv020_fronts.py`.
- Book chapters 60-62 and Appendix K in English and Spanish, with H60.1-H62.4 ledger rows; verifiers: `tools/verify_cap60.py`, `tools/verify_cap61.py`, `tools/verify_cap62.py`.

### Changed (package/API)
- `qang.__version__`, `pyproject.toml`, `.zenodo.json` and `CITATION.cff` move to 0.20.0.

### Book/docs summary
- Expanded v019 chapters 57-59 (ES/EN) with contract maps, contrast/ablation and negative-front reading while keeping v019 preregistration artifacts frozen.
- v0.19.1 tag/release points to pure v019 commit `d907536`; v0.19.0 release remains on its existing target.

## [0.19.0] - 2026-11-29

### Added (package/API)
- `qang.qprereg_v019` and `examples/data/v019.prereg`: 26 preregistered payloads T01-T26 with an explicit `direction`, `alpha=0.05`, the +50 qga control and payload/code SHA-256 digests. Manifest: `examples/data/v019.manifest`; verifier: `tools/verify_v019.py`.
- T08 audit harness in `qang.qaudit`: `control_shift_qga`, `audit_chain`, `subbinomial_flag`, `effect_decision` and `manifest_sha256`; tests: `tests/test_qprereg_v019.py`.
- T01 hierarchical two-drift filter and interval/coverage helpers in `qang.qbayes_noniid`; T02 analytic entropy bias correction with random kept-shot counts in `qang.qestim_nonlinear`.
- Negative-front modules `qang.qdemarc_rel`, `qang.qtwostream` and `qang.qneutrino_uhe`; analytic helpers for the 20 remaining fronts in `qang.qv019_fronts`; tests: `tests/test_qresearch_v019.py` and `tests/test_qv019_fronts.py`.
- Book chapters 57-59 and Appendix J in English and Spanish, with ledger rows `H57.1`-`H59.4`; verifier: `tools/verify_cap57.py`; tests: `tests/test_qresearch_v019_ch57.py`.

### Changed (package/API)
- `qang` exports the v019 preregistration, the negative-front modules and `qv019_fronts`; the frozen v018 code digest is unchanged.
- `qang.__version__`, `pyproject.toml`, `.zenodo.json` and `CITATION.cff` move to 0.19.0.

### Book/docs summary
- Chapters 57-59 and Appendix J added in English and Spanish. They register 26 directed payloads, 20 analytic helpers and the negative fronts without any hardware claim.
- Both master indexes now cover chapters 51-59; both `_quarto.yml` files publish chapters 57-59 and Appendix J. `tools/check_indices.py` passes with 59/59 chapters per edition.
- `tools/verify_cap57.py` checks the 26 payload digests, the 12-artifact manifest, the v018 frozen digest, book anchors and the master indexes.

## [0.18.0] - 2026-11-28

### Added (package/API)
- `qang.qprereg_v018` and `examples/data/v018.prereg`: 26 preregistered payloads T01-T26 with `alpha=0.05`, +50 qga control, payload SHA-256 digests and the fixed code digest `599700e9abc781a6dfbe6c534b550e0aa55c92331e38d679e67867ab49b7cee7`. Verifier: `tools/verify_prereg_v018.py`; tests: `tests/test_qprereg_v018.py`.
- `qang.qfalsify.register_with_code` / `verify_registration_with_code` and `qang.qledger` support for bilingual `qjaxNN.qmd` chapters; the 0.17 snapshot `verify_cap32.py` remains frozen.
- Eight NumPy-only research modules for chapters 51-52: `qang.qbayes_noniid`, `qang.qestim_nonlinear`, `qang.qgeom_sector`, `qang.qconcentration`, `qang.qmitigation_alloc`, `qang.qcurvature`, `qang.qleakage_hetero`, `qang.qaudit`. Tests: `tests/test_qresearch_v018_ch51.py`, `tests/test_qresearch_v018_ch52.py`.
- Missing 0.17 verifiers `tools/verify_cap45.py`, `verify_cap46.py`, `verify_cap48.py`, `verify_cap50.py`; new verifiers `tools/verify_cap51.py`, `verify_cap52.py`, `verify_cap56.py`.

### Changed (package/API)
- `qang` exports the preregistration, ledger and research modules; `qang.__version__`, `pyproject.toml`, `.zenodo.json` and `CITATION.cff` move to 0.18.0.

### Book/docs summary
- Chapters 51-56 and Appendix I added in English and Spanish. Chapters 51-52 register eight exact submeasures; chapters 53-55 are outlines without ledger rows; chapter 56 audits the v0.18 ledger, the inherited cap-39 unresolved reference and the cap-45 `simulado` nuance.
- Both `_quarto.yml` files include chapters 51-56 and Appendix I; Appendix I lists all 26 preregistration digests.
- Structural check: `tools/check_book_api.py` reports 253 Python blocks, 1860 reviewed calls and 0 mismatches. Focused tests for chapters 51-52 and preregistration pass (15 tests).

## [0.17.0] - 2026-11-23

### Added (package/API)
- `qang.qagent` (Cap. 44): two-action agent with Born policy, exact REINFORCE gradient and Fisher information 1, closed-form gradient flow (angle as natural gradient of logit), pole/exploration-floor analysis, decision reading, and Neyman shot allocation across tools. Tests: `tests/test_qagent.py`; verifier: `tools/verify_cap44.py`.
- `qang.qrobot` (Cap. 43): one-qubit-per-joint model with joint readings/sign trap, variances `1/N` and `(cos^4+sin^4)/N` vs CRB `1/(2N)`, end-effector RMS/shot budget, real-time preflight, scalar Kalman steady state, parameter-shift in qga, and Grover query counting. Tests: `tests/test_qrobot.py`; verifier: `tools/verify_cap43.py`.
- `qang.adapters`: lazy-import adapters for PennyLane (`qnode_qg_z`), Cirq (`qg_z_from_result`), TensorCircuit-NG (`qg_z_from_circuit`, duck-typed), and Dynamiqs/jaxquantum states (`qg_z_from_state`, NumPy path; real SDKs not required for core test). Tests: `tests/test_adapters.py`; verifier: `tools/verify_backend_invariance.py`.
- `qang.sectors.stabilizer_shot_budget`: exact 0/1 knapsack for symmetry-check selection under fixed shot/depth budget (arXiv:2607.01072 vocabulary). Tests: `tests/test_sectors.py`; verifier: `tools/verify_stabilizer_budget.py`. Status: `sin_verificar` (not compared against a device noise model).

### Changed (package/API)
- `qang.measures`: `min_area`, `pole_damped`, and `filter_zne` reclassified `ganancia -> mixta`; added `stabilizer_budget` (`sin_verificar`).
- `qang.qrng`: docfix in `shots_for_certified_hmin`.
- `tests/test_measures.py`: `test_code_paths_resolve` skips catalog entries whose optional extra is not installed.
- Tooling/CI support: adapter/tensorcircuit/invariance checks and book parity/export/arch/sync utilities updated or added.

### Book/docs summary
- Normalized chapters 1–44 and appendices A–H (ES/EN): analysis dates, section sources, reproducible validation; Appendix H / `qang-update-39` markers preserved.
- Appendices/ledger refreshed for chapters 7–44: 204 rows (164 exact, 18 unverified, 8 against, 5 tested on hardware, 3 no gain, 2 mixed, 4 not adopted, 0 measured gain); Cap. 43–44 and related references/outline updates included.

## [0.16.0] - 2026-11-16

### Added
- `qang.qstring` (Cap. 42): light-cone bosonic string counting (d_N, D=26, 576=299+276+1), the level as a weighted Hamming weight with a linear Z reading and its T1 filter, T-duality of the compactified boson (spectrum invariant at six radii; 576 -> 676 massless states at the self-dual radius), and the Luttinger parameter of an XXZ ring read from one Z histogram (SciPy lazily); `tools/verify_cap42.py`; 5 tests; 10 Appendix H rows (`mixed`: `luttinger_block_variance`; `not adopted`: `string_physics_claims`).
- Cap. 34 §34.13 and `qang.qlimits`: single-basis no-go (`diagonal_twin`), purity range from a Z distribution
  (`purity_range_from_z`), `total_correlation_z`, `relative_entropy_coherence_z`, two-setting witness for the 3-qubit path
  (`witness_path`, `witness_radius`), shot budgets (`hoeffding_shots`, `sufficient_shots_entropy`), plug-in C_Z bias
  (`plugin_cz_bias_uniform`, `plugin_study_uniform`), and the dephasing / amplitude-damping counterexamples. Checks in
  `tools/verify_cap34.py` [8]–[12]; 9 new Appendix H rows (`against`: `cz_not_entanglement`, `hz_not_witness`).

### Changed
- `qang.multiqubit` docstrings no longer call the joint/marginal entropy gap or C_Z an entanglement witness: it is a signature
  only for globally pure states with von Neumann marginals; no function of the Z distribution certifies entanglement.
- CI matrix Python 3.11–3.13 plus a core-only job (3.9/3.10); SDK floors `qiskit>=2.6`, `qiskit-aer>=0.18`, `cirq>=1.7`.

## [0.15.0] - 2026-11-16

### Added
- Book rewrite, chapters 7–41 (Spanish with English abstracts, `book/cap07_*.md` … `book/cap41_*.md`, each dated), numbering
  shifted by three from the old outline (new chapters 7–9 inserted; `BOOK_OUTLINE.md` now lists 41 chapters). Each chapter
  has a "sin qang vs con qang" table (m-qg and probabilities), a JAX block (`jax<0.9`), a verifier and its pytest block.
  Modules (JAX, optional, `qang/`): `qan` (7), `qdist` (8), `qfisher` (9), `qgeom` (10), `qmetro` (11), `qneutrino` (12–13),
  `qmajorana` (14), `qtele` (15), `qdualrail` (16), `qctc` (17), `qscramble` (18), `qdemarc` (19), `qkd` (20), `qrng` (21),
  `qbattery` (22), `qweightqnn` (23), `qsymfilter` (24), `qecho` (25), `qkernels` (26), `qdynamics` (27), `qchem` (28),
  `qecc` (29), `qchar` (30), `qfalsify` (31), `qledger` (32), `qcft` (33; added chapter on the c=1 free-boson CFT, scope and limits
  versus string theory), `qlimits` (34), `qgarnet` (35), `qarch` (36), `qnano` (37), `qtransv` (38), `qintegr` (39), `qanti` (40), `qtimeloop` (41). Verifiers `tools/verify_cap07.py` … `tools/verify_cap41.py`; `tools/make_qjax_qmd.py` builds `book/es/qjaxNN.qmd`; tests `tests/test_qan.py`, `test_qdist.py`, `test_qfisher.py`,
  `test_qgeom.py`, `test_qmetro.py`, `test_qneutrino_vacuum.py`, `test_qneutrino_matter.py`, `test_qmajorana.py`,
  `test_qtele.py`, `test_qdualrail.py`, `test_qctc.py`, `test_qscramble.py`, `test_qdemarc.py`, `test_qkd.py`,
  `test_qrng.py`, `test_qbattery.py`, `test_qweightqnn.py`, `test_qsymfilter.py`, `test_qecho.py`, `test_qkernels.py`,
  `test_qdynamics.py`, `test_qchem.py`, `test_qecc.py`, `test_qchar.py`, `test_qfalsify.py`, `test_qledger.py`, `test_qcft.py`, `test_qlimits.py`, `test_qgarnet.py`, `test_qarch.py`, `test_qnano.py`, `test_qtransv.py`, `test_qintegr.py`, `test_qanti.py`, `test_qtimeloop.py` (see `pytest` for the count). Statuses follow `qang.measures`: negative findings kept (GHZ no gain under Markovian
  dephasing, flat qg_Z descent against, unit change does not mitigate barren plateaus or kernel concentration, PQC out of
  scope, P-CTC existence unverified, local readings blind to the central charge). `tools/stamp_dates.py` writes the bilingual
  last-modified date under every chapter title of `book/es` and `book/en`.
- Derived quantities of the reading (book, chapter 1, section "Magnitudes derivadas"), from the author's treatise
  formulation: `qang.probability.quantum_snr` (qg_SNR = |qg_Z|/sqrt(1 - qg_Z^2)), `shots_for_sign`,
  `information_curvature` (qg_kappa = -d^2 qg_S/d qg_Z^2 = 1/(ln 2 (1 - qg_Z^2)), the Fisher information about qg_Z in
  bits; not the pulse curvature kappa_qg) and `dissipative_deficit` (qg_tau = sqrt(1 - r^2)); `qang.algebra.geodesic_distance`
  (qg_L = |theta1 - theta2|/2), `chebyshev_trajectory` and `grover_fisher_information`. Tests in
  `tests/test_probability.py` and `tests/test_algebra.py`.
- `qang.integrations.jax`: the qga scale, the derived quantities and the qg algebra of chapters 1–3 as `jax.numpy`
  functions (jit, grad and vmap), checked against their NumPy counterparts, and `curvature_damped_update`, the step the
  treatise proposes with qg_kappa. `tools/bench_jax_curvature_step.py` measures it: it removes the divergence of plain
  gradient descent on qg_Z near the poles and matches plain gradient descent on theta step for step (they are the same
  to first order), so it brings no gain over optimizing the qang angle.
- `qang.measures` (book, appendix H): the catalogue of qang sub-measures, 52 entries in seven families (chapters 1–35 and appendix G), each with its
  definition, the standard quantity it equals, the decision it improves, a status (exact, measured gain, tested on
  hardware, mixed, no gain, against, unverified, not adopted) and its evidence. `tools/make_apendice_h.py` writes
  appendix H in Spanish and English from it; tests in `tests/test_measures.py`.
- README: Qiskit Ecosystem badge (qang joined the Qiskit Ecosystem, Qiskit/ecosystem#1419).

### Changed
- Book, chapters 1–3 (Spanish and English) extended to the treatise formulation: a new section on the derived
  quantities (chapter 1), the capacity curvature and the area-only dissipative deficit of a gate (chapter 2), and the
  geodesic distance, the SNR/curvature table of the Grover trajectory and the visibility limit of amplitude estimation
  read as qg_tau (chapter 3). `tools/verify_cap01.py`, `verify_cap02.py` and `verify_cap03.py` check every new claim.

### Fixed
- CI (`.github/workflows/book.yml`): `GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}` in the "Set up Quarto with TinyTeX" step, so the
  TinyTeX release lookup no longer fails with HTTP 403.
- `qang.qchar` (chapter 30) no longer imports SciPy at module level: the core depends on NumPy only. Found by the chapter 36 audit
  (`qang.qarch`, `tools/verify_cap36.py`); `verify_cap30.py` and its tests give the same numbers.

## [0.14.0] - 2026-11-02

### Added
- `qang.qga` (book, chapter 1, section "La escala angular"): the angular qang of the *Geometric and Dimensional
  Foundation of the Qang System*, 1 turn = 1000 qga = 10^6 m-qga. `radians_from_qga` / `qga_from_radians`,
  `degrees_from_qga` / `qga_from_degrees`, `p0_from_qga` / `qga_from_p0`, `milliqang_from_qga` / `qga_from_milliqang`,
  `azimuth_qga`, `angle_sigma_qga`, `fubini_study_metric_qga`, `cone_phase_qga` and the constants `QGA_PER_TURN`,
  `MILLI_QGA_PER_QGA`, `FISHER_PER_QGA2`. Standard library only; tests in `tests/test_qga.py`.
- Book check scripts for the qga additions: `tools/verify_cap03.py` … `tools/verify_cap08.py` and
  `tools/verify_qga_lecturas.py`; `tools/verify_cap01.py` and `tools/verify_cap02.py` extended.

### Changed
- The milli-qang keeps its meaning: m-qg is the reading 1000·qg_Z, not an angle (documented in `qang.probability`,
  `qang.qga` and the README). The angle scale is named qga so the two never share a symbol.
- The book (chapters 1–24, 30–34, appendices A–B, Spanish and English) gives angles in qga where it helps. Chapter 1
  corrects three claims of the source document (p0 = 0.5 at 250 qga, not 125; curvature 4, not 1; the factor 2 in
  P_rest) and writes its relativistic and antimatter extension as an unverified proposal.
- `tools/make_appendices.py` checks the qga sentences of appendices A and B when it regenerates them.

### Fixed
- Book, chapter 10: P(anti-nu_mu -> anti-nu_e) in vacuum, inverted ordering, 1300 km, 2.6 GeV is 0.038, not 0.039.

## [0.13.1] - 2026-10-25

### Added
- `qang.iqm` (book, chapter 31): what `qang.ibm` does, for IQM devices. `readout_errors` from a fake backend's
  error profile, `pole_circuits` / `readout_from_poles` for a real device, `iqm_qg` (raw, readout-corrected,
  filtered and filtered-after-correction qg_Z from `IQMBackend.run` counts), `predict_kept_fraction`, `best_chain`
  and `check_weight` (the weight pass on the logical circuit). Extra `qang[iqm]` (its own environment).
  Free rehearsal in `examples/iqm_readout_chain_qg.py`; tests in `tests/test_iqm.py`.

### Changed
- README: what is new in 0.13.1, the book (35 chapters, appendices A–F, Spanish and English, with its site), the IQM
  Garnet runs (§165, §168), the upstream proposals posted from chapter 35, every module in the module table, the
  `qang[iqm]` extra and the current test count.
- The book's Appendix D takes its version from `qang.__version__` instead of a fixed string.

## [0.13.0] - 2026-10-25

### Added
- `qang.integrations` (book, chapter 35): qang as a module inside other libraries, one submodule per library, each
  imported only on demand and tested (`tests/test_integrations.py`, skipped when the library is absent):
  `mitiq` (qg readings of `MeasurementResult`, weight post-selection as a float executor, ZNE of filtered readings,
  the chapter 21 filter rule), `qiskit_experiments` (`HeraldedReadout`, the §31 closed form that separates thermal
  population from readout error), `qiskit_dynamics` (pulse-level qg readings and the pulse-area reading),
  `qutip` (qg readings of `Qobj` and `mesolve` results, the filter on density matrices, equal-T1 collapse
  operators), `stim` (detector, observable, measurement and decoded logical readings in qg), `sklearn`
  (`WeightQNNClassifier`, `MultiClassQNNClassifier`), `jax` (jit/grad-able readings and filtered readout),
  `torch` (`WeightQNNTorch`, a PennyLane `TorchLayer` with the filtered readout), and `qibo`, `pytket`, `braket`,
  `cudaq` (the qang rotation and the canonical, filtered readout on each SDK).
- Extras `mitiq`, `experiments`, `dynamics`, `qutip`, `stim`, `sklearn`, `jax`, `torch`, `qibo`, `pytket`, `braket`,
  `cudaq` and `integrations`. Known constraints: qiskit-dynamics 0.6 requires `qiskit<=1.3`; PennyLane 0.45 needs
  `jax<0.9`; amazon-braket-sdk pins `cloudpickle==2.2.1` while recent joblib needs `>=3.0`.

### Added
- `qang.algebra` (§166): the universal single-qubit gate as an algebraic function of qg_Z (`u3_qang`), its
  phase-free transition matrix, the Householder reflector and Grover diffuser in qg, the transition probability between
  two qg states, and the qudit generalization of qg_Z through the Cartan subalgebra of su(d).
- `qang.probability` (§167): the qang probability equation and the milli-qang. The four exact readings of one
  probability (`readings_from_p0`), milli-qang conversions, the local size of one m-qg in angle and at the poles,
  shot-noise resolution in m-qg (`shot_noise_milliqang`, `shots_for_resolution`), the §160 pulse budget in m-qg,
  Wootters' statistical distance for several outcomes, and `analyze(k0, n)`, every reading with its interval.
- Book chapter 1 (ES/EN) rewritten as the foundation: definition, milli-qang theory and the probability equation,
  with five figures generated by `tools/make_cap01_figures.py`; chapters 2-4 grounded on that base (the gate as a
  probability equation, the transition probability's qang angle, Haar uniform in m-qg, intervals and shot plans in
  m-qg) with four figures from `tools/make_cap02_04_figures.py`; Part XI (chapter 33, nanoquantum) added to the outline.
- Book chapter 5 (ES/EN) written on the chapter 1 base (the probability equation with a radius, the deficit as
  4p0(1 - p0), direction apart from the radius, duality), with three figures from `tools/make_cap05_figures.py`;
  outline of chapters 6-11 redefined around the probability equation, chapter 8 now opens with Fisher geometry.
- Book chapter 6 (ES/EN), polarization on the chapter 1 base (Malus's law as the probability equation, Stokes
  parameters as qg values, photon-counting polarimetry), with three figures from `tools/make_cap06_figures.py`.
- `examples/iqm_milliqang_qg.py` (§168): the milli-qang on IQM Garnet, pre-registered; M1, M3, M4 pass, M2 fails.
  An X gate costs 1.64 m-qg, linearly in the number of gates; intermediate R_y angles read 16-55 m-qg off.
- Book: chapter 1 gains "Scope and limits of the base" with the §168 hardware result and figure; chapter 7
  (ES/EN), geometric phases on the chapter 1 base, with two figures from `tools/make_cap07_figures.py`.
### Fixed
- `tests/test_geometric.py`: the cone-phase test compares on the circle, so +pi and -pi agree on the equator.

## [0.12.0] - 2026-10-17

### Added
- Notebooks `qang_qpon_teleport` and `qang_methods` (English and Spanish, with outputs); §163 added to
  `qang_neutrinos` (EN/ES). Neutrino paper `manuscript/qang_neutrinos.pdf` (Spanish: `qang_neutrinos_es.pdf`),
  built by `tools/make_neutrino_paper.py`; `docs/RESUMEN_PUNTOS_QANG.md`.
- `qang.postselection` (§164): postselected closed timelike curves (P-CTC: success cos²(φ/2), whose qang angle is φ;
  the paradoxical branch suppressed) and the Hayden–Preskill/Yoshida–Kitaev black-hole decoder with a scrambling
  Clifford (`find_scrambler`, `yk_decoder_circuit`). `examples/postselection_ctc_blackhole_qg.py`: the decoder recovers
  the message (fidelity 0.55–0.74, success ≈ 1/4) on three device models; H2, H3 pass; C1–C3, H1 fail, mostly narrowly.
- `qang.channels` and `qang.varqte` (§162): every single-qubit channel as an affine map of the qg vector
  (`bloch_affine`, amplitude and phase damping, depolarizing, T1/T2 relaxation), and McLachlan variational time
  evolution with a fixed-depth weight-preserving ansatz. `examples/varqte_kraus_qg.py`: at t = 2 the variational
  circuit beats the best Trotter circuit on three device models; V2–V5 pass, V1 fails (late-time fidelity 0.934).
- `qang.neutrino` (§163): `NUFIT_IO` (inverted ordering), `pmns_majorana`, `majorana_invisible`, `majorana_circuit`,
  `masses`, `m_bb` (neutrinoless double beta decay), and the 3+1 sterile model (`sterile_mixing`,
  `sterile_probabilities`, `sterile_circuit`, 4 qubits, weight 1). `examples/neutrino_ordering_majorana_sterile_qg.py`:
  the ordering is read through matter on three device models, Majorana phases change no probability (the transpiler
  deletes them), the sterile dip is found with a 5.5× filter gain. O1, O2, S1–S3 pass; O3 fails.
- `qang.pulse_area` (§160): the minimal-area rule for fractional gates (RX period 2π, RZZ/RXX/RYY period π via virtual
  Paulis), `minimal_area_circuit` (unitary preserved), the qg damping cos θ e^(−θ²σ²/2) and the sensitivity −sin θ.
  `examples/pulse_area_qg.py`: on a QAOA model with area-proportional errors the error follows the area; P1–P3 pass, P4
  fails (the period-π gain over a 2π wrap is 1.14×).
- `qang.kernels` (§161): the weight-1 fidelity kernel (x·y)² from the inversion test, with raw, filtered and
  diagonal-normalized Gram matrices and the kernel-target alignment. `examples/quantum_kernel_qg.py` (QSVC, breast
  cancer, three device noise models): the qg filter repairs the Gram matrix 2.4–6× and beats the diagonal
  normalization without its 80 extra circuits; accuracy barely moves. K1, K5 pass; K2–K4 fail.

## [0.11.0] - 2026-10-17

### Added
- `qang.fisher` (§159): Fisher information per shot (1 in the angle, 1/(1 − qg²) in qg_Z), the two-evaluation bound of
  shift rules in any coordinate (`indistinguishable_pair`), a real RY + CZ ansatz whose metric diagonal is exactly 1/4,
  and the block-diagonal Fubini–Study metric from qg_Y correlators (`block_metric_from_counts`).
  `examples/fisher_natural_gradient_qg.py` (TFIM n = 4): descent in qg coordinates never converges, the qg_YY block
  metric speeds descent up 1.3×, the full metric 4.6×. V1, G1, G3, G4 pass; G2 fails.
- `qang.qpon` (§157, §158): teleportation through a quantum passive optical network (fibre + 1:N splitter), discrete
  variables. Closed forms tan α* = √η/κ, F* = (2 + η/κ)/3, qg_Z* = (κ² − η)/(κ² + η) for the non-assisted (κ = 1) and
  assisted (the other users herald, a sector filter) protocols; `teleport_circuit` (5 qubits). `fidelity_from_correlators`:
  F = (3 + qg_XX − qg_YY + qg_ZZ)/6 from the resource alone. `dual_rail_teleport_circuit` (8 qubits, photon-number
  conserving): the qg filter heralds every loss. `examples/qpon_teleport_qg.py`: Q1–Q4, Q6 pass, Q5 fails where F* = 1.
  `examples/qpon_teleport_dual_rail_qg.py`: only B4 passes; false heralds (3–6% at 20 km) make the filtered dual-rail F
  fall with distance, yet at 20 km it beats the noiseless single-rail optimum on FakeTorino and FakeFez (post hoc).
- `notebooks/qang_quantum_numbers.ipynb` (English) and `qang_quantum_numbers_es.ipynb` (Spanish): §155 (m_s, m_l,
  l and n read with qang; qang angle vs vector-model angle; the weight filter as the m_l = 0 projection under
  FakeTorino noise) and §153 (Λ as a third filter on LiH, FakeTorino, 4000 shots per group), with outputs.
- `qang.neutrino.solar_circuit`, `solar_p2`, `solar_p2_exact`, `solar_pee_adiabatic`, `solar_pee_from_p2`,
  `solar_slab_unitaries` (§156): solar neutrinos, the adiabatic MSW conversion with two effective flavours, read in
  the vacuum mass basis (P_ee linear in qg_Z of the nu_2 qubit), as a weight-1 slab circuit, a one-qubit circuit or
  one compiled RBS. `examples/neutrino_solar_qg.py`: S1–S6 pass; the filter gains 1.9–2.3× on the slab circuit, but
  the compiled one-rotation circuit beats it even unfiltered, because the observable is a population.
- `notebooks/qang_neutrinos.ipynb` (English) and `notebooks/qang_neutrinos_es.ipynb` (Spanish): §151, §152, §154 and
  §156 on FakeBrisbane and FakeTorino, raw against filtered read-out, saved with outputs (about 5 minutes).
- `qang.ibm.add_static_zz` (§150): always-on ZZ crosstalk on every used coupling-map edge, with phases from the
  calibrated layer durations. `examples/ibm_static_zz_qg.py`: at 15 kHz the filter still removes 32-60% of the added
  error (ZZ acts partly inside native gate decompositions) and the filtered error grows by 14-38%. Z1, Z4 pass; Z2, Z3
  fail.
- `notebooks/qang_ibm_recent.ipynb`: a short runnable version of §145–§150 (coherent and always-on ZZ, PCA
  spectrum, XY Trotter and quantum walk, XXZ with 1–3 excitations, swap vs inversion test) on FakeBrisbane and
  FakeTorino, raw against filtered read-out, saved with outputs (about 15 minutes on a laptop CPU).
- `qang.angular` (§155): the quantum numbers n, l, m_l, m_s in qg terms. m is the Hamming weight of a symmetric
  register (the weight filter is the m projection), ⟨J²⟩ = Σ⟨SWAP_ij⟩ + n(4−n)/4 gives l from qg values of SWAP,
  and a hydrogen shell n is two spins (n−1)/2. `examples/quantum_numbers_qg.py` reads each number with qang on
  sampled circuits.
- `qang.neutrino.collective_mass_hamiltonian`, `collective_exact`, `collective_trotter_circuit`,
  `mass_sector_probabilities` and `qang.sectors.reweight_sectors` (§154): collective neutrino oscillations, where
  the conserved number is the mass number, not the flavour number; the filter for a known distribution over weight
  sectors. `examples/neutrino_collective_qg.py`: pre-registered C1–C7 all fail (the Trotter error exceeds the
  noise); post-hoc against the noiseless circuit the filter gains 2.2–2.8× and reweighting 1.6–1.7×.
- `examples/lih_lambda_filter_qg.py` and `tools/make_lih_lambda_hamiltonian.py` (§153): LiH with complex π±
  orbitals, so Λ (the molecular m_l) is diagonal and filterable shot by shot. L1–L3, L5, L6 pass, L4 fails: Λ reaches
  28 off-diagonal groups and discards 4–10% of their shots, but their error barely moves (it checks the π qubits,
  the error sits on the σ qubits).

## [0.10.0] - 2026-10-13

### Added
- `qang.ibm.unary_overlap_circuit`, `swap_test_circuit`, `overlap_fidelity`, `swap_test_fidelity` (§149): the fidelity
  of two unary states by the inversion test (n qubits, weight-preserving) and by the swap test (2n + 1 qubits, filter on
  the data registers). `examples/ibm_swap_test_qg.py`: on six IBM device noise models the filter cuts the inversion-test
  error 3.8-11.2x and the swap-test error only 1.4-1.8x (the answer is on the ancilla, outside the symmetry); a
  fidelity classifier keeps its noiseless score. S1-S5 pass.

### Fixed
- `qang.ibm.WeightPreservationCheck`: an X gate counts as state preparation when it is the first operation on its
  qubit, independently of the order in which the DAG lists gates on other qubits (a second-order Trotter circuit with
  two excitations was reported as not weight-preserving, §148).
- `qang.ibm.readout_inverse_distribution`: qubits whose readout cannot be inverted (contrast below 0.05, e.g. a qubit
  published as always reading 1) are left uncorrected and reported in `ibm_qg(...)["uncorrectable_qubits"]` instead of
  raising a singular-matrix error (found on FakeCusco, §144).

### Added
- `qang.ibm.xxz_trotter`, `xxz_exact_occupations` (§148): Trotter circuits (first and second order) of the
  interacting XXZ chain with any number of excitations, one two-qubit gate per bond, and its exact dynamics.
  `examples/ibm_xxz_many_body_qg.py`: on 21 IBM device noise models the filter's benefit falls from 5.6x with one
  excitation to 2.6x with two or three; K2-K4 pass, K1 fails on one of 63 cases (FakeKyoto at half filling).
- `qang.ibm.xy_trotter`, `xy_exact_occupations`, `occupations` (§147): first-order Trotter circuits of the XY chain
  (weight-preserving, so the filter applies) and its exact single-excitation dynamics.
  `examples/ibm_trotter_walk_qg.py`: on 21 IBM device noise models the filter halves the best Trotter-simulation error
  and moves the optimal number of Trotter steps deeper (16 of 21); in a quantum walk it turns a raw spreading
  indistinguishable from a classical walk (exponent 0.87) into ballistic spreading (1.84). Five of six predictions pass.
- `qang.ibm.unary_loader`, `unary_orthogonal`, `pca_rotation`, `unary_spectrum` (§146): data loading and real
  orthogonal rotations on the weight-1 sector with nearest-neighbour RBS gates, and a PCA spectrum read from it.
  `examples/ibm_pca_spectrum_qg.py`: on 21 IBM device noise models the filter + readout cut the spectrum error 4.6x
  (median) and order all five eigenvalues on 18 of 21 (raw: 13). V1-V4 pass.
- `examples/ibm_coherent_zz_qg.py` (§145): a coherent conditional-phase error on every native two-qubit gate; it is
  partly caught by the filter (it acts inside the native decomposition) and hurts most on CZ devices. X1-X3 fail.
- `examples/ibm_fleet_qg.py` (§144): the filter on 18 more IBM device noise models; 2.4-8.9x lower qg_Z error on all
  17 that ran (F1-F3 fail as written: one crash, and the filter alone is best on 7).
- `qang.ibm.plan_shots` (§143): shots and estimated QPU seconds for a target precision of the filtered qg_Z; the plan
  met a 0.02 target on three device noise models (P1 passes; P2, per-qubit prediction, fails near the poles).
- `qang.ibm.fold_two_qubit_gates`, `zne_qg` (§142): zero-noise extrapolation by local folding that stacks with the qg
  filter; filter + ZNE gives the lowest qg_Z errors so far (0.011-0.015). Z2 passes; Z1, Z3 fail.
- `qang.ibm.best_layout` (§141): scores the default layout and chains on the circuit that will run (routing
  included); `run_qnn(layout="best")` uses it (`"best_chain"` keeps the §139 behaviour). R1, R2 pass; R3 fails by one
  input.

## [0.9.0] - 2026-10-13

Release of §137–§140: qang on IBM Quantum and in Qiskit. `qang.ibm` reads qg quantities from IBM devices through IBM
Runtime (a transpiler pass for weight conservation, calibrated readout correction, Sampler and Estimator read-outs,
kept-fraction prediction and qubit selection, and the weight-conserving QNN as one parameterized job);
`qang.qiskit_ml` puts the QNN inside qiskit-machine-learning as a `SamplerQNN`.

### Added
- `qang.qiskit_ml` (§140): qang's QNN as a qiskit-machine-learning `SamplerQNN` (`qang_sampler_qnn`, `loader_inputs`,
  `qg_features`, `QangQNNClassifier`), with a workaround for the 0.9.1 layout read-out; optional extra `[ml]`.
  `examples/qiskit_ml_qnn_qg.py`: S1-S3 pass.
- `qang.ibm` (§139): `qnn_template`, `qnn_parameter_values`, `run_qnn`: the weight-conserving QNN as one
  parameterized job on IBM; `examples/ibm_qnn_qg.py` (Q1, Q3 pass; Q2 fails by one input).
  `docs/ibm_quickstart.md`: qang on IBM Quantum in five steps.
- `qang.ibm` (§138): `estimator_qg` (qg_Z and filtered qg_Z from an IBM Runtime Estimator), `predict_kept_fraction`
  (kept fraction from calibration, with a mixed-state floor), `linear_chains` and `best_chain` (choose the physical
  qubits). `examples/ibm_layout_qg.py`: best_chain keeps 6-17 points more shots than Qiskit's default layout
  (L2, L3 pass; L1 fails: the raw prediction is low).
- `qang.ibm` (§137): `WeightPreservationCheck` transpiler analysis pass (is the qg filter applicable, and on which
  sector), `readout_errors` from the device calibration, `readout_inverse_distribution`, and `ibm_qg` (raw,
  readout-corrected, filtered and filtered-after-readout qg_Z from an IBM Runtime Sampler result).
  `examples/ibm_runtime_qg.py`: on three IBM fake backends the filter plus readout correction cuts the qg_Z error
  from 0.065-0.104 to 0.013-0.022 (M1-M3 pass).

## [0.8.0] - 2026-10-12

Release of §128–§136. qang now reads results from every major SDK with one qubit order (`qang.interop`: Qiskit,
Cirq, PennyLane, Braket, pytket), supports the Qiskit V2 primitives (SamplerV2 sweeps and filtered EstimatorV2
observables), gives a differentiable filtered read-out in PennyLane and adds `qang.qsp` (quantum signal processing in
qg terms). The QNN noise studies locate the remaining kept-fraction gap on the IBM Torino noise model in dephasing
inside the gates (§132–§133). The IonQ Forte-1 hardware run (§128) is prepared and rehearsed, not yet submitted.

### Added
- Qiskit primitives and PennyLane (§131): `interop.sampler_qg` (qg_Z profile, filtered profile and kept fraction for
  every parameter set of a SamplerV2 pub), `interop.qg_z_observables`, `interop.filtered_observables` and
  `interop.estimator_filtered_qg` (the filtered read-out as EstimatorV2 observables P_w and P_w Z_i);
  `pennylane_gate.filtered_qg_z`, `kept_fraction` and `qg_z_from_probs` on `qml.probs()`, differentiable.
- `examples/wqsp_kan_parity_qg.py` (§136): odd + even QSP activations reach 182/189 (P1 passes, P2 fails).
- `examples/wqsp_kan_qg.py` (§135): WQSP activations in a one-layer KAN; 179/189 with 17 parameters, same as standard
  QSP with 21 (K3 passes; K1, K2 fail); activations of odd total weight are odd functions.
- `qang.qsp` (§134): QSP and weighted QSP with the signal in qg terms, Hadamard-test read-out as qg_Z, phase fitting
  in the linear or arcsine scale, PennyLane ops. `examples/qsp_arcsine_fit_qg.py`: the arcsine fit is slightly but
  consistently better (Q1, Q3 pass; Q2, Q4 fail). `interop.joint_qg_s_se`: standard error of the register entropy.
- `examples/qnn_ingate_dephasing_qg.py` (§133): pure dephasing inside each RBS, twirled into a per-qubit
  depolarizing channel. Torino's kept fraction is now predicted within 0.012 (0.059 in §129); D1, D4 pass; D2, D3
  fail on brisbane.
- `examples/qnn_torino_residual_qg.py` (§132): channel-by-channel kept fraction, Aer vs qang's simulator, with a
  single-qubit gate channel added. T1, T4 pass; T2, T3 fail. Post hoc: the torino residual is pure dephasing during
  the gates, which changes the Hamming weight inside an RBS decomposition.
- `qang.interop` (§130): one canonical qubit order (qubit 0 first) for Qiskit counts and BitArray, cirq.Result,
  PennyLane qml.counts, Braket and pytket results; per-qubit qg_Z with errors, the qg filter and the register entropy
  on any of them. `qang.qiskit_gate.append_rqang_parameter` (qg_Z gate with a Qiskit Parameter) and
  `qang.cirq_gate.rqang_symbol` (sympy symbol). `examples/interop_sdks_qg.py`: the same W-state read-out from Qiskit,
  Cirq and PennyLane.
- `examples/ionq_qpu_h2_qg.py` (§128): H2 with the qg filter on IonQ Forte-1, submit / status / fetch / rehearse;
  predictions H1-H4 pre-registered; rehearsal on the forte-1 noise model passes; hardware submission pending (the
  IonQ project does not have qpu.forte-1 enabled).
- `examples/qnn_readout_error_qg.py` (§129): per-qubit readout error in the QNN simulator closes the kept-fraction
  gap of §124 on brisbane and sherbrooke (within 0.006); torino keeps half of it; K2, K3 pass, K1 fails.

## [0.7.0] - 2026-10-12

Release of §123–§127. Three new modules, all NumPy or standard library only: `qang.proportions` (the qang angle as the
classical arcsine transformation of any binomial proportion), `qang.clock_comparison` (the differential phase of two
clocks from the ellipse of their qg pairs) and `qang.complementarity` (wave-particle duality as the Bloch radius and
entropic uncertainty with qg_S). §124 adds the published two-qubit gate errors to the QNN training simulator: on the
IBM device noise models noiseless training plus the filter stays the best pipeline. The QML note (EN/ES, PDF and Word)
covers §124. The paper cites the classical sources of the arcsine transformation. A plan for the first real-device run
on the IBM Open Plan and a plan for three separate results papers are added.

### Added
- `qang.clock_comparison` (§126): differential phase of two clocks from the ellipse of their qg pairs, with
  shot-noise-corrected squares; `examples/clock_redshift_qg.py` (gravitational redshift of two Sr clocks): G1-G4 pass.
- `qang.complementarity` (§127): wave-particle duality as the Bloch radius (P^2 + V^2 = r^2) and entropic uncertainty
  qg_S(Z) + qg_S(X) >= 1 + S(rho); `examples/complementarity_qg.py`: U1, U2, U4 pass, U3 fails (threshold below the
  Monte Carlo resolution).
- README: "The idea in one figure" (`examples/unit_circle_qg.py`, unit circle to qg_Z, p0 and qg_S).
- `examples/qnn_gate_noise_qg.py` (§124): two-qubit depolarizing gate errors from the published calibration in qang's
  simulator; R3 passes, R1, R2, R4, R5 fail (gate-aware training does not beat noiseless training plus the filter; the
  simulator overestimates the kept fraction by 0.03-0.12).
- `docs/IBM_RUN_PLAN.md`: plan for the first real-device run on the IBM Open Plan (§86 and §88, about two QPU minutes).
- `manuscript/PAPERS_PLAN.md`: three separate results papers (QNN under device noise, proportions, real-device
  characterization).
- `qang.proportions` (§125): the qang angle as the classical arcsine transformation of a proportion
  (theta = pi - 2 arcsin sqrt(p)); Anscombe-corrected angles, intervals on the angle, Cohen's h and two-sample
  comparisons for any proportion. `examples/proportions_angular_qg.py`: S1, S2, S4 pass, S3 fails (exact binomial
  sums); illustration with COMPR.AR 2020 data. The paper cites Bartlett (1947), Anscombe (1948), Freeman & Tukey
  (1950) and Cohen (1988) for this connection.
- QML notebooks (EN/ES): section 17, the pull-free readout with and without qang (§123); QML note with §123.
- `examples/qnn_pull_free_qg.py` (§123): a pull-free multiclass readout (bias-free, linear in the excitation
  probabilities) whose raw decisions equal the filtered ones exactly; P1-P5 pass (+28.5 points without the filter, no
  noiseless cost).

## [0.6.19] - 2026-10-06

Release of §119–§122. On IBM device noise models, where gate errors dominate, noiseless training plus the filter is
the best pipeline: neither a calibration from the published T1/T2 (§119) nor one measured on the device itself (§120)
beats it. F7: without the filter the raw multiclass logits are exactly K L + (1 - K) v, a constant pull set by
training that explains the seed-to-seed loss (§121). The dephasing results of §118 hold at 8 qubits (§122). The QML
Colab notebooks (EN/ES) gain sections 15-16 and the QML note (EN/ES, PDF and Word) covers §119-§122. The AI-tools
section was removed from the manuscripts.

### Added
- QML notebooks (EN/ES): section 16, F7 and the seed-to-seed pull without qang (§121); notes on §120 and §122 in
  sections 15 and 14; QML note (EN/ES, PDF and Word) with §120-§122.
- `examples/qnn_dephasing_zne_8q_qg.py` (§122): dephasing with the filter plus ZNE at 8 qubits; Y1-Y5 pass (the 5-qubit
  picture of §118 holds).
- `examples/qnn_seed_spread_qg.py` (§121): F7, the raw multiclass logits are K L + (1 - K) v; a pull index predicts
  the seed-to-seed loss without qang (Spearman 0.98 / 0.65); V1, V2, V4, V5 pass; V3 fails.
- `examples/qnn_device_calibration_qg.py` (§120): calibration from the device (echo-aware training, readout refit on
  device data); G1-G5 fail: neither beats noiseless training plus the filter on IBM noise models.
- QML notebooks (EN/ES): section 15, the whole pipeline on the FakeBrisbane noise model (Qiskit/Aer): clean and
  T1/T2-calibrated training, filter and echo, accuracy and decision error with and without qang; QML note with §119.
- `examples/qnn_full_pipeline_qg.py` (§119): calibrated training with qang (from published T1/T2) plus filter and echo
  on the IBM fake backends; K1-K4 fail: gate errors dominate, the filter alone gives 0.958 -> 0.972 and calibrated
  training adds nothing there.

## [0.6.18] - 2026-10-05

Release of §114–§118: the two noises the filter cannot remove alone are now corrected. F5: the filtered readout
depends only on the ratios of the decay rates, so training with qang under the calibrated T1s corrects unequal T1
(within 0.5 points of noiseless, insensitive to a 10% calibration error, robust to a common T1 drift at weight 2).
F6: with equal T1 the filtered readout equals the dephasing-only readout, so zero-noise extrapolation of the filtered
features removes most of the dephasing bias (with enough shots) and noise-aware training with the filter recovers the
noiseless accuracy. Also: eight classes on eight qubits, the echo calibration at 8 qubits, and a guarded IonQ QPU
package for the multiclass model (not submitted). QML Colab notebooks (EN/ES) sections 12–14 and the QML note
(EN/ES, PDF and Word) cover all of it.

### Added
- QML notebooks (EN/ES): section 14, dephasing with the filter plus zero-noise extrapolation and with noise-aware
  training with the filter (exact and 1000 shots, with and without qang); QML note (EN/ES, PDF and Word) with §118.
- `examples/qnn_dephasing_zne_qg.py` (§118): dephasing with the filter plus zero-noise extrapolation (F6: with equal T1
  the filtered readout equals the dephasing-only readout, tested); Z2, Z5 pass; Z1, Z3, Z4 fail; noise-aware training
  with the filter recovers the noiseless accuracy under dephasing.
- QML note (EN/ES, PDF and Word) updated with §114-§117: F5 (the filtered readout depends only on the ratios of
  the decay rates), unequal T1 corrected by calibrated training with the filter, eight classes on eight qubits, the
  echo at 8 qubits and the IonQ package (138 predictions, 99 pass, 39 fail).
- QML notebooks (EN/ES): section 13, unequal T1 corrected by training with qang under the calibrated rates (mean of
  three initializations, with and without qang, including a 1.5x T1 drift).
- `examples/qnn_unequal_t1_qg.py` (§117): unequal T1 corrected by training with qang under the calibrated decay rates
  (within 0.5 points of noiseless, insensitive to a 10% calibration error; the filtered readout depends only on the
  ratios of the rates, tested); U2, U3, U5 pass; U1, U4 fail.

## [0.6.17] - 2026-10-05

Release of the QNN studies §109–§116: `qang.qml.MultiClassQNN` (one class per qubit, "qubit" and "head"
readouts) and `WeightQNN.block_unitaries` (RBS layers built directly in each weight sector, 8-qubit training 13x
faster) are now on PyPI; the QML Colab notebooks (EN/ES) install `qang>=0.6.17` and show every result with and without
qang (sections 8–12); the QML note (EN/ES, PDF and Word) covers §107–§113.

### Added
- `examples/qnn_multiclass_qpu_qg.py` (§116): guarded IonQ QPU package for the multiclass QNN with filter and echo
  (plan / rehearsal / qpu with `--yes-i-accept-qpu-cost`); predictions H1-H4 pre-registered; simulator rehearsal on the
  forte-1 noise model: 8 / 4 / 1 flipped decisions raw / qang / qang + echo. Nothing submitted to hardware.
- `examples/qg_echo_8q_qg.py` (§115): echo calibration at 8 qubits, weight 2 (28 x 28 transfer matrix) on five device
  noise models; removes 32% of the filtered qg_Z error on average, against 40% at 5 qubits (X1-X5 pass).
- QML notebooks (EN/ES): section 12, eight classes on eight qubits (head readout) with the with/without-qang table.
- `examples/qnn_multiclass_8q_qg.py` (§114): multiclass QNN at 8 qubits with 3, 5 and 8 classes of digits, with and
  without qang (head readout loses 0.7 / 15.9 / 11.1 points without the filter; Q1, Q6 pass; Q2-Q5 fail).
- QML note (EN/ES, PDF and Word) updated with §107-§113: echo calibration at weight 2 and on narrow margins,
  training from shots, multiclass, 5-8 qubits, gradients and the multiclass echo (122 predictions, 89 pass, 33 fail).
- QML notebooks (EN/ES): section 11, class confusions inside the sector with the filter and the echo calibration
  (synthetic device with accuracy and flipped decisions without qang / qang / qang + echo, plus the §113 table).
- `examples/qnn_multiclass_echo_qg.py` (§113): the multiclass QNN (5-class digits) on five device noise models with
  the filter and the echo calibration of class confusions. Flipped decisions 46 / 19 / 15 (qubit readout) and
  51 / 24 / 15 (head) for raw / filter / filter + echo over 500 readings (E1, E3 pass; E2, E4 fail).
- QML notebooks (EN/ES): section 10, gradients under T1 with and without qang (variance ratio 1 with qang, K^2 at
  weight 1 without; shots to resolve the gradient).
- `examples/qnn_trainability_qg.py` (§112): gradients of weight-conserving circuits under T1 with and without qang.
  With qang the gradient is exactly the noiseless one; at weight 1 the raw one is K times smaller; the filter
  resolves gradients with fewer shots in 10 of 12 cells but not when K < 0.15 (T1, T2, T4 pass; T3, T5 fail).
- `qang.qml.WeightQNN.block_unitaries`: the RBS layers built directly in each weight sector; `probs` uses it
  (8-qubit training 13x faster, results unchanged).
- QML notebooks (EN/ES): section 9, eight qubits at weight 1 and 2 with the with/without-qang table (in the saved
  run qang adds 15-26 points at weight 1 and 46 at weight 2); the install cell needs `block_unitaries`.
- `examples/qnn_scaling_qg.py` (§111): QNNs at 5, 6 and 8 qubits, weight 1 and 2, with and without qang. With qang
  exactly noiseless at every size; without qang -3 points at weight 1 (flat in n at fixed depth) and up to -26 at
  weight 2 with 8 qubits (SC1, SC3-SC5 pass; SC2 fails for weight 1).
- `qang.qml.MultiClassQNN` (weight 1): C classes with readout "qubit" (class c is qubit c) or "head" (linear
  softmax on the qg_Z values); `logits`, `predict`, `score` with and without qang, under T1, dephasing and shots.
- `examples/qnn_multiclass_qg.py` (§110): multiclass with and without qang on iris, wine and digits 0-4. With qang
  exactly the noiseless accuracy; without qang -5.3 (qubit) and -9.1 (head) points, -15 to -18 on 5 classes
  (MC1, MC3-MC5 pass; MC2 fails narrowly).
- QML notebooks (EN/ES): section 8, multiclass on 5-class digits with the with/without-qang table; the install cell
  falls back to GitHub until the next PyPI release.
- `examples/qnn_shot_training_qg.py` (§109): the QNN trained from shots (SPSA, 100 or 1000 shots per evaluation)
  under T1, with and without qang. With qang 0.939 / 0.930 against 0.929 / 0.915 without; the filter's shot cost did
  not show in training (S3, S4 pass; S1, S2 fail). Noiseless training plus the filter at run time stays the best
  route (0.945).

## [0.6.16] - 2026-10-05

### Changed
- The start-here notebooks (`qang_start_here`, `qang_inicio_formulacion`) gain section 6, the angle in radians
  separated from the radius (`direction_from_qg`, `direction_estimate`), and section 7, the echo calibration of the
  errors the filter keeps (`echo_transfer_matrix`, `unmix_sector`) with the shot-noise check of §108 for when not to
  use it; built by `tools/add_radius_section.py`, executed, install `qang>=0.6.15`.

## [0.6.15] - 2026-10-05

### Added
- `examples/qnn_echo_narrow_margin_qg.py` (§108): the echo calibration on 120 narrow-margin inputs on five device
  noise models. The filter cuts flipped decisions from 47 to 17 (600 readings, +6.4 accuracy points); the echo adds
  nothing (19), because the filtered decision error is close to its shot-noise level (M1-M4 fail). Rule: use the echo
  only when the filtered error is well above shot noise.

## [0.6.14] - 2026-10-05

### Added
- `examples/qg_echo_weight2_qg.py` (§107): the echo calibration in the weight-2 sector (10 x 10 transfer matrix from
  10 echo circuits) on three IBM fake backends and the IonQ simulator (native); it removes 37-43% of the qg_Z error and
  39-48% of the qg_ZZ error left by the filter (W1-W4 pass).

## [0.6.13] - 2026-10-05

### Changed
- The QML note (`manuscript/qang_qml.pdf`, Spanish `manuscript/qang_qml_es.pdf`, Word versions) gains a section on
  the echo calibration of the errors the filter keeps (§104-§106): on five device noise models, decisions that differ
  from the noiseless model fall from 15 (raw) and 7 (filter) to 3 (filter + echo) over 945 readings (91 predictions:
  70 pass, 21 fail).

## [0.6.12] - 2026-10-04

### Added
- `examples/qnn_echo_calibration_qg.py` (§106): the echo calibration on the §91 classifier (189 inputs) on three
  IBM fake backends and the IonQ simulator (native). It halves the decision-value error left by the filter; decisions
  that differ from the noiseless model drop from 15 (raw) and 7 (filter) to 3 (filter + echo) over 945 readings; on
  the IBM noise models filter + echo reaches the noiseless accuracy (L1-L4 pass).

## [0.6.11] - 2026-10-04

### Added
- `qang.sectors.echo_transfer_matrix`, `unmix_sector`, `sector_states` and `matrix_power_stochastic`: echo
  calibration of the errors that move an excitation inside a weight sector (§105), for any weight; tests check
  that they reproduce the §105 example.

### Changed
- The radius note (EN/ES, PDF and Word) gains a section on the echo calibration (27 predictions, 3 failed).

## [0.6.10] - 2026-10-04

### Added
- `examples/qg_sector_echo_mitigation_qg.py` (§105): echo calibration of the errors that move an excitation inside
  the weight sector. Five echo circuits give a 5x5 transfer matrix; inverting its square root on the filtered
  distribution removes 38-47% of the remaining deficit error on three IBM fake backends and the IonQ simulator
  (native); filter plus echo is 6-7x more accurate than the raw readout (C1-C4 pass).

## [0.6.9] - 2026-10-04

### Added
- `examples/qg_radius_ionq_native_qg.py` (§104): the §100 IonQ part rerun in the native gate set. The conclusions
  hold (filter 3.2-3.3x more accurate on trained circuits; removes 17% of the false deficit of product states); the
  QIS echo rows had understated the noise on aria-1 (0.62 against 0.74) (Q1-Q4 pass).

### Changed
- The radius note (EN/ES, PDF and Word) replaces the IonQ caveat of §100 with the §104 result (23 predictions, 3
  failed).

## [0.6.8] - 2026-10-04

### Added
- `examples/qg_direction_ionq_native_qg.py` (§103): the §102 IonQ failure explained. In the QIS gate set IonQ's
  compiler removed the identity CX pairs; sent as 16 native MS gates the noise acts, and the radius-separated angle
  is 8.7-9.0x more accurate (N1-N3 pass). Circuits with identities must go to IonQ in the native gate set.

### Changed
- The radius note (`manuscript/qang_radius.pdf`, Spanish `manuscript/qang_radio_es.pdf`, Word versions) gains a
  section on the angle in radians separated from the radius (§102, §103) and the IonQ caveat for the §100 echo
  circuits (19 predictions, 3 failed).

## [0.6.7] - 2026-10-04

### Added
- `qang.formulation.direction_from_qg` (polar angle and azimuth in radians, separated from the radius) and
  `qang.statistics.direction_estimate` (the same from counts in three bases, with unbiased squares).
- `examples/qg_direction_radians_qg.py` (§102): the angle in radians from the three qg values against
  arccos(qg_Z). Exact under depolarizing noise (arccos(qg_Z) errs 0.12-0.29 rad), 29-52% less error under amplitude
  damping, worse under pure dephasing and without noise; 5-9x more accurate on the IBM noise models, worse on the IonQ
  ones where the vector barely shrank (A1-A5 pass; A6 fails).

## [0.6.6] - 2026-10-04

### Added
- `examples/qg_radius_hardware_qg.py` (§100): the radius deficit on three IBM fake backends and the IonQ simulator
  (aria-1, forte-1). The filter cuts the deficit error of trained circuits 3.2-4.0x, but removes only 15-33% of the
  false deficit of a product state, because errors that move an excitation inside the sector pass it (R1, R2, R4
  pass; R3 fails).
- `examples/qec_syndrome_dephasing_target_qg.py` (§99, post hoc): the §93 dephasing bias is the yardstick; the XXXX
  syndrome reads the product mean over the four qubits, and against it the fit agrees to 0.99-1.04.
- `examples/qnn_distorting_encoding_qg.py` (§101): distorting against faithful encoding over 60 new runs; the §81
  effect (raw ahead under noise-aware training) shrinks to +0.5 points, not significant, and with the qg_Z readout
  the filter is significantly better (D2, D4 pass; D1, D3, D5 fail).
- A short note on the local Bloch radius, `manuscript/qang_radius.pdf` (Spanish `manuscript/qang_radio_es.pdf`, Word
  versions, figure), and its Zenodo record.

### Changed
- The QML note (`manuscript/qang_qml[_es]`, PDF and Word) updated with §100 and §101: the one case where the filter
  lost (§81) does not hold up as a significant effect (79 predictions: 58 pass, 21 fail).

## [0.6.5] - 2026-10-03

### Added
- `examples/qnn_two_channel_qg.py` (§95): the two-channel readout `qang="both"` over 60 runs. With the dual encoding
  the §81 effect does not replicate (trained under T1, filter 0.953 = noiseless, raw 0.950, both 0.950); the two
  channels are safe but add nothing (B4 passes; B1-B3 fail).
- `docs/zenodo/` and `.zenodo.json`: Zenodo metadata for the nine preprints and the software
  (`tools/make_zenodo_pack.py`).

### Changed
- The QML note (`manuscript/qang_qml[_es]`, PDF and Word) updated with §94-§98: two-channel readout, shot cost of
  the filter over 513 configurations, entanglement read after the filter (70 predictions: 53 pass, 17 fail).
- Word versions of the formulation article with the local radius.

## [0.6.4] - 2026-10-03

### Added
- The local radius (sphere surface) metric in `qang.formulation` (§97): `radius2`, `radius_profile`, `radius_deficit`
  (1 - r^2, the one-tangle for pure states), `sphere_area` (4 pi r^2), `meyer_wallach`, `gate_radius_class` (preserves /
  permutes / entangling, with the maximal deficit), `hadamard_test_radius`, `weight_sector_radius` (r = |qg_Z| in a
  definite-weight state) and `algorithm_radii` (the 14 algorithms); `qang.statistics.qg2_unbiased` and
  `radius2_estimate` (unbiased qg^2 from counts).
- `examples/qg_radius_witness_qg.py` (§98): the radius deficit as an entanglement measure under T1, with and without
  qang; the filtered deficit equals the noiseless tangle to 3e-15 under equal T1, no false entanglement on product
  states (raw: 0.60-0.95), filter MSE lower in 30 of 30 configurations (E1, E3-E6 pass; E2 fails).
- `examples/qg_filter_scaling_lowk_qg.py` (§96): the filter at kept fractions down to 2.6e-7 and under unequal T1 and
  dephasing; it wins in 399 of 405 configurations and in every one with K S >= 20; the generalized rule picks the
  winner in 342 of 342 with K S >= 5 (H1, H3, H4 pass; H2 fails).
- `qang.qml`: two-channel readout `qang="both"` (filtered and raw features); study §95 pre-registered.

### Changed
- The formulation article (`manuscript/qang_formulation.pdf`, Spanish `manuscript/qang_teoria_es.pdf`): the 15 gates
  and 14 algorithms restated with the local radius (a radius column in the gates table, a radius line per algorithm,
  the radius of the readout qubits in the readout-classes table, and a section on the radius after the qg filter).
- The start-here notebooks (`qang_start_here`, `qang_inicio_formulacion`) gain section 5, the local radius, built by
  `tools/add_radius_section.py`; they install `qang>=0.6.4`.

## [0.6.3] - 2026-10-03

### Changed
- README (PyPI page): a results table for the QML line (§75-§94), the hardware scripts that are ready, the dual
  encoding in the example, and the avances notebook range (§20-§93).
- `qang.qml.WeightQNN` simulates any weight 1 <= k <= n - 1 (probs, qg_z, kept_fraction); data encodings remain for
  weights 1 and 2 (§94).

### Added
- `examples/qg_filter_scaling_qg.py` (§94): scaling of the qg filter with qubits (4-8), weight (1-4), depth (3-24) and
  shots; under equal T1 the filter has the lower readout MSE in 106 of 108 configurations (up to 1000x), a closed-form
  rule predicts the winner in 99%, break-even at 3-110 shots (G1-G4 pass).
- `examples/qnn_ionq_datasets_qg.py` (§91): the filtered QNN on the IonQ simulator with Forte-1 noise on four datasets
  (189 inputs): qang +1.1 points pooled, qg_Z error 2.7-2.9x smaller (N1-N3 pass). IonQ results now use the measured
  frequencies returned by the API (qiskit-ionq's get_counts resamples them); §85 IonQ numbers corrected.
- `examples/qec_syndrome_jointfit_qg.py` (§92): joint fit of the Leung syndromes over all delays; J1-J3 fail, and the
  diagnosis shows that routing SWAPs made the §88/§92 calibration comparison ill-posed.
- `examples/qec_syndrome_destructive_qg.py` (§93): Leung syndromes read destructively, without ancillas or SWAPs,
  on the best 4-qubit path; on three fake IBM backends the damping is read to 1-4% of the calibration (M1-M4 pass);
  replaces §88 as the hardware test of §33 (real-device run pending).
- `notebooks/qang_avances_colab.ipynb` extended to §20-§93 (sections 31-38: QML with and without qang, T1 spread,
  weight-2 encodings, device noise models, destructive syndromes, optics, geometric phase), built by
  `tools/extend_avances_notebook.py`.
- The QML note (`manuscript/qang_qml[_es]`) updated with §90 and §91 (52 predictions: 40 pass, 12 fail).

## [0.6.2] - 2026-10-03

### Changed
- The notebook builder scripts moved from `notebooks/` to `tools/` (`tools/make_qml_notebooks.py`,
  `tools/make_optics_notebooks.py`), so `notebooks/` holds only the Colab notebooks (.ipynb).
- README (the PyPI project page): formulas in plain text so they render on PyPI, a table of the library's modules,
  the optics section and Colab badges, install from GitHub without a fixed old tag. No code changes.

## [0.6.1] - 2026-10-03

### Added
- `qang.qml`: `WeightQNN(encoding="ring")` loads the weight-1 data on n weight-2 states (§87).
- `qang.qml`: `WeightQNN(encoding="dual")` fills all 10 weight-2 states of 5 qubits (v on the ring, (x^2, 1)/norm on the
  chords) (§90).
  (Version 0.6.0 on PyPI was built before these two options; the study scripts of §87 and §90 need 0.6.1.)
- `notebooks/qang_optics.ipynb` (English) and `notebooks/qang_optics_es.ipynb` (Spanish): polarized light and geometric
  phase in qg units with `qang.polarization` and `qang.geometric`, each result compared with standard optics; built by
  `notebooks/make_optics_notebooks.py`.

## [0.6.0] - 2026-10-02

### Added
- `qang.qml` (NumPy only): `WeightQNN`, a weight-conserving QNN classifier (weight 1 or 2, RBS layers, readout
  over all qg_Z) whose every reading can be taken with qang (the qg filter from `qang.sectors`) or without it;
  exact block simulator for per-qubit T1 and dephasing; noise-aware training (`fit(..., gamma, dephasing, qang)`),
  finite shots, `kept_fraction` ((1 - gamma)^(weight x depth)) and `compare_qang` (accuracy with and without qang
  and their difference). Reproduces the §77-§80 models exactly (tests/test_qml.py, checked against a full density
  matrix).
- `notebooks/qang_qml.ipynb` (English) and `notebooks/qang_qml_es.ipynb` (Spanish): QNNs with and without qang,
  installed from PyPI; built by `notebooks/make_qml_notebooks.py`.
- `examples/qnn_weight2_full_sector_qg.py` (§90, 60 runs): with the dual encoding and the qg_ZZ readout the weight-2
  model reaches the weight-1 accuracy (0.947 = 0.947) and qang adds 14-20 points under T1 (Y1, Y3-Y5 pass; Y2 fails:
  the full sector alone does not help with the qg_Z readout).
- `examples/qnn_weight2_encoding_qg.py` (§87, 60 runs): the weight-2 deficit comes from the pair-product encoding
  (its quadratic-form ceiling is 2.4 points lower; X1 fails); loaded like weight 1, weight 2 is within 1 point of
  weight 1 and qang adds +23.9 points under T1 (X2-X4 pass).
- `examples/qec_syndrome_hardware_qg.py` (§88): the §33 Leung-code syndromes as a T1/dephasing witness on IBM
  circuits; on fake backends D1-D3 pass on brisbane and torino, D1 and D3 fail on sherbrooke (extraction floor
  comparable to the signal); real-device run pending.
- `manuscript/optics/`, `manuscript/optics_es/` (PDF and Word `manuscript/qang_optics[_es]`): note on polarized light
  and geometric phase in qg units (§83-§84); five optics references in `refs.bib`.
- The QML note (`manuscript/qang_qml[_es]`) updated with §81, §82, §85 and §87 (44 predictions: 33 pass, 11 fail).
- `qang.qml`: `WeightQNN(readout="zz")` adds the two-qubit qg_ZZ correlations to the readout (§81).
- `qang.polarization` (NumPy only): Stokes parameters as qg values (the Poincare sphere is the Bloch sphere),
  degree of polarization and purity, Jones and Mueller matrices (a lossless Mueller matrix is the qg gate rule),
  wave plates, polarizers, rotators, depolarizer, Malus's law in qg units, qg values with intervals from analyser
  counts (RESEARCH_NOTES §83).
- `qang.geometric` (NumPy only): geometric (Berry/Pancharatnam) phase in qg units, gamma = -Omega/2 checked three ways
  (overlaps, solid angle, curvature flux: Stokes' theorem on the Bloch sphere); a cone loop's phase is
  (qg_Z - 1)/2 turns; results as `qang.phase.QangPhi` (RESEARCH_NOTES §84).
- `examples/qnn_zz_readout_qg.py` (§81, 60 runs): the qg_ZZ readout does not close the weight-2 gap (U2, U3 fail);
  trained under T1 with a rich readout the model without qang is 1.2 points better (U5 fails); qang adds +14.9
  points when training without noise.
- `examples/qnn_t1_spread_qg.py` (§82, 60 runs): the filter alone loses < 1 point up to a +-80% spread of 1/T1
  across qubits (V1-V3 pass; V4, V5 fail).
- `examples/qnn_hardware_qg.py` (§85): the filtered QNN compiled to Qiskit for IBM (fake or real) and IonQ
  (simulator or QPU, with explicit cost flags); on three fake IBM backends the filter cuts the qg_Z error 2.9-3.6x
  (K1-K3 pass), and on the IonQ simulator with aria-1 and forte-1 noise 3.2x and 2.9x; resumable IonQ job lists (--jobs); QPU default qpu.forte-1; real-device runs pending.
- `examples/hardware_characterization_ibm.py` (§86): the §31 heralded characterization as IBM circuits with a
  mid-circuit herald; C1-C3 pass on three fake backends; real-device run pending.
- `manuscript/qml/` and `manuscript/qml_es/`: note "Training quantum neural networks for T1-limited hardware: what
  the qg symmetry filter does and does not do" (English and Spanish; PDF and Word `manuscript/qang_qml[_es]`),
  §75-§80 with every result with and without qang; figure script `manuscript/qml/make_figure.py`; LaTeX-to-Word
  script `manuscript/to_docx.py`; two references added to `refs.bib`.

### Added (research notes)
- `examples/qnn_seeds_qg.py`: pre-registered replication of the QNN results over 5 seeds (60 runs per model), with
  and without qang and 95% CIs across seeds. All five predictions pass: trained without noise, qang adds +2.5 points
  [0.8, 4.1] at weight 1 and +16.5 [11.8, 21.2] at weight 2; with noise-aware training the difference is 0.1 points;
  the unequal-T1 loss is 0.5-0.7 points; dephasing needs noise-aware training; weight 2 costs 3.0 points
  (RESEARCH_NOTES §80). Needs scipy.
- `examples/qnn_weight2_qg.py`: pre-registered weight-2 QNN, every result with and without qang (filtered vs raw
  readout) and their difference. Trained without noise, qang adds +2 to +12 points for the weight-1 model and +13 to
  +21 for the weight-2 model (exact under equal T1 on all splits); trained under the noise, the model without qang
  catches up (differences within +-0.7 points). Weight 2 costs 3.7 points of accuracy (P3 fails) and P4 fails
  narrowly; P1, P2, P5 pass. Exact block simulator for any Hamming weight with per-qubit T1 and dephasing
  (RESEARCH_NOTES §79).
- `examples/qnn_realistic_noise_qg.py`: pre-registered test of the qg-filtered QNN under unequal T1 across qubits
  and under dephasing. The filter is exact in every fixed-weight sector under equal T1 (F4, checked to 3e-16), but
  a +-50% T1 spread costs it 1.5 points (prediction S2 fails) and dephasing 3.1 points; training under the
  calibrated noise with the filter recovers the noiseless accuracy (0.964/0.963 vs 0.965) and stays at or above
  the noise-aware standard QNN (S1, S3-S5 pass). Exact simulators with per-qubit T1 and dephasing
  (RESEARCH_NOTES §78).
- `examples/qnn_noise_aware_qg.py`: pre-registered comparison of noise-aware training and the qg filter under T1
  (gamma = 0.08). All four predictions pass: training under T1 with the filter reproduces noiseless training
  exactly (F3, parameters within 5e-9); the standard QNN collapses under T1 (0.771) unless trained under it (0.944);
  E with the filter reaches 0.949 with no noisy training, ahead of both by less than one test sample. The kept
  fraction is exactly (1 - gamma)^depth. Includes an exact block simulator for T1 on weight-1 states, about 100x
  faster than the full density matrix (RESEARCH_NOTES §77).
- `examples/qnn_unary_norm_qg.py`: weight-conserving QNN that keeps the norm (5 qubits, unary encoding with a
  constant component, trained readout over all qg_Z); mean accuracy 0.960 (standard QNN 0.952), exactly immune to
  T1 with the qg filter (proved and checked), classically simulable as a quadratic classifier (proved and checked);
  uses `qang.sectors` for the filter (RESEARCH_NOTES §76).
- `examples/qnn_classifier_qg.py`: pre-registered QNN study on four real datasets (iris, breast cancer, wine,
  digits): standard QNN, arccos encoding, register-mean qg readout and a weight-conserving QNN with the qg filter,
  against logistic regression, RBF-SVM, MLP and Chebyshev features. No quantum advantage (as predicted); arccos
  encoding gives no accuracy gain (prediction failed); the qg filter removes the T1 loss of the weight-conserving
  QNN completely (RESEARCH_NOTES §75). Needs scikit-learn (now in the `examples` and `all` extras).

### Added
- `CITATION.cff` (GitHub "Cite this repository"; validated against CFF 1.2.0) and
  `notebooks/qang_start_here.ipynb`, the starter notebook in English; README links both Colab notebooks.
- `manuscript/formulation/` (PDF and Word `manuscript/qang_formulation`): article in English, "Quantum gates and
  algorithms in qg units: Hamming-weight conservation and readout classes", with the original references of the
  14 algorithms in `refs.bib`; the Spanish draft now states that the HHL readout is checked for a 2x2 matrix.

## [0.5.1] - 2026-10-01

### Changed
- `qang.formulation`: `qg_values`, `apply_gate` and `conjugate` round floating-point residue (new helper
  `clean`), so a Bell state reads exactly `{'II': 1.0, 'XX': 1.0, 'YY': -1.0, 'ZZ': 1.0}` instead of
  0.9999999999999998.

## [0.5.0] - 2026-10-01

### Added
- `qang.formulation`: the qg formulation of the 15 main gates and 14 main algorithms as library code (NumPy only):
  `qg_values`, `state_from_qg`, `apply_gate`, `gate_table`, `conjugate`, `is_clifford`, `conserves_weight`, the gate
  matrices, and one readout function per algorithm (Deutsch-Jozsa, Bernstein-Vazirani, Simon, order finding, Grover,
  kickback/QPE, HHL, QFT, VQE energy, MaxCut, counting, quantum walk, product kernel). `tests/test_formulation.py`
  (25 checks) replaces `tests/test_qg_formulation_checks.py`; the example script now imports the module.
- `notebooks/qang_inicio_formulacion.ipynb`: starter Colab (Spanish), installs qang from PyPI and runs the 15 gates
  and 14 algorithms in qg language.
- `manuscript/teoria_es/` (PDF and Word `manuscript/qang_teoria_es`): theoretical draft, in Spanish, of the 15 main
  gates and 14 main algorithms in qg language (qg'_P = qg_{U^dag P U}); which gates conserve Hamming weight, which
  algorithms read out from local qg values and which need the full histogram.
- `examples/qg_formulation_checks.py` and `tests/test_qg_formulation_checks.py`: 21 numerical checks pinning every
  identity of that draft (gate tables; Deutsch-Jozsa, Bernstein-Vazirani, Simon, Grover, QFT, kickback, counting,
  order finding, purity, single-walker quantum walk).

### Changed
- qang 0.4.0 is on PyPI (`pip install qang`); README install section and PyPI badge updated.
- Symmetry-witness preprint now cited with its DOI (10.5281/zenodo.23036963) in the Z-basis preprint, the
  leakage note (EN/ES), the RFC v2 and the cryptography note (EN/ES); all regenerated as PDF and Word
  (Spanish cryptography note now also in Word), revised 30 September 2026.
- Z-basis preprint (`manuscript/main.tex`, PDF and Word `preprint_qang_revisado`): summary table extended with
  §68-§74 (fifty-two follow-up studies), leakage note cited, 1108 tests; Word table now keeps its section numbers.
- `notebooks/qang_avances_colab.ipynb`: sections 25-30 for §68-§74 (sector exposure and the analysis pass, S^2,
  the qutrit tests, the Bayesian flag weight, the transmon channel, erasure qubits), executed; summary updated.

## [0.4.0] - 2026-09-29

### Added
- RFC v2 items, now implemented: `qang.cirq_gate.signed_rqang_gate` (Cirq counterpart of `SignedRQangGate`),
  `qang.statistics.qg_estimate(k0, n_shots, method, confidence)` (one entry point for the Bayesian, Wilson and
  delta-method qg_Z intervals) and `qang.sectors.SectorExposurePass` (the sector-exposure screen as a Qiskit
  transpiler analysis pass, written to `property_set["sector_exposure"]`).
- `manuscript/rfc/`: RFC version 2 for a native qang module in Qiskit and Cirq (PDF `manuscript/qang_rfc_v2.pdf`,
  Word alongside): adds SignedRQangGate, the filter as an operation and the sector-exposure analysis pass;
  withdraws the qudit module and the Householder/Grover constructors on the evidence of §62, §63, §70-§72;
  keeps decoder rules out of the SDKs. Version 1 stays in `manuscript/old/RFC.pdf`.
- `examples/erasure_calibrated_qg.py`: pre-registered test of the (1 - h) prior rule for qg on erasure qubits;
  all four predictions pass: never worse, 1.41x (d = 3) and 1.68x (d = 5) at h = 0.5, fades at h = 0.99,
  robust to h misestimated by 0.1 (RESEARCH_NOTES §74). Needs pymatching.
- `examples/erasure_qubits_qg.py`: the qg T1 decoder on erasure qubits with heralding efficiency h; the gain falls
  from 1.59x/2.04x (h = 0) to nothing, and a naive qg + erasure combination is worse than erasure alone at high h
  (one of four pre-registered predictions fails); exploratory fix: decay priors scaled by (1 - h), never worse
  (RESEARCH_NOTES §73). Needs pymatching.
- `manuscript/leakage/` and `manuscript/leakage_es/`: short note on leakage flags and the qg T1-aware decoder
  (§70-§72), English and Spanish, PDFs `manuscript/qang_fuga.pdf` and `qang_fuga_es.pdf`, Word versions
  alongside; figure script `manuscript/leakage/make_figure.py`; seven leakage references in `refs.bib`.
- `examples/transmon_leakage_channel_qg.py`: coherent three-level transmon CZ (fidelity 0.99967); the derived
  leakage channel has a = 0 and a leaked qubit that keeps its value, so the |2> flag is useless and erasure
  hurts, while the qg T1 reweighting gains 1.81x (d = 3) and 2.02x (d = 5); all four pre-registered
  predictions pass (RESEARCH_NOTES §72). Needs scipy and pymatching.
- `examples/qutrit_bayes_weight_qg.py`: Bayesian weight for a |2> flag (flip probability a/(1+a) from the
  leak asymmetry a); never worse than standard and contains §70 as a limit; not uniformly better than
  erasure (one of four pre-registered predictions fails); the qutrit + qg gain grows from 1.48x (d = 3) to
  1.77x (d = 5) (RESEARCH_NOTES §71). Needs pymatching.
- `examples/qutrit_leakage_rounds_qg.py`: pre-registered second qutrit test (leak from |0> and |1>, random
  return, per-round flags); the |2> readout and the qg T1 reweighting combine super-additively, 1.68x over
  the best leakage-aware decoder (1.43x on a replication seed); the qutrit enters as a decoder input, qg
  stays a qubit quantity (RESEARCH_NOTES §70b). Needs pymatching.
- `examples/qutrit_leakage_qg.py`: the qutrit test on the §64 Z-memory with data-qubit leakage and a
  three-level final readout; negative result: the |2> flags make every decoder worse, and all of the qg
  gain (1.68x in the T1-dominated regime) is the qubit T1 reweighting; qang stays qubit-only
  (RESEARCH_NOTES §70). Needs pymatching.
- `examples/spin_squared_check_qg.py`: singlet (S^2 = 0) projection after the N and N_up/N_down checks on H2O and H4;
  a further 37-38 % of the error removed, at about 20x more Pauli strings to measure (RESEARCH_NOTES §69).
  Needs pyscf, openfermion, openfermionpyscf.
- `qang.sectors` (`filter_distribution`, `sector_exposure`, `hamming_weights`) and
  `qang.qiskit_gate.SignedRQangGate`; `examples/sector_exposure_qg.py`: a noise-free exposure number ranks
  compilations by how much T1 error the qg filter lets through (rank correlation 0.80) (RESEARCH_NOTES §68).
- `notebooks/qang_avances_colab.ipynb`: sections for §45-§67 (error propagation, RBM bounds, coherent errors,
  LiH checks on forte-1, batteries and Bell pairs, GHZ, surface code with T1, XXZ filter reach, shadows,
  Grover, signed qg, Gauss law, filter vs ZNE by shot budget), executed with outputs.
- `manuscript/crypto_es/`, `manuscript/qang_criptografia_es.pdf`: Spanish translation of the cryptography note.

### Changed
- Superseded PDFs moved to `manuscript/old/`.
- `examples/shot_budget_adaptive_zne_qg.py`: filter vs ZNE vs filter + ZNE across shot budgets; the filter wins
  for shallow circuits up to ~2000 shots, filter + ZNE beyond ~10^4 shots and for deep circuits; a pre-registered
  pilot-based switch fails (2.29x worst case) (RESEARCH_NOTES §67).
- `examples/lattice_gauge_gauss_qg.py`: Z2 lattice gauge theory with matter; local Gauss-law checks read as
  qg of parities; the Gauss filter removes more than the number filter (80 vs 64 % depolarizing, 58 vs 30 %
  T1), T1 leaks through CNOT-compiled gates (RESEARCH_NOTES §66).
- `qang.gradients.signed_theta`, `signed_qg_step`, `signed_natural_qg_step`: qg-space updates that keep the
  branch sign sign(qg_X) and reflect through the poles; they remove the arccos range limit (H2 reaches FCI
  from Hartree-Fock); `examples/signed_qg_range_qg.py` shows the natural signed step reduces to theta-space
  descent, so there is no optimization gain (RESEARCH_NOTES §65).
- `requirements.txt`, and optional-dependency groups `ionq` (qiskit-ionq), `qec` (pymatching),
  `chemistry` (pyscf, openfermion; not on native Windows) and `examples` (scipy, matplotlib);
  `all` now includes qiskit-ionq, pymatching and scipy, which examples and tests already used.
- `examples/surface_code_circuit_t1_qg.py`: circuit-level Z-memory (d = 3, 5; d rounds) with decay,
  depolarizing and readout noise; the T1-aware decoder of §59 gains 2.2x (d = 3) and 3.3x (d = 5)
  under pure T1, costs 15 % when depolarizing noise dominates, and a qg witness picks the right
  decoder (RESEARCH_NOTES §64). Needs pymatching.
- `examples/grover_noise_qg.py`: Grover search with gate noise; best iteration and cost per verified
  success; negative result: per-qubit qg signs and magnitudes lose to the outcome histogram
  (~1/P^2 vs ~1/P shots) (RESEARCH_NOTES §63).
- `examples/shadows_vs_direct_qg.py`: classical shadows vs direct measurement for the qg quantities;
  direct is 3-41x cheaper for Z-basis qg, the register-mean witness and the filter, ties for all
  local Paulis with a balanced (L18) design, 4x cheaper for the LiH energy (RESEARCH_NOTES §62).
- `examples/ionq_sim_xxz_filter.py`: the §60 chain in IonQ native gates on the forte-1 noise model;
  MS vs ZZ compilation give the same filter gain (ratio 0.82, predicted 0.8-1.25), no T1-like
  signature in the vendor model (RESEARCH_NOTES §61).
- `examples/xxz_trotter_filter_qg.py`: XXZ Trotter dynamics with the qg number filter; per-noise reach,
  half of the T1 error leaks through a 3-CNOT compilation and none through number-conserving gates;
  filter + ZNE at a finite shot budget; trapped-ion compilations: native MS rotations barely leak,
  a ZZ built by basis change does (RESEARCH_NOTES §60).
- `manuscript/battery_network/`: short note combining qubit batteries (§56) and Bell pairs (§57),
  PDF `manuscript/qang_baterias_redes.pdf`.
- `examples/surface_code_d3_qg.py`: the d = 3 rotated surface code read in qg -- exact code capacity,
  two-weight separation of data and ancilla-readout error, syndromes blind to T1 while mean qg_Z is
  not, T1-aware decoding and its robustness limit (RESEARCH_NOTES §59).
- `examples/ghz_metrology_qg.py`: GHZ vs N independent qubits under Markovian / Gaussian dephasing;
  readout cap N* = 3/(4|ln(1-2e)|); mean qg_Z as a T1 witness on a GHZ sensor (RESEARCH_NOTES §58).
- `examples/bell_pairs_network_qg.py`: Bell pairs read in qg -- noise signatures and a T1 witness, the
  DEJMPS slot rule from finite-shot data, closed-form memory cutoffs for BBM92 (RESEARCH_NOTES §57).
- `examples/battery_ergotropy_qg.py`: qubit battery ergotropy in qg; T2/T1 charging rule with closed-form
  crossover, certification from shots, locked charge of Dicke registers (RESEARCH_NOTES §56).
- `examples/spin_checks_qg.py`: spin-resolved (N_up, N_down) checks vs total-number checks on H4, H2O,
  H6; a further 12-29 % of the error at the same gate cost (RESEARCH_NOTES §55).
- `manuscript/rbm_comment/`: short comment on the RBM mutual-information bounds (§47), PDF
  `manuscript/qang_rbm_comment.pdf`; preprints updated with §47-§54.
- `examples/symmetry_checks_scaling_qg.py`: parity and N mod 4 checks on H4, H2O (8 qubits) and
  H6 (12 qubits); mod 4 reaches the number-projection ceiling, but the ceiling shrinks with depth
  (RESEARCH_NOTES §54). Needs pyscf, openfermion, openfermionpyscf.
- `examples/ionq_sim_lih_mod4.py`: LiH with parity + N mod 4 checks on IonQ's forte-1 noise model;
  error cut 3.8x, recorded as a pre-registered hardware prediction (RESEARCH_NOTES §53).
- `examples/lih_parity_verification_qg.py`: electron-parity and N mod 4 checks on ancillas reach every
  LiH measurement group; error cut 6-8x, below Hartree-Fock at 3 layers (RESEARCH_NOTES §52).
- `qang.statistics.qg_s_estimate`, `qg_s_from_qg_z_interval`: qg_S point estimate (Miller-Madow)
  and interval (Wilson interval for qg_Z mapped through qg_S = H((1+qg_Z)/2));
  `examples/qg_s_error_bars.py`: coverage of qg_S intervals (RESEARCH_NOTES §51).
- `examples/filter_scaling_lih_qg.py`: why the qg filter helps H2 and not LiH -- the LiH error sits
  in the X/Y measurement groups a Z-basis filter cannot reach; witness-based rescaling of those
  groups overcorrects (RESEARCH_NOTES §50).
- `examples/bb84_attacks_beyond_ir_qg.py`: BB84 attacks as Pauli channels (phase-covariant
  cloner, one-basis intercepts) and T2 drift; a dephasing family removes the §43 false alarm and
  exposes a Z-only-intercept blind spot (RESEARCH_NOTES §49).
- `examples/coherent_drift_filter_zne.py`: coherent MS over-rotation and drift on the native
  circuits of the hardware plan; native folding is blind to coherent angle errors, the qg
  filter removes 94 % of them (RESEARCH_NOTES §48).
- `examples/rbm_mutual_information_qg.py`: the I-eta bounds of RBM neural quantum states
  (Singh et al., Academia Quantum 2026) written in qg marginals; lower-bound saturation traced
  to Z2 symmetry and broken by a longitudinal field or a symmetry-broken learner (RESEARCH_NOTES §47).
- Pre-registered Forte-1 predictions for the IonQ hardware plan (RESEARCH_NOTES §46):
  `examples/ionq_sim_h2_stretched.py` (H2 at 1.5 and 2.5 A on the forte-1 noise model),
  `examples/ionq_hardware_plan.py`, and `tests/test_ionq_hardware_predictions.py` pinning them.
- `qang.statistics`: `propagated_theta_variance_mixed`, `theta_qcrb_variance`, `qg_covariance`,
  `delta_method_variance`, `register_witness_variance`; `examples/multiqubit_error_propagation_qg.py`
  (RESEARCH_NOTES §45: §5 error propagation for mixed states and correlated registers).
- `examples/ionq_sim_bb84.py`: BB84 with an ancilla-built T1 memory and a measure-and-resend
  Eve as native circuits on IonQ's noisy simulator; the §43 flags with a fitted device-noise
  model, observed vs predicted flag rates (RESEARCH_NOTES §44).
- `examples/bb84_finite_key_qg.py`: BB84 finite-key rate (Tomamichel et al. 2012) on the §40
  channel and a qg diagnosis of every block from post-error-correction counts (joint T1 +
  intercept-resend likelihood ratios; catches an attack hidden under drift) (RESEARCH_NOTES §43).
- `examples/ionq_sim_qrng.py`: certified QRNG (§41) on IonQ's noisy simulator with an
  environment ion that learns the output through a partial MS gate; naive vs qg estimators,
  native-gate circuits, recorded results (RESEARCH_NOTES §42).
- Cryptography line kept separate: `notebooks/qang_criptografia_colab.ipynb` and the note
  `manuscript/crypto/main.tex` (PDF `manuscript/qang_criptografia.pdf`) on §40-§41 and why qg
  does not apply to post-quantum cryptography.
- `examples/qrng_qg_certified.py`: certified min-entropy of a qubit QRNG,
  H_min(Z|E) = -log2[(1 + sqrt(1 - qg_X^2 - qg_Y^2))/2], naive vs qg estimators with the
  §31 readout calibration (RESEARCH_NOTES §41).
- `examples/bb84_qg_eve_vs_noise.py`: BB84 on a noisy qubit channel; qg asymmetry monitor vs
  QBER monitor for intercept-resend, T1 drift and a T1-mimicking attack (RESEARCH_NOTES §40).
- `notebooks/qang_avances_colab.ipynb`: Colab notebook (Spanish) reproducing fast versions of
  RESEARCH_NOTES §20-§39 with a for/against reading per section; README badge.
- `examples/ionq_sim_zne_grover.py`: native-gate (MS) folding for ZNE on IonQ (CX folding
  is undone by the service), ZNE vs the qg filter on H2 and 3-qubit Grover amplitude
  estimation on IonQ noise models (RESEARCH_NOTES §39).
- `examples/ionq_sim_hubbard_qaoa.py`: Hubbard dynamics and constrained QAOA on
  IonQ's noisy cloud simulator (aria-1, forte-1), resumable job submission, recorded
  results in `examples/data/ionq_sim_results.json` (RESEARCH_NOTES §38).
- `examples/few_shot_tomography_qg.py`, `examples/ramsey_qg_operating_point.py`,
  `examples/amplitude_estimation_chebyshev_qg.py`: few-shot tomography (qg-Haar
  vs Jeffreys, LI, MLE, Bayes), Ramsey Fisher information F = (V^2 - qg^2)/(1 - qg^2),
  and Grover amplitude estimation as T_{2k+1}(qg) with F = m^2/(1 - qg^2), MLAE vs
  Monte Carlo with noise (RESEARCH_NOTES §35-§37).
- `examples/ising_coherence_witness_qg.py`: the §25 entropy gap as the relative
  entropy of coherence, a superadditive single-qubit qg lower bound (92-100%
  tight on thermal transverse-field Ising states), the failing basis-entropy
  bound and the graph-state counterexample (RESEARCH_NOTES §34).
- `examples/qec_syndrome_drift_tracking_qg.py`: syndrome ancillas as a continuous
  qg witness (closed forms <XXXX> = qg_X^4, <X1X2> = qg_X^2), drift tracking and
  adaptive switching between no code, phase code and Leung code (RESEARCH_NOTES §33).
- `examples/qec_leung_code_t1_qg.py`: the 4-qubit Leung code for amplitude
  damping vs no code and repetition codes, the p < gamma/4 (T2 > T1) rule, and
  the qg witness policy with the Leung option (RESEARCH_NOTES §32).
- `manuscript/witness/`: companion preprint on the register-mean qg_Z as a
  symmetry witness (chemistry, noise-type decision rule vs ZNE, Hubbard,
  constrained QAOA, qubit characterization).

### Changed
- Preprints: `manuscript/main.tex` summary table extended to §32-§39; companion witness paper
  gains the trapped-ion (IonQ noise models) and syndrome-witness sections; PDFs regenerated
  (`manuscript/preprint_qang_revisado.pdf`, `manuscript/preprint_testigo_simetria.pdf`).
- `manuscript/main.tex`: revised with a summary table of the follow-up studies
  (RESEARCH_NOTES §15–§31), updated limitations and test count.
- `examples/hardware_characterization_qg.py`: heralded qg sweep that separates
  thermal population (effective temperature) from asymmetric readout error and
  fits T1 and T2, vs the standard calibration suite (RESEARCH_NOTES §31).
- `examples/qaoa_k_constraint_qg.py`: QAOA for maximum K-vertex cover with the
  qg constraint filter, qg budget and warm starts, vs penalty QAOA, XY-mixer
  QAOA, greedy and brute force (RESEARCH_NOTES §30).
- `examples/hubbard_trotter_qg_filters.py`: 1D Fermi-Hubbard Trotter dynamics
  (8 qubits) with N and spin-resolved qg filters vs ZNE, on an all-to-all
  depolarizing device and on fake_brisbane (RESEARCH_NOTES §29).
- `examples/chemistry_spin_resolved_qg_filter.py`: H2 with separate
  spin-up / spin-down qg filters vs the total-N filter, with a spin-leak
  witness, on fake_brisbane and controlled noise (RESEARCH_NOTES §28).
- `examples/qec_repetition_code_choice_qg.py`: bit-flip vs phase-flip
  repetition code vs no code under T1 + dephasing, with a qg_Z / qg_X
  witness that picks the option, cross-checked with a Qiskit
  density-matrix circuit (RESEARCH_NOTES §27).
- `examples/circuit_knitting_qg_cut_selection.py`: choosing which gates to cut
  with the closed-form qg cost, vs counting gates and cutting the weakest
  bonds, checked against qiskit-addon-cutting's find_cuts and end to end
  with proportional vs uniform shot allocation (RESEARCH_NOTES §26).
- `examples/thermal_states_qg_tanh.py`: thermal states with qg_Z = tanh(beta h):
  single-qubit thermodynamics in qg, the optimal-thermometer condition
  qg * artanh(qg) = 1, few-shot thermometry (plug-in vs Haar vs Jeffreys
  posteriors), a purification circuit, qubit effective temperature, and a
  6-qubit Ising ring where the qg entropy decomposition is exact without
  and breaks with a transverse field (RESEARCH_NOTES §25).
- `examples/error_mitigation_qg_vs_zne.py`: H2 under T1, dephasing,
  depolarizing, readout and fake_brisbane noise; qg symmetry filter vs
  zero-noise extrapolation vs both, with the qg witness as decision rule
  (RESEARCH_NOTES §24).
- `examples/barren_plateau_qg_local_cost.py`: barren plateaus with the global
  cost vs the qg local cost (1 - mean qg_Z)/2, finite-shot training, and a
  classical light-cone control that trains 100 qubits (RESEARCH_NOTES §23).
- `examples/ode_qg_vs_angle.py`: differentiable-quantum-circuit ODE solver
  with qg vs angle encoding and a classical Chebyshev spectral control
  (RESEARCH_NOTES §22).
- `examples/qml_multiqubit_and_shots.py`: qg vs angle encoding on two qubits,
  with two input features and with finite-shot parameter-shift training,
  plus a classical Chebyshev-regression control (RESEARCH_NOTES §19).
- `examples/ionq_validation.py`: QV noise benchmark and the qg of an RZZ
  coupling on IonQ (local Aer, IonQ noisy cloud simulator, or hardware only
  with `--yes-i-accept-qpu-cost`); key read from `IONQ_API_KEY` or a
  git-ignored `.ionq_key`. Results on the aria-1 and forte-1 noise models
  in RESEARCH_NOTES §20, including H2 chemistry with the qg witness and
  filter on trapped-ion noise (`--only h2`).
- `examples/chemistry_qg_symmetry_witness.py`: H2 (Jordan-Wigner) classical
  Hartree-Fock / FCI vs noisy quantum energies, raw, with readout
  mitigation, and with the qg electron-number witness and filter
  (RESEARCH_NOTES §21), including the H2 dissociation curve
  (`examples/data/h2_dissociation_jw.json`).
- `examples/chemistry_lih_deep_circuit.py`: 6-qubit LiH at 3.0 Angstrom,
  where the qg witness diagnoses unital noise and the qg filter does not
  help (data in `examples/data/lih_3p0_jw.json`).

## [0.3.0] - 2026-09-24

### Added
- Install straight from GitHub:
  `pip install "qang @ git+https://github.com/Viny2030/qang.git@v0.3.0"`.
- `qang.pennylane_gate`: `rqang`, `full_rqang`, `append_qang` for PennyLane,
  the third SDK after Qiskit and Cirq. Accepts a `Qang` or a raw, trainable
  qg_Z (autograd / torch / jax / tf), so gradients flow directly to qg_Z.
  Same U(theta, phi, 0) convention as Qiskit's UGate. New `[pennylane]`
  extra, also in `[all]`; pinned in `tests/test_pennylane_gate.py`.
  Requires Python >= 3.10 and PennyLane >= 0.42; on Python 3.9 the extra
  installs nothing and the PennyLane tests are skipped.
- `qang.core.qg_s_from_qg_z`: exact, branch-free identity qg_S = H((1 + qg_Z)/2).
- `qang.multiqubit.qg_correlation` (Z-basis total correlation) and the
  Miller-Madow finite-shot estimator `joint_qg_s_from_counts`.
- `theta_pole_damped` optimization space and `multi_param_gradient_descent`
  in `qang.gradients`.
- New modules: `qang.phase` (qg_Phi), `qang.circuits`, `qang.ansatze`,
  `qang.qec`, `qang.algorithms`.
- Examples and pinned tests: H2 and LiH (mixed Ry/Rx) VQE, Quantum Volume
  vs HOP / linear XEB / finite shots / T1-T2 gate-level noise, randomized
  benchmarking, ZNE, barren plateaus, QPE.

- `qang.multiqubit.mean_qg_z` / `mean_qg_z_from_counts`: the register's
  relaxation bias, a T1-aware companion to qg_S (Finding D in
  `examples/quantum_volume_qg_s_realistic_noise.py`).
- `examples/nisq_hardware_validation.py`: qg_S / mean qg_Z / HOP / XEB under
  an idle-delay T1 sweep and raw LiH energies, via Qiskit Runtime on a
  calibration-based fake backend (default) or a real IBM device
  (`--mode ibm`). New `[hardware]` extra (`qiskit-ibm-runtime`), also in
  `[all]`.
- `manuscript/`: arXiv-style preprint draft (`main.tex`, figure script).
- `qang.knitting`: sampling cost of circuit cutting in qg units,
  gamma = 1 + 2*sqrt(1 - qg^2) for RXX/RYY/RZZ/RZX and
  1 + 2*sqrt((1 - qg)/2) for controlled rotations, pinned against
  `qiskit-addon-cutting`. New `[knitting]` extra, also in `[all]`.
- `qang.gradients.qfi_qg` and `natural_gradient_step_qg`: the quantum
  natural gradient in qg coordinates, shown to equal plain descent in theta.
- `qang.statistics.bayes_qg_estimate`, `wilson_qg_estimate`,
  `delta_qg_estimate` (and SciPy-free `beta_cdf` / `beta_ppf`): few-shot
  qg_Z intervals under the Haar (uniform-in-qg_Z) prior.
- `notebooks/qang_verificado.ipynb`: executed notebook that checks every
  claim against an independent reference (RESEARCH_NOTES §15).

- `examples/qml_encoding_qg_vs_angle.py`: qg (arccos) data encoding vs angle
  encoding in a single-qubit re-uploading regressor (RESEARCH_NOTES §16);
  also added as §7 of `notebooks/qang_verificado.ipynb`.
- `examples/control_quantization_qg_vs_theta.py`: b-bit angle grids uniform
  in theta vs uniform in qg, including Grover-Rudolph distribution loading
  (RESEARCH_NOTES §17).
- `examples/noise_type_detection_qg_vs_xeb.py`: T1-vs-unital detection from
  counts, mean qg_Z vs qg_S / XEB / HOP on held-out circuits (§18).

### Changed
- `examples/lih_vqe_ry_rx_ansatz.lih_energy` builds the statevector with
  NumPy instead of simulating a circuit per call (30x faster, identical to
  1e-15; cross-checked by a new test). Full test suite: ~3 min -> ~1 min.
- CI caches pip downloads and reports the slowest tests.

### Fixed
- Leftover `quang` names in module docstrings, user-facing ImportError
  messages and the reference notebook (including its repository link).
- `README.md`: the Citation section was cut off; test count was stale (116).
- `qang/__init__.py` docstring listed only 5 of the 14 modules.
- Docstring numbers that no longer matched the scripts' output
  (pole-trapping rate, finite-shot bias growth, H2 behaviour at lr=5).
- Unused imports in `qang.algorithms`, `qang.mixed` and three examples.
- `examples/quantum_volume_qg_s.py` now warns that qg_S is not monotonic
  under amplitude damping.

### Documentation
- `paper.md` updated to the current module set, test count (633) and
  findings; package name corrected from `quang` to `qang`; references added.
- `RESEARCH_NOTES.md` Part II (§7–§14) and Appendix A (Riesz–Fréchet).
- Fixed the active-space description in `examples/lih_vqe_ry_rx_ansatz.py`
  (2 electrons in 3 spatial orbitals, not 2).

## [Unreleased]

### Added
- Cap. 77 (ES/EN): finite-shot QML/encoding audit with affine-readout bias/MSE sweep and qang-aware compilation contrast (`book/{es,en}/qjax77.qmd`, `tools/verify_cap77.py`).
- Cap. 78 (ES/EN): SHA-256 preregistration and IQM hook verifier with fake default path and parameterized real backend route (`book/{es,en}/qjax78.qmd`, `tools/verify_cap78.py`, `qang.qfalsify`, `qang.iqm`).

## [0.2.2] - 2026-09-20

### Added
- Downloadable `.whl` and `.tar.gz` installer files, attached automatically to
  GitHub Releases via `.github/workflows/tests.yml`-style CI, as an
  installation path independent of PyPI.

### Fixed
- Synced `qang/__init__.py`'s `__version__` to match `pyproject.toml`.

## [0.2.1] - 2026-09-20

### Known issue
- This release was published before the asset-building workflow existed, and
  GitHub's immutable-release policy blocks attaching files to it after the
  fact. It contains no installable `.whl`/`.tar.gz`. Superseded by 0.2.2.

## [0.2.0] - 2026-09-20

### Added
- Initial public release: `qg_Z` / `qg_S` core metrics, native Qiskit and Cirq
  gate integrations (`RQangGate`, `FullRQangGate`), regularized gradient
  optimization (clipped and Tikhonov), analytical shot-noise error
  propagation, and generalization to mixed states, POVMs, and multi-qubit
  registers.

### Known issue
- Same as 0.2.1: no installable assets attached to this release.
