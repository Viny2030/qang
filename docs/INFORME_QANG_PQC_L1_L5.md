# Informe técnico `qang 0.23.0`: líneas L1–L5 sobre PQC, QKD, QRNG, falsación y auditoría

**Alcance.** Revisión local del checkout `qang 0.23.0`, sin hardware, sin corridas PQC, sin certificación externa. Fuentes inspeccionadas: `qang.qdemarc`, `qang.qkd`, `qang.qrng`, `qang.statistics`, `qang.probability`, `qang.qfalsify`, `qang.qledger`, `qang.qlimits`, `qang.qga`, `qang.core`, `examples/bb84_qg_eve_vs_noise.py`, `examples/bb84_finite_key_qg.py`, `examples/bb84_attacks_beyond_ir_qg.py`, `examples/qrng_qg_certified.py`, `notebooks/qang_criptografia_colab.ipynb`, `manuscript/qang_criptografia.pdf`, `book/cap19_demarcacion.md`, `book/es/qjax19.qmd`, `book/en/qjax19.qmd`, `book/es/qjax20.qmd`, `book/es/qjax21.qmd`, `book/es/qjax31.qmd`, `book/es/qjax32.qmd`, `tests`, `tools`, `CHANGELOG.md`, `THEORY_CORE.md`, `pyproject.toml`.

**Tesis.** `qg` es una reparametrización medible de probabilidades/ángulos de un qubit y una infraestructura de incertidumbre y auditoría. No es evidencia de seguridad criptográfica. PQC clásica sobre retículos, códigos, funciones hash o isogenias no admite lectura `qg_Z`, `qg_S`, `m-qg`, `qga`. QKD/QRNG sí son dominios físicos compatibles, pero sus afirmaciones restan condicionadas por supuestos, no por `qg`.

---

## L1. Demarcación ejecutable PQC `against`, incluido test negativo de isogenias

### Entregable implementado

Se añadió `tests/test_qdemarc_pqc_out_of_scope.py`. El test verifica contra el repo real:

- no se incluyen `qang.crypto`, `qang.pqc`, `qang.qcrypto`;
- no existen constructores `Qang.from_pqc`, `Qang.from_lattice`, `Qang.from_code`, `Qang.from_hash`, `Qang.from_isogenia`, `Qang.from_mlkem`, `Qang.from_mldsa`, `Qang.from_slhdsa`, `Qang.from_hqc`;
- `qang.qdemarc` mantiene `AGAINST (direct)`, `PQC is classical`, `no qubit measurement basis`, `no m-qg reading`;
- `qang.qdemarc` nombra familias no aplicables `lattice`, `hash`, `code`, `ML-KEM`, `ML-DSA`, `SLH-DSA`, `HQC`;
- no hay soporte `isogen*` ni inferencia de inseguridad en `qang.qdemarc`; una construcción concreta requiere esquema, versión, parámetros, reducción, test vector y criptanálisis verificado;
- `pqc_out_of_scope` existe en `qledger`, `cap=19`, `primary_status == "against"`, referencias resueltas;
- `pqc_out_of_scope` no tiene estado `exact`, `measured gain`, `tested on hardware`, `mixed`, `no gain`, `unverified`, `not adopted`; su estado verificado es `against`, no veredicto de inseguridad PQC;
- `qdemarc` `against`, `qledger` `pqc_out_of_scope`, `qledger.STATUSES`, `qledger.unresolved`, `qledger.primary_status`, `qledger.load_ledger` son API reales.

**Importante.** `Qang.from_probability(δ)` puede aceptar `δ∈[0,1]`, pero aceptación sintáctica no implica observable físico ni aplicabilidad. Un artefacto PQC no se vuelve medición `Z`.

**Documentación.** Se actualizó `book/es/qjax19.qmd`, `book/en/qjax19.qmd`, `CHANGELOG.md`. Se conserva la frontera existente `PQC no aplica`, no se afirma nueva ventaja.

### Falsificación L1

Se rechaza la demarcación sólo si se exhibe una construcción PQC concreta, versionada, con reducción de seguridad, test vector, verificación reproducible, registro previo, `qfalsify`, `Holm`, ablación, baseline, control negativo y mejora atribuible a `qg`. Ausencia de test no implica inseguridad PQC; `against` no implica `refutada`.

**Familias cubiertas.**

- **Retículos:** `ML-KEM`, `ML-DSA`, `LWE/MLWE`, `SVP/CVP`, `SIS/MSIS`, muestreo, `NTT`, ruido reticular. Nada de esto se mide con `qg`.
- **Códigos:** `HQC`, síndrome, palabra, peso de Hamming criptográfico, decodificación, estructura algebraica. `qang.qec`, `qang.qecc`, filtros de peso Hamming no acreditan PQC.
- **Hash:** `SLH-DSA`, `XMSS`, `LMS`, preimagen, segunda preimagen, colisión, pseudorandomness, separación de dominio, árboles hash. `qfalsify` SHA-256 es digest de auditoría, no firma `SLH-DSA`. `qrng.toeplitz_extract` no es PQC hash-based.
- **Isogenias:** sin esquema concreto en repo. No se infiere soporte, seguridad ni inseguridad. No se afirma automáticamente que Shor rompa toda construcción. Se requiere nombre, versión, parámetros, problema matemático, reducción y criptanálisis vigente.
- **No aplica independientemente del adversario.** Shor, Grover u otros ataques no convierten la dificultad computacional PQC en lectura `qg`.

---

## L2. BB84 diagnóstico `QBER` + `qg`: deriva natural vs. intervención, sin reclamar key rate

### Formulación verificable

**H0.** `QBER`-only y `QBER+qg` tienen igual atribución, igual potencia, igual tasa de alarmas espurias, igual key rate bajo el mismo modelo.
**H1.** Con `N`, `n_blocks`, `block`, `α`, `1−β`, calibración, scenario y controles fijos, `QBER+qg` reduce alarmas espurias bajo deriva natural (`T1`, `T2`, readout) sin reducir potencia contra intercept-resend/clonación.
**No se reclama aumento de secret key rate.**

**Modelo `qang`.** `qang.qkd.BB84`, `ket`, `projector`, `intercept_resend`, `depolarize`, `qber`, `eve_info_intercept_resend`, `key_rate_individual`, `sifted_bits_for_qber_sigma`; `qang.qdemarc.qber_to_qz`, `qz_to_qber`, `bb84_rate_from_qz`; `qang.statistics.wilson_qg_estimate`, `bayes_qg_estimate`, `qg_estimate`, `qg_s_estimate`; `qang.qrng.block_drift_chi2`; `qang.qfalsify`; `qang.qledger`.

**Lecturas.**

\[
e=QBER,\qquad qg_Z=1-2e,\qquad m\text{-}qg=1000(1-2e),\qquad
qg_S=H(p_0)
\]

`qg_S` no es key rate. `m-qg=780` sólo corresponde al modelo restringido `r=1-2h(e)>0`, no es universal. `Q_X` no se infiere de `Q_Z`.

**Escenarios.** `baseline`, `T1`, `T2`, `readout`, `intercept_resend`, `f`, `T1-mimic`, `Z-only`, `X-only`, `cloner`, `attack+drift`, `mixed`, `non-iid`, `memory`, `loss`, `sampling bias`. Los ejemplos repo verifican `T1`, `T2`, `T1-mimic`, clonación óptima, `Z-only`, `X-only`, attack+drift; no son prueba completa.

### Reproducción con `examples/bb84_qg_eve_vs_noise.py`

Condiciones: `N=2000`, `reps=300`, `calibration reps=800`, `α=.01`, `seed=0`, `gamma0=.02`, `p0=.01`, `e01=.005`, `e10=.01`, baseline, scenarios repo. Resultados obtenidos (no hardware; resultados muestrales, no reemplazan `verify_cap20`):

| Escenario | `Q_Z` | `Q_X` | `A_Z` | secret | QBER alarm | qg alarm |
|---|---:|---:|---:|---:|---:|---:|
| baseline | .0174 | .0222 | +.0494 | .7201 | .003 | .010 |
| T1 drift γ=.04 | .0272 | .0271 | +.0888 | .6402 | .497 | .030 |
| T1 drift γ=.06 | .0370 | .0321 | +.1282 | .5668 | .970 | .003 |
| intercept-resend `f=.02` | .0222 | .0270 | +.0494 | .6675 | .240 | .363 |
| intercept-resend `f=.05` | .0294 | .0341 | +.0494 | .5938 | .847 | .793 |
| intercept-resend `f=.10` | .0415 | .0461 | +.0494 | .4814 | 1.000 | .993 |
| intercept-resend `f=.20` | .0656 | .0700 | +.0494 | .2848 | 1.000 | 1.000 |
| `T1`-mimicking +.04 | .0370 | .0321 | +.1282 | .5668 | .967 | .010 |

`A_Z` es testigo `T1`; secret `Shor-Preskill` cambia aunque `qg` diagnostique; `T1-mimic` no se detecta por `qg`, sí por QBER. `A_Z` sin cambio en intercept-resend no prueba ausencia de espía.

### Falsificación L2

No `measured gain` si no mejora atribución sin perder potencia. Blind spots verificados/registrados: `T1-mimic`, `Z-only`, `X-only`, clonación, phase-covariant cloner, attack+drift, Pauli `(p_x,p_y,p_z)`, `T1`, `T2`, readout, memory, correlations, `non-iid`, loss, `sample selection`. Claims sobre key rate requieren pasar a L3; no se concluye seguridad.

---

## L3. BB84 seguridad completa: `Q_Z + Q_X`, autenticación, clave finita y atribución completa

### Formulación verificable

Para claim de key rate no basta `m-qg=780`. Pre-registrar modelo `Shor–Preskill`, hipótesis, `Q_Z`, `Q_X`, `Q_tol`, `e`, `f`, `p`, `γ`, `h`, sifting, error correction, privacy amplification, `ε_sec`, `ε_cor`, `ε_rob`, `n`, `k`, `M`, `μ`, `n_key`, `n_test`, `N`, `seed`, `backend`, `authentication`, `source`, `measurement`, `loss`, `decoy`, `finite key`, `independent repetitions`.

**H0.** key rate no mejora por diagnóstico `qg`.
**H1.** `r(scenario) > r(H0)` con mismo presupuesto y condiciones.

Rate restringida `r=1-h(Q_Z)-h(Q_X)` sólo bajo lema asintótico correspondiente; no es `1-2h(QBER_Z)`, no es medición `qg_S`, no es `m-qg`, no incluye `QBER-only`. `qang.qkd.key_rate_individual` es otro modelo de ataque individual, no sustituto.

**Protocolo.** `QBER-only` vs. `QBER+qg` diagnostic vs. `Q_Z+Q_X+key-rate`. Medir `Q_Z`, `Q_X`, `phase`, `azimuth`, `qg_X`, `qg_Y`, readout; `qg_Z`, `m-qg`. Canal clásico autenticado vs. no autenticado. Fuente y medición confiables o no. `Q_tol`, `Q_Z`, `Q_X`, `μ`, `k`, `n`, `M`. `k`, `q_tol` optimizados. Scenarios `baseline`, `T1`, `T2`, `intercept`, `cloner`, `Z-only`, `X-only`, `mimic`, `attack+drift`.

### `examples/bb84_finite_key_qg.py`

Modelo repo: `n` bits `Z`, `k` tests `X`, abort si test `λ` supera `Q_tol`, `ε=1e-10`, `ε_sec=ε_cor=5e-11`, `xi=1.1`, `M=(√n+√k)²`, `k`, `Q_tol` optimizados.

Rate:

\[
\ell=n[1-h(Q_{\tol}+\mu)]-1.1n h(Q_Z)-\log_2\frac{2}{ε_{\sec}^2ε_{\cor}},
\]

\[
\mu=\sqrt{\frac{n+k}{nk}\frac{k+1}{k}\ln\frac{2}{ε_{\sec}}},
\qquad
r=(1-ε_{\rob})\frac{\ell}{M}.
\]

### Resultados reproducidos

Condiciones `n=100000`, `reps=150`, `seed=1`, `n_key`, `n_test`, scenarios repo. `k`, `Q_tol`, rate tuned on baseline.

Diagnóstico `n=1e5`, `k=7609`, `Q_tol=.0267`:

| Escenario | abort | attack-like | drift-like |
|---|---:|---:|---:|
| baseline | .013 | .020 | .013 |
| T1 drift .03 | .133 | .007 | 1.000 |
| T1 drift .04 | .547 | .007 | 1.000 |
| T1 drift .06 | 1.000 | .007 | 1.000 |
| intercept `f=.02` | .553 | 1.000 | .020 |
| intercept `f=.05` | 1.000 | 1.000 | .033 |
| drift .04 + intercept .02 | .993 | 1.000 | 1.000 |
| `T1`-mimicking | .993 | .007 | 1.000 |

Key rate `n=1e5`, baseline `k=7609`, `Q_tol=.0267`, `Q_Z=.0174`, `Q_X=.0222`, `r=.2684`, asymptotic `.7075`. `qg` no mejora `ε` ni `M`. Otros outputs obtenidos:

| Escenario | `Q_Z` | `Q_X` | rate | k | Q_tol | asymptotic |
|---|---:|---:|---:|---:|---:|---:|
| T1 .03 | .0223 | .0246 | .2448 | 8555 | .0291 | .6638 |
| T1 .04 | .0272 | .0271 | .2225 | 9617 | .0311 | .6222 |
| T1 .06 | .0370 | .0321 | .1819 | 12155 | .0361 | .5440 |
| intercept `f=.02` | .0222 | .0270 | .2400 | 8555 | .0315 | .6522 |
| intercept `f=.05` | .0294 | .0341 | .2006 | 10812 | .0386 | .5746 |
| drift .04 + intercept .02 | .0319 | .0318 | .1975 | 10812 | .0363 | .5721 |
| `T1`-mimic | .0370 | .0321 | .1819 | 12155 | .0361 | .5440 |

### Falsificación L3

`m-qg=780` no rescata `Q_X`; `QBER`-only no ve phase attack; `qg` diagnostic no cambia key rate; falta authentication no hay seguridad; `T1`, `T2`, `Z`, `X`, cloning, attack+drift, `mimic`, loss, detector, source, sampling; no independent verification. `unverified` no es `exact`. Hardware `tested on hardware` no se reclama.

---

## L4. QRNG certificado condicionado + drift + extractor; no confundir `qg_S`, `m-qg`, `H_min`, CHSH

### Formulación verificable

**H1.** Estimador `X/Y ±` + readout calibration + `3σ` lower bound obtiene `Ĥ_min(Z|E) ≤ H_min(Z|E)` con `α`, `n_test`, iid, trusted measurement, no leakage, no drift; `block_drift_chi2` rechaza no estacionariedad; `toeplitz_extract` con `n_output`, `margin`, `ε`, `extraction lemma`, `health tests` produce output `ε`-seguro.

**No se confunde** `qg_Z`, `m-qg`, `qg_S=H(p0)`, `H_min(Z)`, `H_min(Z|E)`.

### `qang.qrng`

- `posterior_qz_quantiles(k0,N,q=.999)`: Beta-Bernoulli + Bayes-Haar; posterior `Beta(1+k0,1+N-k0)`; `p0~Beta(1,1)`; equal-tailed `[1-q,q]`; `q=.999` `.1%` por lado; masa `99.8%`. `SciPy` preferido; fallback normal approximation si SciPy no está.
- `certified_min_entropy`: `H_min^cert=-log2((1+max(|lo|,|hi|))/2)`, output-bias `H_min(Z)`, iid, no `E`; no incluye memoria, readout, drift, source compromise, side channels.
- `point_min_entropy`, `shots_for_certified_hmin`, `block_drift_chi2`, `toeplitz_matrix`, `toeplitz_extract`, `bell_chsh`.
- `toeplitz_extract`: `T`, `x`, `y=Tx mod 2`, lineal, seed, `2`-universal; no implica `n_output` seguro sin `H_min`, `ε`, iid, health tests.
- `bell_chsh`: `S=E00+E01+E10-E11`, `|S|≤2`, `2√2`, `violates_local`; no DI; no free choice; no separation; no leakage; no sample bias; no perfect random.

### `examples/qrng_qg_certified.py`

Medición `Z`, source `|+⟩`, trusted measurement, adversario con purificación, iid, single-qubit.

\[
P_{\guess}(Z\mid E)=\frac{1+\sqrt{1-r_\perp^2}}{2},\qquad
H_{\min}(Z\mid E)=-\log_2P_{\guess},\qquad
r_\perp=\sqrt{qg_X^2+qg_Y^2}.
\]

Independiente de `qg_Z`. Estimadores `naive`, `qg one-sided`, `qg +/- pairs`, `qg calibrated`. `qg_X`, `qg_Y`, `±`, offset `a`, slope `b`, calibración `§31`, `n_test`, `sigmas=3`.

### Resultados reproducidos

Condiciones `n_test=10000`, `reps=150`, `seed=3`, no hardware. `unsafe` = fracción de corridas con estimador por encima de truth. Tabla actual, `n_test`, `reps`, scenario; no se sustituyen outputs repo por afirmaciones.

| Escenario | truth | naive | qg one-sided | qg +/- pairs | qg calibrated |
|---|---:|---:|---:|---:|---:|
| `|+⟩`, readout ideal | 1.000 | .994 / unsafe=0 | .686 / unsafe=0 | .686 / unsafe=0 | .686 / unsafe=0 |
| `|+⟩`, readout `§31` | 1.000 | .964 / unsafe=0 | .578 / unsafe=0 | .513 / unsafe=0 | .682 / unsafe=0 |
| `T2 V=.8` | .322 | .965 / unsafe=1 | .269 / unsafe=0 | .245 / unsafe=0 | .286 / unsafe=0 |
| `T2 V=.5` | .100 | .964 / unsafe=1 | .087 / unsafe=0 | .077 / unsafe=0 | .087 / unsafe=0 |
| `T2 V=.2` | .015 | .964 / unsafe=1 | .012 / unsafe=.03 | .009 / unsafe=0 | .011 / unsafe=0 |
| thermal `p=.05,V=.9` | .334 | .964 / unsafe=1 | .278 / unsafe=0 | .254 / unsafe=0 | .297 / unsafe=0 |
| strong readout asymmetry | .608 | .875 / unsafe=1 | .499 / unsafe=0 | .342 / unsafe=0 | .515 / unsafe=0 |

`verify_cap21` repo verifica números registrados `N=1000→.866`, `10^4→.956`, `10^5→.986`, `10^6→.9955`, `N≈197358`, `N=22500`, `χ²`, Toeplitz, CHSH; esos no se confunden con outputs L4 reproducidos arriba.

### Falsificación L4

Certificado `H_min` excede truth; `naive` parece seguro; output unbiased no implica privado; `qg_S=1`; `qg_Z=0`; `m-qg=0`; `CHSH S>2` sin loops; readout offset; calibration error; correlations; memory; drift; `H_min(Z|E)=0` aunque `H_min(Z)=1`. `no concluyente`, `unverified`, `mixed`, `no gain`, `against` no se promueven.

---

## L5. QRNG→PQC + `qfalsify` + `qledger`: reproducibilidad, límites y veredictos no positivos

### Formulación verificable

Construir cadena **separada**

\[
\text{fuente cuántica}\to\text{tests de salud}\to H_{\min}(Z\mid E)
\to\text{extracción con margen}\to\text{bits clásicos}\to\text{PQC}.
\]

**H1.** Mejor entropía certificada de entrada mejora test vectors/claim sólo si PQC correcta y claim registrada. **No** dice `qg` mejora reducción PQC. **H0.** no diferencia.

**PQC randomness.** `ML-KEM`, `ML-DSA`, `SLH-DSA`, `HQC`, KEM key generation/encapsulation, salt, nonce, seed, secret key; no hay verificación `qang` de un claim concreto. Randomness segura no rescata implementación insegura.

### `qang.qfalsify`

API `register`, `verify_registration`, `canonical`, `register_with_code`, `verify_registration_with_code`, `file_sha256`, `file_sha256_text`, `file_sha256`, `binom_upper`, `binom_lower`, `decide`, `holm`, `power`, `shots_for_power`.

**Registro.** JSON canónico `sort_keys`, `ensure_ascii=False`, separators `(",", ":")`, UTF-8, SHA-256. Pre-registrar `claim`, `metric`, `threshold`, `direction`, `alpha`, `seed`, `date`, `script`, `version`, `backend`, `n`, `m`, `k0`, `N`, `n_shots`, `n_blocks`, `block`, `p0`, `p1`, `p0_hypothesis`, `method`, `confidence`, `z`, `which_outcome`, `calibration`, `exclusion`, `stopping`, `family`, `control`, `ablation`, `data_hash`, `code_hash`. `register_with_code`.

**Anterioridad.** `verify_registration` sólo verifica digest content; no prueba digest público antes de datos. Se requiere commit remoto, timestamp, append-only, signature, transparency log o registro experimental independiente. `qang` no implementa firma PQC. `file_sha256` bytes; `file_sha256_text` normaliza CRLF/CR→LF. `register_with_code` digest + code digest.

**Decisiones binomiales.** `decide` claim `p>p0`; `confirmada`, `refutada`, `no concluyente`. `P(X≥k)`, `P(X≤k)`. `confirmada` no es PQC. `refutada` no es confundir con `qledger.against`. `no concluyente` no es apoyo; `no contrastable` si potencia insuficiente. `Holm` familia completa. `power`, `shots_for_power`.

**Reproducible checks ejecutados.** `register`/`verify_registration`, digest reorder `True`, tamper rejected, `register_with_code`/`verify_registration_with_code` `True`, tamper `False`. `tools.verify_cap31` output `verify_cap31: OK`. `tools.verify_cap32` output `verify_cap32: OK`.

### `qang.qledger`

`STATUSES`: `exact`, `measured gain`, `tested on hardware`, `mixed`, `no gain`, `against`, `unverified`, `not adopted`. API `parse_appendix_h`, `load_ledger`, `primary_status`, `statuses_of`, `function_names`, `unresolved`, `summarize`, `caveats`, `clean_exact`, `negative_inventory`. Tabla `id`, `familia`, `fórmula`, `función`, `estatus`.

`unresolved` verifica referencias función/verificador `.py`, no numérica. `clean_exact` no certifica. `against`, `no gain`, `mixed`, `unverified`, `not adopted`, `measured gain`, `tested on hardware`. `exact` dentro de modelo verificado; no PQC.

**Entradas relevantes.** `pqc_out_of_scope`, `qber_mqg_threshold`, `qrng_hmin_qz`, `bb84_states_qga`, `ir_qber_mqg`, `sifted_bits_budget`, `hmin_certified_haar`, `hmin_shots`, `channel_drift_chi2`, `toeplitz_hash`, `bell_chsh_arithmetic`, `trevisan_extractor`, `prereg_sha256`, `exact_binomial_decision`, `holm_fwer`, `shots_for_power`, `ledger_consistency`, `ledger_evidence_level`, `ledger_rerun_audit`, `page_curve_qgS`, `graph_states`, `plateau_unit_rescale`.

**Estado repo verificado.** `verify_cap32` caps 7–31: `90`, `106/106`, `82 exact`, `against 3`, `no gain 3`, `mixed 1`, `unverified 1`, `0 measured gain`, `0 tested on hardware`; `pqc_out_of_scope against`. No se infiere hardware PQC. `verify_cap19`, `verify_cap20`, `verify_cap21`, `verify_cap31`, `verify_cap32`.

### Falsificación L5

Falta anclaje temporal; hash válido pero claim cambiada; code mismatch; no prereg; p-hacking; Holm incompleto; unreported negative; simulation→hardware; PQC inferred from `qg`; digest=PQC signature.

---

## Condiciones transversales, verificación y autocrítica

- **No se modificó resultado real** ni test data; sólo se añadieron test L1, referencias book, `CHANGELOG`, informe.
- **Falsos positivos.** `QBER` vs `QBER+qg`; `H_min(Z)` vs `H_min(Z|E)`; `qg_S` vs `H_min`; `m-qg` vs `qga`; `QBER` vs `Q_X`; `QBER` vs `Q_Z`; `qg_S` vs `m-qg`; PQC `δ` vs `QBER`; `m-qg` vs energy; `qg_Z` vs phase; `qg_S` vs entanglement; graph states; `qg_Z=0` pero `qg_X=±1`; `H_min(Z)=1`, `H_min(Z|E)=0`.
- **No-claim PQC.** Lattice, code, hash, isogenia no tienen `qg`. No `measured gain`, `tested on hardware`, `exact`, `against→inseguro`. `against` `qdemarc` no es veredicto de inseguridad. `unverified`, `mixed`, `no gain`, `not adopted`, `no concluyente`, `no contrastable`, `refutada`, `confirmada`.
- **Falsos negativos.** No inferir inseguridad por `against`, `unverified`, `no gain`, `mixed`. No rechazar L1 por ausencia de test PQC; no rechazar L2 por key rate no mejorado; no rechazar L3 por diagnostic no key rate; no rechazar L4 por `qg_S` insuficiente; no rechazar L5 por `qfalsify` no proveer PQC.
- **Evidencia.** `exact`, `measured gain`, `tested on hardware`, `mixed`, `no gain`, `against`, `unverified`, `not adopted`. `exact/simulado`, `hardware unverified`. No hardware. No PQC. No certificación externa.
- **Simulación.** `Aer`, `simulator`, `IonQ simulator`, vendor noise, designed attacks, `seed`, shots; no hardware. `IonQ` registros son simulación, no QPU. `scipy`, `jax`, `numpy` condiciones.
- **Clave criptográfica.** authentication, side-channel, timing, cache, power, EM, fault, implementation, test vector, FIPS, KAT, formal proof, reduction, version, parameters. `qfalsify` no protege.

## Verificación ejecutada

Versión `qang 0.23.0`. Se ejecutaron, sin hardware:

1. `python -m pytest -q --tb=short tests/test_qdemarc_pqc_out_of_scope.py tests/test_qdemarc.py tests/test_qledger.py tests/test_aliases_and_demarcation.py` → `37 passed`.
2. `python -m pytest -q --tb=short tests/test_qdemarc.py tests/test_qkd.py tests/test_qrng.py tests/test_qrng_qg_certified.py tests/test_qfalsify.py tests/test_qledger.py tests/test_statistics.py tests/test_probability.py` → `65 passed` (antes de L1; se repitió tras L1 con test adicional en el comando anterior).
3. `python tools/verify_cap19.py` → `verify_cap19: OK`.
4. `python tools/verify_cap20.py` → `verify_cap20: OK`.
5. `python tools/verify_cap21.py` → `verify_cap21: OK`.
6. `python tools/verify_cap31.py` → `verify_cap31: OK`.
7. `python tools/verify_cap32.py` → `verify_cap32: OK`.
8. `python tools/verify_cap32.py`, `qledger`, `qfalsify`, `Qang`, `qg_s_from_qg_z`, `readings_from_p0`, version checks.
9. Scripts reproducibles L2–L4 con `seed`, `N`, `reps`, `n_test`, `n`, `k`, scenarios registrados; outputs resumidos arriba.

**Suite completa:** `python -m pytest -q --tb=short` → **1792 passed, 31 skipped** (1377.90 s). No se ejecutó PQC, isogenias, hardware; no se afirma `measured gain`. `ruff` se verificó sobre `tests/test_qdemarc_pqc_out_of_scope.py`, no sobre todo el repo. Book checks verificados: `tools/check_book_parity.py`, `tools/check_book_api.py`, `tools/check_indices.py`. `git diff --check`, `git diff`, `git status`.
