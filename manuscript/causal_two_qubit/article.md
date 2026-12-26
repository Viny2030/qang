---
title: "Finite-shot pitfalls in two-qubit causal inference: an audit and a boundary-calibrated decision rule"
author: "Vicente Humberto Monteverde (ORCID: 0000-0001-8884-4811)"
date: "26 December 2026"
lang: en
---

## Abstract

Quantum correlations can sometimes reveal whether two qubits are related by a direct cause or by a common cause, a result established for exact correlations. We study what happens when the correlations are estimated from a finite number of shots, using simulation only. We report two failures of naive decision rules. First, a single-qubit estimator of causal regimes (`qang.causal` v0.18) labels a null intervention as a coherent causal effect in up to 96.8 % of runs, because a non-negative angle statistic is biased away from zero by shot noise. Second, a percentile-bootstrap rule for the two-qubit channel/state criterion rejects both explanations for ideal unitary channels and Bell states in 200 of 200 runs, because these mechanisms lie on the boundary of the compatible region. Calibrating the threshold by simulating from the nearest compatible point recovers the correct verdict in at least 97.5 % of runs for those two cases. The rule does not detect partial confounding and exceeds its nominal error level for a classical confounder. No new physics, hardware result or quantum advantage is claimed.

## 1. Introduction and prior work

Observed correlation between two systems does not fix the causal structure that produced it. Quantum theory changes this in part: Ried et al. [1] showed, theoretically and with photons, that for some two-qubit scenarios observational correlations alone distinguish cause–effect from common-cause relations. Kübler and Braun [2] gave the geometry of the problem, including probabilistic mixtures of the two mechanisms, for unital channels and maximally mixed marginals. General frameworks for quantum causal models are due to Costa and Shrapnel [3] and Allen et al. [4]; Fitzsimons, Jones and Vedral [5] studied correlations that imply causation. Process tomography, which underlies the interventional description, goes back to Chuang and Nielsen [6].

The geometry used here is therefore not ours. The contribution is narrow: (i) an audit of one software estimator under repeated sampling, and (ii) a finite-shot treatment of the two-tetrahedra criterion, with its observed error rates and failures.

## 2. Setting

System A is measured in Pauli basis $\sigma_i$ and system B in $\sigma_j$, giving the observational matrix $C_{ij}=\langle a_i b_j\rangle$. The interventional matrix discards A and prepares it in the $\pm i$ eigenstate:

$$M_{ij}=\tfrac12\left(\langle\sigma_j\mid do(A=+i)\rangle-\langle\sigma_j\mid do(A=-i)\rangle\right).$$

For maximally mixed A, $\Delta=C-M$ is the part of the correlation that intervention does not reproduce.

Figure 1 shows the causal graphs. The mixture in (c) uses the common-cause mechanism with probability $p$ and the channel with probability $1-p$. Intervening on A removes the arrow into A, as in (d).

![Figure 1. Causal graphs for the mechanisms studied. Nodes with a solid outline are measured systems; the dashed node is an unobserved shared source (a quantum state or a classical variable).](../../book/en/figuras/cap116/fig1_graphs.png){width=6in}

In the language of quantum causal models [3, 4] each node is split into an input and an output system (Figure 2). A direct cause is a channel, with Choi operator $J^{\mathcal E}$, from the output of A to the input of B; a common cause is a shared state feeding both inputs; and $do(A)$ discards the input of A and prepares a chosen state on its output.

![Figure 2. Split-node quantum graphs. (a) Direct cause. (b) Common cause. (c) Intervention on A.](../../book/en/figuras/cap116/fig5_split_nodes.png){width=6in}

Figure 3 places these graphs next to the Bloch sphere of B, with exact (infinite-shot) values. For a direct cause, observing and intervening give the same vectors. For a common cause they differ: conditioning on A moves B, while $do(A)$ leaves B at the centre. With the Bell pair the three observed vectors form a left-handed set ($Y$ is reflected), which no unitary channel can produce; the classical confounder keeps only the $Z$ vector.

![Figure 3. Causal graphs with the Bloch vector of B for A = +X, +Y, +Z: observed (conditioned on outcome +1) and under intervention. Exact values, no sampling.](../../book/en/figuras/cap116/fig3_bloch.png){width=6in}

Figure 4 extends the representation to four basic graph topologies. These are illustrations computed exactly from the stated operations; the two-node rule studied here is not applied to them. In the chain, $B$ is a rotation of $A$ and $C$ a partially depolarised rotation of $B$. In the fork the marginals of $\Phi^+$ sit at the centre, so the dependence lives only in the correlations. In the collider, $C$ takes the state of one parent chosen at random. The diamond stands for two interferometer paths, $H R_z(\varphi) H$: the output moves from $|0\rangle$ to $|1\rangle$ with the relative phase, and the paths are not two independent copies of $A$.

![Figure 4. Four causal topologies and the Bloch vectors of their nodes. Exact values, no sampling.](../../book/en/figuras/cap116/fig4_topologies.png){width=6in}

Write $C=O_1\,\mathrm{diag}(t)\,O_2^{T}$ with $O_1,O_2\in SO(3)$, and let $F=\{(1,1,1),(1,-1,-1),(-1,1,-1),(-1,-1,1)\}$. Under maximally mixed marginals and a unital mechanism, $C$ is compatible with a channel if $\min_{f\in F}(1+f\cdot t)\ge0$ (the Fujiwara–Algoet conditions [7]) and with a shared two-qubit state if $\min_{f\in F}(1-f\cdot t)\ge0$ [2]. Each explanation is accepted or rejected, giving four verdicts: direct, common, undecided, or neither alone.

Figure 5 shows this geometry with the exact values of the cases studied below. The two sets are opposite tetrahedra, and they overlap in an octahedron where observational data do not decide. The identity channel and the Bell pair are vertices, which is why shot noise moves their estimates outside. The 50/50 mixture lies outside both sets. The 70 % channel, 30 % confounder mixture lies on an edge of the channel tetrahedron, so it cannot be told apart from a channel by $C$ alone.

![Figure 5. The channel and shared-state tetrahedra in the signed singular values of $C$, after Kübler and Braun [2]. The figure is a projection; coordinates are given in the legend.](../../book/en/figuras/cap116/fig6_tetrahedra.png){width=5.5in}

## 3. Methods

**Single-qubit estimator.** `qang.causal` v0.18 takes X, Y, Z counts before and after a treatment and declares a coherent effect when the lower end of a 95 % bootstrap interval of the geodesic angle between Bloch directions exceeds 0.03 rad. We ran it with identical states before and after (400 seeds per setting, 500 bootstrap resamples).

**Initial two-qubit rule.** For each explanation, resample the nine binomial proportions and reject if the 99th percentile of the margin is negative.

**Calibrated rule.** Project $C$ onto the nearest compatible matrix (Euclidean projection of the four tetrahedral coordinates onto the simplex), draw 1000 synthetic data sets from the projected point, and reject if the observed margin is below their 0.01 quantile.

Figure 6 shows representative circuits for the Aer study. In (a), A and B are the same qubit before and after the channel, and an ancilla makes A maximally mixed. In (d), the reset implements $do(A)$ by discarding the shared correlation of A.

![Figure 6. Representative circuits, all in the Z basis. Other bases add single-qubit rotations before and after each measurement.](../../book/en/figuras/cap116/fig2_circuits.png){width=5in}

**Sampling studies.** (a) Born-rule sampling with NumPy from exact correlation matrices, 200 runs per case at 256, 2048 and 8192 shots per setting. (b) Circuits on Qiskit Aer, 2048 shots per setting and 40 repetitions, ideal and with depolarising noise (0.002 one-qubit, 0.01 CX) and readout error 0.02.

## 4. Results

### 4.1 The single-qubit estimator under a null intervention

States $r\,(0.6,0,0.8)$ before and after.

| $r$ | shots per basis | false "coherent" | "null" |
|---:|---:|---:|---:|
| 1.00 | 256 | 0.350 | 0.643 |
| 0.60 | 256 | 0.903 | 0.058 |
| 0.30 | 1024 | 0.910 | 0.063 |
| 0.15 | 4096 | 0.968 | 0.033 |

The estimated displacement norm, whose true value is zero, averaged 0.117 at 256 shots and 0.028 at 4096.

Two further cases are limits of identification rather than defects. A hidden variable that sets both the treatment and the state of B yields the same pair of conditional states as a real rotation, and the estimator reports a coherent effect. A $Z$ rotation applied to $|0\rangle$ changes the channel but not the output, and it reports none. No threshold resolves either case from these data.

### 4.2 Boundary bias of the initial two-qubit rule

For the identity channel and the Bell pair, the initial rule returned "neither" in 200 of 200 runs at all three shot numbers. Simulated noise hid the problem by moving the point into the interior.

### 4.3 Calibrated rule

| Case | correct reading | 256 | 2048 | 8192 |
|:---|:---|---:|---:|---:|
| Identity channel | direct | 0.975 | 0.985 | 0.980 |
| Bell pair | common | 0.980 | 0.995 | 0.990 |
| Partially entangled state | common or undecided | 0.960 | 0.985 | 0.975 |
| Amplitude damping 0.3 | direct or undecided | 1.000 | 1.000 | 1.000 |
| Classical confounder | undecided | 0.955 | 0.945 | 0.935 |
| Werner state, $p=0.25$ | undecided | 1.000 | 1.000 | 1.000 |
| 50 % identity + 50 % Bell | neither alone | 1.000 | 1.000 | 1.000 |
| 70 % identity + 30 % classical confounder | neither alone | 0.020 | 0.020 | 0.040 |

: Fraction of 200 runs giving the listed reading.

### 4.4 Circuit simulation

| Mechanism | ideal | noisy | $\lVert M\rVert$, $\lVert C-M\rVert$ (ideal) |
|:---|:---|:---|:---|
| Identity | direct 39/40 | direct 40/40 | 1.732, 0.014 |
| $R_z(90^\circ)$ | direct 39/40 | direct 40/40 | 1.732, 0.016 |
| $R_y(60^\circ)$ | direct 39/40 | direct 40/40 | 1.731, 0.012 |
| Bell pair | common 40/40 | common 40/40 | 0.009, 1.732 |
| Classical confounder | undecided 36/40 | undecided 40/40 | 0.009, 1.001 |
| 50/50 mixture | neither 40/40 | neither 40/40 | 0.865, 0.868 |

## 5. Limitations

1. **"Direct" does not mean unconfounded.** For 70 % identity and 30 % classical confounder, $C=\mathrm{diag}(0.7,0.7,1)$ is still compatible with a channel. Intervention gives $M=0.7\,I$ and $\Delta=\mathrm{diag}(0,0,0.3)$, but we provide no significance test for $\Delta$.
2. **Error control is empirical.** For the classical confounder a verdict other than "undecided" appears in 4.5–6.5 % of runs, above the 1 % level used per explanation. The bootstrap is known to be inconsistent for parameters on a boundary [8]; our projection-based calibration has no proof of validity.
3. **Post hoc design.** The calibrated rule was devised after the failure was observed and evaluated on cases chosen by the author. It was not preregistered.
4. **Assumptions.** Maximally mixed marginals and unital mechanisms. One test outside each assumption produced no false statement, which does not establish robustness.
5. **Scope.** Single qubits A and B, simulation only; no drift, crosstalk, postselection or hardware.

## 6. Conclusion

Criteria that are exact for infinite statistics can fail systematically at finite shots exactly where the mechanisms of interest lie: at zero effect and on the boundary of physical sets. Causal labels derived from quantum data should be reported with their false-positive rates under null and boundary cases, and checked in ideal as well as noisy simulation.

## Code and data availability

Code, tests and result files are in <https://github.com/Viny2030/qang> (commit `21bb29bb`): `tools/cqi_cap116.py`, `tools/verify_cap116.py`, `tools/cap116_aer.py`, `tools/cap116_figures.py` (figures), `tests/test_verify_cap116.py`, `tests/test_cap116_identidades.py`, `reports/cap116_born.json`, `reports/cap116_aer.json`. The audited estimator is in `qang/causal/`.

## Declaration of AI assistance

An AI assistant (Claude, Anthropic) was used to write and run the verification code and to draft this text. The author is responsible for the content.

## References

1. K. Ried, M. Agnew, L. Vermeyden, D. Janzing, R. W. Spekkens, K. J. Resch, A quantum advantage for inferring causal structure, *Nature Physics* **11**, 414–420 (2015). doi:10.1038/nphys3266
2. J. Kübler, D. Braun, Two-qubit causal structures and the geometry of positive qubit-maps, *New Journal of Physics* **20**, 083015 (2018). doi:10.1088/1367-2630/aad612
3. F. Costa, S. Shrapnel, Quantum causal modelling, *New Journal of Physics* **18**, 063032 (2016). arXiv:1512.07106
4. J.-M. A. Allen, J. Barrett, D. C. Horsman, C. M. Lee, R. W. Spekkens, Quantum common causes and quantum causal models, *Physical Review X* **7**, 031021 (2017). doi:10.1103/PhysRevX.7.031021
5. J. Fitzsimons, J. Jones, V. Vedral, Quantum correlations which imply causation, arXiv:1302.2731.
6. I. L. Chuang, M. A. Nielsen, Prescription for experimental determination of the dynamics of a quantum black box, *Journal of Modern Optics* **44**, 2455 (1997). arXiv:quant-ph/9610001
7. A. Fujiwara, P. Algoet, One-to-one parametrization of quantum channels, *Physical Review A* **59**, 3290 (1999).
8. D. W. K. Andrews, Inconsistency of the bootstrap when a parameter is on the boundary of the parameter space, *Econometrica* **68**, 399–405 (2000).
