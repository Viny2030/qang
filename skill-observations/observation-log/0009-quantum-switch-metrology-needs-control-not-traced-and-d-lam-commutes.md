---
id: 9
title: "QS metrological advantage is not universal; pure depolarizing commutes with unitaries (A∘B=B∘A); advantage needs indefinite order + reading the control, not tracing it out"
status: open
type: open-source
skill: [qang-quantum-research]
proposes_skill: []
target_file: []
siblings_checked: "family registry skill-families.md absent; sibling task-observer gets no propagation; qang-quantum-research inherits verify-before-claiming-advantage"
area: "quantum causal order / metrology; honesty about advantage claims"
date: 2026-12-05
session_context: "Writing book chapter qjax86 (Quantum Switch, TSVF/weak values, Page-Wootters) in qang units; user asked for a code demo of QS metrological advantage vs sequential under depolarizing noise."
parked_until:
resolved:
resolution:
reference:
commands_verified: "verified numeric SLD QFI; QS CPTP (tr=1,herm,PSD); c=|0>->B∘A, c=|1>->A∘B; A=Rx(theta),B=D_lam,|0>,c=|+>; seq QFI lam=.5=0.1111; QS full rho_cS QFI lam=.5=0.4411 ratio 3.97; QS==seq when tracing control; D_lam∘U=U∘D_lam; D_lam1∘D_lam2=D_{1-(1-l1)(1-l2)}; pure D_lam∘D_lam + traced control QS==seq QFI=25.686; PW ||H_total|Psi>||=0; qang.qfisher.QFI_1Q_QGA=3.9478417604357436e-05 const; SIGMA_1Q_QGA=159.15494309189532; classical_fisher_z/fubini_study_metric(state_fn,params); no native QS/TSVF/Page-Wootters in qang 0.23.0"
---

**Issue:** A request to "demonstrate metrological advantage of Quantum Switch vs sequential channels under depolarizing noise" cannot be satisfied by assertion. Numerically: (1) `qang` has no QS/TSVF/Page-Wootters primitive; QS must be built as an explicit CPTP map (verified form; `c=|0>→B∘A`, `c=|1>→A∘B`, `c=|+>` contrasts; note diagonal `ba ρ (ba)†`, not `ba ρ a†b†`-order mistakes). (2) **Depolarizing `D_λ` commutes with unitaries** `D_λ(UρU†)=U D_λ(ρ)U†` and `D_λ1∘D_λ2=D_{1-(1-λ1)(1-λ2)}`, so causal order is irrelevant for pure `D_λ`+unitary sequences. (3) QS metrological advantage (verified scenario: estimate `θ`, `A=U_θ`, `B=D_λ`, QFI-SLD; seq QFI 0.1111 → QS 0.4411 at `λ=0.5`, ratio ~3.97 growing with noise) **appears only when reading the control** `ρ_cS` (`qg_Z(c)`, `qg_X/Y(c)`, `⟨0|ρ_c|1⟩`, measuring control + system) and **NOT tracing out the control**; **no advantage when tracing control out**, or for commuting channels with control read only on system. (4) `qang.qfisher.QFI_1Q_QGA` is a **float constant** (~3.9478e-05), not callable; `classical_fisher_z`/`fubini_study_metric(state_fn,params)` are pure-state JAX; `qang.qfisher` needs `jax<0.9`; **no mixed-state SLD QFI native**. (5) `qang` reads `qg_Z` (`1-2P(b=1)`) and `qg_z_profile` returns `(qg_Z, standard_error)`, NOT `m-qg`; `m-qg=1000 qg_Z` applied by caller; `m-qg≠mHa`.

**Suggested improvement:** In `qang-quantum-research`, require: verify CPTP + exact form before claiming; check commutation (`D_λ` commutes with unitaries); compare sequential vs indefinite-order QS with a **fair metrology metric** (QFI-SLD on `ρ_cS`, same `N`, account `+1` ancilla, `kept`, no hidden postselection cost) on both control-read and control-traced readings; report no-advantage cases; do not claim a universal advantage; honestly separate `m-qg` reading from metrological QFI and `mHa`; verify `qang.qfisher` names (`QFI_1Q_QGA` constant, JAX). Also note Quarto render exit-code pitfalls (see observation id 8): check `$LASTEXITCODE`, avoid `| Select-Object` truncation hiding errors. 

**Principle:** A metrological "advantage" claim must be computed under matched resources and readings, checked against the no-advantage controls (commuting channels, traced-out control); never assert it from causal-order intuition alone.
