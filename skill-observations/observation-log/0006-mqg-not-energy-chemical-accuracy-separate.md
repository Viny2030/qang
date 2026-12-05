---
id: 6
title: "m-qg is milliqang (1000*qg_Z), not energy; chemical accuracy 1.6 mHa must stay separate; do not satisfy 'accuracy in m-qg' by fabricating an energy equivalence"
status: open
type: open-source
skill: [qang-quantum-research]
proposes_skill: []
target_file: []
siblings_checked: "family registry skill-families.md absent; sibling task-observer needs no propagation; rule lives in qang skill scope"
area: "units: m-qg vs mHa; honesty in quantum-chemistry chapters"
date: 2026-12-05
session_context: "Writing book chapter qjax85 (non-adiabatic photochemistry, conical intersections, multireference FeMoco, periodic solids, NMR/2D-ES) in qang units; user asked for a shots-cost table with 'precisión química en m-qg'."
parked_until:
resolved:
resolution:
reference:
commands_verified: "read qang/probability.py lines 10-18: 'm = 1000*qg_Z = 2000*p0-1000 (milli-qang, m-qg)', '1 m-qg is 0.0005 of probability', 'not linear in angle', shot_noise_milliqang=1000 sin(theta)/sqrt(N), shots_for_resolution=ceil((1000 sin(theta)/delta)^2); run: python -c shot_noise_milliqang/shots_for_resolution -> seam N=1024 sigma=31.250, N(delta=1m-qg)=1000000, N(delta=0.1m-qg)=100000000, pole N=1/100; book/qjax67 cites 0.0016 Ha chemical accuracy and separate m-qg witness; repo 'chemical accuracy (1.6 mHa)'"
---

**Issue:** `m-qg` in `qang` is **milli-qang**, `1000*qg_Z` (`qg_Z=1-2P(b=1)`, range `[-1000,1000]`, `1 m-qg = 5e-4` probability; not linear in angle, `dm/dtheta=-1000 sin theta`), a dimensionless angular/probabilistic reading — it is NOT a Hartree/milli-Hartree and is not energy. Chemical accuracy is `1.6 mHa` (≈1 kcal/mol). A user request for a shots-cost + 'precision in m-qg' table, phrased as 'chemical accuracy in m-qg', cannot be satisfied literally; converting m-qg→mHa requires a stated model slope `dE/dqg` and would otherwise be fabrication.

**Suggested improvement:** In `qang-quantum-research`, keep two columns/flags: precision of the `qg` observable in m-qg (shots scaling `1000 sin(theta)/sqrt(N)`, `qang.probability.shot_noise_milliqang`, `shots_for_resolution`) AND energy accuracy in mHa/Ha (chemical accuracy `1.6 mHa`, Cap. 67 `0.0016 Ha`, `qang.qv022_fronts`, `qang.qprereg_v022`). Explicitly state `m-qg != mHa`, and only map energy precision to `m-qg` with a declared local Fisher slope `dE/dqg` for the stated model. Add the shots formulas and this separation to the `qang-quantum-research` unit section. Honor explicit asks but correct the unit premise with evidence; repo proves m-qg definition at `qang/probability.py` and qjax67/qjax84.

**Principle:** Never satisfy a 'precision in X' request by inventing an equivalence when X is a distinct unit; verify unit semantics in the source library, report accuracy in the observable's own unit plus the separate physical precision, and flag the premise conflict honestly.
