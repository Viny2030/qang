# Propuesta Cap. 81 — Benchmarking formal: RB/GST/sombras (payload v025)

**Estado:** propuesta de capítulo; no se afirma resultado en hardware.
**Evidencia objetivo:** `exact/simulado`.
**Payload v025:** `qang.qprereg_v025.prediction("S03")`.
**Tema:** benchmarking formal; el payload v025 cubre RB 1-qubit + classical shadows vs lectura directa, no RB interleaved/GST/cycle benchmarking completos.

## 81.0 Tesis

Cap. 30/78 pueden reportar `T1`, readout, XEB, HOP y preregistro; **no basta**. Se separa caracterización de hardware de **estimación de observables con disparos finitos**. El frente v025 pregunta si la lectura qang reduce error, no si un backend es mejor que otro.

Sin qang/ad hoc: `T1/readout/XEB/HOP` + lectura directa `qg_Z`.
Con qang v025: RB `use_qg` vs `not use_qg`, shadows vs directa, payload congelado, control, ablación, Holm, SHA-256.

## 81.1 Hipótesis preregistrada (S03)

- **Topic:** `S03`.
- **Nombre:** `rb_shadow_estimation_gain`.
- **Familia:** `benchmarking+tomography`.
- **Métrica:** `error_estimation_gain_naive_minus_qg`.
- **Null:** `0.0`.
- **Umbral:** `1e-4`.
- **Dirección:** `gain`.
- **`n_total`:** `2048`.
- **`n_control`:** `2048`.
- **`control_offset_qga`:** `50`.
- **`alpha`:** `0.05`.
- **Seed:** `178003`.
- **`expected_status`:** `simulation`.
- **Potencia:** binomial unilateral, `p0=0.5`, `p1=0.55`, target `0.8`, `min_shots=654`.
- **Multiplicidad:** Holm sobre familia `["S01","S02","S03"]`, `alpha=0.05`.

La hipótesis es `error_naive - error_qg > threshold`, con `value`, `standard_error`, `control_value`, `delta`, `decision`, `ablation`, `evidence`, `seed`. En el código, `control_value = -abs(mse_shadow - mse_direct)` para el control de sombras; el control RB usa `value` alternativo documentado por la implementación, no se inventa una segunda regla.

## 81.2 Verificador

```bash
python tools/verify_v025.py
```

Payload: `qang.qprereg_v025.prediction("S03")`.
Digest: `qang.qfalsify.register(payload)`.
Artefactos: `examples/data/v025.prereg`, `examples/data/v025.manifest`, `tools/verify_v025.py`, `tests/test_qprereg_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`.
Función ejecutable: `qang.qv025_fronts.s03_rb_shadow_estimation_gain`. Verificación `set(FRONT_FUNCS) == set(topics())`, `decision=="confirmada"`, `value > threshold`, `delta`, `standard_error`, ablación, Holm `holm([0.01,0.02,0.20]) == [True,True,False]`, hashes de código/tests.

## 81.3 Experimento simulable

```python
from qang.qv025_fronts import s03_rb_shadow_estimation_gain

result = s03_rb_shadow_estimation_gain()
assert result["evidence"] == "exact/simulado"
```

Simulación determinista con NumPy, seed `178003`, sin Qiskit. RB 1-qubit sobre Clifford 1q, depolarización `p_true=0.02`, longitudes `[1,5,10,20]`, `n_total=2048`, `use_qg=True/False`, `reps=40`, control seed `seed+10+i`. Sombras vs lectura directa: `n_trials=200`, `shots=256`, bases Pauli aleatorias, estimador `3*outcome` en Z y `0` en X/Y para este slice `qg_Z`, control `-abs(mse_shadow-mse_direct)`.

## 81.4 Alcance honesto

No se presenta **GST**, randomized compiling, Pauli twirling, cycle benchmarking, interleaved RB, classical shadows generales, medición Pauli completa, hardware ni ventaja medida. Falta separar readout, coherent drift, leakage, crosstalk, no-Markoviano, presupuesto de disparos y error de modelo. Si `decision != "confirmada"`, se reporta; no se cambia la métrica post hoc.
