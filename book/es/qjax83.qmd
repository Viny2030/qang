# Propuesta Cap. 83 — Termodinámica cuántica (payload v027)

**Estado:** propuesta de capítulo; no se afirma resultado en hardware.
**Evidencia objetivo:** `exact/simulado`.
**Programa propuesto:** `qang-v027`.
**Tema recomendado `#20`:** Jarzynski/Crooks, Szilard, demonio de Maxwell, máquinas térmicas/refrigeradores, baterías más allá de Cap. 22.
**Frente mínimo verificable:** `T01` — **Jarzynski en dos medidas puntuales**.

## 83.0 Tesis

Termodinámica cuántica no se verifica por analogía con máquinas clásicas. Se separa:

- **trabajo `W`** por dos medidas puntuales de energía inicial/final;
- **fuente de no-equilibrio**; si no hay `W`, no hay fluctuación;
- **`ΔF`** entre distribuciones inicial y final de Gibbs a `β`;
- **Jarzynski:** `⟨exp(-βW)⟩ = exp(-βΔF)` para protocolo con estado inicial térmico y cuantización de trabajo por dos medidas puntuales;
- **Crooks:** `P_f(W)/P_r(-W) = exp(β(W-ΔF))`;
- **Szilard:** información medida + feedback + borrado; `W_extracted ≤ k_B T I` con `I` medida;
- **demonio de Maxwell:** medición + memoria + erase/borrado + `Landauer`; no se olvida el costo de borrado;
- **máquinas térmicas/refrigeradores:** `η_C`, `COP`, `η_II`, `σ`, `Q_h`, `Q_c`, `W_out`, `power`, `cycle time`, `stroke`, `alias`;
- **baterías más allá de Cap. 22:** `ergotropy`, `cyclicity`, `charging power`, `capacity`, `self-discharge`, `dissipated work`, `correlated batteries`.

Sin qang/ad hoc: “máquina cuántica” / “rendimiento alto” / “Maxwell demon funciona”.
Con qang v027: payload congelado + `qg_Z`/energía + control + ablación + Holm + SHA-256 + verificador reproducible.

## 83.1 Hipótesis preregistrada (T01)

- **Topic:** `T01`.
- **Nombre:** `jarzynski_two_point_measurement`.
- **Familia:** `quantum-thermodynamics`.
- **Métrica:** `jarzynski_residual`.
- **Null:** `0.0`.
- **Umbral propuesto:** `ε=1e-3` para simulación exacta; `1e-2` si hay ruido de disparo declarado.
- **Dirección:** `no_gain` / residual acotado; no `gain` sin `W`.
- **`n_total`:** `654`.
- **`n_control`:** `654`.
- **`control_offset_qga`:** `50`.
- **`alpha`:** `0.05`.
- **Seed propuesta:** `180001`.
- **`expected_status`:** `simulation`.
- **Evidencia:** `exact/simulado`.
- **Multiplicidad:** Holm; no confundir `T01` con todos los subtemas termodinámicos.

Hipótesis: `|⟨exp(-βW)⟩ - exp(-βΔF)| ≤ ε`, con `β`, `E0`, `E1`, `H(λ0)`, `H(λ1)`, `ρ_th(β,λ0)`, protocolo `λ_t`, `W=E_f-E_i`, `ΔF=-(1/β) ln(Z1/Z0)`, medidas inicial/final, `P(W)`, repeticiones, `seed`, exclusiones.

## 83.2 Verificador propuesto

```bash
python tools/verify_v027.py
```

Requisitos:

- `qang.qprereg_v027.prediction("T01")`;
- `qang.qfalsify.register(payload)` + SHA-256;
- `examples/data/v027.prereg`;
- `examples/data/v027.manifest`;
- `tests/test_qprereg_v027.py`, `tests/test_qv027_fronts.py`, `tests/test_verify_v027.py`;
- `set(FRONT_FUNCS)==set(topics())`;
- `decision=="confirmada"`;
- `value`, `standard_error`, `control_value`, `delta`, `ablation` (`coordinate_qg`, `cost_filter`, `model`);
- `evidence=="exact/simulado"`;
- no `measured` sin hardware.

## 83.3 Experimento simulable mínimo

```python
from qang.qv027_fronts import t01_jarzynski_two_point_measurement

result = t01_jarzynski_two_point_measurement()
assert result["evidence"] == "exact/simulado"
```

Simulación determinista con NumPy, sin Qiskit requerido. Sistema mínimo de dos niveles `E0`, `E1`. Estado inicial térmico `p0=1/(1+exp(-β(E0-E1)))`, `p1=1-p0`. Hamiltoniano inicial `H0`, final `H1`. Medida inicial de energía; protocolo `H(λ_t)`; medida final; `W=E_f-E_i`; histograma `P(W)`; `⟨exp(-βW)⟩`; `ΔF`; `Z0`, `Z1`. Control `λ1=λ0` o protocolo inverso. Ablación `coordinate_qg`, `cost_filter`, `model`. Seed fijo.

## 83.4 Extensiones no desarrolladas

`Crooks`, `Szilard`, `Landauer`, `Maxwell`, `refrigeradores`, `baterías`, `ergotropy`, `no-Markoviano`, `strong coupling`, `measurement-induced work`, `quantum Otto/Carnot/Stirling`, `squeezing`, `coherence`, `correlations`, `hardware`. Estas no quedan `confirmadas` por el mero payload `T01`.
