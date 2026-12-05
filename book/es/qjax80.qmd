# Propuesta Cap. 80 — QFT/QPE/Shor y lectura qang (payload v025)

**Estado:** propuesta de capítulo; no se afirma factorización ni hardware.
**Evidencia objetivo:** `exact/simulado`.
**Payload v025:** `qang.qprereg_v025.prediction("S02")`.
**Tema:** QFT, estimación de fase y Shor/factorización; el payload v025 cubre el núcleo verificable mínimo QPE/QFT, no Shor completo.

## 80.0 Tesis

La QFT no se trata como “fuera del filtro”. Se separa la QFT/QPE estándar de la **lectura qang posterior**: histograma naive vs estimador marginal `qg` de los bits del registro de conteo. El algoritmo de Shor queda como capa superior que requiere orden, modular exponentiation, QPE y postprocesamiento clásico; no se confunde con una ventaja medida por qang.

Sin qang/ad hoc: `argmax` del histograma → fase.
Con qang v025: probabilidades marginales por bit `qg_Z`, payload congelado, control, ablación, Holm y verificador SHA-256.

## 80.1 Hipótesis preregistrada (S02)

- **Topic:** `S02`.
- **Nombre:** `qpe_phase_qg_readout_gain`.
- **Familia:** `algorithms+qft`.
- **Métrica:** `phase_mse_gain_naive_minus_qg`.
- **Null:** `0.0`.
- **Umbral:** `1e-5`.
- **Dirección:** `gain`.
- **`n_total`:** `4096`.
- **`n_control`:** `4096`.
- **`control_offset_qga`:** `50`.
- **`alpha`:** `0.05`.
- **Seed:** `178002`.
- **`expected_status`:** `simulation`.
- **Potencia:** binomial unilateral, `p0=0.5`, `p1=0.55`, target `0.8`, `min_shots=654`.
- **Multiplicidad:** Holm sobre familia `["S01","S02","S03"]`, `alpha=0.05`.

La hipótesis es `MSE_naive - MSE_qg > threshold`, con `value`, `standard_error`, `control_value`, `delta`, `decision`, `ablation`, `evidence`, `seed`.

## 80.2 Verificador

```bash
python tools/verify_v025.py
```

Payload: `qang.qprereg_v025.prediction("S02")`.
Digest: `qang.qfalsify.register(payload)`.
Artefactos: `examples/data/v025.prereg`, `examples/data/v025.manifest`, `tools/verify_v025.py`, tests `tests/test_qprereg_v025.py`, `tests/test_qv025_fronts.py`, `tests/test_verify_v025.py`.
Función ejecutable: `qang.qv025_fronts.s02_qpe_phase_qg_readout_gain`. El verificador exige `decision == "confirmada"`, `value > threshold`, `delta == value - null`, `standard_error > 0`, ablación `coordinate_qg/cost_filter/model`, Holm y hashes.

## 80.3 Experimento simulable

```python
from qang.qv025_fronts import s02_qpe_phase_qg_readout_gain

result = s02_qpe_phase_qg_readout_gain()
assert result["evidence"] == "exact/simulado"
```

Simulación determinista por seed `178002`, sin Qiskit requerido. QPE de **3 bits** sobre fase conocida `phi=0.34375` (`11/32`, no representable exactamente por 3 bits), `n_total=4096`, `trials=64`, `shots` por trial `4096`, construcción exacta de amplitudes QPE/QFT, `argmax` naive vs `_phase_from_qg`, error circular, control `phi_c=0.375` (`3/8` representable) con `seed + 1000 + t`, `control_offset_qga=50` en payload.

## 80.4 Alcance honesto

No se desarrolla aquí **Shor completo**, factorización, estimación de orden, QPE sin fase conocida, QFT inversa en hardware, barras de error completas ni ventaja medida. Falta demostrar QFT compilada, profundidad, ruido, amplitude estimation, QSVT/block encoding/qubitization, HHL y Shor/factorización como capítulos separados. Si la ganancia `MSE_naive - MSE_qg` no cruza `1e-5` con Holm, el resultado no se marca `confirmada`.
