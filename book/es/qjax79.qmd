# Propuesta Cap. 79 — QEC estabilizador + surface code (payload v025)

**Estado:** propuesta de capítulo; no se afirma resultado en hardware.
**Evidencia objetivo:** `exact/simulado`.
**Payload v025:** `qang.qprereg_v025.prediction("S01")`.
**Tema:** QEC avanzada, empezando por el frente verificable mínimo; el formalismo estabilizador, surface/toric/color codes, MWPM, umbral, lattice surgery, magic state distillation y tolerancia a fallos quedan como ampliación, no como resultado ya medido.

## 79.0 Tesis

El capítulo separa **corregir errores** de **verificar que una corrección reduce error lógico**. La lectura qang no sustituye un decodificador; supla información blanda por qubit para un decodificador T1-aware, con baseline MW (minimum-weight) bajo el mismo ruido y el mismo número de disparos.

Sin qang/ad hoc: síndrome crudo → MW naive → métrica post hoc.
Con qang v025: `qg_Z` por qubit + payload congelado + SHA-256 + regla Holm + ablación.

## 79.1 Hipótesis preregistrada (S01)

- **Topic:** `S01`.
- **Nombre:** `surface_d3_t1_logical_gain`.
- **Familia:** `qec+stabilizer`.
- **Métrica:** `logical_error_gain_mw_minus_t1aware`.
- **Null:** `0.0`.
- **Umbral:** `1e-4`.
- **Dirección:** `gain`.
- **`n_total`:** `4096`.
- **`n_control`:** `4096`.
- **`control_offset_qga`:** `50`.
- **`alpha`:** `0.05`.
- **Seed:** `178001`.
- **`expected_status`:** `simulation`.
- **Potencia:** binomial unilateral, `p0=0.5`, `p1=0.55`, target `0.8`, `min_shots=654`.
- **Multiplicidad:** Holm sobre familia `["S01","S02","S03"]`, `alpha=0.05`.

La hipótesis es que `p_MW - p_T1-aware > threshold`, con `value`, `standard_error`, `control_value`, `delta`, `decision`, `ablation` (`coordinate_qg`, `cost_filter`, `model`) y `evidence` exactamente como emite `qang.qv025_fronts`.

## 79.2 Verificador

```bash
python tools/verify_v025.py
```

Artefactos congelados:

- `examples/data/v025.prereg`
- `examples/data/v025.manifest`
- `qang/qprereg_v025.py`
- `qang/qv025_fronts.py`
- `tools/verify_v025.py`
- `tests/test_qprereg_v025.py`
- `tests/test_qv025_fronts.py`
- `tests/test_verify_v025.py`

El verificador recalcula `qang.qfalsify.register`, comprueba `power`, Holm, hashes SHA-256 y re-ejecuta `qang.qv025_fronts.FRONT_FUNCS["S01"]`. **No se presenta como ganancia hardware.**

## 79.3 Experimento simulable

```python
from qang.qv025_fronts import s01_surface_d3_t1_logical_gain

result = s01_surface_d3_t1_logical_gain()
assert result["evidence"] == "exact/simulado"
```

Simulación determinista con NumPy, seed `178001`, sin Qiskit ni `pymatching`. Código `d=3`, 9 qubits de dato, Z-stabilizers, memoria Z, ruido T1 simplificado, MW vs T1-aware soft `qg_Z`, control de bajo ruido con `seed + control_offset_qga`.

## 79.4 Alcance honesto

Este frente **no** demuestra tolerancia a fallos completa ni supera umbral en hardware. Falta MWPM real, amplitud damping completa, erasure, surface/toric/color, lattice surgery, magic state distillation, leakage, crosstalk, calibración y replicación. Si `decision != "confirmada"`, el capítulo debe decirlo, no reescribir la regla.
