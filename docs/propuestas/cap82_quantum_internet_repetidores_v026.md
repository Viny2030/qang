# Propuesta Cap. 82 — Quantum internet: redes y repetidores (payload v026)

**Estado:** propuesta de capítulo; no se afirma resultado en hardware.
**Evidencia objetivo:** `exact/simulado`.
**Payload v026:** `qang.qprereg_v026.prediction("R01")`.
**Tema recomendado:** quantum internet — repetidores, memorias, entanglement swapping/distillation, transductores, routers, sincronización.
**Frente v026 mínimo:** `R01` verifica **swapping de entrelazamiento ideal** sobre dos pares Bell; **no** demuestra ventaja de repetidor, memoria, distillation, transducción, routing ni sincronización física.

## 82.0 Tesis

La red cuántica no se verifica por “conectividad” ni por pares de Bell aislados. Se separa:

- **entanglement swapping:** una medición de Bell en el repetidor conecta entrelazamiento entre nodos que no interactuaron directamente;
- **heralding:** el éxito/fracaso debe ser anunciado; no se cuenta un par no heralded;
- **memoria:** `T_mem`, `t_mem`, leakage, retrieval, reload y timing son recursos verificables;
- **distillation:** purificación consume pares y disparos; no se asume `F=1` con ruido;
- **routing/sincronización:** transductores, relojes, detector timing, `clock sync`, `router` y `memory scheduling` son capas distintas.

Sin qang/ad hoc: “hay entrelazamiento” / “hay repetidor” / “mejora red”.
Con qang v026: payload congelado + `qg_Z`/correlaciones + control + ablación + Holm + SHA-256 + verificador reproducible.

## 82.1 Hipótesis preregistrada (R01)

- **Topic:** `R01`.
- **Nombre:** `repeater_entanglement_swapping_fidelity`.
- **Programa:** `qang-v026`.
- **Familia:** `quantum-internet+repeaters`.
- **Métrica:** `swapped_bell_fidelity`.
- **Null:** `0.0`.
- **Umbral:** `1e-12`.
- **Dirección:** `gain`.
- **`n_total`:** `654`.
- **`n_control`:** `654`.
- **`control_offset_qga`:** `50`.
- **`alpha`:** `0.05`.
- **Seed:** `179001`.
- **`expected_status`:** `simulation`.
- **Evidencia:** `exact/simulado`.
- **Potencia:** `test="structural_exact"`, `target=1.0`, `min_shots=654`; no es prueba de sampling ni hardware.
- **Multiplicidad:** Holm familia `["R01"]`, `alpha=0.05`.
- **Nuance:** `ideal entanglement swapping; no repeater advantage or hardware`.

## 82.2 Verificador

```bash
python tools/verify_v026.py
```

Artefactos congelados:

- `examples/data/v026.prereg`
- `examples/data/v026.manifest`
- `qang/qprereg_v026.py`
- `qang/qv026_fronts.py`
- `tools/verify_v026.py`
- `tests/test_qprereg_v026.py`
- `tests/test_qv026_fronts.py`
- `tests/test_verify_v026.py`

El verificador recalcula `qang.qfalsify.register`, comprueba hashes SHA-256, `REQUIRED`, Holm, `set(FRONT_FUNCS)==set(topics())`, `decision=="confirmada"`, `value > threshold`, `delta == value - null`, `standard_error > 0`, ablación `coordinate_qg/cost_filter/model`, `evidence=="exact/simulado"`. **No se presenta como ganancia hardware.**

## 82.3 Experimento simulable

```python
from qang.qv026_fronts import r01_repeater_entanglement_swapping_fidelity

result = r01_repeater_entanglement_swapping_fidelity()
assert result["evidence"] == "exact/simulado"
assert result["decision"] == "confirmada"
```

Simulación determinista con NumPy, seed `179001`, sin Qiskit. `|Phi+>_01 |Phi+>_23`; medición de Bell ideal sobre qubits `1,2`; corrección local de Pauli; salida `|Phi+>_03` entre nodos extremos. `value = swapped_bell_fidelity - null`. `with_qang=1.0`, `without_qang=0.0`, `delta=value`, `standard_error=1e-15` para check estructural exacto. Control estructural `control_value=0.0`. Ablación `coordinate_qg=input_norm-1`, `cost_filter=output_fidelity-input_norm`, `model=control_value`.

## 82.4 Alcance honesto

No se afirma **repeater advantage**, distillation, memorias cuánticas reales, transductores microonda-óptico, routers, sincronización de relojes, heralding físico, pérdida de fibra, ruido de memoria, `entanglement swapping` ruidoso, `entanglement distillation`, `QKD`, seguridad de red ni hardware. Esos temas requieren payloads futuros (`R02...`) y modelos de canal explícitos. Si no hay `hardware`, no se dice `measured`; si no hay verificador, no se dice `confirmada`.
