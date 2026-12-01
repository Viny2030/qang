# v022 Claims Boundary

## Allowed
- Claims labeled `exact/simulado` and traceable to preregistered payload hash, manifest hash, seed, front result, and verifier output.
- Comparative claims `with qang` vs `without qang` with `delta`, `decision`, `standard_error`, `control_value/control_delta`, and ablation `coordinate_qg/cost_filter/model`.

## Forbidden
- `measured gain`, hardware advantage, or physical performance claims unless a hardware/data artifact and its verifier are present in-repo and cited.
- Any claim that changes preregistered thresholds/seeds/direction after observing results.

## Required citation fields per claim
- `program`, `topic`, `seed`, `threshold`, `direction`, `null/null_value`
- `value`, `with_qang`, `without_qang`, `delta`, `control_delta`, `decision`
- `evidence`
- `prereg payload hash`, `code digest`, `manifest entry`
- verifier command and observed output
