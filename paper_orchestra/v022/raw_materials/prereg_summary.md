# v022 PaperOrchestra Raw Materials

## Scope
- Program: `qang-v022`
- Topics: T01-T04 (chemistry Fisher, VQE T1 bias, kernel Gram repair, barren plateau variance ratio)
- Evidence label: `exact/simulado` only.
- No `measured gain` claim is allowed without hardware artifact and associated verifier.

## Preregistered contract
- `alpha=0.05`, `n_total=n_control=65536`, `control_offset_qga=50` (registered constant).
- `null` and `null_value` present and equal per topic.
- `control_delta` measured from control arm; decision by `qang.qaudit.effect_decision`.
- Seeds: 175001-175004. Thresholds/directions as frozen in `examples/data/v022.prereg`.

## Traceability
- Prereg: `examples/data/v022.prereg`
- Manifest: `examples/data/v022.manifest`
- Front code: `qang/qv022_fronts.py`
- Prereg code: `qang/qprereg_v022.py`
- Verifier: `tools/verify_v022.py`
- Book: `book/es/qjax66-69.qmd`, `book/en/qjax66-69.qmd`, `book/es/apendice_m.qmd`, `book/en/appendix_m.qmd`

## Reproduction
- `$env:PYTHONPATH='.'; python tools/verify_v022.py`
- `$env:PYTHONPATH='.'; python tools/verify_cap66.py` (and cap67-69)
- `$env:PYTHONPATH='.'; python tools/check_indices.py`
- `$env:PYTHONPATH='.'; python tools/check_book_parity.py`
- `$env:PYTHONPATH='.'; python tools/check_book_api.py`
