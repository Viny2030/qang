# Registered sources of the `examples/` pre-registrations

Each file here is the exact script, byte for byte, whose SHA-256 is recorded in
`examples/data/<name>.prereg`. The scripts in `examples/` no longer match those
digests because the Findings block was added to their docstrings after the run.

Recovered on 2026-12-26: six by removing that block, and `neutrino_matter_qg.py`
and `neutrino_oscillation_qg.py` from the transcript of the session that wrote
them. The executable code is the same as in `examples/` at that date.

This shows which file was registered. It does not by itself prove that the
registration preceded the run: the timestamp in each `.prereg` is self-declared.
Do not edit these files. `tests/test_prereg_bytes.py` checks them.
