# Verification record

The bundle was checked in the build environment on 17 June 2026.

## Checks completed

- Python compilation of `hvac_v3_engine.py`, `analysis_core.py`, and `streamlit_app.py`: passed.
- Unit tests: 3 passed.
- End-to-end ablation smoke test: passed.
- Corrected state-update audit in the smoke test: passed for every row.
- Two-sample paired robustness smoke test: passed.
- Morris API smoke test: passed.
- Sobol API smoke test: passed.
- Streamlit HTTP startup test: returned HTTP 200.

## Scope of verification

These tests verify software execution, experiment switching, paired sampling and state-update auditing. They do not constitute field validation of the HVAC model or establish that the default uncertainty ranges are universally applicable.
