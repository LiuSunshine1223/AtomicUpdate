# Study 2 Four-Quadrant Stratified Blind Human Audit (n = 200)

This directory archives the completed 200-row blind human audit of the Study 2 deterministic semantic state scorer (`Y_sem` and duplicate-tolerant `Y_sem_dup`).

## Sampling Protocol
- **Population**: All 7,200 Study 2 (`formal_g3`) step states, stratified across the four `(Y_sem, Z_tgt_DS)` quadrants with fixed seed `20261201`:
  - `Y1_Z1`: 60 sampled states
  - `Y1_Z0`: all 28 states (100% exhaustive)
  - `Y0_Z1` (masked defects): 60 sampled states
  - `Y0_Z0`: 52 sampled states
- **Blinding**: All 200 rows were randomly permuted (`AUD_001`..`AUD_200`) and annotated blind to updater model, edit interface, localization mode, deterministic scorer verdict, and reader QA outcome, inspecting only the clean initial memory state, cumulative update instructions, and final executed Markdown blocks.
- **Annotator**: Conducted by one author (single-rater blinded audit); all 200 item-level verdicts are archived verbatim in `blind_audit_200_rater1.csv` for independent inspection.

## Files
- `blind_audit_200_rater1.csv`: Verbatim 200-row human verdicts (`rater_state_clean_strict_1_or_0`, `rater_state_clean_allow_dup_1_or_0`, `rater_defect_type_if_0`, `rater_notes`).
- `audit_200_key.jsonl`: Stratified sample metadata and pre-correction deterministic scorer / DeepSeek-Flash QA keys.
- `audit_200_summary.json`: Offline-verified confusion matrix, Cohen's kappa, quadrant error rates, and exact 95% Clopper-Pearson upper bounds.

## Offline Verification
```bash
python -B scripts/exp6_natural_blocks/verify_human_audit_200.py --check
```
