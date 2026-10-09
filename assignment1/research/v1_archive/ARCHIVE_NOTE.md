# Frozen v1 audit snapshot

This directory is a pre-promotion snapshot of `assignment1` created on 2026-10-05 before
`assignment1/gomoku_ai.py` was promoted to the v2 implementation.

- `gomoku_ai.py` is the original v1 source used by the historical v1 evidence.
- The copied `results/` and research evidence are not rewritten after promotion.
- Run commands from this directory; do not point the historical verifiers at the live
  parent directory after v2 promotion.
- `assignment-one` remains the immutable Git reference for the original submitted v1.

A safe v1 replay command is:

```powershell
python -B -S .\verify_results.py --output .\results\verification_v1_local.json
```

Choose a fresh output filename on every rerun. The original 2026-10-05 recheck is
retained in `results/verification_v1_recheck.json`; do not overwrite it.
