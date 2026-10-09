# Frozen local baseline

`previous_ai.py` is this project's enhanced implementation immediately before
the final optimization pass. It is retained byte-for-byte for reproducible
comparisons; it is not an external engine or the submission entry point.

SHA-256: `472f1f7181dbd9095546988370f149f6ca4d084be7d1eac72d1e60c7a8bb1ccf`

The final submission remains `../gomoku_ai.py`. The previous losses in
`../results/previous_losses.json` belong to this baseline, not the final AI.

`development_openings.json` records the 20 distinct two-stone openings used
in that version's development experiments. The final comparison excludes
these boards and duplicates among new boards, regardless of match outcomes.
