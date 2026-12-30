# Token-Aware MemForest v3 — limited engineering patch

Source: Gemini's `chatgpt_review_bundle_v3.txt` (four Python files extracted without changing filenames).

## Changes
- Judge parsing: strict JSON boolean, optional JSON fence, malformed response recorded as `correct=0`, `error_type=parse_error`. No substring fallback.
- Dev lock: exclusive creation, early refusal to overwrite, exact manifest and conversation split validation before Test, and locked ratio validation against registered sweep.
- Empty formatted contexts: count the actual placeholder text rather than zero. If the placeholder itself exceeds a tiny budget, no nodes are retrieved; the reported formatted token count still includes the placeholder.
- Compression cache key: unambiguous JSON encoding of existing fields, preserving the full ratio rather than rounding.
- Eight regression tests; original unit suite unchanged.

Compression, StructuredFactChecker, SafeCompressionGate, node merging, statistical bootstrap, cost ledger, and registered experiment thresholds (1.5 percentage points, 15% savings) are unchanged. The original default QA/judge prompts are still placeholders for the official templates. The lock is not a cryptographic proof of input data or enforcement of a single held-out run. Malformed judge output is scored as incorrect and should be audited before interpreting experimental results.

## Offline checks
```sh
pip install numpy
python test_unit_rigor_v3.py
python test_regressions_v3.py
```
Both passed during packaging (see TEST_RESULTS.txt). These tests do not establish actual QA accuracy, compression savings, or costs.

## Actual experiment
Install `numpy`, `tiktoken`, and `openai`; set `OPENAI_API_KEY` locally. Supply a verified official MemForest checkout, a frozen official AGPR JSON dump and the exact official QA/judge prompts as required by the original runner. Run the Dev stage to create a fresh lock, then the held-out Test stage using the same inputs and settings. See `run_experiment_v3.py` for commands. No live API experiment was performed here.
