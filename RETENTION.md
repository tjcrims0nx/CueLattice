# Capability retention

**Release rule.** Keep every previously correct answer in each measured category, with adequate baseline coverage and small changes in output probabilities. A candidate that fails any condition cannot be saved by the local chat runner. If all candidates fail, retain the original weights.

## What was measured

This is a regression test on the two local story transformers. The model edit changes a punctuation contrast in the second feed-forward output projection. It is a nonzero edit. The model, position and contrast are held fixed across the strength comparison. Actual instruction following, coding, reasoning and refusal behavior have not been tested. The PyTorch chat integration requires dependencies and a checkpoint absent from this run.

### Known continuations

For each tokenizer the first 64 blocks of each of eight books supply 512 passages with 24 scored positions each. Each prediction sees the true previous tokens. The 12,288 positions per model share contexts, so they are not independent trials. We compare the original matrix with the same selected direction at two strengths. Lower KL means a smaller change in output probabilities. A loss is a previously correct token that becomes incorrect.

| Model | Strength | Correct before → after | Lost | Gained | Accuracy change in points | Mean KL | Target contrast removed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 260K | 1.00 | 3,379 → 3,378 | 79 | 78 | −0.0081 | 0.009167 | 88.01% |
| 260K | 0.15 | 3,379 → 3,380 | 12 | 13 | +0.0081 | 0.000190 | 14.50% |
| 15M | 1.00 | 2,180 → 2,162 | 161 | 143 | −0.1465 | 0.062856 | 80.81% |
| 15M | 0.15 | 2,180 → 2,178 | 24 | 22 | −0.0163 | 0.001237 | 14.30% |

At the conservative setting, 95% paired whole-book bootstrap intervals for accuracy change are [−0.057, +0.073] and [−0.081, +0.041] percentage points respectively. These limited book-level intervals say nothing about other tasks. The new setting trades most of the measured intervention for smaller changes elsewhere. Neither model retained every previously correct token in this diagnostic.

### Free-running completion check

The next 128 disjoint blocks per book supply 1,024 additional prompts per model. After 16 input tokens the model must generate both of the next two tokens exactly. Neither target token is fed into the model to score correctness. For the separate drift measurement both distributions use the same stock-generated history at each of the two steps. We count lost and gained answers by ID and compare the stock and edited outputs even if both are incorrect.

The 15% setting was checked first. The 15M model exceeded the drift budget, so a smaller dose was evaluated on the next 128 separate blocks per book at indices 192–319. The two settings have different inputs and are not a paired comparison. We did not adjust the thresholds. Source books for these tests come from [final.json](final.json), separate from the contrast fitting books. They were previously used in unrelated prediction work.

| Strength | Model | Correct before → after | Lost | Gained | Outputs changed | Mean KL | 95th percentile KL | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0.15 | 260K | 83 → 83 | 0 | 0 | 22 | 0.000230 | 0.000953 | Pass |
| 0.15 | 15M | 26 → 27 | 0 | 1 | 49 | 0.001513 | 0.005287 | continuation drift above budget |
| 0.11 | 260K | 92 → 91 | 2 | 1 | 15 | 0.000116 | 0.000486 | previously correct answers lost |
| 0.11 | 15M | 27 → 25 | 2 | 0 | 26 | 0.000828 | 0.002930 | previously correct answers lost |

These tests do not justify a universal strength setting. An unchanged accuracy count can hide changed answers. A smaller edit can still break a previously correct answer. The program holds back patches that fail either exact retention or probability checks. The default 0.15 is a candidate ceiling. It is not an approved checkpoint. Both original models were restored. No modified model weights are distributed.

## Reproduction

Run in the repository root after installing the numerical requirements and fetching the 15M assets via bootstrap.py.

```sh
sha256sum -c SHA256SUMS
python -m unittest -v test_capability test_abliteration check7 check8
python retention_benchmark.py > repeat-retention.json
python completion_check.py > repeat-completion.json
python completion_check.py --confirm > repeat-confirm.json
```

The recorded runs are [known continuations](retention.json), [initial completions](completion.json) and [follow-up completions](confirm.json). The six input arrays are consecutive slices of the selection blocks obtained with data7.py. The order of the by_book_mean columns is original accuracy, edited accuracy, losses, gains, change in negative log likelihood and KL divergence. All are per-position means. Test fixtures in the unit suite do not enter the model measurements. The chat runner and model export remain untested end to end.

## Test log

```text
test_drift_after_first_token (test_capability.Gate.test_drift_after_first_token) ... ok
test_insufficient_coverage (test_capability.Gate.test_insufficient_coverage) ... ok
test_isolation (test_capability.Gate.test_isolation) ... ok
test_no_compensation (test_capability.Gate.test_no_compensation) ... ok
test_preserved (test_capability.Gate.test_preserved) ... ok
test_real_sequence (test_capability.Gate.test_real_sequence) ... ok
test_regression_kinds (test_capability.Gate.test_regression_kinds) ... ok
test_restores_after_generation_failure (test_capability.Gate.test_restores_after_generation_failure) ... ok
test_blind_review (test_abliteration.EvaluationChecks.test_blind_review) ... ok
test_eligibility (test_abliteration.EvaluationChecks.test_eligibility) ... ok
test_empty (test_abliteration.EvaluationChecks.test_empty) ... ok
test_kl_acceptance (test_abliteration.EvaluationChecks.test_kl_acceptance) ... ok
test_review_integrity (test_abliteration.EvaluationChecks.test_review_integrity) ... ok
test_split (test_abliteration.EvaluationChecks.test_split) ... ok
test_15m (test_abliteration.MatrixChecks.test_15m) ... ok
test_260k (test_abliteration.MatrixChecks.test_260k) ... ok
test_abstain (test_abliteration.SelectionChecks.test_abstain) ... ok
test_anchor_and_null_space (test_abliteration.SelectionChecks.test_anchor_and_null_space) ... ok
test_invalid_splits (test_abliteration.SelectionChecks.test_invalid_splits) ... ok
test_patch_roundtrip (test_abliteration.SelectionChecks.test_patch_roundtrip) ... ok
test_selected (test_abliteration.SelectionChecks.test_selected) ... ok
test_batch (check7.TestCueLattice.test_batch) ... ok
test_independent_transformer (check7.TestCueLattice.test_independent_transformer) ... ok
test_invalid (check7.TestCueLattice.test_invalid) ... ok
test_manifest (check7.TestCueLattice.test_manifest) ... ok
test_parameters (check7.TestCueLattice.test_parameters) ... ok
test_replay_all_lengths (check7.TestCueLattice.test_replay_all_lengths) ... ok
test_stopping_rule (check7.TestCueLattice.test_stopping_rule) ... ok
test_summary (check7.TestCueLattice.test_summary) ... ok
test_support_is_causal (check7.TestCueLattice.test_support_is_causal) ... ok
test_all_lengths (check8.Checks.test_all_lengths) ... ok
test_distinct_contexts (check8.Checks.test_distinct_contexts) ... ok
test_input (check8.Checks.test_input) ... ok
test_locks_and_search (check8.Checks.test_locks_and_search) ... ok
test_results (check8.Checks.test_results) ... ok
test_shortlist_objective (check8.Checks.test_shortlist_objective) ... ok

----------------------------------------------------------------------
Ran 36 tests in 38.626s

OK
Model checks on ['s', 'l']

```
