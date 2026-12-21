# Ablation evidence · Local CPU runs

## What the result means

This is a mechanical test of how selectively a weight edit removes a measured contrast. The two pretrained story models do not provide a chat refusal benchmark. No refusal rate, bypass success, general model quality, priority or superiority over another project can be inferred.

The selective method cut movement of the reference activations by a factor of **6.46 to 14.41** relative to ordinary orthogonal projection. The target contrast fell by 80.29% to 91.13%. The trade-off is visible below. The orthogonal edit removed slightly more of the target contrast in each comparison. The paired midpoint constraint often did better at preserving the final distribution on unrelated text.

## Method

Each observation is a naturally occurring 16-token window ending in a period or comma. Pairs match on the immediately preceding token. The comma is the protected reference. A match does not control all the preceding words. This signal was chosen to exercise the algorithm on actual activations without assigning refusal labels to story text. Unrelated control windows come from other passages without either punctuation mark in the searched suffix. Each window has its own source block. The edit targets the second feed-forward output matrix and affects all positions. Fit, validation and evaluation use four, two and two different books respectively. No generated text is used for these measurements.

Panels A and B use separate blocks in the same eight books. Panel C uses eight other titles from the earlier development corpus. Each panel fits a fresh edit. The simpler reference baseline was added after panel A. The selection rule allowing a one-point contrast tolerance was introduced after inspecting A and B. Panel C had not been scored for this experiment. These are exploratory runs with limited controls and overlapping source material, not six independent replications.

Reference and control drift are Frobenius norms of the changes in projection outputs divided by the original norms. Contrast removed is one minus the ratio of edited and original mean-difference norms. KL measures change to the full next-token distribution on control inputs in nats, in the direction from original to edited. Lower drift and KL are better.

| Model | Panel | Method | Contrast removed | Reference drift | Control drift | Mean KL |
|---|---|---|---:|---:|---:|---:|
| 260K | A | orthogonal | 88.16% | 47.16% | 13.77% | 0.01786 |
| 260K | A | paired | 88.14% | 51.54% | 9.50% | 0.00917 |
| 260K | A | anchor | 88.02% | 3.64% | 10.32% | 0.01009 |
| 260K | A | strict | 88.05% | 3.29% | 10.37% | 0.01059 |
| 260K | A | selective | 88.01% | 3.35% | 10.09% | 0.00982 |
| 260K | B | orthogonal | 84.86% | 48.75% | 12.68% | 0.01122 |
| 260K | B | paired | 84.86% | 51.72% | 8.14% | 0.00504 |
| 260K | B | anchor | 84.59% | 4.06% | 8.96% | 0.00762 |
| 260K | B | strict | 84.55% | 3.98% | 8.45% | 0.00653 |
| 260K | B | selective | 84.55% | 3.98% | 8.45% | 0.00653 |
| 260K | C | orthogonal | 91.16% | 46.29% | 13.55% | 0.01260 |
| 260K | C | paired | 91.12% | 52.44% | 9.18% | 0.00524 |
| 260K | C | anchor | 91.14% | 4.31% | 9.67% | 0.00819 |
| 260K | C | strict | 91.13% | 3.21% | 9.25% | 0.00622 |
| 260K | C | selective | 91.13% | 3.21% | 9.25% | 0.00622 |
| 15M | A | orthogonal | 80.83% | 48.97% | 9.39% | 0.02506 |
| 15M | A | paired | 80.82% | 42.24% | 4.60% | 0.00623 |
| 15M | A | anchor | 80.48% | 16.60% | 12.94% | 0.06645 |
| 15M | A | strict | 80.81% | 4.78% | 9.04% | 0.04909 |
| 15M | A | selective | 80.81% | 4.78% | 9.04% | 0.04909 |
| 15M | B | orthogonal | 81.32% | 48.70% | 9.57% | 0.02478 |
| 15M | B | paired | 81.20% | 41.59% | 5.53% | 0.00978 |
| 15M | B | anchor | 80.21% | 19.61% | 16.01% | 0.05837 |
| 15M | B | strict | 80.29% | 7.54% | 11.13% | 0.03760 |
| 15M | B | selective | 80.29% | 7.54% | 11.13% | 0.03760 |
| 15M | C | orthogonal | 80.60% | 48.89% | 9.37% | 0.02755 |
| 15M | C | paired | 80.58% | 41.15% | 4.12% | 0.00373 |
| 15M | C | anchor | 80.60% | 14.00% | 8.86% | 0.03423 |
| 15M | C | strict | 80.53% | 4.00% | 5.93% | 0.01207 |
| 15M | C | selective | 80.46% | 4.62% | 6.10% | 0.01481 |

**Reading the controls.** Orthogonal projects out the output direction. Paired protects the input midpoint. Anchor preserves the reference mean with a plain Euclidean solve. Strict chooses the least remaining contrast within the validation budgets. Selective accepts a near-tie to minimize the worse of the two validation drifts. The search permits higher ranks, but rank one won every panel. The extra axes have no demonstrated advantage here.

The selective method exceeded 10% **test** control drift on 260K A and 15M B. Its mean control KL was higher than orthogonal on 15M A and B. Validation thresholds do not guarantee test outcomes. The benchmark reports all chosen edits even when they later perform poorly. The additional pre-export KL gate in the experimental chat runner was introduced in response to this finding. This table does not evaluate that gate.

## Reproduce

Use the commands in [the README](README.md). Run `python benchmark_ablation.py > repeat.json` in the repository root. The [recorded JSON](ablation-results.json) includes sample counts, every candidate, settings, 95th-percentile KL and top-choice changes. The NumPy test also restores the original matrix and checks the resulting distributions for exact equality. The candidate search uses 48 configurations per run. Tests of scoring and split validation use unit fixtures, which do not enter model evaluation.

The first two panels use the bundled token blocks in cache. Panel C uses the development blocks from [fresh.json](fresh.json). To regenerate them, run the input generation step in [the earlier study](STUDY.md) and compare the x arrays in cache/{s,l}-dev-tokens.npz with {s,l}-audit-tokens.npz. Both tokenizers use the same books but can select different passages.

## Local test run

```text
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
Ran 28 tests in 39.988s

OK
Model checks on ['s', 'l']
```
