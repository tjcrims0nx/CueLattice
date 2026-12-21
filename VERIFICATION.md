# CueLattice v0.8 verification

The original nine checks and six new checks ran with both checkpoints. Full replay used content tokens, the deployed inference interface and context lengths 8 through 40. The replay compares each correctness flag and target log loss against the stored evaluation.

```json
[
  {
    "tag": "s",
    "positions": 2640,
    "max_loss_error": 2.2747201544603968e-07,
    "correctness_mismatches": 0
  },
  {
    "tag": "l",
    "positions": 2640,
    "max_loss_error": 2.5736186741731615e-06,
    "correctness_mismatches": 0
  }
]
```

Run `python check7.py`, `python check8.py` and `python check8.py --full` after fetching the larger checkpoint.

```text
test_batch (__main__.TestCueLattice.test_batch) ... ok
test_independent_transformer (__main__.TestCueLattice.test_independent_transformer) ... ok
test_invalid (__main__.TestCueLattice.test_invalid) ... ok
test_manifest (__main__.TestCueLattice.test_manifest) ... ok
test_parameters (__main__.TestCueLattice.test_parameters) ... ok
test_replay_all_lengths (__main__.TestCueLattice.test_replay_all_lengths) ... ok
test_stopping_rule (__main__.TestCueLattice.test_stopping_rule) ... ok
test_summary (__main__.TestCueLattice.test_summary) ... ok
test_support_is_causal (__main__.TestCueLattice.test_support_is_causal) ... ok

----------------------------------------------------------------------
Ran 9 tests in 39.368s

OK
Model checks on ['s', 'l']
test_all_lengths (__main__.Checks.test_all_lengths) ... ok
test_distinct_contexts (__main__.Checks.test_distinct_contexts) ... ok
test_input (__main__.Checks.test_input) ... ok
test_locks_and_search (__main__.Checks.test_locks_and_search) ... ok
test_results (__main__.Checks.test_results) ... ok
test_shortlist_objective (__main__.Checks.test_shortlist_objective) ... ok

----------------------------------------------------------------------
Ran 6 tests in 38.319s

OK

```
