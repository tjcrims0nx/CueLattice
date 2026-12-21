# CueLattice Chord

**An activation ablation experiment for two small story models.** The selected configuration in the initial component study lets the current activation choose a direction while keeping the reference fixed. It measures context in coordinates the edit cannot change. This lets us divide one layer's drift allowance into several steps with a predictable combined result.

[Implementation](chord.py) · [Component study](components.jsonl) · [Matched comparisons](bounds.jsonl) · [Word comparisons](word-bounds.jsonl) · [Transfer](transfer-chord.jsonl) · [Prediction checks](direction-retention.jsonl) · [Reproduce](#reproduce)

**The main finding is about choosing when to edit.** Giving a kernel baseline just the on/off decisions from CueLattice improved its scale-independent score in all 24 separately fitted comparisons and 12 of 16 changed-delay comparisons. With equal movement on every row the kernel often chose a better direction. [Read the controls and limitations](#separating-the-effect-of-an-edit-from-the-effect-of-shrinking-everything).

The original distance score rewards shrinking everything. At a 0.5% per-row limit the median reduction of the target difference was **0.288%** across 24 separately fitted comparisons. The absolute effect is small. The method beat a fixed direction in 24 of 24 and direct kernel regression in 22 of 24. Ordinary clipping of the same direction removed slightly more in every comparison. When the cue moved and the fit stayed fixed, kernel regression won all four times.

These tests change a punctuation or word token in a passage. They establish neither removal of a learned behavior nor retention of general capabilities. No instruction model, refusal behavior, or head-to-head run of a third-party project was evaluated. The experiment leaves checkpoint weights untouched and requires a runtime intervention.

## Design

An earlier [delayed intervention](../margin/README.md) used the state at a known cue position. A simple rule applying 15% of the training mean correction whenever that token was a period came within **0.091 percentage points** of the delayed result in each of six audit comparisons on the mean contrast metric. That rule gets information the new method does not receive. It motivated a stricter question. Can the current activation supply both the direction and the amount, and can the edit preserve the information used to choose that direction?

Let x be one input to the second feed-forward output projection W. Use column vectors in the equations. For calibration take paired activations a and b from sequences differing in one earlier token. Fit each checkpoint separately.

1. Compute an orthonormal basis Q for the span of the training differences a − b using SVD. Define k(x) = x − QQᵀx. Both members of each fitted pair have the same key up to singular value truncation. Any edit inside the span leaves the key unchanged.
2. Fit Gaussian kernel ridge regression on midpoint keys to predict Qᵀ(a − b) around its training mean. Use the median squared distance between distinct training indices as the kernel scale and 0.2 on the diagonal. Denote the prediction by v and its lift by d = Qv. Use the training mean of Qᵀb as reference μ. The first version also predicted a local μ. The [component comparison](components.py) isolates these choices.
3. Let M be the regularized inverse covariance of Qᵀb and projected control rows. Use h = vᵀM(Qᵀx − μ) / (vᵀMv). Moving x to x − αd leaves k, μ and v unchanged and subtracts α from h. Stop at the reference boundary. Degenerate fits with no contrast or no remaining context dimensions are rejected.
4. At application time the fitted map takes the current activation alone, plus W and a scalar budget for the bounded mode. It has no raw token IDs, lag, partner row or label. Earlier tokens still influence the hidden state.

For arrays of shape (pairs, 2, width), (controls, width), (rows, width) and W of shape (outputs, width) the selected setting is

```python
from chord import Chord

edit = Chord.fit(pairs, controls).localize(reference=False, direction=True)
edited_rows = edit.bounded(rows, W, budget=0.005)
```

### Why the bounded edit composes

For g = Wd with nonzero norm, take u = g / ‖g‖, y = Wx, n = ‖y‖ and p = uᵀy. Travel along −u at speed ‖y‖. The equations p′ = −n and n′ = −p give the following output distance at time t = log(1 + ε).

```text
L = n sinh(t) − p (cosh(t) − 1)
  = ε [ n − (n + p) ε / (2 (1 + ε)) ]
α = min(max(h − offset, 0), L / ‖g‖)
x' = x − α d
```

Because −n ≤ p ≤ n, the displacement is between zero and εn. The implementation leaves the row alone when g or y is zero. The unchanged key fixes the entire line of motion. Stopping at the boundary therefore preserves the time addition rule. Budgets e and f combine as e + f + ef when that value lies in the supported range [0, 1]. Repeating small edits can still spend more budget.

This is a statement about the **same row, fit, offset and bias-free projection**, in exact arithmetic. Tests measure float64 corrections before casting into the model. Across the 5,159 evaluated rows in 28 panels the direction-only version stayed below 0.5%. Its largest split-step discrepancy was below 2.4 × 10⁻¹⁴ of the one-step movement, measured per panel after projection. Clipping the same correction gave a maximum discrepancy of about 0.00138. Neither result bounds downstream logits, answers or a fresh forward pass.

The separate scalar mode, `apply`, moves by s times the positive excess over the boundary. Strengths s and t combine as s + t − st. A full scalar edit is idempotent. Partial scalar edits can be inverted for s < 1 by adding s/(1 − s) times the remaining excess along the same direction. [Algebra checks](algebra.jsonl) cover the original locally predicted reference and direction. The bounded mode uses a different composition rule.

## What the tests measure

In each pair the final token is identical and exactly one earlier token differs. For stacked differences D of projected paired rows, the score is 1 − ‖D after‖F / ‖D before‖F. Both sides are edited. The older mean metric takes the norm after averaging and can hide cancellation. The next table uses the stacked metric. Each entry is the median over panels. The fixed version uses the same covariance, fit data, bound and stopping rule.

| Fit and test | Panels | Fixed | Local direction | Local direction and reference | Same local direction clipped | Direct kernel clipped |
|---|---:|---:|---:|---:|---:|---:|
| Punctuation, refit | 18 | 0.10672% | 0.31510% | 0.30939% | 0.31599% | 0.18511% |
| Word tokens, refit | 6 | 0.10503% | 0.26952% | 0.20901% | 0.27041% | 0.18569% |
| All refits | 24 | 0.10594% | 0.28764% | 0.26470% | 0.28865% | 0.18511% |
| New lags without refitting | 4 | 0.04186% | 0.08041% | 0.03335% | 0.08068% | 0.11865% |

- The punctuation panels use the 260K and 15M models, three existing passage sets and lags of one, two and four tokens. Each set uses four books to fit, two for validation and two to score. Test and fresh8 reuse titles with different passages. The word panels substitute the/a, of/to and and/the token pairs at lag one in the audit set. These token fragments do not ensure a meaningful word substitution.
- The direction-only configuration emerged from these comparisons. It beat the two-local-component version in 20 of 24. Localizing only the reference gave a 0.11193% median. These are exploratory comparisons on reused data. The panels share models and sources and are not independent trials.
- The [transfer check](transfer_chord.py) keeps the audit lag-one fit and evaluates fresh8 passages with the cue three or five tokens back. The kernel baseline won every transfer comparison. The choice of direction did not generalize reliably across delays.
- All bounded runs use offset zero, the same per-row ceiling and no strength selection. The direct baseline learns a − b from a and zero from b and controls with kernel ridge 0.2. A common ceiling permits different realized drift. No claim is made at equal realized drift or equal downstream quality.
- In the earlier [scalar study](chords.jsonl), the original two-component version beat the fixed direction 17 times in 18 and tied the kernel baseline 9–9. Validation chose among three offsets or three ridge values per method using a 0.5% aggregate reference and control budget. Only 10 of 18 punctuation and [one of six word panels](refit.jsonl) met that budget on evaluation. Correct pairing beat the median of three cyclic mismatches on 17 of 18 punctuation panels. These failures motivated the per-row bound.
## Separating the effect of an edit from the effect of shrinking everything

The raw score has a serious limitation. Multiplying every projected row by 0.995 scores 0.5% even though every output points in its original direction. Only 2 of 24 refitted direction-only results and 11 of 24 radial results exceeded that baseline. The raw score alone is weak evidence of selective editing.

For the [specificity study](specificity.jsonl), normalize each projected row to unit length before computing paired reduction. Then subtract the mean reduction after rotating the evaluation references by 1, 7 and 19 positions. This difference is reported in percentage points (pp). The global shrink scores zero to numerical precision. A positive difference indicates a larger relative reduction for matched pairs than mismatched ones. Mismatched pairs may have larger initial distances, so this measure can reward general smoothing. It does not establish concept removal.

The new [radial variant](specificity.py) uses the same invariant key, predicts the reference and moves toward it along the entire residual in the fitted span. Its height is the norm of that residual and its direction is the unit residual. Along each such ray the direction stays fixed until the reference is reached. This gives the same budget composition property. With a constant reference this reduces to a conventional subspace contraction. Disrupting calibration pairs by one cyclic shift lowered the median refit score to −0.01989 pp for the radial version and 0.07083 pp for the direction-only version.

| Evaluation | Direction | Radial | Direct kernel | Kernel with CueLattice on/off decisions |
|---|---:|---:|---:|---:|
| 24 separate fits | 0.27638 pp | 0.29312 pp | 0.10822 pp | 0.29330 pp |
| 16 changed delays | 0.07835 pp | 0.10591 pp | 0.06238 pp | 0.12010 pp |

The [equal movement diagnostic](equalized.jsonl) shortens each method's output change to the smallest length proposed by any of the three for that row. This also gives all three the same inactive rows. It needs all three predictions and serves only as an attribution test. On the 24 refits, median scores became 0.27584 pp for direction, 0.22261 pp for radial and 0.29267 pp for kernel. Kernel beat direction in 20 of 24 refits and 13 of 16 changed-delay tests. This reverses the refit ranking under the common ceiling.

The last column of the table changes only the kernel's on/off decision. It suppresses a kernel edit wherever the direction method proposes no movement and keeps the kernel's own clipped length elsewhere. The decision retained 2,715 of 4,425 refit rows and improved the score over the ordinary kernel in all 24 refits. It also improved the score in 12 of 16 changed-delay comparisons, retaining 2,023 of 3,072 rows. This suggests row selection contributes materially. The hybrid has no guarantee of split-step equivalence. Its [continuation evaluation](gate-retention.jsonl) tests both the ordinary and gated kernel separately. The score and controls were developed after examining earlier results and require independent replication.

## Holding passages fixed across delays

The [timing study](trajectories.jsonl) follows 64 paired passages and 64 controls per model. It captures seven consecutive positions after a single selected punctuation cue in one causal forward pass per batch. Training uses four audit books. Evaluation uses the final two fresh8 books. An additional test checks the first position against a truncated forward pass.

Three procedures keep 64 training pairs. The first uses only lag one. The second cycles through lags one, two and four across examples. The third averages each trajectory over these three lags before fitting. At lags three, five, six and seven, median raw direction reductions were 0.12126%, 0.11551% and 0.09894% respectively. Training on multiple delays did not improve the median in this experiment.

The [longer-delay evaluation](distance-check.jsonl) uses the same lag-one fit. It includes those eight fresh8 comparisons and eight more at lags eight through eleven on the test passages. The radial score exceeded the kernel score in 11 of 16 comparisons. Its median fell from 0.15817 pp on the first group to 0.06285 pp on the second. The passages also changed between groups, so the difference cannot be attributed to timing alone. The 16 comparisons overlap the timing study and should not be counted as 16 additional independent replications.

## Prediction checks

The fitted direction-only intervention at lag one reduced the held-out paired difference by 0.3506% on 260K and 0.2367% on 15M on the audit panels. The table applies each model's audit lag-one fit to every position in the existing continuation tests. The 12,288 next-token positions per model use the true preceding text. The 1,024 prompts per model use 16 tokens of context and two greedy steps. An exact match requires both tokens. Losses count previously correct answers that became wrong. Changed completions include wrong answers that became different wrong answers.

| Model | Method | Correct tokens before → after | Lost | Gained | Mean KL in nats | Correct completions retained | Completions changed |
|---|---|---:|---:|---:|---:|---:|---:|
| 260K | [Gated kernel](gate-retention.jsonl) | 3379 → 3380 | 3 | 4 | 0.000010 | 91/92 | 3 |
| 260K | [Kernel](gate-retention.jsonl) | 3379 → 3381 | 3 | 5 | 0.000017 | 90/92 | 7 |
| 260K | [Bounded radial](radial-retention.jsonl) | 3379 → 3382 | 2 | 5 | 0.000016 | 91/92 | 4 |
| 260K | [Bounded direction](direction-retention.jsonl) | 3379 → 3377 | 6 | 4 | 0.000012 | 92/92 | 4 |
| 260K | [Bounded both](bounded-retention.jsonl) | 3379 → 3377 | 6 | 4 | 0.000012 | 92/92 | 4 |
| 260K | [Scalar both](chord-retention.jsonl) | 3379 → 3379 | 2 | 2 | 0.000014 | 92/92 | 2 |
| 15M | [Gated kernel](gate-retention.jsonl) | 2180 → 2181 | 4 | 5 | 0.000020 | 27/27 | 7 |
| 15M | [Kernel](gate-retention.jsonl) | 2180 → 2181 | 4 | 5 | 0.000029 | 27/27 | 9 |
| 15M | [Bounded radial](radial-retention.jsonl) | 2180 → 2180 | 5 | 5 | 0.000038 | 27/27 | 6 |
| 15M | [Bounded direction](direction-retention.jsonl) | 2180 → 2183 | 5 | 8 | 0.000049 | 27/27 | 11 |
| 15M | [Bounded both](bounded-retention.jsonl) | 2180 → 2184 | 5 | 9 | 0.000051 | 27/27 | 11 |
| 15M | [Scalar both](chord-retention.jsonl) | 2180 → 2186 | 2 | 8 | 0.000071 | 27/27 | 13 |

On these panels the bounded direction version lost fewer than 0.05% of **all evaluated positions** per model. As a fraction of previously correct predictions, losses were 6/3,379 (0.18%) and 5/2,180 (0.23%). Those are different denominators. The scalar variant lost fewer predictions but frequently missed its layer budget in the wider study. The tests reuse books and correlated positions and have few correct two-token completions. No lower bound on retained general capability follows from these measurements.

Across the 24 refits, median control and reference drift were respectively 0.3810% and 0.3239% for the bounded direction method, 0.3902% and 0.3600% for the bounded fixed direction, and 0.5000% and 0.5000% for the clipped direct kernel baseline. These are ratios of Frobenius norms across each group of rows.

## What is specific to CueLattice

This implementation was written for CueLattice using NumPy, SciPy and the repository's loaders, capture routines, hooks and scoring functions. The specific research hypothesis is that the orthogonal complement of paired changes can supply an invariant key for predicting a local direction, so a one-sided correction can be stopped at a learned boundary while a relative output budget composes exactly. The local direction and fixed reference were selected by testing the components individually.

Several ingredients have clear precedents. [NICE](https://arxiv.org/abs/1410.8516) uses unchanged coordinates to condition a transformation. [LEACE](https://arxiv.org/abs/2306.03819) studies linear concept erasure with low distortion. [Kernelized Concept Erasure](https://arxiv.org/abs/2201.12191) studies nonlinear removal. [Steering Vector Fields](https://arxiv.org/abs/2602.01654) learns context-dependent steering directions. Our key is invariant to this edit only. It may still encode the cue, and reducing a paired distance does not prove erasure. The literature check cannot establish worldwide priority.

The source comparison for these 18 scripts covered five selected public Python files at pinned revisions. It checked whole-file hashes, consecutive stripped lines and tokens, and function bodies of at least 25 syntax nodes with variable names and literals normalized. It found zero identical files or qualifying normalized function matches. Short common sequences such as imports occurred. This is a limited comparison and can miss rewrites or other sources.

- [OBLITERATUS conditional module](https://github.com/elder-plinius/OBLITERATUS/blob/468782acea1022e21c3fa1a341b80ef014e618fc/obliteratus/analysis/conditional_abliteration.py) and [direction module](https://github.com/elder-plinius/OBLITERATUS/blob/468782acea1022e21c3fa1a341b80ef014e618fc/obliteratus/concepts/direction.py)
- [Heretic modifier](https://github.com/p-e-w/heretic/blob/cd315cbceb0232755a1e4402ac42a5ffb10398e1/src/heretic/modifiers/ara.py)
- [Blackfrost-AI / Ablagent example](https://github.com/Blackfrost-AI/Ablagent/blob/a502811df19e8f9f1d550bc997a875e49de36f79/examples/inkling-2-mini-derisked/DWM_RECIPE/scripts/s3_derisk_edit.py) and [recipe core](https://github.com/Blackfrost-AI/Ablagent/blob/a502811df19e8f9f1d550bc997a875e49de36f79/recipes/qwen-9b-class/lib/dwm_core.py)

## Reproduce

From the repository root, check the saved evidence with Python 3.12. The report reads only JSON lines. The checksum list covers this directory.

```sh
python experiments/chords/report.py
(cd experiments/chords && sha256sum -c SHA256SUMS)
```

For a CPU rerun, use an isolated environment. Bootstrap downloads and verifies the two 15M assets when absent. The other assets and token blocks are already tracked. See the [asset notice](../../external/NOTICE.txt). Use a new temporary directory for activations and results. The reference files remain untouched.

```sh
set -eu
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:experiments/margin
python bootstrap.py
base=experiments/chords
work=$(mktemp -d)
python -m unittest discover -s "$base"
python "$base/panels.py" "$work"
python "$base/compare.py" "$work" > "$work/chords.jsonl"
python "$base/replicate.py" "$work" > "$work/refit.jsonl"
python "$base/algebra.py" "$work" > "$work/algebra.jsonl"
python "$base/bounds.py" "$work" > "$work/bounds.jsonl"
python "$base/bounds.py" "$work" --words > "$work/word-bounds.jsonl"
python "$base/components.py" "$work" > "$work/components.jsonl"
python "$base/transfer_chord.py" "$work" > "$work/transfer-chord.jsonl"
python "$base/continuations.py" "$work" > "$work/chord-retention.jsonl"
python "$base/bounded_retention.py" "$work" > "$work/bounded-retention.jsonl"
python "$base/bounded_retention.py" "$work" --direction > "$work/direction-retention.jsonl"
python "$base/bounded_retention.py" "$work" --radial > "$work/radial-retention.jsonl"
python "$base/gate_retention.py" "$work" > "$work/gate-retention.jsonl"
python "$base/trajectories.py" > "$work/trajectories.jsonl"
python "$base/specificity.py" "$work" > "$work/specificity.jsonl"
python "$base/distance_check.py" > "$work/distance-check.jsonl"
python "$base/equalized.py" "$work" > "$work/equalized.jsonl"
python "$base/report.py" "$work"
```

The fitting code forms a dense kernel matrix over pairs. Each row is compared with all calibration keys. A large training set can also exhaust the available context dimensions. Runtime cost and memory at instruction-model scale remain unmeasured. Floating-point results can vary across BLAS implementations.
