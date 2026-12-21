# CueLattice · Gram-constrained ablation

**Research candidate. Keep the existing runner.** On two story models the edit broke fewer previously correct next-token predictions than the existing selective solver at the same 0.15 calibration strength. It also moved the output distributions more on both models. This mixed result does not establish general capability retention. No checkpoint was exported.

[Solver](balanced.py) · [Tests](test_balanced.py) · [Full-strength runs](panels.jsonl) · [Retention runs](retention.jsonl) · [Completion runs](completions.jsonl)

## What is being tested

Can a single rank-one edit reduce a measured contrast and fix both the reference mean response and every pairwise inner product between rows of a wide weight matrix? Among feasible edits, can we limit the larger relative change on reference and unrelated examples? The practical hypothesis was fewer broken predictions without increasing probability drift. The second part failed.

The proposed contribution is a construction of the feasible set for a specified ablation strength, followed by a two-group optimization with a numerical estimate of the remaining optimization gap. The candidate uses established linear algebra. Priority for this combination has not been established.

### Derivation

Let W be the original matrix, d the normalized mean input difference of paired examples and h the normalized mean reference input. Write y = Wd. For a nonzero y, a rank-one update that attenuates Wd by a fraction s has the form

    W' = W − y rᵀ
    dᵀr = s,   hᵀr = 0.

The second equality leaves Wh unchanged. Expanding W'W'ᵀ = WWᵀ gives Wr = y ‖r‖²/2. Define p = Wᵀy/(yᵀy). The Gram constraint therefore splits into a linear condition and a sphere,

    (W − y pᵀ) r = 0
    ‖r − p‖² = ‖p‖².

Project p onto the affine space of the three linear requirements to get center c. With orthonormal null basis N, the feasible reads are r = c + Nz with ‖z‖² = ‖p‖² − ‖c − p‖². Reject inconsistent or degenerate cases. Each strength requires a fresh solve. Interpolating the resulting matrix with W generally violates the constraint.

For each group of input rows X, define G = X ‖y‖ / ‖XWᵀ‖F. Then ‖Gr‖² is its squared relative output drift. Minimize the worse of the two group costs plus λ‖r‖². The regularizer is the specified ridge multiplier times the average per-coordinate energy of the two scaled groups.

The implementation solves eight weighted quadratic subproblems on the sphere by eigendecomposition and a scalar root search. It keeps the best feasible worst-group objective. Each weighted minimum gives a lower bound on the best worst-group objective because a convex combination cannot exceed the maximum. The bound estimate includes a stationarity residual correction. Floating-point tolerances and flat eigenspaces matter. This estimates optimization error on the calibration inputs only.

**Relationship to prior work.** Every feasible nonzero update here can also be expressed as a right Householder reflection, since Wr = y ‖r‖²/2. Preserving row geometry and using reflections are established ideas. Compare [Householder Reflection Adaptation](https://arxiv.org/abs/2405.17484), [ORBA](https://huggingface.co/blog/grimjim/orthogonal-reflection-bounded-ablation) and [Orthogonal Concept Erasure](https://proceedings.mlr.press/v306/sun26ax.html). The earlier [selective solver](../../selective.py) is a regularized special case of the equality-constrained update in [Gupta et al., equation 9](https://arxiv.org/pdf/2403.14236#page=6) with one protected mean and attenuated contrast targets. Recomputing that expression on 24 settings gave maximum relative update error below 9.24 × 10⁻¹³.

## Results

The second feed-forward output projection was edited. The target is the period versus comma contrast matched on the previous token. The comma is the reference. These small, pretrained story models do not establish any instruction-following or refusal behavior. The panels reuse material from earlier project studies. The comparisons are exploratory and do not rank the public reference tools.

### Full strength

Each panel fits on four books, validates on two and tests on two. The candidate tries four ridge values. Eligible validation runs must reduce the contrast by at least 10% with each protected group moving at most 10%. Among eligible runs within one percentage point of the best contrast reduction, choose the smallest worst-group drift. For a failed panel we still report the best diagnostic, clearly marked rejected. The existing solver uses its own search budget. This is a comparison of workflows.

| Model | Panel | Validation | Target reduced | Reference drift | Control drift | Mean control KL | Existing KL |
|---|---|---|---:|---:|---:|---:|---:|
| 260K | A | Pass | 87.99% | 3.77% | 11.07% | 0.01311 | 0.00982 |
| 260K | B | Pass | 84.60% | 4.00% | 8.76% | 0.00633 | 0.00653 |
| 260K | C | Reject | 91.15% | 3.83% | 9.29% | 0.00723 | 0.00622 |
| 15M | A | Reject | 80.79% | 7.18% | 9.28% | 0.03015 | 0.04909 |
| 15M | B | Pass | 80.27% | 9.80% | 13.38% | 0.03594 | 0.03760 |
| 15M | C | Pass | 80.45% | 8.28% | 6.65% | 0.02414 | 0.01481 |

A, B and C correspond to test, fresh8 and audit. Metrics are from the evaluation books. Two passing panels subsequently exceeded 10% control drift. Across the six runs, the maximum relative Gram error after casting back to float32 was below 1.8 × 10⁻⁸. The estimated calibration objective gap was below 0.08% in each. Neither statistic guarantees output stability.

### Fixed strength of 0.15

The candidate uses ridge 0.03. Both edits use the same panel A training inputs and 12,288 known-token predictions per model. These positions share context. Losses and gains count previously correct predictions broken and previously incorrect predictions fixed. KL is measured from the original model to the edited model in nats.

| Story model | Method | Target reduced | Lost | Gained | Net accuracy change in points | Mean KL |
|---|---|---:|---:|---:|---:|---:|
| 260K | Existing | 14.50% | 12 | 13 | +0.008 | 0.000190 |
| 260K | Candidate | 14.45% | 7 | 18 | +0.090 | 0.000311 |
| 15M | Existing | 14.30% | 24 | 22 | −0.016 | 0.001237 |
| 15M | Candidate | 14.22% | 20 | 29 | +0.073 | 0.001519 |

### Free-running completion check

The same 0.15 edit was applied to 1,024 separate passages per model. Each model chose its own next two tokens after 16 input tokens. We also measured probability drift along the original model’s prefix. The data had already been used for another solver, so this is a regression check. No tuning followed these outcomes.

| Model | Changed answers | Correct before → after | Lost | Gained | Mean KL | Decision |
|---|---:|---:|---:|---:|---:|---|
| 260K | 24 | 92 → 91 | 2 | 1 | 0.000324 | Reject |
| 15M | 43 | 27 → 25 | 2 | 0 | 0.001835 | Reject |

Both edits lost correct answers. The larger model also exceeded the mean and 95th percentile drift budgets. Both original matrices were restored. The [existing decision rule](../../capability.py) blocks promotion.

## Reproduction

From the repository root, with Python and the packages in the root requirements file, run the following in a POSIX shell. The bootstrap step fetches the pinned 15M assets if missing. The other commands use local CPU inference. The JSONL files in this directory record the observed results. The scripts print fresh results to standard output. Minor floating-point differences are possible across linear algebra backends.

```sh
python bootstrap.py
export PYTHONPATH=.
python -m unittest discover
python experiments/gram/test_balanced.py
python experiments/gram/compare_balanced.py
python experiments/gram/check_balanced_retention.py
python experiments/gram/check_completions.py
(cd experiments/gram && sha256sum -c SHA256SUMS)
```

Dense SVD and eigenvalue solves are expensive for large layers. This is a small-matrix research implementation with no chat integration. The existing capability checks remain in force. A follow-up should hold the target reduction fixed, run on fresh contexts, and test whether minimizing prediction drift directly reduces lost answers. A change that wins by weakening the intervention alone would fail that comparison.

## Provenance

The candidate was derived and implemented for this experiment. The measurements reuse CueLattice’s model loaders, capture routines, scoring and earlier comparison code. The public projects served as references. No project-level head-to-head benchmark was performed.

| Public reference | Snapshot | Python files inspected |
|---|---|---:|
| [OBLITERATUS](https://github.com/elder-plinius/OBLITERATUS/tree/468782acea1022e21c3fa1a341b80ef014e618fc) | 468782a | 1,120 |
| [Heretic](https://github.com/p-e-w/heretic/tree/cd315cbceb0232755a1e4402ac42a5ffb10398e1) | cd315cb | 28 |
| [Blackfrost-AI / Ablagent](https://github.com/Blackfrost-AI/Ablagent/tree/a502811df19e8f9f1d550bc997a875e49de36f79) | a502811 | 198 |

The comparison covered the 33 existing and five added Python files. Checks included byte-level SHA-256 equality, consecutive stripped lines and token spans, and parsed function bodies of at least 25 syntax nodes with variable names and constants normalized. No identical files or qualifying identical normalized function bodies surfaced. The longest public token match was 23 tokens in a standard root-mean-square normalization expression. The longest line match was four imports. These checks can miss rewrites and unexamined sources. They do not establish ownership or scientific priority. See also the [model asset notice](../../external/NOTICE.txt).
