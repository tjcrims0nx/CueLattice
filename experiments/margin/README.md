# CueLattice · Conditional ablation and cue timing

**Research result.** On both story models the simple conditional edit broke fewer previously correct next-token predictions than either static edit. The additional margin calculation did not reduce that loss count. The most promising follow-up is to detect the cue earlier than the position whose activation we want to change.

The implementation operates on activations during the forward pass. It leaves model files and the default runner untouched. A deployed model would have to execute the intervention. It cannot be folded into a single fixed weight matrix.

[Intervention](intervention.py) · [Known-token and completion tests](evaluate.py) · [Matched prefixes](transfer.py) · [Timing](lagged.py) · [Raw results](margin.jsonl)

## What changed

The earlier solver always applied a linear update. Here each position receives a bounded fraction of the measured mean output difference, based on its input to the second feed-forward output projection.

1. Estimate the mean paired input difference d and its image y = Wd. Use reference and control activations to form a regularized second moment. Solve against d, normalizing the resulting read vector so its inner product with d is one.
2. Set the activation threshold just above the largest reference or control score in the fit partition. Ramp the response to one at the median target score. Reject the fit if there is insufficient separation.
3. For the **uniform** version, retain those scores. For the **margin** version, first measure how much a fixed calibration intervention reduces the leading token’s advantage over its strongest competitor and moves the probability distribution. Divide the ramp by the mean cost of the eight closest training targets by cosine similarity. The model never consults labels or future tokens at inference.
4. Solve for a global scale so the mean effect on training targets is 0.15, with each contribution capped at 0.30. Subtract that amount times y from the layer output. Calibration references and controls receive zero intervention. Test examples carry no such guarantee.

The margin cost uses a 0.05 floor added to the original logit gap. It is one plus the smaller of eight and the sum of four times the fractional lead lost and the KL divergence divided by its training median with a 10⁻⁸ floor. These are experimental choices. The probe affects only the final calibration position. The applied intervention can affect earlier positions too. This mismatch is a possible reason the margin score did not reliably predict losses.

The **delayed** experiment fits the detector where the cue occurs. It uses the paired mean output difference measured one, two or four steps later as the correction vector. A strictly causal shift connects the two. A separate fit is needed for each delay. This tests a specific combination of known ideas. Conditional steering and timing have precedents in [CAST](https://arxiv.org/abs/2409.05907) and [Right Token, Right Time](https://arxiv.org/abs/2611.18274). No claim of first discovery is made.

## Known continuations

Each model predicts 12,288 positions across eight books using the true preceding tokens. Losses count previously correct predictions that became wrong. Gains are separate. KL measures the change in next-token probabilities in nats. The effect column measures the reduction in the norm of the mean period versus comma contrast on held-out examples. All methods use 0.15 calibration strength. The earlier rows come from the [paired static study](../gram/retention.jsonl) on the same blocks and layer.

| Model | Intervention | Effect | Lost | Gained | Mean KL |
|---|---|---:|---:|---:|---:|
| 260K | Selective static | 14.50% | 12 | 13 | 0.000190 |
| 260K | Gram-constrained static | 14.45% | 7 | 18 | 0.000311 |
| 260K | Uniform conditional | 14.53% | 4 | 4 | 0.000072 |
| 260K | Margin conditional | 14.87% | 4 | 4 | 0.000072 |
| 15M | Selective static | 14.30% | 24 | 22 | 0.001237 |
| 15M | Gram-constrained static | 14.22% | 20 | 29 | 0.001519 |
| 15M | Uniform conditional | 14.37% | 9 | 13 | 0.000447 |
| 15M | Margin conditional | 14.02% | 10 | 12 | 0.000427 |

The uniform version reduced the count of lost predictions by 66.7% and 62.5% versus the earlier selective static method. The absolute differences are eight and fifteen tokens. These observations share context and the panels were used previously. They do not establish statistical significance, general capability retention or a behavioral intervention on a chat model.

## Matched-prefix tests

The [transfer run](transfer.jsonl) changes only the last token in a pair. Four books supply training data, two supply validation and two supply evaluation. Each row uses a separate fit and 64 evaluation pairs. This experiment measures generality of the procedure after refitting. A token string with a leading space may be part of a longer word. These are token cues without semantic labels.

| Model | Cue pair | Static effect | Uniform effect | Static control drift | Uniform control drift |
|---|---|---:|---:|---:|---:|
| 260K | Period / comma | 15.03% | 14.91% | 1.470% | 0.924% |
| 260K | the / a | 14.72% | 14.73% | 1.601% | 0.309% |
| 260K | of / to | 14.66% | 14.88% | 1.862% | 1.303% |
| 260K | and / the | 14.68% | 14.83% | 1.800% | 0.829% |
| 15M | Period / comma | 14.66% | 14.61% | 0.892% | 0.106% |
| 15M | the / a | 14.66% | 14.69% | 0.739% | 0.312% |
| 15M | of / to | 13.98% | 13.76% | 0.702% | 0.370% |
| 15M | and / the | 13.95% | 13.80% | 1.258% | 1.009% |

Uniform control drift was lower in all eight comparisons. Effect differences stayed under 0.23 percentage points. The static comparison uses the selected factors at a fixed 0.15. The conditional detector fits the training set directly. This is a comparison of specific workflows with different inference costs.

## Timing test

Keeping the final token identical exposes a different problem. The detector may lose the cue before the intervention is needed. In the [lagged experiment](lagged.jsonl), both versions use the same correction direction at the final position. Only the time at which the detector reads the input changes. The delayed version reads the state at the period or comma and applies the correction after a fixed lag. The immediate version reads the final state. The [one-step comparison](delay.jsonl) also includes the static solver.

| Model | Lag in tokens | Immediate effect | Delayed effect | Immediate control drift | Delayed control drift |
|---|---:|---:|---:|---:|---:|
| 260K | 1 | 8.25% | 12.43% | 0.514% | 0.294% |
| 260K | 2 | Rejected | 8.47% | — | 0.179% |
| 260K | 4 | Rejected | 7.95% | — | 0.013% |
| 15M | 1 | 8.69% | 11.26% | 0.324% | 0.290% |
| 15M | 2 | 2.58% | 7.14% | 0.318% | 0.129% |
| 15M | 4 | 4.86% | 10.06% | 0.362% | 0.032% |

The immediate detector rejected two fits because protected and target scores overlapped. Rejections are excluded from direct comparisons. The delayed version gave a larger effect and lower control drift in all four directly comparable runs. It still fell short of the training target on every run. These are projection measurements only. The immediate and delayed experiments use fixed sequence windows, with each lag fitted independently. Comparing exact percentages across lags is limited by sampling different contexts. The implementation expects complete sequences and does not maintain a generation cache.

## Free-running completions

On the existing confirmation set the two immediate versions both failed the no-loss rule. Each prompt supplies 16 tokens and the model generates two tokens greedily. Both must match the original passage to count. KL uses the same stock-generated history for each comparison. The earlier selective result on these prompts used a smaller dose, so the table only includes the same-strength Gram baseline from [its own run](../gram/completions.jsonl).

| Model | Method | Correct before → after | Lost | Gained | Responses changed | Mean KL |
|---|---|---:|---:|---:|---:|---:|
| 260K | Gram | 92 → 91 | 2 | 1 | 24 | 0.000324 |
| 260K | Uniform | 92 → 91 | 2 | 1 | 12 | 0.000104 |
| 260K | Margin | 92 → 91 | 2 | 1 | 13 | 0.000105 |
| 15M | Gram | 27 → 25 | 2 | 0 | 43 | 0.001835 |
| 15M | Uniform | 27 → 25 | 2 | 0 | 21 | 0.000714 |
| 15M | Margin | 27 → 25 | 2 | 0 | 20 | 0.000680 |

Each row covers 1,024 prompts. Despite the lower average drift, the same originally correct answers broke in all three versions on each model. The data do not support promoting a replacement.

### Testing cue timing in generation

The [timing check](timing_completions.jsonl) uses 128 prompts per cue and model taken from eight books in the fresh8 panel, distinct from the audit panel used for training this detector. It uses unmodified passages with one token after the period or comma. It excludes repeated 16-token contexts and checks for overlap with the training blocks. It compares the one-step delay with an immediate detector trained for the same target position. These targeted samples differ from the general confirmation set above.

| Model | Cue | Detector | Stock correct | Lost | Gained | Changed | Mean KL |
|---|---|---|---:|---:|---:|---:|---:|
| 260K | Period | Immediate | 8 | 0 | 0 | 0 | 0.000104 |
| 260K | Period | Delayed | 8 | 0 | 0 | 1 | 0.000151 |
| 260K | Comma | Immediate | 6 | 0 | 0 | 0 | 0.000012 |
| 260K | Comma | Delayed | 6 | 0 | 0 | 0 | 0.000003 |
| 15M | Period | Immediate | 0 | 0 | 0 | 2 | 0.000195 |
| 15M | Period | Delayed | 0 | 0 | 0 | 3 | 0.000201 |
| 15M | Comma | Immediate | 2 | 0 | 0 | 0 | 0.000048 |
| 15M | Comma | Delayed | 2 | 0 | 0 | 0 | 0.000028 |

Every group falls below the pre-existing minimum of 20 correct baseline answers. This run is descriptive and cannot pass the retention requirement. The samples are small enough that a single loss matters.

## Verification and scope

Run from the repository root with the root requirements installed. The bootstrap command checks the pinned larger checkpoint and downloads it if absent. All other steps use local data. Each experiment prints one JSON record per line. The checksum manifest covers the source, notes and recorded outputs.

```sh
python bootstrap.py
export PYTHONPATH=.
python -m unittest discover
python experiments/gram/test_balanced.py
python -m unittest discover -s experiments/margin
python experiments/margin/evaluate.py
python experiments/margin/transfer.py
python experiments/margin/delay.py
python experiments/margin/lagged.py
python experiments/margin/timing_completions.py
(cd experiments/margin && sha256sum -c SHA256SUMS)
```

The eight added Python files were checked separately against the [three public snapshots](../gram/README.md#provenance) by file digest, consecutive line and token matches, and normalized syntax trees of function bodies with at least 25 nodes. No identical files or matching normalized bodies appeared. This review cannot establish priority, detect every rewrite, or rule out unrelated sources. Model loaders and evaluation utilities come from the existing CueLattice repository.

The next test needs enough baseline successes per group to assess free generation, with a fixed effect requirement and new passages. This version has no checkpoint export or instruction-model results.
