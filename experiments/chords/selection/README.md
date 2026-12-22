# CueLattice Chord · Selective ablation

**Use the product rule for a one-token delay calibrated on the same checkpoint.** It improved selectivity while reducing drift on unrelated examples. Keep the [previous gate](../gate_retention.py) when timing is unknown. A fit trained at one position did poorly when applied several positions later.

[Implementation](selective_chord.py) · [Paired tests](comparisons.jsonl) · [Book replication](books.jsonl) · [Next-token and completion tests](product.jsonl) · [Reproduce](#reproduce)

## What changed

The earlier [gated kernel](../README.md) applies a correction as soon as the row crosses a global reference in a locally predicted direction. The new rule asks for two kinds of evidence before changing the same projection.

1. The first score measures how far the activation has moved along the paired direction, relative to a **local** reference. Both the reference and direction depend on coordinates outside the fitted contrast span. Clip this height to [0, 1].
2. A second readout uses the full activation and the same Gaussian similarity matrix as the correction. It fits one on the target examples and zero on paired references and controls, using ridge 0.01. This is a regression score, without a probability interpretation.
3. Apply the displacement only if the product exceeds 0.30. The correction keeps the original ridge 0.2 and a 0.5% relative limit on the output of the edited projection for each row. The weights of the regression are projected into output space at fit time so inactive rows need no displacement calculation.

In the code, `mode="height"` and `mode="support"` apply the 0.30 threshold to a single score. The default is `mode="product"`. The `previous` control reconstructs the original rule for comparison. The combined decision depends on the full activation. It does not inherit the split-step identity of the original bounded chord. This is an activation intervention at runtime and leaves the saved checkpoint unchanged.

```python
from selective_chord import SelectiveChord

edit = SelectiveChord.fit(pairs, controls, W)
output = rows @ W.T - edit.correction(rows)
```

Here W is a bias-free projection of shape (outputs, width). Pairs have shape (observations, 2, width) with target first. Controls have shape (examples, width). Use the current activations in rows with shape (examples, width) or (batch, sequence, width). The fit receives the paired data once. At inference the rule sees only the current activation with no raw cue, lag or paired counterpart.

## What the ablation changed

The score compares paired output distances after normalizing each output to unit length. It subtracts the average reduction for three mismatched pairings, in percentage points (pp). Larger values mean more reduction on corresponding pairs. Control drift measures the norm of the change on unrelated examples divided by the norm of their original outputs. The table reports panel medians. The [parent study](../README.md) explains the metric and its limitations.


| Comparison | Panels | Previous score | Product score | Higher score | Previous control drift | Product control drift |
|---|---:|---:|---:|---:|---:|---:|
| One-token check by book | 16 | 0.21013 pp | 0.28208 pp | 16/16 | 0.40439% | 0.03159% |
| All refits | 24 | 0.29330 pp | 0.30331 pp | 20/24 | 0.38504% | 0.20036% |
| ↳ One-token punctuation subset | 6 | 0.28406 pp | 0.38735 pp | 6/6 | 0.39275% | 0.08819% |
| Additional passages | 12 | 0.26274 pp | 0.22027 pp | 7/12 | 0.37036% | 0.19634% |
| ↳ One-token punctuation subset | 4 | 0.22567 pp | 0.30176 pp | 4/4 | 0.37348% | 0.10111% |
| Changed timing without refit | 16 | 0.12010 pp | 0.00334 pp | 3/16 | 0.39016% | 0.10911% |

The product rule reduced control drift in all 68 comparisons. Its advantage is most consistent at a one-token delay. On the book check, using height alone scored 0.28922 pp with 0.29851% median drift. Using support alone scored 0.28767 pp with 0.15489% drift. Both single signals slightly exceeded the product score. The product reduced drift further, to 0.03159%. The score increased even where raw differences did not. For example, on 15M the median raw reduction across the eight books fell from 0.30891% to 0.30605%.

The new rule traded away most of the measured effect on the 16 changed-delay comparisons. The 12 additional panels also had a lower overall median score despite improvements in seven panels. Do not extrapolate the one-token result to an unknown delay.

## Prediction checks

On each model the audit lag-one fit ran at every position. The tests count previously correct next tokens that became wrong, gains elsewhere and all changed predictions across 12,288 positions. A separate 1,024 prompts per model generated two greedy tokens. The last column counts previously correct completions that stayed correct. Raw measurements are available for the [previous gate](../gate-retention.jsonl), [product rule](product.jsonl) and [height-only comparison](height.jsonl).

| Model | Gate | Lost | Gained | Predictions changed | Mean KL in nats | Correct completions retained |
|---|---|---:|---:|---:|---:|---:|
| 260K | previous | 3 | 4 | 22 | 0.00000964 | 91/92 |
| 260K | height | 2 | 1 | 12 | 0.00000537 | 91/92 |
| 260K | product | 0 | 0 | 1 | 0.00000060 | 92/92 |
| 15M | previous | 4 | 5 | 37 | 0.00002042 | 27/27 |
| 15M | height | 3 | 5 | 28 | 0.00001199 | 27/27 |
| 15M | product | 3 | 4 | 16 | 0.00000312 | 27/27 |

The product changed 17 next-token predictions across both models, compared with 59 previously. It lost 3 of 5,559 previously correct next tokens and gained 4. On the two-token test, only 119 of 2,048 prompts were correct before editing. Retaining all 119 is encouraging but leaves substantial uncertainty.

## Scope and selection

These are exploratory measurements on 260K and 15M story models, using punctuation and word-token pairs. The development sweep inspected previously used panels, including a threshold sweep on the old rule. It compared global and local references, different thresholds, a scalar readout, ensembles and combinations. The joint threshold was chosen on validation for its balance of target reduction and control drift. No optimality claim follows from that choice.

The 24 refits and 16 timing changes reuse prior panels. Their original gate metrics are checked against the [saved baseline](../equalized.jsonl). The 12 additional panels use the existing completion blocks split into two groups, three delays and two models. They were evaluated after selecting the joint rule. We then focused on lag one and tested that setting on the eight confirmation books per model. Those passages were used for earlier prediction checks. Each book supplies 64 pairs and between 3 and 43 controls. Some control estimates are therefore noisy. The panels share books and models and are not independent trials.

The per-row bound applies to float64 corrections at the second feed-forward projection before casting. The forward pass can still change predictions. General capability preservation and effects on instruction models or refusal behavior are untested.

The implementation reuses CueLattice's original chord estimator, model loaders and measurements. The six additional Python files were compared with the [five selected public reference files](../README.md#what-is-specific-to-cuelattice). No identical file or matching normalized function body above the comparison threshold was found. This check cannot establish scientific priority.

## Reproduce

From the repository root, run the report using the included measurements with Python 3.12.

```sh
python experiments/chords/selection/verify_selection.py
(cd experiments/chords/selection && sha256sum -c SHA256SUMS)
```

To repeat the fits and real checkpoint tests in a fresh temporary directory, use an isolated Python environment. Bootstrap verifies the 15M assets and fetches them if missing.

```sh
set -eu
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:experiments/margin:experiments/chords
python bootstrap.py
base=experiments/chords
study="$base/selection"
work=$(mktemp -d)
python -m unittest discover -s "$study"
python "$base/panels.py" "$work"
python "$base/replicate.py" "$work" > "$work/refit.jsonl"
python "$study/compare_selection.py" "$work" > "$work/comparisons.jsonl"
python "$study/by_book.py" "$work" > "$work/books.jsonl"
python "$study/predictions.py" "$work" > "$work/product.jsonl"
python "$study/predictions.py" "$work" --height > "$work/height.jsonl"
python "$study/verify_selection.py" "$work"
```
