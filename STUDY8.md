# CueLattice v0.8 · Candidate calibration

The primary question is whether a lightweight correction can put more probability on the observed next token. The transformer and v0.7 router stay fixed. A single shared vector scores each of the 64 highest-probability tokens. Each score adjusts that token's log probability. A final normalization includes the entire vocabulary, so an observed token outside the shortlist contributes to training too. All tokens outside the list retain their relative probabilities.

## What changed

The router assigns a mixture weight to each source for the entire prediction. The new step can favor different evidence for two competing tokens in that same prediction. It uses the model's probability for a candidate, its agreement with multiple orders of token counts, whether the candidate occurred in the visible context and how recently it occurred. Interactions let these effects vary with context length, confidence and suffix support. Both selected vectors contain 70 coefficients, with no new transformer pass or table of phrases.

For a base distribution p and shortlist S, the new probability is

    q(i) = p(i) exp(w · f(i)) / Z
    Z = sum over shortlist p(i) exp(w · f(i)) + sum outside shortlist p(i)

Features outside S are zero. The implementation optimizes exact mean negative log probability plus an L2 penalty on the vector. The test suite compares that objective to full-vocabulary inference and checks every gradient coordinate numerically on real passages. The shared bias shifts mass into or out of the shortlist.

## Design and stopping rule

The [v0.7 study](STUDY.md) describes the frozen router, model assets and book manifests. Within each of eight development books, the first 66 windows remain reserved for earlier neural calibration. The next 264 per book fit the new vector. Eight separate selection books choose the setting with the lowest mean log loss. Results use 330 further, disjoint 48-word blocks in each of the same eight test books used by v0.7. These are shuffled block indices 330 through 659, using zero-based numbering. Each tokenizer is evaluated on 2,640 positions spanning lengths 8 through 40. The tokenizers may predict different parts of the same passage. The two samples are paired within models and share source books across models.

| Search step | 260K loss | 15M loss |
|---|---:|---:|
| Frozen v0.7 | 2.442173 | 4.926754 |
| Best through 3 features | 2.442173 | 4.925708 |
| Best through 11 | 2.424396 | 4.892217 |
| Best through 22 | 2.424396 | 4.889005 |
| Best through 70 | 2.423692 | 4.886872 |
| After local refinement | 2.423692 | 4.886371 |

The grid includes the unchanged model and four penalties at each width. Two additional penalties per round bracket the best penalty at the selected width. Both runs stopped after two consecutive improvements under 0.001 nat. Gains were 0 and 0 for 260K, then 0.000501 and 0 for 15M. Each run compared 21 settings. This establishes a local stopping point for the chosen search. Broader designs could improve further. The new parameters, scripts and evaluation inputs were hashed before scoring.

## Evidence and limits

All 16 model-by-book comparisons show lower log loss with v0.8 than with v0.7. The mean changes are −0.02727 and −0.02099 nats. The corresponding 95% intervals are [−0.03553, −0.02069] and [−0.02812, −0.01414]. For top-1 accuracy, gains of 0.61 and 0.08 percentage points have intervals of approximately [0.00, 1.14] and [−0.57, 0.72] points. The small checkpoint also trails the four-gram baseline by three correct answers. Interpret the accuracy changes cautiously.

The intervals use 20,000 resamples of paired whole books, conditional on one fit. There are only eight books. Reusing the titles limits independence from earlier research decisions. No correction was made for multiple comparisons. The direct baseline uses the original v0.7 routing search without the new calibrator. Only the paired v0.7 comparison isolates the effect of the added stage. External counts still contribute substantially to the gains over stock. This experiment cannot establish the advantage of the signed readout, scientific priority or generality to other tasks.

## Reproduce

Run in an extracted checkout. The smaller model is bundled. Full replay requires the separately verified 15M weights and tokenizer. No source books are needed for replay.

```sh
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python bootstrap.py
python check7.py
python check8.py
python check8.py --full
```

For a fresh fit, work in a separate copy. Keep the released v0.7 tables and router files. The first step obtains source texts from the pinned book manifests and builds states. The following steps recreate the new calibration search and evaluation set.

```sh
python data7.py --inputs --forward
python fit8.py
python tune8.py
python fresh8.py
sha256sum -c locked8.sha256
python evaluate8.py
```

The evaluation checks both manifests before scoring. Floating-point or serialization changes can produce a different digest. Investigate those changes separately and preserve the original locks. Per-position arrays in `out/*-scores8.npz` have dimensions book, position and metric (loss, correctness). The corresponding summaries give v0.8 minus each comparator. Per-model grids and selected vectors are in `models/*-rank.json`.
