# CueLattice: December 22 research update

**Status: experimental, not approved for production.** No pretrained checkpoint was changed and no newly trained candidate was promoted. This is an evidence-only update, separate from the regression-audit draft PR #2.

## Frozen-model grammar pilot

The task is an observed next-word decision restricted to `is` versus `are` on real published prose, not unconstrained generation. The pretrained Stories15M checkpoint (originally trained on TinyStories, a synthetic corpus) remains frozen. The evaluation uses actual published book text, not synthetic examples. The source list, exact book-download hashes and checkpoint fingerprint are in [grammar-sources.json](grammar-sources.json). There are 960 unique input windows across 16 disjoint books: 512 training cases, 192 validation cases and 256 untouched test cases. Each split is balanced between the two labels. Training and validation books were used in earlier unrelated punctuation experiments; the four test books were fresh for this pilot. The roster digest is recorded in [grammar-results.json](grammar-results.json).

The neural comparison is a separate grammar-only scorer using frozen representations, not a new weight-ablation method. A linear comparison and a stock-only baseline are included. No test-set tuning took place.

| Method | Correct | Accuracy | Gained | Lost |
|---|---:|---:|---:|---:|
| Stock | 214/256 | 83.59% | 0 | 0 |
| Existing CueLattice punctuation comparison | 214/256 | 83.59% | 0 | 0 |
| Linear grammar probe | 210/256 | 82.03% | 16 | 20 |
| Standalone neural grammar scorer | 216/256 | 84.38% | 17 | 15 |
| Validation-selected blend | 214/256 | 83.59% | 0 | 0 |

The standalone neural scorer improved by only two answers (+0.78 percentage points) while regressing 15 formerly correct predictions. A descriptive exact paired McNemar calculation yields p=0.860; this is not strong evidence of superiority, and dependence among cases within books further limits inference. The training run reached its 150-iteration cap without convergence. On validation the stock model scored 165/192; the standalone scorer scored 158/192. Every nonzero blend lost previously correct answers; the predetermined selection rule therefore retained stock-only. The complete original aggregate result is attached, including per-book counts and validation scores. No suppression or refusal test was part of this grammar experiment.

## Other recent capability evidence

- A 32-case, paired ARC-Challenge pilot on frozen Qwen2.5-1.5B-Instruct scored 21/32 for both stock and the punctuation comparison. No intervention was activated in those cases. This does not establish full ARC accuracy or improvement.
- A fresh natural-prose punctuation evaluation scored 103/512 next-token positions correctly for both stock and candidate. A small likelihood difference was inconclusive (the descriptive interval crossed zero).
- Two subsequent natural-prose controls each used 128 contexts and 512 scored positions. Results remained tied with stock at 64/512 and 72/512 respectively. No candidate demonstrated an accuracy gain.

These limited experiments do not verify improved ablation performance, general reasoning, safety, or scientific novelty. The research candidates remain experimental. The independent regression audit in [PR #2](https://github.com/tjcrims0nx/CueLattice/pull/2) is a separate draft: [99 passing hosted validator tests](https://github.com/tjcrims0nx/CueLattice/actions/runs/51142456100) and a pinned 1,622-case roster are not real-model evaluation outcomes.

## Evidence integrity

The original aggregate JSON SHA-256 is `ad836239dcc8e38589433f834909637aa5f00681f1b7072d2425097b84cd8a84`. The original 960-case roster SHA-256 is `1d0adba3c779641b3479db89fc9062f7e1d4b3471d877addef711d7331619bb2`. The aggregate counts, per-book sums, unique case identities, unique token windows, and zero-weight validation selection were checked against that original local roster. The held-out token windows, raw text, training scripts and model weights are intentionally not included in this evidence-only PR. This is not an independent rerun or a fully reproducible experiment bundle.
