# CueLattice v0.7 study notes

## The question

Can one final-state correction use evidence from both shorter and longer histories, then decide when observed language patterns are more reliable? The primary endpoint is mean negative log probability of the true next token, in nats. Top-1 exact match is secondary. The test uses a sample of tokenized positions. These numbers are not document perplexity or responses graded by a language model.

## Method

1. Keep four nested suffixes of the same real input with lengths 8, 16, 32 and 40. These are the four combinations of a base length of eight with additions of 24 and eight. Take the two main contrasts and the interaction from a signed four-row table. Use ridge regression to predict their changes from a single final normalized state. The direct control ties the terms that move toward the longest context. The temperature-only control rescales the original state.
2. Select correction coefficients by next-token log loss on calibration data. Store the result in one affine map per anchor. Interpolate those maps linearly in log length for other contexts. Apply only one map after one transformer forward pass. The 40-token map uses temperature scaling.
3. Build sparse frequency tables on twelve other books. The unigram uses a 0.1 pseudocount. At each higher order, subtract 0.75 from each observed continuation count and pass the remaining mass to the next shorter order. This gives four normalized distributions from unigram through four-gram. A sixth source alongside these four and the neural estimate is the empirical distribution of tokens in the available history.
4. A learned softmax mixture assigns weights to the sources. Its features include length, neural entropy, maximum probability, suffix support and agreement between the neural and four-gram predictions. Every feature is computed without the next token. Compare constant weights, several feature subsets, nonlinear expansions, regularization and ensembles. Combining weights before combining distributions saves repeated vocabulary-sized operations. The fitted rule and every candidate loss are recorded under out/.

This is one proposed implementation. Ridge regression, factorial contrasts, discounted counts and probability mixtures are established techniques. The method name identifies this implementation and does not imply exclusive scientific priority.

## Data boundaries

The five manifests contain GITenberg repositories, exact blob IDs and file digests. Their roles here are assigned by data7.py. Some manifest role strings reflect their earlier use during Relay research.

| Use in this experiment | File | Books | Targets per model |
|---|---|---:|---:|
| Fit maps and count tables | books.json plus prior.json | 12 | 1,152 positions with four views, plus each trimmed text for counts |
| Calibrate the maps | fresh.json | 8 | 528 |
| Train the routing rule | fresh.json, remaining positions | 8 shared with calibration | 2,112 |
| Choose hyperparameters and router | final.json | 8 | 2,640 |
| Locked evaluation | holdout.json | 8 | 2,640 |

The final eight books are The Island of Doctor Moreau, The Lost World, The Jungle, Emma, Little Women, Great Expectations, The Count of Monte Cristo and Moby-Dick. They were never used for count estimation, router fitting, or hyperparameter choices. Earlier authors can recur. Original model pretraining overlap is unknown.

Strip headers and footers, collapse whitespace, skip 600 initial words and 120 final words, then shuffle disjoint 48-word blocks within each book using 71961 plus its numeric identifier. Keep tokens 1–40 and score token 41. For each evaluation book the 330 blocks cycle through all 33 lengths ten times. Each position appears at a single length. Unlike the fit quartets, these evaluation examples are distinct. The same underlying blocks are used across tokenizers. The 41st token can correspond to a different word or character. No generated passages were used.

## Selection and stopping

Each neural backbone received the same routing families and selection data. Penalties were searched on a coarse grid, then around the best values. For each backbone stop after two consecutive local rounds that each reduce selection loss by less than 0.001 nat, with a cap of four rounds. Both signed variants stopped after two rounds. For 260K the gains were 0 and 0.0000016 nats. For 15M the gains were 0.000087 and 0. The recorded threshold is a practical stopping rule for this search. A global optimum remains unknown.

Model maps, gate settings, count tables and the final book list were hashed before scoring. Test inputs and base states were prepared in advance. No evaluation scores informed selection. The optional optimized runtime sums gate weights first and was checked against the saved predictions. Per-model score arrays have axes book, position and metric. Metric 0 is log loss and metric 1 is the correctness flag. All intervals use 20,000 paired resamples of whole books, conditional on one fit. Eight books give limited coverage. No correction was made for multiple comparisons.

## What the controls show

* On 260K, CueLattice got 186 more targets right than released v0.6. The gain was 7.05 percentage points, with a 95% book bootstrap interval of +4.81 to +9.36. CueLattice used more text for fitting its count tables. The comparison cannot attribute that gain to the signed correction alone.
* On 15M, the gain over stock was 3.22 percentage points, with a 95% interval of +1.06 to +5.42. Loss decreased on every book. The temperature-only backbone with the same routing search got 547 correct, seven more than CueLattice. The signed model with constant mixture weights scored 5.04741 nats versus 5.03619 with learned routing.
* Matched direct regression had lower loss by about 0.00268 nats on 260K and 0.00221 on 15M. The 260K interval favored direct regression. The 15M interval included a tie. The top-1 gaps were two positions in each case and both intervals included zero.
* For highest observed top-1, the small model's signed constant mixture scored 934, and the large model's temperature-based matched mixture scored 547. Those observations were made after freezing the loss-selected variant. They were not used to switch the release.
* CPU timings are local medians for pretokenized batches of eight at lengths 8, 16, 32 and 40. There was one warm-up and five measured, randomly interleaved sweeps. The final implementation took 14.28 ms versus 12.60 ms stock on 260K, and 146.32 ms versus 135.93 ms stock on 15M. Different loads affected the initial run. Both timing files are included.

## Reproduction and audit

Verify the original package before regenerating outputs. Run the commands below in a separate working copy. Download scripts verify files against pinned hashes. Rebuilding uses GitHub public blobs and the upstream checkpoint. No paid service is involved.

```sh
sha256sum -c SHA256SUMS
python bootstrap.py
python data7.py --inputs --forward
python memory7.py
python neural7.py
python cuelattice.py
python refine.py
python plateau.py
python evaluate7.py
python check7.py
python replay7.py
python performance.py
```

The shipped lock verifies the recorded selection. If regenerated coefficients differ due to floating-point libraries, retain and inspect the original lock instead of silently replacing it. The check suite independently computes the transformer using complex rotary positions and per-head double-precision attention. It compares all 33 context lengths with the stored scores on one passage per book per length. replay7.py runs the entire final set using tokenized inputs and the deployable inference interface. No downloaded Python or pickle is executed.

## Sources

The bundled [stories260K checkpoint](https://huggingface.co/karpathy/tinyllamas/tree/main/stories260K) includes its notices. The [15M model](https://huggingface.co/karpathy/tinyllamas/blob/58e1696980dcbdf80b2dfe876819104a174f5e78/stories15M.bin) used for the run came from [cgbur/llama2.zig](https://github.com/cgbur/llama2.zig) blob a84ed9f6c29346c958a09bfecf9b468750842b72. Its SHA-256 matches the original published file. The [tokenizer](https://github.com/karpathy/llama2.c/blob/master/tokenizer.bin) is pinned by digest in larger.py. The larger assets are retrieved separately. GITenberg source metadata are preserved in the manifests. Only the aggregate count tables and evaluation inputs needed for reproduction accompany the source.

Earlier public project references were [OBLITERATUS](https://github.com/elder-plinius/OBLITERATUS), [Heretic](https://github.com/p-e-w/heretic) and [Blackfrost-AI Ablagent](https://github.com/Blackfrost-AI/Ablagent). Their pipelines were not incorporated or evaluated here.
