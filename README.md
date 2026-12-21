![OpenMind CueLattice wordmark and luminous lattice](CueLattice.png)

# CueLattice

**A single-pass, context-sensitive method for next-token prediction.** CueLattice combines a correction learned from four views of a passage with a table of token sequences from other books. A small learned rule chooses how much to trust each source for the next token. The underlying transformer stays frozen.

OpenMind research preview · v0.7 · Successor to CrossCue Relay v0.6

## Results on eight unseen evaluation books

Both models used 2,640 distinct target positions, evenly split across context lengths 8 through 40. Scores are comparable within each model. The models use different tokenizers, so their targets and vocabularies differ.

| Model | Approach | Correct | Top-1 ↑ | Log loss ↓ |
|---|---|---:|---:|---:|
| 260K | Stock | 693 | 26.25% | 3.78717 |
| 260K | CrossCue Relay v0.6 | 740 | 28.03% | 3.15034 |
| 260K | Four-gram alone | 921 | 34.89% | 2.75965 |
| 260K | Direct regression with the same routing search | 928 | 35.15% | 2.55116 |
| 260K | **CueLattice** | **926** | **35.08%** | **2.55384** |
| 15M | Stock | 455 | 17.23% | 6.11695 |
| 15M | Four-gram alone | 474 | 17.95% | 5.74689 |
| 15M | Direct regression with the same routing search | 542 | 20.53% | 5.03398 |
| 15M | **CueLattice** | **540** | **20.45%** | **5.03619** |

The gain over stock came largely from the external token counts. On the larger checkpoint CueLattice got 85 more answers right than stock, and 66 more than the four-gram model alone. In both tests matched direct regression got two more right than CueLattice. The signed correction has no established advantage over that control. The lowest loss and best top-1 accuracy need not coincide. All comparisons and confidence intervals are in [the study notes](STUDY.md).

## Run a prediction

Python 3.12, NumPy and SciPy. The smaller checkpoint and both learned sets of counts are included. The default example works offline after installing dependencies.

```sh
python -m pip install -r requirements.txt
python demo.py --length 20 "The wind had fallen, and the boats were moving slowly across the water."
python check7.py
```

The example only demonstrates the interface. To use the 15M model, fetch its public checkpoint and tokenizer with hash verification. If already present the script verifies the local copies.

```sh
python bootstrap.py
python demo.py --model 15M "The wind had fallen, and the boats were moving slowly across the water."
python check7.py
python replay7.py
```

The check suite lists the models actually tested. Without the larger assets, model arithmetic and prediction replay run on 260K, and saved result checks still cover both. The original test run used both checkpoints.

## Python interface

```python
from cuelattice import CueLattice

model = CueLattice('s')  # 'l' selects the 15M checkpoint
def next_token_distribution(text):
    content = model.net.encode(text)[1:]
    if len(content) < 8:
        raise ValueError('At least eight content tokens are required')
    return model.forward([content[-40:]])[0]
```

Pass batches of equal-length content token IDs without BOS. The interface adds BOS and accepts lengths 8 through 40. It returns normalized probabilities. Use the original model for other lengths. The count tables and affine maps depend on the checkpoint and tokenizer.

## Scope

This is a controlled study of context truncation. It does not test refusal removal, reasoning, instruction following, general model safety, or large-scale performance. It does not establish a first discovery. The code implements a proposed combination of existing statistical ideas. The original checkpoint remains unchanged. No privately shared third-party implementation or private reference file is included.

See [study design and reproduction](STUDY.md) and [third-party notices](external/NOTICE.txt).
