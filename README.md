![OpenMind CueLattice wordmark and luminous lattice](CueLattice.png)

# CueLattice

**A single-pass, context-sensitive method for next-token prediction.** CueLattice combines a correction learned from four views of a passage with a table of token sequences from other books. A small learned rule chooses how much to trust each source for the next token. The underlying transformer stays frozen.

**v0.8 adds a 70-coefficient correction for the 64 leading candidates.** It reduced next-token log loss on every evaluation book across both checkpoints. The effect on top-1 accuracy was smaller.

## Fresh evaluation · v0.8

Each checkpoint used 2,640 new passages from the same eight test books. Within each checkpoint, all methods saw identical inputs. Lower log loss means the model assigned more probability to the correct tokens on average. Top-1 counts how often the first choice was correct.

| Model | Method | Correct | Top-1 ↑ | Log loss ↓ |
|---|---|---:|---:|---:|
| 260K | Stock | 675 | 25.57% | 3.65368 |
| 260K | Four-gram | **959** | **36.33%** | 2.70433 |
| 260K | Direct regression + routing | 942 | 35.68% | 2.52128 |
| 260K | CueLattice v0.7 | 940 | 35.61% | 2.52144 |
| 260K | **CueLattice v0.8** | 956 | 36.21% | **2.49418** |
| 15M | Stock | 437 | 16.55% | 6.24850 |
| 15M | Four-gram | 450 | 17.05% | 5.86857 |
| 15M | Direct regression + routing | 517 | 19.58% | 5.11235 |
| 15M | CueLattice v0.7 | 521 | 19.73% | 5.11348 |
| 15M | **CueLattice v0.8** | **523** | **19.81%** | **5.09250** |

The update got 16 more predictions right on 260K and two more on 15M. The accuracy intervals touch or include zero. The small four-gram model still got three more right on 260K. Most gains over stock rely on the external book counts. See the [v0.8 study and reproduction steps](STUDY8.md) for the paired comparisons and limits. The [earlier study](STUDY.md) and [PDF](CueLattice-Results.pdf) cover v0.7 on its original passages.

## Run a prediction

Python 3.12, NumPy and SciPy. The smaller checkpoint and both learned sets of counts are included. The default example works offline after installing dependencies.

```sh
python -m pip install -r requirements.txt
python demo.py --length 20 "The wind had fallen, and the boats were moving slowly across the water."
python check7.py
python check8.py
```

Use `--json --top 10` for structured output or `--legacy` for v0.7. To use the 15M model, fetch its public checkpoint and tokenizer with hash verification. If already present the script verifies the local copies.

```sh
python bootstrap.py
python demo.py --model 15M "The wind had fallen, and the boats were moving slowly across the water."
python check7.py
python check8.py
python check8.py --full
```

Without the larger assets, model arithmetic and prediction replay run on 260K, and saved result checks still cover both. The original test run used both checkpoints.

## Python interface

```python
from rank8 import Calibrated

model = Calibrated('s')  # 'l' selects the 15M checkpoint
def next_token_distribution(text):
    content = model.net.encode(text)[1:]
    if len(content) < 8:
        raise ValueError('At least eight content tokens are required')
    return model.forward([content[-40:]])[0]
```

Pass batches of equal-length content token IDs without BOS. The interface adds BOS and accepts lengths 8 through 40. It returns normalized probabilities. Use the original model for other lengths. The count tables and affine maps depend on the checkpoint and tokenizer.

## Scope

This is a controlled study of context truncation. It does not test refusal removal, reasoning, instruction following, general model safety, or large-scale performance. It does not establish a first discovery. The code implements a proposed combination of existing statistical ideas. The original checkpoint remains unchanged. No privately shared third-party implementation or private reference file is included.

See [study design and reproduction](STUDY8.md) and [third-party notices](external/NOTICE.txt).
