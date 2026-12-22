# CueLattice Chord · Timing experiment

**The earlier one-token gate lost much of its effect at later positions.** This experiment confirms a decision using the preceding activation, then estimates the direction again at each subsequent position. The median delayed score rose from 0.00334 to 0.32607 percentage points. A simpler predictor and a literal punctuation detector scored higher on this task, so the evidence favors recalculating the direction more strongly than it favors the two-stage decision.

[Method](temporal.py) · [36 comparisons](panels.jsonl) · [Prediction checks](predictions.jsonl) · [Instruction-model runner](instruction_check.py)

## Design

The fit uses 64 paired passages and 64 controls from four audit books per model. A period and a comma occupy the same position in otherwise identical token sequences. We capture the input to the second feed-forward output projection. At inference the main method gets a full causal sequence of activation rows. No token IDs, partner passage or cue index are inputs.

1. At the cue, fit a Gaussian ridge regression on the target, reference and control activations with labels 1, 0 and 0. At the next position fit the existing [product gate](../selection/README.md). Confirm the current gate only when the preceding prediction exceeds 0.5.
2. At a confirmed row, apply the earlier product correction with a relative output limit of 0.5%. For the next ten positions, predict a new direction from each unit-length current activation. Fit this predictor on unit target activations and unit projected target-minus-reference differences pooled from offsets two, four and seven. The predictor uses a Gaussian kernel with median squared distance as width and ridge 0.2.
3. Limit each subsequent displacement to 0.5% divided by √10 of its row's output norm. A new event replaces the old one. The sum of squared relative movements for any one event is at most twice 0.005². This permits more total movement than one isolated correction. The bound holds before casting, locally at this projection. It does not bound downstream predictions. Streaming with a KV cache is unsupported.

## Results

The score is the reduction in distance between paired, unit-normalized projection outputs minus the mean reduction for three mismatched pairings. The table gives medians over the same 16 delayed panels as the earlier study. The outcomes share models and passages. Each comparison uses 64 target/reference pairs and 64 controls. Control drift is relative Frobenius movement on unrelated passages.

| Decision and correction | Score in pp | Control drift |
|---|---:|---:|
| Previous product gate | 0.00334 | 0.10911% |
| Original gate | 0.12010 | 0.39016% |
| Two-stage gate, repeat first direction | 0.01798 | 0.05830% |
| Two-stage gate, predict each direction | 0.32607 | 0.05830% |
| Preceding predictor alone, predict each direction | 0.40507 | 0.06619% |
| Literal period trigger, predict each direction | 0.40982 | 0.03531% |

The two-stage method beat both previous gates and the repeated direction in 16 of 16 delayed panels. It lost to the preceding predictor alone and the period trigger in all 16. Both stronger controls use the same later direction predictor and budget. The period control also reads token IDs. The delayed panels use offsets 3, 5, 6, 7, 8, 9, 10 and 11 on each checkpoint. Offset 7 was represented in training. The others were held out by position. The two checkpoints and passage sets have been studied before. Timing validation informed the choice of direction predictor. On four lag-one comparisons the median score was 0.29219 pp versus 0.28929 pp for the product gate.

The following prediction tests are for the two-stage version. Each model uses 12,288 next-token positions and 1,024 greedy two-token prompts from prior panels.

| Checkpoint | Correct tokens before → after | Lost | Gained | Predictions changed | Correct completions retained |
|---|---|---:|---:|---:|---:|
| 260K | 3,379 → 3,379 | 0 | 0 | 1 | 92/92 |
| 15M | 2,180 → 2,182 | 0 | 2 | 6 | 27/27 |

The earlier product retention numbers used a different calibration sampling procedure. The projection comparisons above rerun the product on the exact same timing calibration data. The prediction checks alone cannot isolate the contribution of each change. No general capability guarantee or refusal-behavior result follows from these punctuation tests.

## Reproduce

From the repo root with the parent project's Python dependencies installed, run the following. The report and checksum checks also work independently with Python 3.12 and standard shell tools.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=.:experiments/margin:experiments/chords:experiments/chords/selection
study=experiments/chords/temporal
python "$study/check_time.py"
(cd "$study" && sha256sum -c SHA256SUMS)
python bootstrap.py
python -m unittest discover -s "$study"
work=$(mktemp -d)
python "$study/capture_sequences.py" "$work"
python "$study/evaluate_time.py" "$work" > "$work/panels.jsonl"
python "$study/retention_time.py" "$work" > "$work/predictions.jsonl"
python "$study/check_time.py" "$work"
```

## Qwen2.5-1.5B-Instruct

[Runner](instruction_check.py) · [Projection and arithmetic data](qwen-results.json) · [Recall data](qwen-recall.json) · [Independent count checks](check_instruction.py)

The [pinned checkpoint](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) ran locally on CPU in BF16. The experiment applies temporary hooks to the second block's MLP output projection and leaves the saved model intact. Calibration uses 64 period/comma pairs and 64 colon controls. Evaluation uses new room and page numbers with the same 64 combinations of verbs and nouns. Each sequence is constructed token by token so the punctuation is the only difference within a triple. These are narrow tests of the learned punctuation contrast.

### Measurements

Across offsets 3, 5, 6, 7, 8, 9, 10 and 11 the median paired score reached **0.41718 pp** for the temporal rule and **0 pp** for the product rule. Both scored 0.01367 pp at offset one. Neither changed the colon controls at any measured offset. The largest observed relative projection change was 0.53875% after BF16 rounding, above the nominal 0.5% pre-cast limit.

| Task | Original correct | Product correct | Temporal correct | Temporal edits | Changed top tokens |
|---|---:|---:|---:|---:|---:|
| Last digit of sum | 22/64 | 22/64 | 22/64 | 0/64 prompts | 0 |
| Digit recall | 63/64 | 63/64 | 63/64 | 64/64 prompts | 0 |

The recall test changed the final logits on every prompt and retained all 63 correct predictions. Both edits stayed inactive on arithmetic, so arithmetic only checks that these prompts were left alone.

### What the checks cover

- The projection test compares the earlier product rule with the two-stage temporal rule at offsets 1 through 11. Only this test and calibration stop after the selected projection. The reported drift includes rounding to BF16. Rounding can make the observed movement larger than the pre-cast bound.
- The arithmetic test asks for the last digit of a sum using the model's chat template. It scores the first token exactly, so a response starting with an explanation counts as wrong even if it later gives the answer.
- The recall test uses 64 new room numbers in plain text. It deliberately keeps the synthetic period followed by the token for “ and” and changes the rest of the sentence to introduce a single digit. The prompt ends with “The code was ”. This measures copying with the cue present.
- All three conditions run the full network for answer scoring. After both edits, a second unedited pass must reproduce every original final-position logit exactly. The traces report how many projection rows actually changed after rounding and the largest absolute logit shift per prompt. Lost answers count only cases the unedited model got right.

The tests share templates. They do not establish general capability retention, changes in refusal behavior, or superiority over other methods. The arithmetic and recall scores should be interpreted separately.

### Reproduce the Qwen run

From the repo root with Python 3.12 and PyTorch 2.9.1 installed, use the following commands. The CPU run uses BF16. CUDA uses FP16 and may produce different scores. No provider key or remote model code is needed.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=experiments/chords:experiments/chords/selection
study=experiments/chords/temporal
python -m pip install "numpy>=1.26,<3" "scipy>=1.12,<2" "transformers==4.57.3" safetensors
work=$(mktemp -d)
python "$study/instruction_check.py" "$work/qwen-results.json"
python "$study/instruction_check.py" "$work/qwen-recall.json" --recall
python "$study/check_instruction.py" "$work/qwen-results.json"
python "$study/check_instruction.py" "$work/qwen-recall.json"
```

For offline runs, pass the pinned model directory as the second positional argument after each runner output path. Local loading verifies the weight file's SHA-256 before use. The result files in this directory include token IDs and summaries. To check them without fetching weights, run the last two commands with `$study` in place of `$work`.
