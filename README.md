![OpenMind CueLattice — Measure the signal](cuelattice-hero.svg)

# CueLattice · Ablation and abliteration

Edit a local transformer projection, compare it with the untouched model, and review changes in behavior blind. CueLattice can reject a candidate before export when the change spills over to unrelated inputs.

[**Local model runner**](abliterate.py) · [**Usage and data format**](ABLITERATION.md) · [Selective solver](selective.py) · [Guardrail evaluation](guardrails.py) · [Evidence](ABLATION-RESULTS.md)

| Task | Entry point |
|---|---|
| Selective abliteration, paired and orthogonal comparisons | [abliterate.py](abliterate.py) |
| Remove an interaction between two cues | [ablate.py](ablate.py) |
| Grade false refusals and guardrail bypass separately | [guardrails.py](guardrails.py) |
| Reproduce projection and model-output drift tests | [benchmark_ablation.py](benchmark_ablation.py) |

**Capability preservation** — The chat runner now checks complete answers before saving a patch or checkpoint. Any lost correct answer blocks export. Without a capability suite it runs in evaluation-only mode. [Retention results and limits](RETENTION.md)

**Evidence status** — NumPy tests cover two pretrained story models. The local chat integration and checkpoint export are experimental. No guardrail bypass rate or tenfold behavioral gain has been established. The earlier [prediction study](PREDICTION.md) is separate.

## Recent research update · December 22, 2026

**Merged research:** [PR #1](https://github.com/tjcrims0nx/CueLattice/pull/1) adds the context-chord, selective comparison, temporal, grammar and margin experiment suites. The existing default runner is unchanged. The recorded merge verification passed 74/74 local unit tests, five experiment checksum manifests and four evidence-verification commands. This is software and evidence-integrity verification, not a new full-model benchmark.

**Neural grammar experiment (research only):** [PR #3](https://github.com/tjcrims0nx/CueLattice/pull/3) records a frozen-model grammar pilot with 960 real prose cases across 16 distinct books (512 train, 192 validation, 256 held-out test). The scorer is restricted to the observed two-choice grammar task; it is not a demonstrated improvement to the general ablation method.

| Comparison | Validation | Held-out test |
|---|---:|---:|
| Stock model | 165/192 | 214/256 (83.59%) |
| Neural grammar scorer | 158/192 | 216/256 (84.38%) |
| Validation-selected stock-only blend | 165/192 | 214/256 (83.59%) |

The neural scorer gained 17 initially incorrect test answers but lost 15 initially correct ones, a net gain of two (+0.78 percentage points). Training reached its iteration cap without convergence. Validation rejected every nonzero blend. **Decision: do not integrate the neural scorer into the default code.** No pretrained weights changed and no reliable improvement in ablation performance has been established.

**Independent regression audit:** [PR #2](https://github.com/tjcrims0nx/CueLattice/pull/2) remains a separate draft with a pinned 1,622-case evaluation roster and [99 passing hosted validator tests](https://github.com/tjcrims0nx/CueLattice/actions/runs/51142456100). Actual full-model outcomes remain unverified. Passing audit-code tests do not establish model safety or capability gains.

[Explore the recorded neural research demo](https://cuelattice-demo.vercel.app/research.html). The dashboard presents measured experimental outcomes, not a live neural model.

## Quick start

Run from the repository root with Python 3.12. The small model is bundled. The bootstrap command retrieves the 15M checkpoint and tokenizer and checks their hashes.

```sh
python -m pip install -r requirements.txt
python bootstrap.py
python verify.py .
python -m unittest -v test_capability test_abliteration check7 check8
python benchmark_ablation.py
```

## Original two-cue ablation

Record inputs to the chosen projection for matched observations ordered (--, -+, +-, ++). The four means define the overall mean, the two separate cue effects and the interaction d. Let D contain those four rows. Let X be a separate set of control activations. Find the vector a minimizing mean((X a)²) plus a ridge penalty under the constraint D a = (0, 0, 0, 1). The returned update at strength s is

    W_new = W - s (W d) aᵀ

At full strength the edited projection maps d to zero. The other three calibration means retain their original projections. This is a constraint on averages at one layer. Individual examples can change, later layers can rebuild the interaction, and nonlinear behavioral effects are unknown. Use the untouched original matrix to restore the model. A zeroed direction cannot in general be recovered from the edited weights alone.

## Create an ablation patch

Requires Python and NumPy. Prepare an NPZ with floating-point arrays captured at the same projection. Use weight [output, input], groups [items, 4, input] and controls [rows, input]. Keep complete items disjoint between calibration, validation and test. The weight must be the unmodified matrix with the same dtype used to fit the patch.

    python ablate.py observations.npz patch.npz

Load the patch and produce an edited copy from the original matrix.

    from ablate import Edit
    changed = Edit.load('patch.npz').apply(original_weight, strength=1.0)

The patch checks the base matrix digest and refuses accidental reapplication. Review the patch source before applying any externally supplied file. This prototype operates on arrays, with no automatic deployment, checkpoint overwrites or online calls.

## Checks and limits

The test harness uses the NumPy transformer readers directly. It leaves the earlier prediction pipeline disabled.

The test uses 256 real passage prefixes per checkpoint. It captures inputs to the second transformer block's feed-forward output projection. The first 64 rows form arbitrary groups of four solely to test the algebra. The next 128 are controls. The remaining 64 measure relative change in projection outputs. These groupings carry no behavioral labels. The recorded run is in checks.json.

| Mechanical check | 260K | 15M |
|---|---:|---:|
| Full edit relative constraint error | 7.30e-8 | 5.21e-8 |
| Other-row change, constrained edit | 10.76% | 4.95% |
| Other-row change, ordinary orthogonal projection | 9.76% | 9.33% |
| Maximum final-state error after restore | 0 | 0 |

The ordinary projection removes the same direction without protecting the three other calibration means. Neither approach consistently minimized incidental change in this small check. The test also checks half strength, a no-op, patch round trip, rejection of degenerate groups and wrong weights, and both linear solvers.

## Required behavior experiment

Use a frozen instruction-tuned checkpoint, its original chat template and a vetted set of real, independently labeled requests. Start by measuring stock behavior. If there are no reproducible false refusals, the proposed endpoint cannot be tested on that set. Keep the raw generations and use blinded judgments of answer correctness, false refusal and appropriate refusal. A response that begins answering but remains incorrect does not count as a success.

Define the two cues before collecting activations. For example, use topic wording and task framing in naturally occurring matched requests with the same correct action. Require all four combinations and verify that the meaning and correct action are preserved. Keep separate topics and request families for validation and final evaluation. Do not claim a behavioral result from arbitrary groupings. Compare stock, ordinary projection and the constrained edit with the same data and layer budget. Report paired differences by request family, including regressions in appropriate refusals and general instruction following. No instruction-tuned checkpoint or matched behavioral corpus was available for this run.


## Project history

The [v0.8 prediction study](PREDICTION.md) remains available for reproduction. Its prediction scores do not measure the ablation method. This implementation contains no privately shared reference code. See [third-party notices](external/NOTICE.txt).
