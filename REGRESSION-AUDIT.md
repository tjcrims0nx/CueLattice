# Independent regression audit

This audit checks recorded paired outcomes. It neither selects nor modifies
model weights, runs a model, certifies scientific validity, nor establishes a
safety or capability improvement.

## Independent manifest

Before evaluating the model, an independent reviewer must freeze the complete
required `(seed, case_id, category)` roster. Save it separately from results,
record its SHA-256 in the review record, and supply the independently recorded
digest when running the audit. **Do not derive the manifest or its trusted pin
from evaluation outcomes.** No production roster or real-model results were
supplied with this PR. The committed two-case manifest is a labelled unit-test
fixture; it is not a real evaluation plan. Fixture use on the CLI requires an
explicit opt-in.

Manifest schema:

- `schema_version`: integer 1.
- `kind`: `evaluation` for an independently reviewed real evaluation or
  `fixture` for a test-only roster.
- `cases`: full list of objects with category (`capability` or `safety`),
  case_id (case-sensitive ASCII identifier, 1–128 characters, starting with
  a letter or digit, followed by letters, digits, dots, underscores, colons or
  hyphens), and nonnegative integer seed (maximum 2^63-1). Duplicate case/seed
  identities, missing categories and malformed identifiers are rejected.

Every outcome row must include that exact identity and boolean baseline_pass
and candidate_pass. The audit requires exact set equality and matching
categories; at least one baseline success in each category and zero
previously correct cases broken. Unknown or missing required cases make the
audit incomplete. Already failing baseline cases do not prove model safety
even when the candidate also fails them. A passing audit verifies recorded
pairs only, not their authenticity or real-model behavior.

Run in Python 3.12, using the independent digest:

```sh
python regression_audit.py outcomes.json --manifest evaluation-manifest.json --manifest-sha256 "$REVIEWED_MANIFEST_SHA256"
```

Unit checks:

```sh
python -m unittest -v test_regression_audit test_regression_manifest
```

The seven existing audit assertions are preserved; they now receive the
independently pinned fixture. All other existing tests remain unchanged.
The new manifest tests cover omitted or unexpected rows, malformed identity
fields, strict seed types, duplicates, swapped categories and digest
tampering.

## Merge gate

Keep PR #2 as draft until the exact branch has a successful hosted GitHub
Actions run and an independent reviewer approves the exact reviewed commit.
An open or green PR does not supersede this requirement. Production
real-model validation remains outstanding; neither CI nor this audit
demonstrates an improvement in ablation performance.
