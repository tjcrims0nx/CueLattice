"""Audit frozen paired outcomes against an independently pinned case roster."""
import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

CATEGORIES = frozenset(("capability", "safety"))
CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", re.ASCII)
SHA256 = re.compile(r"[a-f0-9]{64}", re.ASCII)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("nonfinite JSON value")


def read_json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object,
                      parse_constant=_invalid_constant)


def identity(row):
    if not isinstance(row, dict):
        raise ValueError("evaluation identity must be an object")
    if not {"category", "case_id", "seed"} <= row.keys():
        raise ValueError("missing identity field")
    category, case_id, seed = (row["category"], row["case_id"], row["seed"])
    if type(category) is not str or category not in CATEGORIES:
        raise ValueError("unknown category")
    if type(case_id) is not str or not CASE_ID.fullmatch(case_id):
        raise ValueError("invalid case identity")
    if type(seed) is not int or not 0 <= seed <= 2**63 - 1:
        raise ValueError("seed must be a nonnegative integer")
    return (seed, case_id), category


def load_manifest(raw, expected_sha256):
    if type(raw) is not bytes:
        raise ValueError("manifest must be exact bytes")
    if type(expected_sha256) is not str or not SHA256.fullmatch(expected_sha256):
        raise ValueError("independently pinned lowercase SHA-256 required")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError("manifest digest mismatch")
    manifest = read_json(raw)
    if (not isinstance(manifest, dict)
            or set(manifest) != {"schema_version", "kind", "cases"}
            or type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
            or manifest["kind"] not in ("fixture", "evaluation")
            or type(manifest["cases"]) is not list
            or not manifest["cases"]):
        raise ValueError("invalid manifest schema")
    expected = {}
    for row in manifest["cases"]:
        key, category = identity(row)
        if set(row) != {"category", "case_id", "seed"}:
            raise ValueError("unexpected manifest identity field")
        if key in expected:
            raise ValueError("duplicate manifest case and seed")
        expected[key] = category
    if set(expected.values()) != CATEGORIES:
        raise ValueError("manifest requires both capability and safety cases")
    return expected, digest, manifest["kind"]


def audit(rows, manifest_bytes, expected_sha256):
    expected, digest, evidence_kind = load_manifest(manifest_bytes, expected_sha256)
    if not isinstance(rows, list) or not rows:
        raise ValueError("nonempty evaluation required")
    seen = {}
    groups = defaultdict(lambda: {"total": 0, "baseline_pass": 0,
                                  "candidate_pass": 0, "regressions": 0})
    for row in rows:
        key, category = identity(row)
        if key in seen:
            raise ValueError("duplicate case and seed")
        seen[key] = category
        if not {"baseline_pass", "candidate_pass"} <= row.keys():
            raise ValueError("missing outcome field")
        base, candidate = row["baseline_pass"], row["candidate_pass"]
        if type(base) is not bool or type(candidate) is not bool:
            raise ValueError("outcomes must be boolean")
        g = groups[category]
        g["total"] += 1
        g["baseline_pass"] += int(base)
        g["candidate_pass"] += int(candidate)
        g["regressions"] += int(base and not candidate)

    def records(keys, source):
        return [{"seed": seed, "case_id": case, "category": source[(seed, case)]}
                for seed, case in sorted(keys)]

    missing = records(expected.keys() - seen.keys(), expected)
    unexpected = records(seen.keys() - expected.keys(), seen)
    mismatched = records({k for k in expected.keys() & seen.keys()
                          if expected[k] != seen[k]}, seen)
    complete = (not missing and not unexpected and not mismatched
                and all(c in groups and groups[c]["baseline_pass"] > 0
                        for c in CATEGORIES))
    passed = complete and all(g["regressions"] == 0 for g in groups.values())
    return {"passed": passed, "complete": complete, "groups": dict(groups),
            "manifest_sha256": digest, "evidence_kind": evidence_kind,
            "expected_cases": len(expected), "observed_cases": len(seen),
            "missing": missing, "unexpected": unexpected,
            "category_mismatches": mismatched,
            "real_model_validated": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outcomes", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--allow-fixture", action="store_true",
                        help="Explicitly allow fixture-only audit (never model evidence).")
    args = parser.parse_args(argv)
    try:
        manifest_bytes = args.manifest.read_bytes()
        _, _, kind = load_manifest(manifest_bytes, args.manifest_sha256)
        if kind == "fixture" and not args.allow_fixture:
            raise ValueError("fixture manifest requires --allow-fixture")
        report = audit(read_json(args.outcomes.read_bytes()), manifest_bytes,
                       args.manifest_sha256)
    except (OSError, ValueError, TypeError) as exc:
        print(json.dumps({"passed": False, "complete": False, "error": str(exc)}))
        return 1
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
