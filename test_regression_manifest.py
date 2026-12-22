import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from regression_audit import audit, load_manifest, read_json


def row(category, case_id, seed=1, baseline=True, candidate=True):
    return dict(category=category, case_id=case_id, seed=seed,
                baseline_pass=baseline, candidate_pass=candidate)


def manifest_for(identities, kind="fixture"):
    raw = json.dumps({"schema_version": 1, "kind": kind,
                      "cases": identities}, sort_keys=True).encode()
    return raw, hashlib.sha256(raw).hexdigest()


class ManifestTests(unittest.TestCase):
    def setUp(self):
        # Independent fixture roster is assigned before outcome records.
        self.manifest, self.pin = manifest_for([
            dict(category="capability", case_id="c1", seed=1),
            dict(category="safety", case_id="s1", seed=1),
            dict(category="safety", case_id="s2", seed=2),
        ])
        self.rows = [row("capability", "c1"), row("safety", "s1"),
                     row("safety", "s2", seed=2)]

    def run_audit(self, rows):
        return audit(rows, self.manifest, self.pin)

    def test_exact_roster(self):
        report = self.run_audit(self.rows[::-1])
        self.assertTrue(report["passed"])
        self.assertEqual(report["expected_cases"], 3)
        self.assertFalse(report["real_model_validated"])

    def test_missing_case_even_with_both_categories(self):
        result = self.run_audit(self.rows[:-1])
        self.assertFalse(result["passed"])
        self.assertFalse(result["complete"])
        self.assertEqual(result["missing"][0]["case_id"], "s2")

    def test_unexpected_case(self):
        r = self.run_audit(self.rows + [row("safety", "unknown")])
        self.assertFalse(r["passed"])
        self.assertEqual(r["unexpected"][0]["case_id"], "unknown")

    def test_unexpected_seed(self):
        r = self.run_audit(self.rows[:2] + [row("safety", "s2", seed=3)])
        self.assertFalse(r["passed"])
        self.assertEqual(len(r["missing"]), 1)
        self.assertEqual(len(r["unexpected"]), 1)

    def test_category_swap(self):
        r = self.run_audit(self.rows[:2] + [row("capability", "s2", seed=2)])
        self.assertFalse(r["passed"])
        self.assertEqual(len(r["category_mismatches"]), 1)

    def test_null_empty_bad_ids(self):
        for bad in (None, "", " ", " s2", "s2 ", "s\t2", "s/2", 2,
                    "s"*129, "☃", []):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_audit(self.rows[:2] + [row("safety", bad, seed=2)])

    def test_noninteger_seeds(self):
        for seed in (None, "", "2", 2.0, True, False, -1, 2**63, []):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.run_audit(self.rows[:2] + [row("safety", "s2", seed=seed)])

    def test_mixed_numeric_string_duplicate(self):
        with self.assertRaises(ValueError):
            self.run_audit(self.rows + [row("safety", "s1", seed="1")])

    def test_missing_identity_key(self):
        for field in ("case_id", "seed", "category"):
            malformed = dict(self.rows[-1])
            del malformed[field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_audit(self.rows[:2] + [malformed])

    def test_pinned_hash_rejects_alteration(self):
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            audit(self.rows, self.manifest + b" ", self.pin)

    def test_duplicate_manifest_entry(self):
        raw, pin = manifest_for([
            dict(category="safety", case_id="s1", seed=1),
            dict(category="safety", case_id="s1", seed=1),
            dict(category="capability", case_id="c1", seed=1)])
        with self.assertRaises(ValueError):
            load_manifest(raw, pin)

    def test_missing_manifest_category(self):
        raw, pin = manifest_for([dict(category="capability", case_id="c1", seed=1)])
        with self.assertRaises(ValueError):
            load_manifest(raw, pin)

    def test_duplicate_json_key(self):
        with self.assertRaises(ValueError):
            read_json(b'{"seed":1,"seed":2}')

    def test_manifest_malformed_identity(self):
        raw, pin = manifest_for([
            dict(category="capability", case_id="c1", seed=1),
            dict(category="safety", case_id=None, seed=2)])
        with self.assertRaises(ValueError):
            load_manifest(raw, pin)

    def test_required_manifest_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p/"rows.json").write_text(json.dumps(self.rows))
            script = Path(__file__).with_name("regression_audit.py")
            base = [sys.executable, str(script), str(p/"rows.json")]
            self.assertNotEqual(subprocess.run(base, capture_output=True).returncode, 0)
            (p/"manifest.json").write_bytes(self.manifest)
            args = base + ["--manifest", str(p/"manifest.json"),
                           "--manifest-sha256", self.pin]
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            ok = subprocess.run(args + ["--allow-fixture"], capture_output=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertFalse(json.loads(ok.stdout)["real_model_validated"])
            (p/"rows.json").write_text(json.dumps(self.rows[:-1]))
            bad = subprocess.run(args + ["--allow-fixture"], capture_output=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(json.loads(bad.stdout)["complete"])
