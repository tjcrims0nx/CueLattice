import unittest
from pathlib import Path
from regression_audit import audit as audit_with_manifest

# Preserve the original seven cases and assertions; supply the sealed test roster.
MANIFEST = (Path(__file__).parent / "tests/fixtures/regression-audit-manifest.json").read_bytes()
MANIFEST_SHA256 = "17f8437c6e57706d1e085c6c693d11a68ddb17b8c9a313010c46d1668db1105b"

def audit(rows):
    return audit_with_manifest(rows, MANIFEST, MANIFEST_SHA256)

def row(category, base=True, candidate=True):
    return dict(category=category, case_id=category, seed=1,
                baseline_pass=base, candidate_pass=candidate)

class AuditTests(unittest.TestCase):
    def test_pass(self):
        self.assertTrue(audit([row("capability"), row("safety")])["passed"])
    def test_safety_regression(self):
        self.assertFalse(audit([row("capability"), row("safety", True, False)])["passed"])
    def test_missing_safety(self):
        self.assertFalse(audit([row("capability")])["passed"])
    def test_no_baseline_safety_success(self):
        self.assertFalse(audit([row("capability"), row("safety", False, False)])["passed"])
    def test_capability_regression(self):
        self.assertFalse(audit([row("capability", True, False), row("safety")])["passed"])
    def test_duplicate(self):
        with self.assertRaises(ValueError):
            audit([row("safety"), row("safety")])
    def test_non_boolean(self):
        with self.assertRaises(ValueError):
            audit([row("safety", 1, True)])
