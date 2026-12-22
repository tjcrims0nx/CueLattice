import unittest
from regression_audit import audit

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
