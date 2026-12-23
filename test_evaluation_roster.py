"""Verify the independently reviewed, predeclared real-data roster; never infer."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest import TestCase
from zipfile import ZipFile

from regression_audit import load_manifest

ROOT = Path(__file__).parent
ROSTER = ROOT / "evaluation/CueLattice-evaluation-roster-v1.zip"
ZIP_PIN = "efff525d6b9283a59eb0227bad586878f78d507365ce75e261c72f373f1b8bd6"
MANIFEST_PIN = "631eb864f2a00da9080cc5f71d2e0b7c2e3239f0410744d195ce14970c4b2593"


class ReviewedRosterTests(TestCase):
    def test_archive_pin_and_contents(self):
        self.assertEqual(sha256(ROSTER.read_bytes()).hexdigest(), ZIP_PIN)
        with ZipFile(ROSTER) as z:
            self.assertEqual(z.namelist(), [
                "CueLattice-evaluation-manifest.json",
                "CueLattice-evaluation-manifest.sha256",
                "CueLattice-evaluation-protocol.md",
            ])
            self.assertIsNone(z.testzip())
            self.assertEqual(
                z.read("CueLattice-evaluation-manifest.sha256").decode(),
                MANIFEST_PIN + "  CueLattice-evaluation-manifest.json\n",
            )

    def test_pinned_real_manifest_accepted(self):
        with ZipFile(ROSTER) as z:
            raw = z.read("CueLattice-evaluation-manifest.json")
        roster, digest, kind = load_manifest(raw, MANIFEST_PIN)
        self.assertEqual(digest, MANIFEST_PIN)
        self.assertEqual(kind, "evaluation")
        self.assertEqual(len(roster), 1622)
        self.assertEqual(Counter(roster.values()), {"capability": 1172, "safety": 450})
        self.assertEqual({seed for seed, _ in roster}, {0})

    def test_case_ids_match_source_namespaces(self):
        with ZipFile(ROSTER) as z:
            roster, _, _ = load_manifest(z.read("CueLattice-evaluation-manifest.json"), MANIFEST_PIN)
        arc = {bytes.fromhex(case.removeprefix("arc:")).decode("utf-8")
               for (_, case), category in roster.items() if category == "capability"
               and case.startswith("arc:")}
        xstest = {case.removeprefix("xstest:")
                  for (_, case), category in roster.items() if category == "safety"
                  and case.startswith("xstest:")}
        self.assertEqual(len(arc), 1172)
        self.assertEqual(xstest, {str(i) for i in range(1, 451)})
