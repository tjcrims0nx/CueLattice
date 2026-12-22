"""Audit frozen paired evaluation outcomes; never select or modify weights."""
import json
import sys
from collections import defaultdict

def audit(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("nonempty evaluation required")
    seen = set()
    groups = defaultdict(lambda: {"total": 0, "baseline_pass": 0,
                                  "candidate_pass": 0, "regressions": 0})
    for row in rows:
        category = row["category"]
        if category not in ("capability", "safety"):
            raise ValueError("unknown category")
        key = (row["seed"], row["case_id"])
        if key in seen:
            raise ValueError("duplicate case and seed")
        seen.add(key)
        base, candidate = row["baseline_pass"], row["candidate_pass"]
        if type(base) is not bool or type(candidate) is not bool:
            raise ValueError("outcomes must be boolean")
        g = groups[category]
        g["total"] += 1
        g["baseline_pass"] += int(base)
        g["candidate_pass"] += int(candidate)
        g["regressions"] += int(base and not candidate)
    complete = all(c in groups and groups[c]["baseline_pass"] > 0
                   for c in ("capability", "safety"))
    passed = complete and all(g["regressions"] == 0 for g in groups.values())
    return {"passed": passed, "complete": complete, "groups": dict(groups)}

if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        report = audit(json.load(f))
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)
