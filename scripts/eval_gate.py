"""CI model-eval gate: compare current eval metrics to evals/baseline.json (ADR-0007).

TODO(research-plan week 3): run `sbdrl eval` on a small pinned slice to produce metrics.json,
then fail if worse than baseline on the pinned dataset revision. Scaffold now: loads baseline.
"""

from __future__ import annotations

import json
import pathlib
import sys


def main() -> int:
    b = pathlib.Path("evals/baseline.json")
    if not b.exists():
        print("no baseline yet; skipping gate")
        return 0
    data = json.loads(b.read_text())
    print("baseline:", data.get("model"), data.get("updated"))
    # TODO: compare metrics; return 1 if regression vs baseline
    return 0


if __name__ == "__main__":
    sys.exit(main())
