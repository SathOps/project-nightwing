"""Fail if detection or alerting quality drops below what the README claims (used by CI).

    python scripts/check_quality.py            # 5 noise seeds, a few seconds
"""

from __future__ import annotations

import sys

from nightwing.config import DEFAULT_SCENARIO
from nightwing.evaluation import run_evaluation

FLOORS = {"detection_f1": 0.94, "zone_accuracy": 0.99, "entity_purity": 1.0, "alert_recall": 1.0, "alert_precision": 0.95}

aggregate = run_evaluation(DEFAULT_SCENARIO, seeds=5)["aggregate"]
failed = False
for metric, floor in FLOORS.items():
    mean = aggregate[metric][0]
    ok = mean >= floor
    failed |= not ok
    print(f"{'ok  ' if ok else 'FAIL'} {metric:<16} {mean:.3f} (floor {floor})")
sys.exit(failed)
