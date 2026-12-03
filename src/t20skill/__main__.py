"""python -m t20skill <step>"""

import sys
import warnings
from importlib import import_module

CORE = ["ingest", "descriptives", "repeatability", "forecast", "shrinkage", "tune", "figures"]
FEATURES = [
    "readme",
    "runvalue",
    "stabilisation",
    "marcel",
    "repeat_fair",
    "wicketfc",
    "persistence",
    "intent",
    "dismissal",
    "toss",
    "calibration",
    "dependence",
]
STEPS = CORE + FEATURES

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        sys.exit(f"usage: python -m t20skill {{{','.join(STEPS)}}}")
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    import_module(f"t20skill.{sys.argv[1]}").main()
