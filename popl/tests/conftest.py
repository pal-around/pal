import sys
from pathlib import Path

POPL = Path(__file__).resolve().parent.parent
for p in (POPL, POPL / "bayesian_networks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
