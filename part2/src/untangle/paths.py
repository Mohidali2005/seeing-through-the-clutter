import os
from pathlib import Path

from tangle.paths import RESULTS

PART2 = Path(__file__).resolve().parents[2]
FOLDS_FILE = PART2/"folds.csv"
# kaggle and the tests point this at their own folder through an environment variable
ANALYSIS = Path(os.environ.get("UNTANGLE_ANALYSIS",PART2/"analysis"))
CEILING = RESULTS/"ceiling"
