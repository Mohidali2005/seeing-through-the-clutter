import os
from pathlib import Path

from tangle.paths import RESULTS

PART2 = Path(__file__).resolve().parents[2]
FOLDS_FILE = PART2/"folds.csv"
# kaggle and the tests point these at their own folders through environment variables
ANALYSIS = Path(os.environ.get("UNTANGLE_ANALYSIS",PART2/"analysis"))
# the activations are large so kaggle keeps them outside the results that get downloaded
ACTS = Path(os.environ.get("UNTANGLE_ACTS",RESULTS/"acts"))
CEILING = RESULTS/"ceiling"
ACTS_CHECK = RESULTS/"acts_check"
EDITORS = RESULTS/"editors"
EVAL = RESULTS/"eval"
RANK = RESULTS/"rank"
MECHANISM = RESULTS/"mechanism"
