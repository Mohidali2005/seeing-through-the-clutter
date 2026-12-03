from collections import Counter

from tangle import data
from tangle import records
from untangle import config
from untangle.paths import FOLDS_FILE
from untangle.split import folds


def test_folds_split_the_scenes_outside_validation():
    """Five folds of 85 scenes cover train and test while every validation scene stays out"""
    fold = folds()
    scenes = data.load_scenes(config.DATASET)
    assert len(fold)==len(scenes)==500
    counts = Counter(fold.values())
    assert counts=={"val":75,0:85,1:85,2:85,3:85,4:85}
    for s in scenes:
        assert (fold[s["scene_id"]]=="val")==(s["split"]=="validation")


def test_folds_file_matches_the_code():
    """The committed folds file is exactly what the code gives"""
    fold = folds()
    rows = records.read_csv(FOLDS_FILE)
    assert len(rows)==500
    for row in rows:
        assert row["fold"]==str(fold[int(row["scene_id"])])
