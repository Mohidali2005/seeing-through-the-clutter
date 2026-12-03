import numpy as np

from tangle import data
from tangle import records
from untangle import config
from untangle.paths import FOLDS_FILE


def folds(dataset=config.DATASET):
    """Give every scene its cross fit fold or val when it is a validation scene"""
    scenes = data.load_scenes(dataset)
    out = {s["scene_id"]:"val" for s in scenes if s["split"]=="validation"}
    rest = np.array([s["scene_id"] for s in scenes if s["split"]!="validation"])
    size = len(rest)//config.FOLDS
    assert len(rest)==size*config.FOLDS,"the scenes outside validation must split evenly into folds"
    order = np.random.default_rng(config.FOLD_SEED).permutation(rest)
    for i,scene in enumerate(order):
        out[int(scene)] = i//size
    return out


if __name__=="__main__":
    scenes = data.load_scenes(config.DATASET)
    fold = folds()
    records.write_csv(FOLDS_FILE,[{"scene_id":s["scene_id"],"split":s["split"],"fold":fold[s["scene_id"]]} for s in scenes])
    print(f"folds: {len(scenes)} scenes written with {config.FOLDS} folds of {sum(1 for f in fold.values() if f==0)}")
