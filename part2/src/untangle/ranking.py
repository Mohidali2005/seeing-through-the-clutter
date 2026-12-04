import argparse
import time

import numpy as np

from tangle import records
from untangle import config
from untangle.paths import EDITORS
from untangle.paths import RANK

parser = argparse.ArgumentParser(description="join the attribution chunks into one ranking of the candidate clutter slots per layer")
parser.add_argument("dataset",nargs="?",default=config.DATASET)
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)


def ranked(folder,layer):
    """The ranked candidate clutter slots of one layer best first"""
    table = records.read_csv(folder/f"layer{layer}"/"rank.csv")
    return [int(r["slot"]) for r in sorted([r for r in table if r["rank"]!=""],key=lambda r:int(r["rank"]))]


if __name__=="__main__":
    args = parser.parse_args()
    started = time.time()
    folder = EDITORS/args.model/args.dataset
    parts = [np.load(f) for f in sorted((RANK/args.model/args.dataset/"attrib").glob("chunk_*.npz"))]
    parts = [p for p in parts if len(p["image_id"])]
    assert parts,"no attribution was found"
    counts = {}
    for layer in config.ACT_LAYERS:
        gain = np.concatenate([p[f"gain{layer}"] for p in parts]).mean(0)
        act = records.read_csv(folder/f"layer{layer}"/"activity.csv")
        # candidates fire more on cluttered tokens and the largest first order gain in log probability comes first
        candidates = sorted([int(a["slot"]) for a in act if a["candidate"]=="True"],key=lambda s:-gain[s])
        rank = {s:r+1 for r,s in enumerate(candidates)}
        table = [{"rank":rank.get(int(a["slot"]),""),"slot":int(a["slot"]),"candidate":a["candidate"],"gain":float(gain[int(a["slot"])]),
                  "cluttered_mean":a["cluttered_mean"],"clean_mean":a["clean_mean"]} for a in act]
        records.write_csv(folder/f"layer{layer}"/"rank.csv",sorted(table,key=lambda t:t["rank"] if t["rank"]!="" else len(table)+1))
        counts[layer] = len(candidates)
    print(f"ranking {args.model} {args.dataset}: {sum(len(p['image_id']) for p in parts)} pictures, candidates per layer {counts} in {(time.time()-started)/60:.1f} min")
