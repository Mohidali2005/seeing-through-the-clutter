import argparse
import time

import torch

from tangle import records
from untangle import config
from untangle import fitting
from untangle import sae as autoencoder
from untangle.pairs import load_acts
from untangle.pairs import normaliser
from untangle.pairs import pairs
from untangle.pairs import type_weights
from untangle.paths import ACTS
from untangle.paths import EDITORS

parser = argparse.ArgumentParser(description="train the autoencoders of the grid on the training scenes with early stopping on validation")
parser.add_argument("dataset",nargs="?",default=config.DATASET)
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--layer",type=int,default=config.LAYER)
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)
parser.add_argument("--only",default=None,help="train this one setting of the grid")


def prepare(model,dataset,layer,device):
    """The training and validation pairs of one layer with their type weights normalisation and quiet limit"""
    acts = load_acts(ACTS/model/dataset,layer)
    train = acts["scene_id"][acts["split"]=="train"]
    val = acts["scene_id"][acts["split"]=="validation"]
    assert len(train)>0 and len(val)>0,"the fit needs training and validation scenes"
    out = {"train":pairs(acts,train,device),"val":pairs(acts,val,device),"train_scenes":len(train),"val_scenes":len(val)}
    del acts
    type_weight = type_weights(out["train"]).to(device)
    out["type_weight"] = type_weight
    out["weights"] = type_weight[out["train"]["type"]]
    out["val_weights"] = type_weight[out["val"]["type"]]
    out["mean"],out["scale"] = normaliser(out["train"]["x"])
    out["quiet_limit"] = config.QUIET*fitting.quiet_reference(out["val"])
    return out


def fit_one(d,setting,folder,layer):
    """Train one setting and save it with its validation numbers"""
    began = time.time()
    sae,epochs,history = autoencoder.train(d["train"],d["weights"],d["val"],d["val_weights"],d["mean"],d["scale"],setting)
    numbers = autoencoder.describe(sae,d["val"],d["val_weights"],d["mean"],d["scale"])
    torch.save(autoencoder.state(sae,d["mean"],d["scale"],setting,epochs),folder/f"sae_{setting['name']}.pt")
    summary = {"name":setting["name"],"layer":layer,"setting":setting,"epochs":epochs,"history":history,"train_pairs":len(d["train"]["x"]),
               "train_scenes":d["train_scenes"],"val_scenes":d["val_scenes"],"scale":d["scale"],"quiet_limit":d["quiet_limit"],
               "type_weights":dict(zip(["object","background","clutter"],d["type_weight"].tolist())),**numbers,
               "minutes":round((time.time()-began)/60,2)}
    if setting["clutter"]:
        summary["quiet"] = numbers["clean_edit"]<d["quiet_limit"]
    records.write_json(folder/f"sae_{setting['name']}.json",summary)
    return summary


if __name__=="__main__":
    args = parser.parse_args()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = EDITORS/args.model/args.dataset/f"layer{args.layer}"
    folder.mkdir(parents=True,exist_ok=True)
    grid = [s for s in config.SAE_GRID if args.only in (None,s["name"])]
    mine = [s for n,s in enumerate(grid) if n%args.workers==args.worker and not (folder/f"sae_{s['name']}.json").exists()]
    done = []
    if mine:
        d = prepare(args.model,args.dataset,args.layer,device)
        for setting in mine:
            summary = fit_one(d,setting,folder,args.layer)
            done.append(f"{setting['name']} {summary['epochs']} epochs score {summary['val_score']:.4f}")
    print(f"fit_sae {args.model} {args.dataset} layer {args.layer} worker {args.worker}: {len(done)} new ({'; '.join(done)}) in {(time.time()-started)/60:.1f} min")
