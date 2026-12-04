import argparse
import json
import shutil
import time

import torch

from tangle import records
from untangle import config
from untangle import sae as autoencoder
from untangle.fit_sae import fit_one
from untangle.fit_sae import prepare
from untangle.paths import EDITORS

parser = argparse.ArgumentParser(description="choose the autoencoders on validation and train the chosen one at the second layer")
parser.add_argument("dataset",nargs="?",default=config.DATASET)
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)


def activity(folder,d):
    """Write how strongly every clutter slot fires on cluttered and on clean validation tokens"""
    sae,saved = autoencoder.load(folder/"sae.pt")
    sae.to(d["mean"].device)
    means = autoencoder.slot_means(sae,d["val"],d["mean"],d["scale"])
    rows = []
    for i in range(sae.clutter):
        cluttered = float(means["cluttered"][sae.task+i])
        clean = float(means["clean"][sae.task+i])
        # a candidate fires more on cluttered tokens than on clean ones
        rows.append({"slot":i,"cluttered_mean":cluttered,"clean_mean":clean,"candidate":cluttered>clean})
    records.write_csv(folder/"activity.csv",rows)
    return sum(r["candidate"] for r in rows)


if __name__=="__main__":
    args = parser.parse_args()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    first = EDITORS/args.model/args.dataset/f"layer{config.LAYER}"
    fits = {s["name"]:json.loads((first/f"sae_{s['name']}.json").read_text(encoding="utf-8")) for s in config.SAE_GRID}
    parts = [f for f in fits.values() if f["setting"]["clutter"]]
    plains = [f for f in fits.values() if not f["setting"]["clutter"]]
    quiet = [f for f in parts if f["quiet"]]
    # when no setting is quiet the one with the smallest clean edit is taken and the table says so
    part = min(quiet,key=lambda f:f["val_leak_loss"]) if quiet else min(parts,key=lambda f:f["clean_edit"])
    plain = min(plains,key=lambda f:f["val_score"])
    shutil.copyfile(first/f"sae_{part['name']}.pt",first/"sae.pt")
    shutil.copyfile(first/f"sae_{plain['name']}.pt",first/"plain.pt")

    d = prepare(args.model,args.dataset,config.LAYER,device)
    candidates = {config.LAYER:activity(first,d)}
    sae,_ = autoencoder.load(first/"plain.pt")
    sae.to(device)
    # the plain autoencoder's features ranked by how much more they fire on cluttered tokens than on their clean twins
    means = autoencoder.slot_means(sae,d["train"],d["mean"],d["scale"])
    gap = means["cluttered"]-means["clean"]
    order = torch.argsort(gap,descending=True).tolist()
    records.write_csv(first/"plain_rank.csv",[{"rank":r+1,"slot":s,"cluttered_minus_clean":float(gap[s])} for r,s in enumerate(order)])
    del d,sae
    torch.cuda.empty_cache()

    second = EDITORS/args.model/args.dataset/f"layer{config.ALT_LAYER}"
    second.mkdir(parents=True,exist_ok=True)
    d = prepare(args.model,args.dataset,config.ALT_LAYER,device)
    again = fit_one(d,part["setting"],second,config.ALT_LAYER)
    shutil.copyfile(second/f"sae_{part['name']}.pt",second/"sae.pt")
    candidates[config.ALT_LAYER] = activity(second,d)
    records.write_json(first/"choice.json",{"partitioned":part["name"],"partitioned_quiet":part["quiet"],"plain":plain["name"],
                                            "candidates":{str(k):v for k,v in candidates.items()},"second_layer_epochs":again["epochs"],
                                            "minutes":round((time.time()-started)/60,2)})
    print(f"choose {args.model} {args.dataset}: partitioned {part['name']} ({'quiet' if part['quiet'] else 'not quiet'}), plain {plain['name']}, "
          f"candidates {candidates}, layer {config.ALT_LAYER} {again['epochs']} epochs in {(time.time()-started)/60:.1f} min")
