import argparse
import time

import torch

from tangle import records
from untangle import config
from untangle import fitting
from untangle.pairs import load_acts
from untangle.pairs import leak_table
from untangle.pairs import normaliser
from untangle.pairs import pairs
from untangle.pairs import type_weights
from untangle.paths import ACTS
from untangle.paths import EDITORS

parser = argparse.ArgumentParser(description="fit the cheap editors on the training scenes and choose their settings on validation")
parser.add_argument("dataset",nargs="?",default=config.DATASET)
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--layer",type=int,default=config.LAYER)
# the gpu workers of every stage take these two but the fit runs as one process
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)
args = parser.parse_args()

started = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
acts = load_acts(ACTS/args.model/args.dataset,args.layer)
train = acts["scene_id"][acts["split"]=="train"]
val = acts["scene_id"][acts["split"]=="validation"]
assert len(train)>0 and len(val)>0,"the fit needs training and validation scenes"
train_pairs = pairs(acts,train,device)
val_pairs = pairs(acts,val,device)
del acts

out = EDITORS/args.model/args.dataset/f"layer{args.layer}"
table = [dict(row,scenes="train") for row in leak_table(train_pairs)]+[dict(row,scenes="validation") for row in leak_table(val_pairs)]
records.write_csv(out/"leak.csv",table)
type_weight = type_weights(train_pairs).to(device)
weights = type_weight[train_pairs["type"]]
val_weights = type_weight[val_pairs["type"]]
mean,scale = normaliser(train_pairs["x"])
quiet = config.QUIET*fitting.quiet_reference(val_pairs)

candidates = [("lin_a",setting,editor) for setting,editor in fitting.fit_ablate(train_pairs,weights)]
candidates += [("lin_b",setting,editor) for setting,editor in fitting.fit_ridge(train_pairs,weights,mean,scale)]
mlp,epochs,history = fitting.fit_mlp(train_pairs,weights,val_pairs,val_weights,mean,scale)
candidates.append(("mlp",f"epochs={epochs}",mlp))

rows = []
for family,setting,editor in candidates:
    loss,clean_edit = fitting.leak_loss(editor,val_pairs,val_weights,scale)
    rows.append({"family":family,"setting":setting,"val_leak_loss":loss,"clean_edit":clean_edit,"quiet_limit":quiet,"quiet":clean_edit<quiet,"chosen":False,"editor":editor})
chosen = {}
for family in ["lin_a","lin_b","mlp"]:
    options = [r for r in rows if r["family"]==family]
    quiet_options = [r for r in options if r["quiet"]]
    # when no setting is quiet the one with the smallest clean edit is taken and the table says so
    best = min(quiet_options,key=lambda r:r["val_leak_loss"]) if quiet_options else min(options,key=lambda r:r["clean_edit"])
    best["chosen"] = True
    chosen[family] = {"setting":best["setting"],"val_leak_loss":best["val_leak_loss"],"clean_edit":best["clean_edit"],"quiet":best["quiet"]}
    torch.save(best["editor"].state(),out/f"{family}.pt")
records.write_csv(out/"fit.csv",[{k:v for k,v in r.items() if k!="editor"} for r in rows])
records.write_json(out/"summary.json",{
    "layer":args.layer,"train_scenes":len(train),"val_scenes":len(val),"train_pairs":len(train_pairs["x"]),
    "type_weights":dict(zip(["object","background","clutter"],type_weight.tolist())),"scale":scale,"quiet_limit":quiet,
    "mlp_epochs":epochs,"mlp_val_history":history,"chosen":chosen,"minutes":round((time.time()-started)/60,2),
})
print(f"fit {args.model} {args.dataset} layer {args.layer}: "+", ".join(f"{f} {c['setting']} loss {c['val_leak_loss']:.4f}" for f,c in chosen.items())+f" in {(time.time()-started)/60:.1f} min")
