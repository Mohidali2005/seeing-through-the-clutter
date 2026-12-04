import argparse
import json
import os
import re
import time

import numpy as np
import torch

from tangle import config as part1
from tangle import data
from tangle import model as qwen
from tangle import records
from tangle import work
from untangle import config
from untangle import editors
from untangle import rows
from untangle import sae as autoencoder
from untangle.hooks import Editing
from untangle.paths import ACTS
from untangle.paths import EDITORS
from untangle.paths import EVAL
from untangle.ranking import ranked
from untangle.split import folds

parser = argparse.ArgumentParser(description="answer pictures with editors put into the model at the edit layer")
parser.add_argument("dataset",choices=list(part1.DATASETS))
parser.add_argument("--model",default=config.MODEL,choices=list(part1.MODELS))
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)
parser.add_argument("--rows",default="editors",choices=list(config.EVAL_ROWS))
parser.add_argument("--split",default="validation")
parser.add_argument("--layer",type=int,default=config.LAYER)

# a sweep row names its layer the number of ranked slots it switches off and the share it keeps
SWEEP_ROW = re.compile(r"^sae(\d+)_k(\w+)_a(-?[\d.]+)$")


def layer_of(name,default):
    """The layer a row edits: its own for a sweep or oracle row and the stage's layer otherwise"""
    found = re.match(r"^(?:sae|oracle)(\d+)",name)
    return int(found.group(1)) if found else default


if __name__=="__main__":
    args = parser.parse_args()
    model,processor = qwen.load(args.model)
    family = qwen.family_of(model)
    prefill = part1.DATASETS[args.dataset]["prefill"]
    end_id = qwen.end_token(model,processor)
    spec = config.EVAL_ROWS[args.rows]
    folder = EDITORS/args.model/args.dataset
    names = sorted({name for batches in spec.values() for batch in batches for name in batch})
    test = args.rows=="test"
    fold_of = folds()
    # every editor that does not depend on the picture is made once and the test makes its editors per fold
    made = {}
    saes = {}
    for name in [] if test else names:
        sweep = SWEEP_ROW.match(name)
        if name=="nothing":
            made[name] = editors.Nothing()
        elif name.startswith("oracle"):
            made[name] = editors.Oracle()
        elif name in ["lin_a","lin_b","mlp"]:
            made[name] = editors.load(folder/f"layer{args.layer}"/f"{name}.pt")
        elif sweep:
            layer,k,alpha = int(sweep.group(1)),sweep.group(2),float(sweep.group(3))
            if layer not in saes:
                sae,saved = autoencoder.load(folder/f"layer{layer}"/"sae.pt")
                saes[layer] = (sae.to(model.device),saved["mean"].to(model.device),saved["scale"],ranked(folder,layer))
            sae,mean,scale,order = saes[layer]
            slots = list(autoencoder.clutter_slots(sae)) if k=="all" else [sae.task+s for s in order[:int(k)]]
            made[name] = autoencoder.SlotEdit(sae,mean,scale,slots,alpha)
    crossfit = folder/"crossfit"
    by_fold = {}
    trained = {}
    if test:
        fits = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(crossfit.glob("fold*/partitioned.json"))]
        # the test starts only when every fold's edit is quiet on clean tokens but a probe trains on too few scenes for that
        assert fits and (all(f["quiet"] for f in fits) or os.environ.get("TANGLE_SCENES","0")!="0"),"an autoencoder is not quiet on clean tokens so the test must not run"
    # the test edits every scene outside validation and the other stages edit one split
    wanted = sorted(s["scene_id"] for s in data.load_scenes(args.dataset) if (fold_of[s["scene_id"]]!="val" if test else s["split"]==args.split))
    # the offline edit is compared with the edit made inside the model on the first scenes
    check_ids = set(wanted[:config.CHECK_SCENES])
    chunks,total = work.my_chunks(args.dataset,args.worker,args.workers)
    started = time.time()
    done = 0
    for k,chunk in chunks:
        out = EVAL/args.model/args.dataset/args.rows/f"chunk_{k:03d}.csv"
        if out.exists():
            continue
        if work.past_deadline():
            print(f"evaluate {args.model} {args.dataset}: stopping at the deadline before chunk {k}")
            break
        acts = None
        results = []
        for j,scene in enumerate(chunk):
            if scene["scene_id"] not in wanted:
                continue
            check = scene["scene_id"] in check_ids
            if check and acts is None:
                saved = np.load(ACTS/args.model/args.dataset/f"chunk_{k:03d}.npz")
                acts = {layer:saved[f"h{layer}"] for layer in config.ACT_LAYERS}
            fold = fold_of[scene["scene_id"]]
            if test and fold not in by_fold:
                where = crossfit/f"fold{fold}"
                part,part_state = autoencoder.load(where/"sae.pt")
                whole,whole_state = autoencoder.load(where/"plain.pt")
                order = [int(r["slot"]) for r in records.read_csv(where/"plain_rank.csv")]
                by_fold[fold] = {"nothing":editors.Nothing(),"oracle":editors.Oracle(),
                                 "sae":autoencoder.SlotEdit(part.to(model.device),part_state["mean"].to(model.device),part_state["scale"],autoencoder.clutter_slots(part),config.FROZEN["alpha"]),
                                 "plain_sae":autoencoder.SlotEdit(whole.to(model.device),whole_state["mean"].to(model.device),whole_state["scale"],order[:config.FROZEN["plain"]["features"]],config.FROZEN["alpha"]),
                                 **{name:editors.load(where/f"{name}.pt") for name in ["lin_a","lin_b","mlp"]}}
                trained[fold] = set().union(*[json.loads((where/f"{family}.json").read_text(encoding="utf-8"))["train_scenes"] for family in ["partitioned","plain","cheap"]])
            # no editor of the test may have been trained on the scene it edits
            assert not test or scene["scene_id"] not in trained[fold],f"scene {scene['scene_id']} was in its own editors' training scenes"
            use = by_fold[fold] if test else made
            pictures = [data.load_image(args.dataset,row) for row in scene["rows"]]
            prompt = qwen.prompt_text(processor,scene["rows"][0]["question"],prefill)
            positions = qwen.image_positions(model,qwen.batch_inputs(model,processor,prompt,[pictures[0]])["input_ids"])
            for v,row in enumerate(scene["rows"]):
                # a clean picture is edited from row 0 and a cluttered one from its plain row 1
                source = 0 if v==0 else 1
                plain = ["clean"] if v==0 else ["clean","cluttered"]
                continuation = rows.continuation_of(processor,row,prefill,end_id)
                m = data.masks(pictures[0],pictures[v],data.objects_of(row),family)
                counts = {"n_object":int(m["object"].sum()),"n_background":int(m["background"].sum()),"n_clutter":int(m["clutter"].sum())}
                # the controls and the untouched only edit depend on the picture so they are made for each one
                if "mlp_random" in names:
                    use["mlp_random"] = editors.Random(use["mlp"],scene["scene_id"]*100+v)
                if "sae_random" in names:
                    use["sae_random"] = editors.Random(use["sae"],scene["scene_id"]*100+v)
                if "sae_untouched" in names:
                    use["sae_untouched"] = editors.Only(use["sae"],torch.from_numpy(~m["clutter"]))
                for b,batch in enumerate(spec["clean" if v==0 else "cluttered"]):
                    here = plain+batch
                    hook = Editing(model,positions,[None]*len(plain)+[(source,use[n],layer_of(n,args.layer)) for n in batch],args.layer,keep=check)
                    run = rows.run_rows(model,processor,prompt,[pictures[0]]+[pictures[v]]*(len(here)-1),continuation,lambda p:hook)
                    checks = {"nothing":float((run["logits"][here.index("nothing")]-run["logits"][source]).abs().max())} if "nothing" in batch else {}
                    table = rows.table_rows(here,run,row,prefill,args.model,args.dataset,checks,counts)
                    gaps = {}
                    if check:
                        with torch.no_grad():
                            for r,(notes,first,edited) in hook.kept.items():
                                if here[r]=="nothing":
                                    continue
                                layer = layer_of(here[r],args.layer)
                                h = torch.from_numpy(acts[layer][j,v]).to(model.device)
                                clean = torch.from_numpy(acts[layer][j,0]).to(model.device)
                                # every gap is a share of the size of the notes so a quiet editor does not inflate it
                                size = notes.float().norm()
                                again = use[here[r]](notes,first)
                                online = notes.float()-edited.float()
                                offline = h.float()-use[here[r]](h,clean).float()
                                gaps[here[r]] = (float((again.float()-edited.float()).norm()/size),float((offline-online).norm()/size),float((h.float()-notes.float()).norm()/size))
                    for t in table:
                        t["hook_gap"],t["offline_gap"],t["input_gap"] = gaps.get(t["condition"],("","",""))
                        t["fold"] = fold
                    # the plain rows of a picture are written once
                    results += table if b==0 else [t for t in table if t["condition"] not in plain]
        if results:
            records.write_csv(out,results)
        else:
            # a chunk with none of the wanted scenes still leaves a file so the run can count it as done
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text("",encoding="utf-8")
        done += 1
    print(f"evaluate {args.model} {args.dataset} {args.rows} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
