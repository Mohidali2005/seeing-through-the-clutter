import argparse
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
from untangle.hooks import Editing
from untangle.paths import ACTS
from untangle.paths import EDITORS
from untangle.paths import EVAL

parser = argparse.ArgumentParser(description="answer pictures with editors put into the model at the edit layer")
parser.add_argument("dataset",choices=list(part1.DATASETS))
parser.add_argument("--model",default=config.MODEL,choices=list(part1.MODELS))
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)
parser.add_argument("--rows",default="editors",choices=list(config.EVAL_ROWS))
parser.add_argument("--split",default="validation")
parser.add_argument("--layer",type=int,default=config.LAYER)

if __name__=="__main__":
    args = parser.parse_args()
    model,processor = qwen.load(args.model)
    family = qwen.family_of(model)
    prefill = part1.DATASETS[args.dataset]["prefill"]
    end_id = qwen.end_token(model,processor)
    spec = config.EVAL_ROWS[args.rows]
    folder = EDITORS/args.model/args.dataset/f"layer{args.layer}"
    fitted = {name:editors.load(folder/f"{name}.pt") for name in ["lin_a","lin_b","mlp"]}
    wanted = sorted(s["scene_id"] for s in data.load_scenes(args.dataset) if s["split"]==args.split)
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
                acts = np.load(ACTS/args.model/args.dataset/f"chunk_{k:03d}.npz")[f"h{args.layer}"]
            pictures = [data.load_image(args.dataset,row) for row in scene["rows"]]
            prompt = qwen.prompt_text(processor,scene["rows"][0]["question"],prefill)
            positions = qwen.image_positions(model,qwen.batch_inputs(model,processor,prompt,[pictures[0]])["input_ids"])
            for v,row in enumerate(scene["rows"]):
                # a clean picture is edited from row 0 and a cluttered one from its plain row 1
                source = 0 if v==0 else 1
                plain = ["clean"] if v==0 else ["clean","cluttered"]
                names = plain+spec["clean" if v==0 else "cluttered"]
                seed = scene["scene_id"]*100+v
                made = {"nothing":editors.Nothing(),"oracle":editors.Oracle(),**fitted,"mlp_random":editors.Random(fitted["mlp"],seed)}
                hook = Editing(model,positions,[None]*len(plain)+[(source,made[n]) for n in names[len(plain):]],args.layer,keep=check)
                continuation = rows.continuation_of(processor,row,prefill,end_id)
                run = rows.run_rows(model,processor,prompt,[pictures[0]]+[pictures[v]]*(len(names)-1),continuation,lambda p:hook)
                checks = {"nothing":float((run["logits"][names.index("nothing")]-run["logits"][source]).abs().max())}
                m = data.masks(pictures[0],pictures[v],data.objects_of(row),family)
                counts = {"n_object":int(m["object"].sum()),"n_background":int(m["background"].sum()),"n_clutter":int(m["clutter"].sum())}
                table = rows.table_rows(names,run,row,prefill,args.model,args.dataset,checks,counts)
                gaps = {}
                if check:
                    h = torch.from_numpy(acts[j,v]).to(model.device)
                    clean = torch.from_numpy(acts[j,0]).to(model.device)
                    with torch.no_grad():
                        for r,(notes,first,edited) in hook.kept.items():
                            if names[r]=="nothing":
                                continue
                            # every gap is a share of the size of the notes so a quiet editor does not inflate it
                            size = notes.float().norm()
                            again = made[names[r]](notes,first)
                            online = notes.float()-edited.float()
                            offline = h.float()-made[names[r]](h,clean).float()
                            gaps[names[r]] = (float((again.float()-edited.float()).norm()/size),float((offline-online).norm()/size),float((h.float()-notes.float()).norm()/size))
                for t in table:
                    t["hook_gap"],t["offline_gap"],t["input_gap"] = gaps.get(t["condition"],("","",""))
                results += table
        if results:
            records.write_csv(out,results)
        else:
            # a chunk with none of the wanted scenes still leaves a file so the run can count it as done
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text("",encoding="utf-8")
        done += 1
    print(f"evaluate {args.model} {args.dataset} {args.rows} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
