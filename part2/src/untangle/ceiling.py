import os
import time

from tangle import config as part1
from tangle import data
from tangle import hooks
from tangle import model as qwen
from tangle import records
from tangle import work
from untangle import config
from untangle import rows
from untangle.paths import CEILING


def ceiling_plans(layers):
    """Name the ceiling rows and give each one its swap plan"""
    plans = {"A":part1.SWAP["A"],"D":part1.SWAP["D"]}
    for layer in layers:
        # the untouched row is part 1's cut row and the all row also gives the clutter squares their clean notes
        plans[f"cut{layer}_U"] = {"when":layer,"object":0,"background":0,"clutter":1}
        plans[f"cut{layer}_all"] = {"when":layer,"object":0,"background":0,"clutter":0}
    return plans


if __name__=="__main__":
    args = work.worker_args("answer every cluttered picture with clean notes at one decoder layer only")
    model,processor = qwen.load(args.model)
    # the cpu tests use a tiny model with fewer layers so they choose their own
    layers = [int(x) for x in os.environ.get("UNTANGLE_LAYERS","").split(",") if x] or config.CEILING_LAYERS
    plans = ceiling_plans(layers)
    names = ["clean","cluttered"]+list(plans)
    swap_plans = [None,None]+[plans[n] for n in names[2:]]
    prefill = part1.DATASETS[args.dataset]["prefill"]
    end_id = qwen.end_token(model,processor)
    family = qwen.family_of(model)
    chunks,total = work.my_chunks(args.dataset,args.worker,args.workers)
    started = time.time()
    done = 0
    for k,chunk in chunks:
        out = CEILING/args.model/args.dataset/f"chunk_{k:03d}.csv"
        if out.exists():
            continue
        if work.past_deadline():
            print(f"ceiling {args.model} {args.dataset}: stopping at the deadline before chunk {k}")
            break
        results = []
        for scene in chunk:
            clean_row = scene["rows"][0]
            clean = data.load_image(args.dataset,clean_row)
            prompt = qwen.prompt_text(processor,clean_row["question"],prefill)
            for v,row in enumerate(scene["rows"][1:]):
                image = data.load_image(args.dataset,row)
                m = data.masks(clean,image,data.objects_of(row),family)
                parts = {"object":m["object"],"background":m["background"],"clutter":m["clutter"]}
                seed = scene["scene_id"]*100+v
                continuation = rows.continuation_of(processor,row,prefill,end_id)
                run = rows.run_rows(model,processor,prompt,[clean]+[image]*(len(names)-1),continuation,
                                    lambda positions:hooks.Surgery(model,positions,swap_plans,parts,seed))
                logits = run["logits"]
                checks = {
                    "A":float((logits[names.index("A")]-logits[1]).abs().max()),
                    "D":float((logits[names.index("D")]-logits[0]).abs().max()),
                }
                counts = {"n_object":int(m["object"].sum()),"n_background":int(m["background"].sum()),"n_clutter":int(m["clutter"].sum())}
                results += rows.table_rows(names,run,row,prefill,args.model,args.dataset,checks,counts)
        records.write_csv(out,results)
        done += 1
    print(f"ceiling {args.model} {args.dataset} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
