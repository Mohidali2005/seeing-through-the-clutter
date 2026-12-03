import time

import numpy as np
import torch

from tangle import config as part1
from tangle import data
from tangle import hooks
from tangle import model as qwen
from tangle import records
from tangle import work
from tangle.notes import means
from untangle import config
from untangle.paths import ACTS
from untangle.paths import ACTS_CHECK


def square_types(m):
    """Code every square as object 0 background 1 or clutter 2"""
    types = np.ones(part1.TOKENS,np.int8)
    types[m["object"]] = 0
    types[m["clutter"]] = 2
    return types


if __name__=="__main__":
    args = work.worker_args("record the image tokens entering the edit layers for every picture of every scene")
    model,processor = qwen.load(args.model)
    family = qwen.family_of(model)
    prefill = part1.DATASETS[args.dataset]["prefill"]
    check_ids = {s["scene_id"] for s in data.load_scenes(args.dataset)[:config.CHECK_SCENES]}
    chunks,total = work.my_chunks(args.dataset,args.worker,args.workers)
    started = time.time()
    done = 0
    for k,chunk in chunks:
        out = ACTS/args.model/args.dataset/f"chunk_{k:03d}.npz"
        check_out = ACTS_CHECK/args.model/args.dataset/f"chunk_{k:03d}.npz"
        if out.exists() and check_out.exists():
            continue
        if work.past_deadline():
            print(f"acts {args.model} {args.dataset}: stopping at the deadline before chunk {k}")
            break
        kept = {layer:[] for layer in config.ACT_LAYERS}
        result = {"types":[],"scene_id":[],"split":[],"versions":[]}
        check = {"scene_id":[],"dup_diff":[],"nonfinite":[],"check_image_id":[],"bg_clean":[],"bg_clut":[]}
        for scene in chunk:
            rows = scene["rows"]
            pictures = [data.load_image(args.dataset,row) for row in rows]
            prompt = qwen.prompt_text(processor,rows[0]["question"],prefill)
            # the clean picture goes in twice so the two copies show whether the gpu gives the same notes every time
            recs = []
            # one picture per pass because the place of a picture inside a batch changes the rounding
            for picture in [pictures[0],pictures[0]]+pictures[1:]:
                inputs = qwen.batch_inputs(model,processor,prompt,[picture])
                qwen.check_picture(model,inputs)
                positions = qwen.image_positions(model,inputs["input_ids"])
                with hooks.Recorder(model,positions,1) as rec,torch.no_grad():
                    model.model(**inputs)
                # the vision notes are not needed here so they are dropped right away
                rec.vision = []
                recs.append(rec)
            llm = [torch.cat([rec.llm[i] for rec in recs]) for i in range(len(recs[0].llm))]
            assert len(llm)==model.config.text_config.num_hidden_layers+1,"missed a residual point"
            # row 1 is the second copy of the clean picture so rows 0 and 2 to 5 are the five versions
            order = [0]+list(range(2,len(recs)))
            for layer in config.ACT_LAYERS:
                kept[layer].append(llm[layer][order].cpu().numpy())
            masks = [data.masks(pictures[0],pictures[0],data.objects_of(rows[0]),family)]
            masks += [data.masks(pictures[0],pictures[i],data.objects_of(rows[i]),family) for i in range(1,len(rows))]
            result["types"].append(np.stack([square_types(m) for m in masks]))
            result["scene_id"].append(scene["scene_id"])
            result["split"].append(scene["split"])
            result["versions"].append([row["version"] for row in rows])
            check["scene_id"].append(scene["scene_id"])
            check["dup_diff"].append(max(float((p[1].float()-p[0].float()).abs().max()) for p in llm))
            check["nonfinite"].append(sum(int((~torch.isfinite(llm[layer])).sum()) for layer in config.ACT_LAYERS))
            if scene["scene_id"] in check_ids:
                for i in range(1,len(rows)):
                    # the same means part 1 saved in its notes so the two can be compared exactly
                    bg = np.flatnonzero(masks[i]["background"])
                    check["check_image_id"].append(rows[i]["image_id"])
                    check["bg_clean"].append(means(llm,0,bg,[config.CHECK_LAYER])[0])
                    check["bg_clut"].append(means(llm,i+1,bg,[config.CHECK_LAYER])[0])
        arrays = {f"h{layer}":np.stack(values) for layer,values in kept.items()}
        arrays.update({name:np.array(values) for name,values in result.items()})
        records.write_npz(out,arrays)
        width = model.config.text_config.hidden_size
        check_arrays = {name:np.array(values) for name,values in check.items()}
        if not check["check_image_id"]:
            check_arrays.update({"check_image_id":np.zeros(0,"<U1"),"bg_clean":np.zeros((0,width),np.float16),"bg_clut":np.zeros((0,width),np.float16)})
        records.write_npz(check_out,check_arrays)
        done += 1
    print(f"acts {args.model} {args.dataset} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
