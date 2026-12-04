import time

import numpy as np
import torch

from tangle import records
from tangle import work
from untangle import config
from untangle import editors
from untangle import sae as autoencoder
from untangle.pairs import TYPE_NAMES
from untangle.paths import ACTS
from untangle.paths import EDITORS
from untangle.paths import MECHANISM
from untangle.split import folds


def one_minus_cos(x,c):
    """One minus the cosine of every token with its clean twin"""
    return 1-torch.nn.functional.cosine_similarity(x.float(),c.float(),dim=-1)


def by_type(values,types):
    """The mean over the tokens of each square type and nan for a type the picture does not have"""
    return [float(values[types==t].mean()) if (types==t).any() else float("nan") for t in range(len(TYPE_NAMES))]


if __name__=="__main__":
    args = work.worker_args("read the leak left by every editor of the test from the saved activations of its scenes")
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_of = folds()
    crossfit = EDITORS/args.model/args.dataset/"crossfit"
    by_fold = {}
    chunks,total = work.my_chunks(args.dataset,args.worker,args.workers)
    done = 0
    for k,chunk in chunks:
        out = MECHANISM/args.model/args.dataset/f"chunk_{k:03d}.npz"
        if out.exists():
            continue
        saved = np.load(ACTS/args.model/args.dataset/f"chunk_{k:03d}.npz")
        h_all = saved[f"h{config.FROZEN['layer']}"]
        types_all = saved["types"]
        result = {"image_id":[],"scene_id":[],"version":[],"fold":[],"count":[],"base":[],"change_base":[]}
        result.update({f"left_{name}":[] for name in config.MECHANISM})
        result.update({f"change_{name}":[] for name in config.MECHANISM})
        clean = {"clean_image_id":[],"clean_fold":[],"clean_active":[],"clean_l1":[],"clean_edit":[]}
        for j,scene in enumerate(chunk):
            fold = fold_of[scene["scene_id"]]
            if fold=="val":
                continue
            if fold not in by_fold:
                where = crossfit/f"fold{fold}"
                part,part_state = autoencoder.load(where/"sae.pt")
                whole,whole_state = autoencoder.load(where/"plain.pt")
                order = [int(r["slot"]) for r in records.read_csv(where/"plain_rank.csv")]
                by_fold[fold] = {"sae":autoencoder.SlotEdit(part.to(device),part_state["mean"].to(device),part_state["scale"],autoencoder.clutter_slots(part),config.FROZEN["alpha"]),
                                 "plain_sae":autoencoder.SlotEdit(whole.to(device),whole_state["mean"].to(device),whole_state["scale"],order[:config.FROZEN["plain"]["features"]],config.FROZEN["alpha"]),
                                 **{name:editors.load(where/f"{name}.pt") for name in ["lin_a","lin_b","mlp"]}}
            use = by_fold[fold]
            c = torch.from_numpy(h_all[j,0]).to(device)
            with torch.no_grad():
                # how much the clutter block fires on the clean picture and how far the edit moves it
                edit = use["sae"]
                _,code,_ = edit.sae.codes((c.float()-edit.mean)*edit.scale)
                clean["clean_image_id"].append(scene["rows"][0]["image_id"])
                clean["clean_fold"].append(fold)
                clean["clean_active"].append(float((code>0).any(1).float().mean()))
                clean["clean_l1"].append(float(code.sum(1).mean()))
                clean["clean_edit"].append(float(edit.delta(c.float()).norm(dim=-1).mean()))
                for v in range(1,h_all.shape[1]):
                    h = torch.from_numpy(h_all[j,v]).to(device)
                    types = torch.from_numpy(types_all[j,v].astype(np.int64)).to(device)
                    untouched = types!=TYPE_NAMES.index("clutter")
                    use["sae_random"] = editors.Random(use["sae"],scene["scene_id"]*100+v)
                    row = scene["rows"][v]
                    result["image_id"].append(row["image_id"])
                    result["scene_id"].append(scene["scene_id"])
                    result["version"].append(row["version"])
                    result["fold"].append(fold)
                    result["count"].append([int((types==t).sum()) for t in range(len(TYPE_NAMES))])
                    result["base"].append(by_type(one_minus_cos(h,c),types))
                    result["change_base"].append((h.float()-c.float())[untouched].mean(0).cpu().numpy())
                    for name in config.MECHANISM:
                        # the edit the model would get as the hook makes it from the same notes
                        edited = use[name](h,c)
                        result[f"left_{name}"].append(by_type(one_minus_cos(edited,c),types))
                        result[f"change_{name}"].append((edited.float()-c.float())[untouched].mean(0).cpu().numpy())
        width = h_all.shape[-1]
        arrays = {}
        # every array keeps its type and shape even when a chunk holds only validation scenes
        for name,values in {**result,**clean}.items():
            if name.startswith("change"):
                arrays[name] = np.array(values,np.float32).reshape(-1,width)
            elif name in ["count","base"] or name.startswith("left"):
                arrays[name] = np.array(values,np.float32).reshape(-1,len(TYPE_NAMES))
            elif name in ["image_id","version","clean_image_id"]:
                arrays[name] = np.array(values,dtype=str)
            elif name in ["scene_id","fold","clean_fold"]:
                arrays[name] = np.array(values,np.int64)
            else:
                arrays[name] = np.array(values,np.float32)
        records.write_npz(out,arrays)
        done += 1
    print(f"mechanism {args.model} {args.dataset} worker {args.worker}: {done} new chunks of {total} in {(time.time()-started)/60:.1f} min")
