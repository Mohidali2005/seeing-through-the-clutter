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
from untangle.split import folds

parser = argparse.ArgumentParser(description="train every editor of the test again on each fold with the frozen settings")
parser.add_argument("dataset",nargs="?",default=config.DATASET)
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--worker",type=int,default=0)
parser.add_argument("--workers",type=int,default=1)


def prepare(acts,fold,device):
    """The pairs of one fold's training scenes and of the validation scenes with the fold's weights and normalisation"""
    fold_of = folds()
    ids = [int(s) for s in acts["scene_id"]]
    assert all((fold_of[s]=="val")==(split=="validation") for s,split in zip(ids,acts["split"])),"the folds must keep validation apart"
    train = [s for s in ids if fold_of[s] not in ("val",fold)]
    tested = [s for s in ids if fold_of[s]==fold]
    val = [s for s in ids if fold_of[s]=="val"]
    # no editor may see a scene it edits in the test or a validation scene
    assert not set(train)&set(tested) and not set(train)&set(val),"a fold trains only on the other folds"
    assert train and tested and val,f"fold {fold} needs training test and validation scenes"
    out = {"train":pairs(acts,train,device),"val":pairs(acts,val,device),"train_ids":train,"test_ids":tested,"val_ids":val}
    type_weight = type_weights(out["train"]).to(device)
    out["type_weight"] = type_weight
    out["weights"] = type_weight[out["train"]["type"]]
    out["val_weights"] = type_weight[out["val"]["type"]]
    out["mean"],out["scale"] = normaliser(out["train"]["x"])
    # the limit comes from the validation tokens so it is the same for every fold
    out["quiet_limit"] = config.QUIET*fitting.quiet_reference(out["val"])
    return out


if __name__=="__main__":
    args = parser.parse_args()
    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = config.FROZEN
    root = EDITORS/args.model/args.dataset/"crossfit"
    mine = [job for n,job in enumerate(config.CROSSFIT_JOBS) if n%args.workers==args.worker and not (root/f"fold{job[0]}"/f"{job[1]}.json").exists()]
    acts = load_acts(ACTS/args.model/args.dataset,frozen["layer"]) if mine else None
    done = []
    for fold in sorted({f for f,_ in mine}):
        d = prepare(acts,fold,device)
        folder = root/f"fold{fold}"
        folder.mkdir(parents=True,exist_ok=True)
        for family in [family for f,family in mine if f==fold]:
            began = time.time()
            # the frozen epochs are used without early stopping and the cpu tests cut them through the most epochs
            if family=="partitioned":
                setting = frozen["partitioned"]
                epochs = min(setting["epochs"],config.MAX_EPOCHS)
                sae,_,_ = autoencoder.train(d["train"],d["weights"],None,None,d["mean"],d["scale"],setting,epochs=epochs)
                torch.save(autoencoder.state(sae,d["mean"],d["scale"],setting,epochs),folder/"sae.pt")
                numbers = autoencoder.describe(sae,d["val"],d["val_weights"],d["mean"],d["scale"])
                edit = autoencoder.SlotEdit(sae,d["mean"],d["scale"],autoencoder.clutter_slots(sae),frozen["alpha"])
                numbers["epochs"] = epochs
                numbers["clean_edit_alpha"] = fitting.leak_loss(edit,d["val"],d["val_weights"],d["scale"])[1]
                # the test only starts when the edit it uses is quiet on clean tokens
                numbers["quiet"] = numbers["clean_edit_alpha"]<d["quiet_limit"]
            elif family=="plain":
                setting = frozen["plain"]
                epochs = min(setting["epochs"],config.MAX_EPOCHS)
                sae,_,_ = autoencoder.train(d["train"],d["weights"],None,None,d["mean"],d["scale"],setting,epochs=epochs)
                torch.save(autoencoder.state(sae,d["mean"],d["scale"],setting,epochs),folder/"plain.pt")
                # the features ranked by how much more they fire on cluttered tokens than on their clean twins in the training scenes
                means = autoencoder.slot_means(sae,d["train"],d["mean"],d["scale"])
                gap = means["cluttered"]-means["clean"]
                order = torch.argsort(gap,descending=True).tolist()
                records.write_csv(folder/"plain_rank.csv",[{"rank":r+1,"slot":s,"cluttered_minus_clean":float(gap[s])} for r,s in enumerate(order)])
                numbers = autoencoder.describe(sae,d["val"],d["val_weights"],d["mean"],d["scale"])
                numbers["epochs"] = epochs
                edit = autoencoder.SlotEdit(sae,d["mean"],d["scale"],order[:setting["features"]],frozen["alpha"])
                numbers["val_leak_loss"],numbers["clean_edit_alpha"] = fitting.leak_loss(edit,d["val"],d["val_weights"],d["scale"])
            else:
                lin_a = dict(fitting.fit_ablate(d["train"],d["weights"]))[f"k={frozen['lin_a']['k']}"]
                lin_b = dict(fitting.fit_ridge(d["train"],d["weights"],d["mean"],d["scale"]))[f"rank={frozen['lin_b']['rank']} strength={frozen['lin_b']['strength']:g}"]
                epochs = min(frozen["mlp"]["epochs"],config.MAX_EPOCHS)
                mlp,_,_ = fitting.fit_mlp(d["train"],d["weights"],None,None,d["mean"],d["scale"],epochs=epochs)
                numbers = {"mlp_epochs":epochs}
                for name,editor in [("lin_a",lin_a),("lin_b",lin_b),("mlp",mlp)]:
                    torch.save(editor.state(),folder/f"{name}.pt")
                    numbers[f"{name}_val_leak_loss"],numbers[f"{name}_clean_edit"] = fitting.leak_loss(editor,d["val"],d["val_weights"],d["scale"])
            records.write_json(folder/f"{family}.json",{
                "fold":fold,"family":family,"train_scenes":d["train_ids"],"test_scenes":d["test_ids"],"val_scenes":d["val_ids"],
                "train_pairs":len(d["train"]["x"]),"scale":d["scale"],"quiet_limit":d["quiet_limit"],
                "type_weights":dict(zip(["object","background","clutter"],d["type_weight"].tolist())),**numbers,
                "minutes":round((time.time()-began)/60,2)})
            done.append(f"fold {fold} {family}")
        del d
        torch.cuda.empty_cache()
    print(f"crossfit {args.model} {args.dataset} worker {args.worker}: {len(done)} new ({', '.join(done)}) in {(time.time()-started)/60:.1f} min")
