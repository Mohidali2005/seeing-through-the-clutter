import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tangle.analysis.common import boot_ratio
from tangle.analysis.common import fmt
from tangle.analysis.common import load_swap
from tangle.analysis.common import scene_resamples
from untangle import config
from untangle.analysis.compare import compare
from untangle.analysis.compare import flat
from untangle.analysis.compare import markdown
from untangle.analysis.compare import wide
from untangle.pairs import TYPE_NAMES
from untangle.paths import ANALYSIS

parser = argparse.ArgumentParser(description="the final test: gap closed over the cross fit and everything the rules report with it")
parser.add_argument("results",type=Path,help="the results folder of the downloaded test run")
parser.add_argument("--ceiling",type=Path,required=True,help="the results folder of the stage 1 ceiling run")
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--dataset",default=config.DATASET)
args = parser.parse_args()

table = load_swap(args.results/"eval"/args.model/args.dataset/"test")
spec = {kind:[name for batch in batches for name in batch] for kind,batches in config.EVAL_ROWS["test"].items()}
cluttered = wide(table[table["version"]!="clean"])
clean = wide(table[table["version"]=="clean"])
# the untouched only edit is read against stage 1's clean notes given to the untouched squares at the same layer
ceiling = load_swap(args.ceiling/"ceiling"/args.model/args.dataset)
cut = ceiling[ceiling["condition"]==f"cut{config.LAYER}_U"].set_index("image_id")
cluttered["cut_U"] = cluttered["image_id"].map(cut["exact_match"]).astype(float)
cluttered["cut_U_lp"] = cluttered["image_id"].map(cut["logprob"])
assert cluttered["cut_U"].notna().all(),"every test picture needs its stage 1 ceiling row"
versions = list(dict.fromkeys(cluttered["version"]))
lines = [f"# The test: {args.model} on {args.dataset}","",
         f"{len(cluttered)} cluttered and {len(clean)} clean pictures from {cluttered['scene_id'].nunique()} scenes, "
         f"every scene outside validation edited once by editors trained on the other {config.FOLDS-1} folds. "
         "A is the plain cluttered picture and D the plain clean one. Ranges: 95%, 10,000 bootstrap resamples over scenes.",""]
csv_rows = []

# the primary test and the comparisons the outcome table reads
pooled = compare(cluttered,spec["cluttered"],"cluttered",top="clean")
sae = next(r for r in pooled if r["run"]=="sae")
oracle = next(r for r in pooled if r["run"]=="oracle")
against = {name:compare(cluttered,["sae"],name)[0] for name in ["sae_random","lin_a","lin_b","plain_sae","mlp"]}
success = sae["share"][1]>0
beats_random = against["sae_random"]["minus_base"][1]>0
beats_linear = against["lin_a"]["minus_base"][1]>0 and against["lin_b"]["minus_base"][1]>0
removable = oracle["minus_base"][1]>0
if success and beats_random and beats_linear:
    reading = "Sparse clutter slots untangle the clutter. RQ3: yes."
elif success and beats_random:
    reading = "The clutter sits in a low-rank linear subspace; the SAE adds names, not accuracy. RQ3: yes, said plainly."
elif success:
    reading = "Edits help, but not through the clutter features. RQ3: not shown."
elif removable:
    reading = "Removable in principle; our editor failed. Report it, then try two layers."
else:
    reading = "A one-layer edit cannot fix it."
lines += ["## Primary test (RULES section 2, fixed before any data)","",
          f"Gap closed by the partitioned SAE edit (layer {config.FROZEN['layer']}, every clutter slot, alpha {config.FROZEN['alpha']:g}), "
          f"pooled over the four cluttered versions: **{fmt(*sae['share'])}%** of the gap; accuracy {fmt(*sae['accuracy'])}% against A "
          f"{fmt(*next(r for r in pooled if r['run']=='nothing')['accuracy'])}%. Success needs the range above 0: **{'success' if success else 'not shown'}**.","",
          "## Required comparison and the outcome table (RULES sections 3 and 5)","",
          "| comparison | accuracy difference (points) | McNemar p | log p difference (nats) | range above 0 |","|---|---|---|---|---|"]
for name,r in against.items():
    lines.append(f"| sae minus {name} | {fmt(*r['minus_base'])} | {r['mcnemar_p']:.2g} | {fmt(*r['logp_minus_base'],scale=1,digits=2)} | {'yes' if r['minus_base'][1]>0 else 'no'} |")
lines += ["",f"Gap closed above 0: {'yes' if success else 'no'}; beats the norm matched random edit: {'yes' if beats_random else 'no'}; "
          f"beats both linear editors: {'yes' if beats_linear else 'no'}; ceiling (oracle) clearly above A: {'yes' if removable else 'no'}.","",
          f"**Reading: {reading}**",""]
csv_rows += flat(list(against.values()),pictures="cluttered",version="pooled",base="sae minus")

# how much of the ceiling each edit reaches
of_oracle = compare(cluttered,["sae"],"cluttered",top="oracle")[0]
of_cut = compare(cluttered,["sae_untouched"],"cluttered",top="cut_U")[0]
cut_row = compare(cluttered,["cut_U"],"cluttered",top="clean")[0]
lines += ["## Share of the ceiling reached","",
          f"- the all token edit against the oracle (clean notes on all 256 tokens at layer {config.LAYER}): {fmt(*of_oracle['share'])}%",
          f"- the untouched only edit against stage 1's cut{config.LAYER}_U on the same pictures: {fmt(*of_cut['share'])}% "
          f"(cut{config.LAYER}_U itself closes {fmt(*cut_row['share'])}% of the gap)",""]

for version in ["pooled"]+versions:
    c = cluttered if version=="pooled" else cluttered[cluttered["version"]==version]
    result = pooled if version=="pooled" else compare(c,spec["cluttered"],"cluttered",top="clean")
    lines += [f"## Cluttered pictures, {version} (exact McNemar against A)",""]+markdown(result,"A",share=True)+[""]
    csv_rows += flat(result,pictures="cluttered",version=version,base="A")

# clean pictures must not get worse
result = compare(clean,spec["clean"],"clean")
drop = next(r for r in result if r["run"]=="sae")["minus_base"]
safe = -drop[1]<0.02
lines += ["## Clean pictures (RULES section 4: the upper end of the drop's range stays below 2 points)",""]+markdown(result,"plain clean")+["",
          f"Drop of the SAE edit on the {len(clean)} clean pictures: {fmt(-drop[0],-drop[2],-drop[1])} points -> **{'holds' if safe else 'fails'}**",""]
csv_rows += flat(result,pictures="clean",version="clean",base="plain clean")

# the official test split alone so the numbers can be set beside v1
official = cluttered[cluttered["split"]=="test"]
result = compare(official,spec["cluttered"],"cluttered",top="clean")
lines += [f"## The official test split alone ({official['scene_id'].nunique()} scenes)",""]+markdown(result,"A",share=True)+[""]
csv_rows += flat(result,pictures="cluttered",version="official test split",base="A")

# over and under counting from the scorer's signed error of the total count
lines += ["## Over and under counting (share of pictures whose total count is too high or too low)","",
          "| run | cluttered over % | cluttered under % | clean over % | clean under % |","|---|---|---|---|---|"]
for name in ["clean","cluttered"]+spec["cluttered"]:
    on_clut = table[(table["version"]!="clean")&(table["condition"]==name)]["total_bias"]
    on_clean = table[(table["version"]=="clean")&(table["condition"]==name)]["total_bias"]
    cells = [f"{100*(b>0).mean():.1f} | {100*(b<0).mean():.1f}" if len(b) else " | " for b in [on_clut,on_clean]]
    lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
lines.append("")

# accuracy per fold shows whether one fold carries the result
lines += ["## Per fold (cluttered pictures)","","| fold | scenes | A % | D % | sae % | mlp % | sae share of the gap % |","|---|---|---|---|---|---|---|"]
folds_of = cluttered["image_id"].map(table.drop_duplicates("image_id").set_index("image_id")["fold"])
for fold in sorted(folds_of.unique()):
    c = cluttered[folds_of==fold]
    gap = (c["sae"].astype(float)-c["cluttered"].astype(float)).sum()/(c["clean"].astype(float)-c["cluttered"].astype(float)).sum()
    lines.append(f"| {fold} | {c['scene_id'].nunique()} | {100*c['cluttered'].astype(float).mean():.1f} | {100*c['clean'].astype(float).mean():.1f} | "
                 f"{100*c['sae'].astype(float).mean():.1f} | {100*c['mlp'].astype(float).mean():.1f} | {100*gap:.1f} |")
lines.append("")

# mechanism tables from the saved activations as rule 8 asks
parts = [np.load(f) for f in sorted((args.results/"mechanism"/args.model/args.dataset).glob("chunk_*.npz"))]
mech = {name:np.concatenate([p[name] for p in parts]) for name in parts[0].files}
count = mech["count"]
scenes = np.sort(np.unique(mech["scene_id"]))
draws = scene_resamples(scenes)
index = np.searchsorted(scenes,mech["scene_id"])
labels = np.array([versions.index(v) for v in mech["version"]])
lines += ["## Leak left after the edit (1 − cos with the clean twin, pooled over the tokens of each square type)","",
          "| edit | "+" | ".join(TYPE_NAMES)+" | "+" | ".join(f"{t} left %" for t in TYPE_NAMES)+" |","|---|"+"---|"*2*len(TYPE_NAMES)]
base = [(np.nan_to_num(mech["base"][:,t])*count[:,t]).sum()/count[:,t].sum() for t in range(len(TYPE_NAMES))]
lines.append("| none | "+" | ".join(f"{b:.4f}" for b in base)+" | "+" | ".join("100" for _ in TYPE_NAMES)+" |")
for name in config.MECHANISM:
    left = [(np.nan_to_num(mech[f"left_{name}"][:,t])*count[:,t]).sum()/count[:,t].sum() for t in range(len(TYPE_NAMES))]
    lines.append(f"| {name} | "+" | ".join(f"{x:.4f}" for x in left)+" | "+" | ".join(f"{100*x/b:.1f}" for x,b in zip(left,base))+" |")
lines += ["",f"## Version information left: part 1's probe 2 on the mean change of the untouched squares (chance {100/len(versions):.1f}%)","",
          "| change read | accuracy % |","|---|---|"]
for name in ["base"]+config.MECHANISM:
    right = np.zeros(len(labels),bool)
    x = mech[f"change_{name}"]
    for train,held in GroupKFold(n_splits=5).split(x,labels,mech["scene_id"]):
        probe = make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000))
        probe.fit(x[train],labels[train])
        right[held] = probe.predict(x[held])==labels[held]
    accuracy = boot_ratio(np.bincount(index,weights=right.astype(float),minlength=len(scenes)),np.bincount(index,minlength=len(scenes)).astype(float),draws)
    lines.append(f"| {'h − h_c (no edit)' if name=='base' else name+': h′ − h_c'} | {fmt(*accuracy)} |")
    csv_rows.append({"pictures":"cluttered","version":"pooled","base":"probe 2","run":name,"accuracy":accuracy[0],"accuracy_low":accuracy[1],"accuracy_high":accuracy[2]})
lines += ["",f"## Clutter block on the clean test pictures ({len(mech['clean_active'])} pictures)","",
          "| fold | clean tokens with a clutter slot active % | mean clutter L1 | mean edit on clean tokens |","|---|---|---|---|"]
for fold in np.unique(mech["clean_fold"]):
    pick = mech["clean_fold"]==fold
    lines.append(f"| {fold} | {100*mech['clean_active'][pick].mean():.1f} | {mech['clean_l1'][pick].mean():.4g} | {mech['clean_edit'][pick].mean():.4g} |")
lines.append("")

# the editors each fold trained
lines += ["## Editors trained per fold (validation numbers, reported only)","",
          "| fold | training scenes | SAE epochs | SAE mean edit on clean tokens (quiet below) | SAE clutter active on clean % | SAE dead task % | plain rebuild error | MLP leak loss | minutes (SAE / plain / cheap) |",
          "|---|---|---|---|---|---|---|---|---|"]
crossfit = args.results/"editors"/args.model/args.dataset/"crossfit"
for fold in range(config.FOLDS):
    jobs = {f:json.loads((crossfit/f"fold{fold}"/f"{f}.json").read_text(encoding="utf-8")) for f in ["partitioned","plain","cheap"]}
    p = jobs["partitioned"]
    lines.append(f"| {fold} | {len(p['train_scenes'])} | {p['epochs']} | {p['clean_edit_alpha']:.4g} ({p['quiet_limit']:.4g}) | {100*p['clutter_active_clean']:.1f} | "
                 f"{100*p['dead_task']:.1f} | {jobs['plain']['val_score']:.4f} | {jobs['cheap']['mlp_val_leak_loss']:.4f} | "
                 f"{p['minutes']} / {jobs['plain']['minutes']} / {jobs['cheap']['minutes']} |")
lines.append("")

out = ANALYSIS/"stats"
out.mkdir(parents=True,exist_ok=True)
(out/f"test_{args.model}_{args.dataset}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
pd.DataFrame(csv_rows).to_csv(out/f"test_{args.model}_{args.dataset}.csv",index=False,lineterminator="\n")
print(f"test {args.model} {args.dataset}: gap closed {fmt(*sae['share'])}% ({'success' if success else 'not shown'}), {reading}")
