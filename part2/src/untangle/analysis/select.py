import argparse
import json
import re
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

from tangle import records
from tangle.analysis.common import load_swap
from untangle import config
from untangle.analysis.compare import compare
from untangle.analysis.compare import flat
from untangle.analysis.compare import markdown
from untangle.analysis.compare import wide
from untangle.paths import ANALYSIS

parser = argparse.ArgumentParser(description="the autoencoders and the k alpha and layer sweep on validation with the choice of rule 9.8")
parser.add_argument("results",type=Path,help="the results folder of a downloaded run")
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--dataset",default=config.DATASET)
args = parser.parse_args()

folder = args.results/"editors"/args.model/args.dataset
table = load_swap(args.results/"eval"/args.model/args.dataset/"sweep")
cluttered = wide(table[table["version"]!="clean"])
clean = wide(table[table["version"]=="clean"])
versions = list(cluttered["version"].unique())
oracles = [f"oracle{layer}" for layer in config.ACT_LAYERS]

pooled = compare(cluttered,["nothing"]+oracles+config.SWEEP,"cluttered",top="clean")
score = {r["run"]:r for r in pooled}
# rule 9.8: the highest accuracy then the larger log probability gain then the first layer
best = max(config.SWEEP,key=lambda n:(score[n]["accuracy"][0],score[n]["logp_minus_base"][0],n.startswith(f"sae{config.LAYER}_")))
layer,k,alpha = re.match(r"^sae(\d+)_k(\w+)_a(-?[\d.]+)$",best).groups()

lines = [f"# Autoencoders and the sweep: {args.model} on {args.dataset}","",
         f"{len(cluttered)} cluttered and {len(clean)} clean validation pictures from {cluttered['scene_id'].nunique()} scenes. "
         "A sweep row switches off the top k ranked clutter slots (or every clutter slot) of the chosen partitioned autoencoder at one layer, "
         "keeping the share alpha of each (rule 9.1). A is the plain cluttered picture and D the plain clean one. Ranges: 95%, bootstrap over scenes.","",
         "## Choice (rule 9.8, fixed in RULES.md before any data)","",
         f"Highest validation accuracy, ties to the larger log probability gain, then to layer {config.LAYER}: **{best}**, "
         f"so layer {layer}, k = {k}, alpha = {alpha}. Accuracy {100*score[best]['accuracy'][0]:.1f}%, "
         f"{100*score[best]['minus_base'][0]:+.1f} points over A, log p {score[best]['logp_minus_base'][0]:+.2f} nats.",""]

choice = json.loads((folder/f"layer{config.LAYER}"/"choice.json").read_text(encoding="utf-8"))
fits = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(folder.glob("layer*/sae_*.json"))]
lines += ["## Autoencoders (rule 9.4: lowest validation leak loss among quiet settings; plain: lowest rebuild error)","",
          f"Chosen partitioned setting: **{choice['partitioned']}** ({'quiet' if choice['partitioned_quiet'] else 'no setting was quiet so the quietest was taken'}); "
          f"chosen plain setting: **{choice['plain']}**. Candidate clutter slots per layer: "+", ".join(f"layer {l} {n}" for l,n in choice["candidates"].items())+".","",
          "| layer | setting | epochs | validation leak loss | mean edit on clean tokens (quiet below) | clean rebuild error | share of clean variance left | dead task slots % | dead clutter slots % | clean tokens with clutter active % | leak explained: object / background / clutter % | minutes |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for f in sorted(fits,key=lambda f:(f["layer"],f["name"])):
    if f["setting"]["clutter"]:
        lines.append(f"| {f['layer']} | {f['name']} | {f['epochs']} | {f['val_leak_loss']:.4f} | {f['clean_edit']:.4g} ({f['quiet_limit']:.4g}) | {f['clean_error']:.4f} | "
                     f"{f['clean_left']:.3f} | {100*f['dead_task']:.1f} | {100*f['dead_clutter']:.1f} | {100*f['clutter_active_clean']:.1f} | "
                     f"{100*f['leak_explained_object']:.1f} / {100*f['leak_explained_background']:.1f} / {100*f['leak_explained_clutter']:.1f} | {f['minutes']} |")
    else:
        lines.append(f"| {f['layer']} | {f['name']} | {f['epochs']} | rebuild {f['val_score']:.4f} | | {f['clean_error']:.4f} | {f['clean_left']:.3f} | {100*f['dead_task']:.1f} | | | | {f['minutes']} |")
lines.append("")

ablation = pd.concat([pd.DataFrame(records.read_csv(f)) for f in sorted((args.results/"rank"/args.model/args.dataset/"ablate").glob("chunk_*.csv")) if f.stat().st_size>0],ignore_index=True)
ablation["logprob_gain"] = pd.to_numeric(ablation["logprob_gain"])
for layer_number in config.ACT_LAYERS:
    rank = pd.DataFrame(records.read_csv(folder/f"layer{layer_number}"/"rank.csv"))
    top = rank[rank["rank"]!=""].head(config.RANK_CHECK).copy()
    top["gain"] = pd.to_numeric(top["gain"])
    direct = ablation[ablation["layer"]==str(layer_number)].groupby("slot")["logprob_gain"].mean()
    top["direct"] = top["slot"].map(direct)
    rho = spearmanr(top["gain"],top["direct"]).statistic
    lines += [f"## Ranking at layer {layer_number}: top {len(top)} candidates, attribution against direct ablation (Spearman {rho:.2f})","",
              "| rank | slot | attribution gain (nats) | direct ablation gain (nats) | mean on cluttered tokens | mean on clean tokens |","|---|---|---|---|---|---|"]
    for _,r in top.iterrows():
        lines.append(f"| {r['rank']} | {r['slot']} | {r['gain']:+.4f} | {r['direct']:+.4f} | {float(r['cluttered_mean']):.4f} | {float(r['clean_mean']):.4f} |")
    lines.append("")

lines += ["## Cluttered pictures, pooled","",]+markdown(pooled,"A",share=True)+[""]
csv_rows = flat(pooled,pictures="cluttered",version="pooled")
for version in versions:
    result = compare(cluttered[cluttered["version"]==version],list(dict.fromkeys(["nothing"]+oracles+[best,f"sae{config.LAYER}_kall_a0",f"sae{config.ALT_LAYER}_kall_a0"])),"cluttered",top="clean")
    lines += [f"## Cluttered pictures, {version} (the chosen row and the full clutter edits)",""]+markdown(result,"A",share=True)+[""]
    csv_rows += flat(result,pictures="cluttered",version=version)
result = compare(clean,["nothing"]+config.SWEEP,"clean")
lines += ["## Clean pictures (reported; the choice uses the cluttered pictures only)",""]+markdown(result,"plain clean")+[""]
csv_rows += flat(result,pictures="clean",version="clean")

out = ANALYSIS/"stats"
out.mkdir(parents=True,exist_ok=True)
(out/f"sweep_{args.model}_{args.dataset}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
pd.DataFrame(csv_rows).to_csv(out/f"sweep_{args.model}_{args.dataset}.csv",index=False,lineterminator="\n")
print(f"sweep {args.model} {args.dataset}: chosen {best} (layer {layer} k {k} alpha {alpha}), accuracy {100*score[best]['accuracy'][0]:.1f}% against A {100*score['nothing']['accuracy'][0]:.1f}%")
