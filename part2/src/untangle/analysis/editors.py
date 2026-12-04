import argparse
import json
from pathlib import Path

import pandas as pd

from tangle import records
from tangle.analysis.common import fmt
from tangle.analysis.common import load_swap
from untangle import config
from untangle.analysis.compare import compare
from untangle.analysis.compare import flat
from untangle.analysis.compare import markdown
from untangle.analysis.compare import wide
from untangle.paths import ANALYSIS

parser = argparse.ArgumentParser(description="cheap editors with the model in the loop on validation and gate g2")
parser.add_argument("results",type=Path,help="the results folder of a downloaded run")
parser.add_argument("--model",default=config.MODEL)
parser.add_argument("--dataset",default=config.DATASET)
parser.add_argument("--layer",type=int,default=config.LAYER)
args = parser.parse_args()

table = load_swap(args.results/"eval"/args.model/args.dataset/"editors")
fit_folder = args.results/"editors"/args.model/args.dataset/f"layer{args.layer}"
summary = json.loads((fit_folder/"summary.json").read_text(encoding="utf-8"))
cluttered = wide(table[table["version"]!="clean"])
clean = wide(table[table["version"]=="clean"])
spec = {kind:[name for batch in batches for name in batch] for kind,batches in config.EVAL_ROWS["editors"].items()}
versions = list(cluttered["version"].unique())

lines = [f"# Cheap editors at layer {args.layer}: {args.model} on {args.dataset}","",
         f"{len(cluttered)} cluttered and {len(clean)} clean validation pictures from {cluttered['scene_id'].nunique()} scenes. "
         "Each editor is put into the model at the residual entering the edit layer, on all 256 image tokens. "
         "A is the plain cluttered picture and D the plain clean one. Ranges: 95%, bootstrap over scenes.",""]
csv_rows = []
gate = None
for version in ["pooled"]+versions:
    c = cluttered if version=="pooled" else cluttered[cluttered["version"]==version]
    result = compare(c,spec["cluttered"],"cluttered",top="clean")
    lines += [f"## Cluttered pictures, {version}",""]+markdown(result,"A",share=True)+[""]
    csv_rows += flat(result,pictures="cluttered",version=version)
    if version=="pooled":
        gate = next(r for r in result if r["run"]=="mlp")
result = compare(clean,spec["clean"],"clean")
lines += ["## Clean pictures (an edit must not make them worse)",""]+markdown(result,"plain clean")+[""]
csv_rows += flat(result,pictures="clean",version="clean")

passed = gate["minus_base"][0]>0 and gate["logp_minus_base"][1]>0
verdict = "pass" if passed else "fail"
head = ["## Gate G2 (fixed in RULES.md before any data)","",
        f"MLP denoiser against A on the validation scenes: accuracy {fmt(*gate['minus_base'])} points (point estimate must be above 0), "
        f"log p {fmt(*gate['logp_minus_base'],scale=1,digits=2)} nats (range must be above 0) -> **{verdict}**",""]
fit_rows = records.read_csv(fit_folder/"fit.csv")
choice = ["## Settings chosen on validation (rule 9.4)","",
          f"Training pairs {summary['train_pairs']:,} from {summary['train_scenes']} scenes; type weights "+
          ", ".join(f"{k} {v:.3g}" for k,v in summary["type_weights"].items())+f"; a quiet edit stays below {summary['quiet_limit']:.4g} on clean tokens.","",
          "| editor | setting | validation leak loss | mean edit on clean tokens | quiet | chosen |","|---|---|---|---|---|---|"]
for r in fit_rows:
    choice.append(f"| {r['family']} | {r['setting']} | {float(r['val_leak_loss']):.4f} | {float(r['clean_edit']):.4g} | {r['quiet']} | {'yes' if r['chosen']=='True' else ''} |")
leak = records.read_csv(fit_folder/"leak.csv")
leak_lines = ["## Leak at the edit layer by square type (training scenes)","",
              "| version | type | tokens | mean squared leak | mean 1 − cos | share of the squared leak % |","|---|---|---|---|---|---|"]
for r in leak:
    if r["scenes"]=="train":
        leak_lines.append(f"| {r['version']} | {r['type']} | {int(r['tokens']):,} | {float(r['mean_sq_leak']):.4g} | {float(r['mean_one_minus_cos']):.4f} | {100*float(r['energy_share']):.1f} |")
lines = lines[:4]+head+choice+[""]+leak_lines+[""]+lines[4:]

out = ANALYSIS/"stats"
out.mkdir(parents=True,exist_ok=True)
(out/f"editors_{args.model}_{args.dataset}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
pd.DataFrame(csv_rows).to_csv(out/f"editors_{args.model}_{args.dataset}.csv",index=False,lineterminator="\n")
print(f"editors {args.model} {args.dataset}: {len(cluttered)} cluttered pictures, gate g2 {verdict}")
