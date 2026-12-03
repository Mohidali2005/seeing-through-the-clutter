import argparse
import json
from pathlib import Path

import numpy as np

from tangle import config as part1
from tangle.analysis.common import load_swap
from untangle import config
from untangle.paths import ANALYSIS

parser = argparse.ArgumentParser(description="health report of one downloaded part 2 run")
parser.add_argument("results",type=Path,help="the results folder of a downloaded run")
parser.add_argument("--part1",type=Path,default=None,help="the results folder of the part 1 full run to compare with")
parser.add_argument("--name",default=None,help="name of the report file")
args = parser.parse_args()

lines = [f"# Part 2 run checks: {args.results}",""]
environment = json.loads((args.results/"environment.json").read_text(encoding="utf-8"))
manifest = json.loads((args.results/"manifest.json").read_text(encoding="utf-8"))
lines += [f"- mode {environment['mode']}, commit {environment['commit'][:10]}, gpus {environment['gpus']}",f"- packages: {environment['packages']}",""]
lines += ["| step | exit codes | minutes | chunks |","|---|---|---|---|"]
for step in manifest["steps"]:
    lines.append(f"| {step['step']} | {step.get('exit_codes',step.get('skipped'))} | {step.get('minutes','')} | {step.get('chunks','')} |")
lines.append("")
verdicts = []

for folder in sorted((args.results/"ceiling").glob("*/*")):
    table = load_swap(folder)
    answers = table.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first")
    logprob = table.pivot_table(index="image_id",columns="condition",values="logprob",aggfunc="first")
    plain = table[table["condition"].isin(["clean","cluttered"])]
    a_gap = table.loc[table["condition"]=="A","check_diff"].max()
    d_gap = table.loc[table["condition"]=="D","check_diff"].max()
    same_a = (answers["A"]==answers["cluttered"]).mean()
    same_d = (answers["D"]==answers["clean"]).mean()
    parsed = table["parsed"].mean()
    nonfinite = int((~np.isfinite(table["logprob"])).sum())
    lines += [f"## Ceiling {folder.parent.name} {folder.name}: {table['image_id'].nunique()} cluttered images",
              f"- largest logit gap A vs plain cluttered (must be 0): {a_gap}",
              f"- largest logit gap D vs plain clean (must be 0): {d_gap}",
              f"- A answers equal plain cluttered answers: {same_a:.2%}",
              f"- D answers equal plain clean answers: {same_d:.2%}",
              f"- parsed answers: {parsed:.2%}",
              f"- non finite log probabilities (must be 0): {nonfinite}",
              f"- answers that hit the {part1.MAX_NEW_TOKENS} token cap: {int((table['new_tokens']>=part1.MAX_NEW_TOKENS).sum())}",
              f"- greedy path equals gold agrees with the scorer (plain rows): {(plain['greedy_gold']==plain['exact_match']).mean():.2%}",""]
    verdicts += [("A equals plain cluttered",a_gap==0 and same_a==1),("D equals plain clean",d_gap==0 and same_d==1),
                 ("every answer parsed",parsed==1),("no non finite values",nonfinite==0)]
    lines += ["| version | images | clean % | cluttered % |","|---|---|---|---|"]
    for version,group in table[table["condition"]=="cluttered"].groupby("version",sort=False):
        clean = table[(table["condition"]=="clean")&(table["version"]==version)]
        lines.append(f"| {version} | {len(group)} | {100*clean['exact_match'].mean():.1f} | {100*group['exact_match'].mean():.1f} |")
    lines.append("")

    if args.part1 is not None:
        old = load_swap(args.part1/"swap"/folder.parent.name/folder.name)
        old = old[old["image_id"].isin(answers.index)]
        old_answers = old.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first").loc[answers.index]
        old_logprob = old.pivot_table(index="image_id",columns="condition",values="logprob",aggfunc="first").loc[answers.index]
        agree_clean = (answers["clean"]==old_answers["clean"]).mean()
        agree_cluttered = (answers["cluttered"]==old_answers["cluttered"]).mean()
        lines += ["### Against the part 1 full run (same images)",
                  f"- plain clean answers equal part 1: {agree_clean:.2%}",
                  f"- plain cluttered answers equal part 1: {agree_cluttered:.2%}"]
        verdicts += [("plain answers match part 1 on at least 99% of images",min(agree_clean,agree_cluttered)>=0.99)]
        for layer in config.CEILING_LAYERS:
            ours = float((logprob[f"cut{layer}_U"]-logprob["A"]).mean())
            theirs = float((old_logprob[f"cut_{layer}"]-old_logprob["A"]).mean())
            largest = float((logprob[f"cut{layer}_U"]-old_logprob[f"cut_{layer}"]).abs().max())
            lines.append(f"- cut{layer}_U log p gain over A {ours:.3f} nats against part 1's cut_{layer} {theirs:.3f} (largest per image difference {largest:.4f})")
            verdicts += [(f"cut{layer}_U gain within 0.05 nats of part 1",abs(ours-theirs)<=0.05)]
        lines.append("")

lines += ["## Verdict",""]+[f"- {'PASS' if ok else 'FAIL'}: {what}" for what,ok in verdicts]
lines += ["",f"**{'All checks pass.' if all(ok for _,ok in verdicts) else 'At least one check failed: read no result.'}**",""]
out = ANALYSIS/"checks"
out.mkdir(parents=True,exist_ok=True)
name = args.name or args.results.parent.name
(out/f"{name}.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
print("\n".join(lines))
