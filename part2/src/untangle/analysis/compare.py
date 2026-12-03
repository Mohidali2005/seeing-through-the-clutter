import numpy as np

from tangle.analysis.common import boot_ratio
from tangle.analysis.common import fmt
from tangle.analysis.common import mcnemar
from tangle.analysis.common import scene_resamples


def compare(frame,names,base,top=None):
    """Accuracy and log probability of each row against a base row with ranges from scene resamples"""
    scenes = np.sort(frame["scene_id"].unique())
    draws = scene_resamples(scenes)
    index = np.searchsorted(scenes,frame["scene_id"].to_numpy())
    # summing a per image quantity within each scene so the resamples draw whole scenes
    per_scene = lambda values:np.bincount(index,weights=np.asarray(values,dtype=float),minlength=len(scenes))
    n = per_scene(np.ones(len(frame)))
    a = frame[base].astype(float).to_numpy()
    out = []
    for name in names:
        x = frame[name].astype(float).to_numpy()
        row = {"run":name,"images":len(frame),"scenes":len(scenes),
               "accuracy":boot_ratio(per_scene(x),n,draws),"minus_base":boot_ratio(per_scene(x-a),n,draws),
               "logp_minus_base":boot_ratio(per_scene(frame[name+"_lp"].to_numpy()-frame[base+"_lp"].to_numpy()),n,draws),
               "mcnemar_p":mcnemar(int(((x==1)&(a==0)).sum()),int(((x==0)&(a==1)).sum()))}
        if top is not None:
            d = frame[top].astype(float).to_numpy()
            row["share"] = boot_ratio(per_scene(x-a),per_scene(d-a),draws) if (d-a).sum()>0 else (np.nan,np.nan,np.nan)
        out.append(row)
    return out


def wide(table,key=("scene_id","image_id","version","split")):
    """One row per picture with a column of exact match and a column of log probability per condition"""
    key = list(key)
    correct = table.pivot_table(index=key,columns="condition",values="exact_match",aggfunc="first").reset_index()
    logprob = table.pivot_table(index=key,columns="condition",values="logprob",aggfunc="first").reset_index()
    return correct.merge(logprob,on=key,suffixes=("","_lp"))


def markdown(rows,base_label,share=False):
    """Lay out compare rows as a markdown table"""
    head = f"| run | accuracy % | minus {base_label} (points) | McNemar p | log p minus {base_label} (nats) |"+(" share of the gap % |" if share else "")
    lines = [head,"|---|---|---|---|---|"+("---|" if share else "")]
    for r in rows:
        line = f"| {r['run']} | {fmt(*r['accuracy'])} | {fmt(*r['minus_base'])} | {r['mcnemar_p']:.2g} | {fmt(*r['logp_minus_base'],scale=1,digits=2)} |"
        lines.append(line+(f" {fmt(*r['share'])} |" if share else ""))
    return lines


def flat(rows,**extra):
    """Turn compare rows into flat records for a csv file"""
    out = []
    for r in rows:
        record = dict(extra,run=r["run"],images=r["images"],scenes=r["scenes"],mcnemar_p=r["mcnemar_p"])
        for name in ["accuracy","minus_base","logp_minus_base","share"]:
            if name in r:
                record[name],record[name+"_low"],record[name+"_high"] = r[name]
        out.append(record)
    return out
