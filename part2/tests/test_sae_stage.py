import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from tangle import records
from tangle.analysis.common import load_swap
from tangle.paths import ROOT
from untangle import config


def run(module,env,*args):
    """Run one module as its own process and return what it printed"""
    done = subprocess.run([sys.executable,"-m",module,*args],env=env,capture_output=True,text=True)
    assert done.returncode==0,done.stderr[-3000:]
    return done.stdout


def test_sae_stage_end_to_end(tiny,tmp_path):
    """Activations then the grid then the choice the ranking the ablation and the sweep all run and every check holds"""
    _,models = tiny
    results = tmp_path/"results"
    env = dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"part2"/"src")]),
               TANGLE_MODELS=str(models),TANGLE_RESULTS=str(results),UNTANGLE_ANALYSIS=str(tmp_path/"analysis"),UNTANGLE_ACTS=str(tmp_path/"acts"),
               TANGLE_DTYPE="float32",TANGLE_DEVICE_MAP="cpu",TANGLE_SCENES="4",TANGLE_CHUNK="1",
               UNTANGLE_LAYER="3",UNTANGLE_ALT_LAYER="4",UNTANGLE_CHECK_LAYER="5",UNTANGLE_MAX_EPOCHS="2")
    for worker in ["0","1"]:
        run("untangle.acts",env,"objects","--worker",worker,"--workers","2")
    for worker in ["0","1"]:
        run("untangle.fit_sae",env,"objects","--worker",worker,"--workers","2")
    editors = results/"editors"/"qwen4b"/"objects"
    assert len(list((editors/"layer3").glob("sae_*.json")))==len(config.SAE_GRID)
    assert "0 new" in run("untangle.fit_sae",env,"objects")
    printed = run("untangle.choose",env,"objects")
    assert "partitioned" in printed
    choice = json.loads((editors/"layer3"/"choice.json").read_text(encoding="utf-8"))
    for layer in ["layer3","layer4"]:
        assert (editors/layer/"sae.pt").exists() and (editors/layer/"activity.csv").exists()
    assert (editors/"layer3"/"plain.pt").exists() and len(records.read_csv(editors/"layer3"/"plain_rank.csv"))>0
    assert choice["partitioned"].startswith("part") and choice["plain"].startswith("plain")

    for worker in ["0","1"]:
        run("untangle.rank",env,"objects","--worker",worker,"--workers","2")
    attrib = [np.load(f) for f in sorted((results/"rank"/"qwen4b"/"objects"/"attrib").glob("chunk_*.npz"))]
    assert len(attrib)==4 and sum(len(a["image_id"]) for a in attrib)==4
    run("untangle.ranking",env,"objects")
    for layer in ["layer3","layer4"]:
        rank = records.read_csv(editors/layer/"rank.csv")
        ranked = [r for r in rank if r["rank"]!=""]
        # the candidates come first in rank order and their gains fall
        assert [int(r["rank"]) for r in ranked]==list(range(1,len(ranked)+1))
        assert all(float(a["gain"])>=float(b["gain"]) for a,b in zip(ranked,ranked[1:]))
    run("untangle.rank",env,"objects","--ablate")
    ablate = pd.concat([pd.DataFrame(records.read_csv(f)) for f in (results/"rank"/"qwen4b"/"objects"/"ablate").glob("chunk_*.csv") if f.stat().st_size>0])
    assert len(ablate)>0 and np.isfinite(pd.to_numeric(ablate["logprob_gain"])).all()

    for worker in ["0","1"]:
        run("untangle.evaluate",env,"objects","--rows","sweep","--worker",worker,"--workers","2")
    table = load_swap(results/"eval"/"qwen4b"/"objects"/"sweep")
    spec = config.EVAL_ROWS["sweep"]
    # one validation scene: four cluttered pictures with their plain rows and every sweep row and the clean picture
    assert len(table)==4*(2+sum(len(b) for b in spec["cluttered"]))+1+sum(len(b) for b in spec["clean"])
    # this process reads the real layers so the tiny model's sweep rows are matched by their pattern
    sweep = {c for c in table["condition"] if c.startswith("sae")}
    assert len(sweep)==len(config.SWEEP) and all(c.split("_")[0] in ["sae3","sae4"] for c in sweep)
    assert (table[table["condition"]=="nothing"]["check_diff"]<1e-5).all()
    hook = pd.to_numeric(table["hook_gap"],errors="coerce")
    assert hook.notna().sum()==len(table)-table["condition"].isin(["clean","cluttered","nothing"]).sum() and hook.max()==0
    inputs = pd.to_numeric(table["input_gap"],errors="coerce")
    assert inputs.max()<1e-2

    printed = run("untangle.analysis.select",env,str(results))
    assert "chosen sae" in printed
    assert (tmp_path/"analysis"/"stats"/"sweep_qwen4b_objects.csv").exists()
    (results/"environment.json").write_text(json.dumps({"mode":"test","commit":"0"*40,"gpus":"cpu","packages":""}),encoding="utf-8")
    records.write_json(results/"manifest.json",{"steps":[]})
    printed = run("untangle.analysis.checks",env,str(results),"--name","test")
    assert "## Autoencoders" in printed and "## Ranking" in printed
    assert "PASS: every attribution gradient and gain is finite" in printed and "PASS: every direct ablation log probability is finite" in printed
    assert "FAIL: the validation numbers" not in printed and "PASS: the edit inside the model is the editor's own output" in printed
