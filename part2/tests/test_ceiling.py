import json
import os
import subprocess
import sys

import pandas as pd
import torch

from tangle import data
from tangle import hooks
from tangle import model as qwen
from tangle import records
from tangle.analysis.common import load_swap
from tangle.paths import ROOT
from untangle.ceiling import ceiling_plans


def run(module,env,*args):
    """Run one module as its own process and return what it printed"""
    done = subprocess.run([sys.executable,"-m",module,*args],env=env,capture_output=True,text=True)
    assert done.returncode==0,done.stderr[-3000:]
    return done.stdout


def test_ceiling_rows_take_the_right_notes(processor,tiny,scene):
    """Each ceiling row is plain cluttered before its layer and takes clean notes on its squares at that layer"""
    model,_ = tiny
    first,pictures = scene
    row = first["rows"][2]
    m = data.masks(pictures[0],pictures[2],data.objects_of(row))
    parts = {"object":m["object"],"background":m["background"],"clutter":m["clutter"]}
    plans = ceiling_plans([2,4])
    names = ["clean","cluttered"]+list(plans)
    prompt = qwen.prompt_text(processor,first["rows"][0]["question"],"apple:")
    inputs = qwen.batch_inputs(model,processor,prompt,[pictures[0]]+[pictures[2]]*(len(names)-1))
    positions = qwen.image_positions(model,inputs["input_ids"])
    with hooks.Surgery(model,positions,[None,None]+[plans[n] for n in names[2:]],parts,seed=3),hooks.Recorder(model,positions,len(names)) as rec,torch.no_grad():
        logits = model(**inputs,logits_to_keep=4).logits
    r = {n:i for i,n in enumerate(names)}
    untouched = torch.as_tensor(m["untouched"])
    clut = torch.as_tensor(m["clutter"])
    for layer in [2,4]:
        for k in range(layer):
            assert torch.equal(rec.llm[k][r[f"cut{layer}_all"]],rec.llm[k][1])
            assert torch.equal(rec.llm[k][r[f"cut{layer}_U"]],rec.llm[k][1])
        assert torch.equal(rec.llm[layer][r[f"cut{layer}_all"]],rec.llm[layer][0])
        assert torch.equal(rec.llm[layer][r[f"cut{layer}_U"]][untouched],rec.llm[layer][0][untouched])
        assert torch.equal(rec.llm[layer][r[f"cut{layer}_U"]][clut],rec.llm[layer][1][clut])
        # image tokens see only earlier tokens so with every image token clean they stay clean up to rounding
        # once deepstack has added its last vision features after the first three layers
        if layer>2:
            assert torch.allclose(rec.llm[layer+1][r[f"cut{layer}_all"]],rec.llm[layer+1][0],atol=1e-5)
        # with the clutter squares left cluttered the leak comes back after the layer
        assert not torch.allclose(rec.llm[layer+1][r[f"cut{layer}_U"]][untouched],rec.llm[layer+1][0][untouched],atol=1e-5)
    # cpu matrix products round a row a little differently depending on its place in the batch
    assert torch.allclose(logits[r["A"]],logits[1],atol=1e-5)
    assert torch.allclose(logits[r["D"]],logits[0],atol=1e-5)


def test_ceiling_workers_resume_and_analysis(tiny,tmp_path):
    """Two workers fill every chunk and a rerun adds nothing and the checks and the ceiling analysis read the result"""
    _,models = tiny
    results = tmp_path/"results"
    env = dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"part2"/"src")]),
               TANGLE_MODELS=str(models),TANGLE_RESULTS=str(results),UNTANGLE_ANALYSIS=str(tmp_path/"analysis"),
               TANGLE_DTYPE="float32",TANGLE_DEVICE_MAP="cpu",TANGLE_SCENES="6",TANGLE_CHUNK="3",UNTANGLE_LAYER="2",UNTANGLE_ALT_LAYER="4")
    for worker in ["0","1"]:
        run("untangle.ceiling",env,"objects","--worker",worker,"--workers","2")
    folder = results/"ceiling"/"qwen4b"/"objects"
    assert len(list(folder.glob("chunk_*.csv")))==2
    assert "0 new chunks" in run("untangle.ceiling",env,"objects","--worker","0","--workers","2")

    table = load_swap(folder)
    assert len(table)==24*8
    assert list(table["condition"].unique())==["clean","cluttered","A","D","cut2_U","cut2_all","cut4_U","cut4_all"]
    # cpu matrix products round a row a little differently depending on its place in the batch
    assert (table.loc[table["condition"].isin(["A","D"]),"check_diff"]<1e-5).all()
    answers = table.pivot_table(index="image_id",columns="condition",values="answer",aggfunc="first")
    assert (answers["A"]==answers["cluttered"]).all() and (answers["D"]==answers["clean"]).all()

    printed = run("untangle.analysis.ceiling",env,str(results),"--layer","2")
    assert "gate g1 pass" in printed or "gate g1 fail" in printed
    stats = pd.read_csv(tmp_path/"analysis"/"stats"/"ceiling_qwen4b_objects.csv")
    assert set(stats["run"])=={"A","D","cut2_U","cut2_all","cut4_U","cut4_all"}
    assert set(stats["group"])>={"all scenes","outside validation","validation"}
    assert (stats.loc[stats["run"]=="A","minus_A"]==0).all()

    (results/"environment.json").write_text(json.dumps({"mode":"test","commit":"0"*40,"gpus":"cpu","packages":""}),encoding="utf-8")
    records.write_json(results/"manifest.json",{"steps":[{"step":"ceiling","exit_codes":[0,0],"minutes":1,"chunks":"2/2"}]})
    printed = run("untangle.analysis.checks",env,str(results),"--name","test")
    assert "A equals plain cluttered" in printed and "every answer parsed" in printed
