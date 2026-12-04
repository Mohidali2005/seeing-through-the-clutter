import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from tangle import records
from tangle.analysis.common import load_swap
from tangle.paths import ROOT
from untangle import config
from untangle import editors
from untangle.split import folds


def run(module,env,*args):
    """Run one module as its own process and return what it printed"""
    done = subprocess.run([sys.executable,"-m",module,*args],env=env,capture_output=True,text=True)
    assert done.returncode==0,done.stderr[-3000:]
    return done.stdout


def test_only_edits_the_chosen_tokens():
    """The untouched only edit moves the chosen tokens like its base editor and leaves the others exactly"""
    base = editors.Ablate(torch.eye(8)[:,:2],torch.zeros(8))
    notes = torch.randn(5,8).half()
    keep = torch.tensor([True,False,True,False,False])
    out = editors.Only(base,keep)(notes,notes)
    assert torch.equal(out[~keep],notes[~keep])
    assert torch.equal(out[keep],base(notes,notes)[keep])


def test_test_stage_end_to_end(tiny,tmp_path):
    """Activations the ceiling rows the cross fit the mechanism tables and the test all run on six scenes and the checks hold"""
    _,models = tiny
    results = tmp_path/"results"
    env = dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"part2"/"src")]),
               TANGLE_MODELS=str(models),TANGLE_RESULTS=str(results),UNTANGLE_ANALYSIS=str(tmp_path/"analysis"),UNTANGLE_ACTS=str(tmp_path/"acts"),
               TANGLE_DTYPE="float32",TANGLE_DEVICE_MAP="cpu",TANGLE_SCENES="6",TANGLE_CHUNK="1",
               UNTANGLE_LAYER="3",UNTANGLE_ALT_LAYER="4",UNTANGLE_CHECK_LAYER="5",UNTANGLE_MAX_EPOCHS="2")
    fold_of = folds()
    scenes = list(range(1,7))
    tested = {s for s in scenes if fold_of[s]!="val"}
    # six scenes give each fold one scene to edit so every fold trains on four
    assert {fold_of[s] for s in tested}==set(range(config.FOLDS))
    # each step needs the files of both workers of the step before it
    for module in ["untangle.acts","untangle.ceiling","untangle.crossfit"]:
        for worker in ["0","1"]:
            run(module,env,"objects","--worker",worker,"--workers","2")
    crossfit = results/"editors"/"qwen4b"/"objects"/"crossfit"
    jobs = [json.loads(p.read_text(encoding="utf-8")) for p in crossfit.glob("fold*/*.json")]
    assert sorted((j["fold"],j["family"]) for j in jobs)==sorted(config.CROSSFIT_JOBS)
    for job in jobs:
        assert job["test_scenes"]==[s for s in scenes if fold_of[s]==job["fold"]]
        assert sorted(job["train_scenes"])==sorted(tested-set(job["test_scenes"]))
    assert "0 new" in run("untangle.crossfit",env,"objects")

    for worker in ["0","1"]:
        run("untangle.mechanism",env,"objects","--worker",worker,"--workers","2")
    for worker in ["0","1"]:
        run("untangle.evaluate",env,"objects","--rows","test","--worker",worker,"--workers","2")
    mech = [np.load(f) for f in sorted((results/"mechanism"/"qwen4b"/"objects").glob("chunk_*.npz"))]
    assert len(mech)==6 and sum(len(m["image_id"]) for m in mech)==4*len(tested) and sum(len(m["clean_image_id"]) for m in mech)==len(tested)
    table = load_swap(results/"eval"/"qwen4b"/"objects"/"test")
    spec = config.EVAL_ROWS["test"]
    # every scene outside validation gives four cluttered pictures with their plain rows and edit rows and a clean picture with its rows
    assert len(table)==len(tested)*(4*(2+sum(len(b) for b in spec["cluttered"]))+1+sum(len(b) for b in spec["clean"]))
    assert set(table["scene_id"])==tested
    assert (table["fold"].astype(str)==table["scene_id"].map(fold_of).astype(str)).all()
    assert (table[table["condition"]=="nothing"]["check_diff"]<1e-5).all()
    hook = pd.to_numeric(table["hook_gap"],errors="coerce")
    assert hook.notna().sum()==len(table)-table["condition"].isin(["clean","cluttered","nothing"]).sum() and hook.max()==0

    printed = run("untangle.analysis.test",env,str(results),"--ceiling",str(results))
    assert "gap closed" in printed
    report = (tmp_path/"analysis"/"stats"/"test_qwen4b_objects.md").read_text(encoding="utf-8")
    assert "## Primary test" in report and "## Leak left after the edit" in report and "Reading:" in report
    (results/"environment.json").write_text(json.dumps({"mode":"test","commit":"0"*40,"gpus":"cpu","packages":""}),encoding="utf-8")
    records.write_json(results/"manifest.json",{"steps":[]})
    printed = run("untangle.analysis.checks",env,str(results),"--name","test")
    for line in ["every job of the cross fit finished","no editor was trained on a scene it edits or on a validation scene","every mechanism value is finite",
                 "the test edits every scene outside validation once with its own fold's editors","the edit inside the model is the editor's own output",
                 "every number of the cross fit is finite"]:
        assert f"PASS: {line}" in printed
