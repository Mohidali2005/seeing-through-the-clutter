import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from tangle import records
from tangle.analysis.common import load_swap
from tangle.paths import ROOT
from untangle.pairs import load_acts


def run(module,env,*args):
    """Run one module as its own process and return what it printed"""
    done = subprocess.run([sys.executable,"-m",module,*args],env=env,capture_output=True,text=True)
    assert done.returncode==0,done.stderr[-3000:]
    return done.stdout


def test_editor_stage_end_to_end(tiny,tmp_path):
    """Activations then the fit then the evaluation then the analysis all run and every built in check holds"""
    _,models = tiny
    results = tmp_path/"results"
    acts_folder = tmp_path/"acts"
    env = dict(os.environ,PYTHONPATH=os.pathsep.join([str(ROOT/"src"),str(ROOT/"scripts"),str(ROOT/"part2"/"src")]),
               TANGLE_MODELS=str(models),TANGLE_RESULTS=str(results),UNTANGLE_ANALYSIS=str(tmp_path/"analysis"),UNTANGLE_ACTS=str(acts_folder),
               TANGLE_DTYPE="float32",TANGLE_DEVICE_MAP="cpu",TANGLE_SCENES="4",TANGLE_CHUNK="1",
               UNTANGLE_LAYER="3",UNTANGLE_ALT_LAYER="4",UNTANGLE_CHECK_LAYER="5")
    for worker in ["0","1"]:
        run("untangle.acts",env,"objects","--worker",worker,"--workers","2")
    assert len(list((acts_folder/"qwen4b"/"objects").glob("chunk_*.npz")))==4
    assert "0 new chunks" in run("untangle.acts",env,"objects","--worker","0","--workers","2")
    acts = load_acts(acts_folder/"qwen4b"/"objects",3)
    # the cpu tests run the tiny model in full precision so its notes are kept in that type
    assert acts["h"].shape==(4,5,256,64) and acts["h"].dtype==np.float32
    assert list(acts["split"])==["train","train","validation","train"]
    # the clean picture has no clutter squares and every cluttered picture has some
    assert (acts["types"][:,0]!=2).all() and all((acts["types"][:,v]==2).any() for v in range(1,5))
    checks = [dict(np.load(f)) for f in sorted((results/"acts_check"/"qwen4b"/"objects").glob("chunk_*.npz"))]
    assert max(c["dup_diff"].max() for c in checks)==0 and sum(c["nonfinite"].sum() for c in checks)==0
    assert sum(len(c["check_image_id"]) for c in checks)==16

    printed = run("untangle.fit",env,"objects")
    assert "lin_a" in printed and "mlp" in printed
    fit = records.read_csv(results/"editors"/"qwen4b"/"objects"/"layer3"/"fit.csv")
    assert sorted(r["family"] for r in fit if r["chosen"]=="True")==["lin_a","lin_b","mlp"]

    for worker in ["0","1"]:
        run("untangle.evaluate",env,"objects","--worker",worker,"--workers","2")
    folder = results/"eval"/"qwen4b"/"objects"/"editors"
    assert len(list(folder.glob("chunk_*.csv")))==4
    table = load_swap(folder)
    # one validation scene: four cluttered pictures with eight rows and the clean picture with five
    assert len(table)==4*8+5
    nothing = table[table["condition"]=="nothing"]
    assert (nothing["check_diff"]<1e-5).all()
    hook = pd.to_numeric(table["hook_gap"],errors="coerce")
    offline = pd.to_numeric(table["offline_gap"],errors="coerce")
    inputs = pd.to_numeric(table["input_gap"],errors="coerce")
    assert hook.notna().sum()==4*5+3 and hook.max()==0
    assert inputs.max()<1e-2 and offline.max()<1e-2

    printed = run("untangle.analysis.editors",env,str(results),"--layer","3")
    assert "gate g2 pass" in printed or "gate g2 fail" in printed
    stats = pd.read_csv(tmp_path/"analysis"/"stats"/"editors_qwen4b_objects.csv")
    assert set(stats["run"])>={"nothing","oracle","lin_a","lin_b","mlp","mlp_random"}
    (results/"environment.json").write_text(json.dumps({"mode":"test","commit":"0"*40,"gpus":"cpu","packages":""}),encoding="utf-8")
    records.write_json(results/"manifest.json",{"steps":[]})
    # the kaggle run leaves a done file next to the row folders
    records.write_json(results/"eval"/"qwen4b"/"objects"/"done.json",{"chunks":4})
    printed = run("untangle.analysis.checks",env,str(results),"--name","test")
    assert "saved notes against the notes inside the batch" in printed and "two passes of the same clean picture are identical" in printed
    assert "PASS: the edit inside the model is the editor's own output" in printed
