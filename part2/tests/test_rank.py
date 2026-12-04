import numpy as np
import torch

from tangle import model as qwen
from untangle import rows
from untangle import sae as autoencoder
from untangle.hooks import Editing
from untangle.rank import attribution


def test_attribution_matches_direct_ablation(processor,tiny,scene):
    """The first order gain of removing a slot matches the change in log probability when a small share of it is removed"""
    model,_ = tiny
    model.requires_grad_(False)
    first,pictures = scene
    row = first["rows"][2]
    torch.manual_seed(0)
    saes = {}
    for layer in [3,4]:
        sae = autoencoder.SAE(64,64,4,6)
        with torch.no_grad():
            # every clutter slot is switched on so each one moves the notes
            sae.enc_bias[64:] = 2.0
        saes[layer] = (sae,torch.zeros(64),0.5)
    prompt = qwen.prompt_text(processor,first["rows"][0]["question"],"apple:")
    end_id = qwen.end_token(model,processor)
    continuation = rows.continuation_of(processor,row,"apple:",end_id)
    inputs = qwen.batch_inputs(model,processor,prompt,[pictures[2]])
    positions = qwen.image_positions(model,inputs["input_ids"])
    gains,logp,nonfinite = attribution(model,saes,inputs,positions,continuation)
    assert nonfinite==0 and all(g.shape==(6,) for g in gains.values())
    # removing one percent of each slot so the first order term dominates
    share = 0.01
    edits = [(layer,slot) for layer in saes for slot in range(6)]
    batch = qwen.batch_inputs(model,processor,prompt,[pictures[2]]*(1+len(edits)))
    plan = [None]+[(0,autoencoder.SlotEdit(saes[l][0],saes[l][1],saes[l][2],[64+s],1-share),l) for l,s in edits]
    scored = rows.score_rows(model,batch,positions,continuation,lambda p:Editing(model,p,plan,3))
    assert abs(scored["logprob"][0]-logp)<1e-4
    direct = np.array(scored["logprob"][1:])-scored["logprob"][0]
    first_order = share*np.concatenate([gains[3],gains[4]])
    assert np.abs(first_order).max()>1e-4
    assert np.allclose(direct,first_order,rtol=0.1,atol=0.05*np.abs(first_order).max())
