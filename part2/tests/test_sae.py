import torch

from untangle import config
from untangle import fitting
from untangle import sae as autoencoder
from untangle.pairs import normaliser
from untangle.pairs import type_weights


def sparse_pairs(n=4000,width=32,seed=0):
    """Clean tokens in one half of the space and a leak made of a few fixed directions in the other half"""
    g = torch.Generator().manual_seed(seed)
    fixed = torch.Generator().manual_seed(99)
    directions = torch.zeros(4,width)
    directions[:,16:] = torch.randn(4,16,generator=fixed)
    directions = directions/directions.norm(dim=1,keepdim=True)
    clean = torch.zeros(n,width)
    clean[:,:16] = torch.randn(n,16,generator=g)+1
    # every cluttered token carries one of the leak directions with a positive size
    which = torch.randint(0,4,(n,),generator=g)
    size = 2+torch.rand(n,generator=g)*2
    leak = directions[which]*size[:,None]
    clean_types = torch.randint(0,2,(n,),generator=g)
    clutter_types = torch.randint(0,3,(n,),generator=g)
    return {
        "x":torch.cat([clean+leak,clean]).half(),
        "c":torch.cat([clean,clean]).half(),
        "type":torch.cat([clutter_types,clean_types]),
        "version":torch.cat([torch.ones(n,dtype=torch.long),torch.zeros(n,dtype=torch.long)]),
    }


def test_no_slot_switched_off_gives_the_notes_back():
    """With nothing switched off the edit returns the notes exactly and alpha scales the edit"""
    torch.manual_seed(0)
    sae = autoencoder.SAE(32,64,4,8)
    mean = torch.randn(32)
    scale = 0.7
    h = torch.randn(10,32).half()
    assert torch.equal(autoencoder.SlotEdit(sae,mean,scale,[],0)(h,None),h)
    full = autoencoder.SlotEdit(sae,mean,scale,autoencoder.clutter_slots(sae),0)
    _,clutter,_ = sae.codes((h.float()-mean)*scale)
    assert torch.allclose(full.delta(h.float()),sae.clutter_out(clutter)/scale,atol=1e-6)
    half = autoencoder.SlotEdit(sae,mean,scale,autoencoder.clutter_slots(sae),0.5)
    assert torch.allclose(half.delta(h.float()),0.5*full.delta(h.float()),atol=1e-6)
    reverse = autoencoder.SlotEdit(sae,mean,scale,autoencoder.clutter_slots(sae),-0.5)
    assert torch.allclose(reverse.delta(h.float()),1.5*full.delta(h.float()),atol=1e-6)


def test_partitioned_sae_learns_a_sparse_leak(monkeypatch):
    """The clutter block explains a leak made of a few directions and stays nearly silent on clean tokens"""
    monkeypatch.setattr(config,"SAE_LR",3e-3)
    monkeypatch.setattr(config,"SAE_K",4)
    monkeypatch.setattr(config,"MAX_EPOCHS",10)
    train = sparse_pairs(seed=0)
    val = sparse_pairs(seed=1)
    type_weight = type_weights(train)
    weights = type_weight[train["type"]]
    val_weights = type_weight[val["type"]]
    mean,scale = normaliser(train["x"])
    setting = {"name":"part8","task":64,"clutter":8,"l1":1e-3}
    sae,epochs,history = autoencoder.train(train,weights,val,val_weights,mean,scale,setting,batch=256)
    nothing,_ = fitting.leak_loss(autoencoder.SlotEdit(sae,mean,scale,[],0),val,val_weights,scale)
    numbers = autoencoder.describe(sae,val,val_weights,mean,scale)
    assert epochs>=1 and len(history)>=epochs
    assert numbers["val_leak_loss"]<0.1*nothing
    assert numbers["clutter_l1_clean"]<0.05*numbers["clutter_l1_cluttered"]
    assert numbers["leak_explained_background"]>0.8
    means = autoencoder.slot_means(sae,val,mean,scale)
    clutter = slice(sae.task,sae.task+sae.clutter)
    assert (means["cluttered"][clutter]>=means["clean"][clutter]).all()


def test_plain_sae_rebuilds_and_loads_back(monkeypatch,tmp_path):
    """The plain autoencoder rebuilds the tokens better after training and a saved one gives the same edit"""
    monkeypatch.setattr(config,"SAE_LR",3e-3)
    monkeypatch.setattr(config,"SAE_K",4)
    monkeypatch.setattr(config,"MAX_EPOCHS",10)
    train = sparse_pairs(seed=0)
    val = sparse_pairs(seed=1)
    weights = type_weights(train)[train["type"]]
    mean,scale = normaliser(train["x"])
    setting = {"name":"plain64","task":64,"clutter":0,"l1":0.0}
    untrained = autoencoder.train(train,weights,val,weights,mean,scale,setting,epochs=1,batch=100000)[0]
    sae,epochs,history = autoencoder.train(train,weights,val,weights,mean,scale,setting,batch=256)
    assert autoencoder.score(sae,val,weights,mean,scale)<0.5*autoencoder.score(untrained,val,weights,mean,scale)
    torch.save(autoencoder.state(sae,mean,scale,setting,epochs),tmp_path/"plain.pt")
    again,saved = autoencoder.load(tmp_path/"plain.pt")
    assert saved["epochs"]==epochs and saved["setting"]==setting
    h = val["x"][:50]
    edit = autoencoder.SlotEdit(sae,mean,scale,[0,3,5],0.5)
    assert torch.equal(autoencoder.SlotEdit(again,saved["mean"],saved["scale"],[0,3,5],0.5)(h,None),edit(h,None))
