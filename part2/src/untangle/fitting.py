import copy

import torch

from untangle import config
from untangle import editors
from untangle.pairs import BACKGROUND
from untangle.pairs import batches

SIZE = 8192


def leak_loss(editor,p,weights,scale):
    """Weighted mean squared error of an editor's leak in the normalised space and its mean edit on clean tokens"""
    total = 0.0
    weight = 0.0
    clean_edit = 0.0
    clean_count = 0
    width = p["x"].shape[1]
    with torch.no_grad():
        for i in batches(len(p["x"]),SIZE):
            h = p["x"][i].float()
            delta = editor.delta(h)
            error = ((h-p["c"][i].float()-delta)*scale).pow(2).sum(-1)/width
            total += float((weights[i]*error).sum())
            weight += float(weights[i].sum())
            clean = p["version"][i]==0
            clean_edit += float(delta[clean].norm(dim=-1).sum())
            clean_count += int(clean.sum())
    return total/weight,clean_edit/clean_count


def quiet_reference(p):
    """Mean leak of the cluttered background tokens which sets how small an edit of clean tokens must stay"""
    total = 0.0
    count = 0
    for i in batches(len(p["x"]),SIZE):
        pick = (p["version"][i]>0)&(p["type"][i]==BACKGROUND)
        total += float((p["x"][i][pick].float()-p["c"][i][pick].float()).norm(dim=-1).sum())
        count += int(pick.sum())
    return total/count


def fit_ablate(p,weights):
    """Linear editor a for every k: the top leak directions ablated to the mean of the clean tokens"""
    width = p["x"].shape[1]
    covariance = torch.zeros(width,width,dtype=torch.float64,device=p["x"].device)
    clean_sum = torch.zeros(width,dtype=torch.float64,device=p["x"].device)
    clean_count = 0
    for i in batches(len(p["x"]),SIZE):
        leak = p["x"][i].float()-p["c"][i].float()
        covariance += (leak.T@(leak*weights[i][:,None])).double()
        clean = p["version"][i]==0
        clean_sum += p["x"][i][clean].float().sum(0).double()
        clean_count += int(clean.sum())
    values,vectors = torch.linalg.eigh(covariance)
    # eigh sorts from small to large so the top directions are the last columns
    top = vectors.flip(1).float()
    clean_mean = (clean_sum/clean_count).float()
    return [(f"k={k}",editors.Ablate(top[:,:k].contiguous(),clean_mean)) for k in config.ABLATE_K if k<=width]


def fit_ridge(p,weights,mean,scale):
    """Linear editor b for every rank and strength: a reduced rank ridge regression of the leak on the notes"""
    width = p["x"].shape[1]
    device = p["x"].device
    sums = {"w":0.0,"x":torch.zeros(width,dtype=torch.float64,device=device),"y":torch.zeros(width,dtype=torch.float64,device=device),
            "xx":torch.zeros(width,width,dtype=torch.float64,device=device),"yx":torch.zeros(width,width,dtype=torch.float64,device=device)}
    for i in batches(len(p["x"]),SIZE):
        x = (p["x"][i].float()-mean)*scale
        y = (p["x"][i].float()-p["c"][i].float())*scale
        w = weights[i][:,None]
        sums["w"] += float(weights[i].sum())
        sums["x"] += (x*w).sum(0).double()
        sums["y"] += (y*w).sum(0).double()
        sums["xx"] += (x.T@(x*w)).double()
        sums["yx"] += (y.T@(x*w)).double()
    x_bar = sums["x"]/sums["w"]
    y_bar = sums["y"]/sums["w"]
    gram = sums["xx"]/sums["w"]-torch.outer(x_bar,x_bar)
    cross = sums["yx"]/sums["w"]-torch.outer(y_bar,x_bar)
    out = []
    for strength in config.RIDGE_STRENGTHS:
        ridge = gram+strength*torch.trace(gram)/width*torch.eye(width,dtype=torch.float64,device=device)
        full = torch.linalg.solve(ridge,cross.T).T
        # keeping the directions that carry most of the fitted leak
        _,vectors = torch.linalg.eigh(full@gram@full.T)
        vectors = vectors.flip(1)
        for rank in config.RIDGE_RANKS:
            if rank>width:
                continue
            v = vectors[:,:rank]
            weight = v@(v.T@full)
            bias = y_bar-weight@x_bar
            out.append((f"rank={rank} strength={strength:g}",editors.Ridge(weight.float(),bias.float(),mean,scale)))
    return out


def fit_mlp(p,weights,val,val_weights,mean,scale,seed=0,epochs=None):
    """The denoiser trained on the weighted leak with early stopping on validation unless the epochs are given"""
    width = p["x"].shape[1]
    device = p["x"].device
    torch.manual_seed(seed)
    net = editors.mlp_net(width).to(device)
    optimiser = torch.optim.Adam(net.parameters(),lr=config.MLP_LR)
    editor = editors.MLP(net,mean,scale)
    generator = torch.Generator().manual_seed(seed)
    best = (float("inf"),0,copy.deepcopy(net.state_dict()))
    history = []
    for epoch in range(1,(epochs or config.MAX_EPOCHS)+1):
        net.train()
        for i in batches(len(p["x"]),config.BATCH,generator):
            x = (p["x"][i].float()-mean)*scale
            y = (p["x"][i].float()-p["c"][i].float())*scale
            loss = (weights[i]*(net(x)-y).pow(2).sum(-1)).sum()/weights[i].sum()/width
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        net.eval()
        if epochs is not None:
            continue
        score,_ = leak_loss(editor,val,val_weights,scale)
        history.append(score)
        if score<best[0]:
            best = (score,epoch,copy.deepcopy(net.state_dict()))
        if epoch-best[1]>=config.PATIENCE:
            break
    if epochs is None:
        net.load_state_dict(best[2])
    return editor,(epochs or best[1]),history
