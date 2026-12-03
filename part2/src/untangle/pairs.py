import numpy as np
import torch

# square types as the activation files store them
TYPE_NAMES = ["object","background","clutter"]
BACKGROUND = 1


def load_acts(folder,layer):
    """Join the activation chunks of one layer into arrays over scenes"""
    files = sorted(folder.glob("chunk_*.npz"))
    assert files,f"no activations in {folder}"
    parts = [np.load(f) for f in files]
    out = {"h":np.concatenate([p[f"h{layer}"] for p in parts])}
    for name in ["types","scene_id","split","versions"]:
        out[name] = np.concatenate([p[name] for p in parts])
    return out


def pairs(acts,scenes,device):
    """Pair every image token of the chosen scenes with the same square of the clean picture"""
    pick = np.flatnonzero(np.isin(acts["scene_id"],scenes))
    assert len(pick)==len(set(scenes)),"every chosen scene must have activations"
    h = torch.from_numpy(acts["h"][pick]).to(device)
    n,versions,tokens,width = h.shape
    # version 0 is the clean picture so its tokens pair with themselves and their leak is exactly 0
    return {
        "x":h.reshape(-1,width),
        "c":h[:,:1].expand(n,versions,tokens,width).reshape(-1,width),
        "type":torch.from_numpy(acts["types"][pick].astype(np.int64)).to(device).reshape(-1),
        "version":torch.arange(versions,device=device).view(1,versions,1).expand(n,versions,tokens).reshape(-1),
        "scene":torch.as_tensor(acts["scene_id"][pick],device=device).view(n,1,1).expand(n,versions,tokens).reshape(-1),
        "names":[str(v) for v in acts["versions"][pick[0]]],
    }


def batches(n,size,generator=None):
    """Split the indices of n pairs into batches in order or shuffled"""
    order = torch.randperm(n,generator=generator) if generator is not None else torch.arange(n)
    return order.split(size)


def normaliser(x,size=8192):
    """The mean of the tokens and the scale that brings their mean distance from it to the square root of the width"""
    mean = sum(x[i].float().sum(0) for i in batches(len(x),size))/len(x)
    distance = sum((x[i].float()-mean).norm(dim=-1).sum() for i in batches(len(x),size))/len(x)
    return mean,float(x.shape[1]**0.5/distance)


def leak_table(p,size=8192):
    """Leak size per version and square type and each type's share of the squared leak over the cluttered tokens"""
    sums = {}
    for i in batches(len(p["x"]),size):
        x = p["x"][i].float()
        c = p["c"][i].float()
        leak = x-c
        energy = leak.pow(2).sum(-1)
        cos = torch.nn.functional.cosine_similarity(x,c,dim=-1)
        for v in p["version"][i].unique().tolist():
            for t in p["type"][i].unique().tolist():
                pick = (p["version"][i]==v)&(p["type"][i]==t)
                if not pick.any():
                    continue
                s = sums.setdefault((v,t),[0,0.0,0.0,0.0])
                s[0] += int(pick.sum())
                s[1] += float(energy[pick].sum())
                s[2] += float(leak[pick].norm(dim=-1).sum())
                s[3] += float((1-cos[pick]).sum())
    total = sum(s[1] for (v,t),s in sums.items() if v>0)
    rows = []
    for (v,t),s in sorted(sums.items()):
        rows.append({"version":p["names"][v],"type":TYPE_NAMES[t],"tokens":s[0],"mean_sq_leak":s[1]/s[0],"mean_leak":s[2]/s[0],
                     "mean_one_minus_cos":s[3]/s[0],"energy_share":s[1]/total if v>0 else 0.0})
    return rows


def type_weights(p,size=8192):
    """Weights that give object background and clutter squares one third each of the squared leak of the cluttered tokens"""
    energy = torch.zeros(len(TYPE_NAMES),dtype=torch.float64)
    for i in batches(len(p["x"]),size):
        leak = (p["x"][i].float()-p["c"][i].float()).pow(2).sum(-1).double().cpu()
        energy.index_add_(0,p["type"][i].cpu(),leak)
    assert (energy>0).all(),"every square type needs some leak"
    return (energy.sum()/len(TYPE_NAMES)/energy).float()
