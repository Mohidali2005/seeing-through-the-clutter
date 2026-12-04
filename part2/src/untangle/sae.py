import math

import torch

from untangle import config
from untangle.editors import Editor
from untangle.fitting import leak_loss
from untangle.pairs import TYPE_NAMES
from untangle.pairs import batches

SIZE = 8192


class SAE(torch.nn.Module):
    """A sparse autoencoder whose first slots form a topk task block and whose last slots form a relu clutter block"""

    def __init__(self,width,task,k,clutter=0):
        super().__init__()
        self.task = task
        self.k = k
        self.clutter = clutter
        decoder = torch.randn(width,task+clutter)
        decoder = decoder/decoder.norm(dim=0,keepdim=True)
        # every decoder column has unit length and the encoder starts as the decoder turned over
        self.decoder = torch.nn.Parameter(decoder)
        self.encoder = torch.nn.Parameter(decoder.T.clone())
        self.enc_bias = torch.nn.Parameter(torch.zeros(task+clutter))
        self.dec_bias = torch.nn.Parameter(torch.zeros(width))

    def codes(self,x):
        """The task code the clutter code and the activations before either block's rule"""
        a = (x-self.dec_bias)@self.encoder.T+self.enc_bias
        top = a[:,:self.task].topk(self.k,dim=-1)
        task = torch.zeros_like(a[:,:self.task]).scatter(1,top.indices,top.values.relu())
        return task,a[:,self.task:].relu(),a

    def task_out(self,z):
        """The notes the task block rebuilds"""
        return z@self.decoder[:,:self.task].T+self.dec_bias

    def clutter_out(self,z):
        """The leak the clutter block predicts"""
        return z@self.decoder[:,self.task:].T

    def unit_columns(self):
        """Bring every decoder column back to unit length after a step"""
        with torch.no_grad():
            self.decoder /= self.decoder.norm(dim=0,keepdim=True)


class SlotEdit(Editor):
    """Switch off chosen slots of an autoencoder keeping the share alpha of each and everything it does not explain"""

    def __init__(self,sae,mean,scale,slots,alpha):
        self.sae = sae
        self.mean = mean
        self.scale = scale
        # slots count over the whole code so a clutter slot i is task plus i
        self.slots = torch.as_tensor(list(slots),dtype=torch.long)
        self.alpha = alpha

    def delta(self,h):
        self.sae.to(h.device)
        task,clutter,_ = self.sae.codes((h-self.mean.to(h.device))*self.scale)
        slots = self.slots.to(h.device)
        z = torch.cat([task,clutter],1)[:,slots]
        return ((1-self.alpha)*z)@self.sae.decoder[:,slots].T/self.scale


def clutter_slots(sae):
    """Every clutter slot counted over the whole code"""
    return range(sae.task,sae.task+sae.clutter)


def aux_loss(sae,a,error,dead):
    """Error of the clean notes rebuilt by the strongest dead task slots"""
    n = int(dead.sum())
    if n==0:
        return torch.zeros(len(a),device=a.device)
    pre = a[:,:sae.task].masked_fill(~dead,float("-inf"))
    top = pre.topk(min(config.SAE_AUX_K,n),dim=-1)
    z = torch.zeros_like(pre).scatter(1,top.indices,top.values.relu())
    return (error-z@sae.decoder[:,:sae.task].T).pow(2).sum(-1)/error.shape[1]


def batch_loss(sae,x,c,w,l1,lam_inv,dead):
    """The loss of one batch of pairs and the task slots that fired in it"""
    width = x.shape[1]
    if sae.clutter==0:
        # the plain autoencoder rebuilds every token it is given
        task,_,a = sae.codes(x)
        error = x-sae.task_out(task)
        loss = error.pow(2).sum(-1)/width+config.SAE_LAMBDA_AUX*aux_loss(sae,a,error.detach(),dead)
        return loss.mean(),(task>0).any(0)
    task_c,_,a_c = sae.codes(c)
    task_x,clutter_x,_ = sae.codes(x)
    error = c-sae.task_out(task_c)
    leak = (x-c-sae.clutter_out(clutter_x)).pow(2).sum(-1)/width
    # the clean side of the invariance is a fixed target
    inv = (task_x-task_c.detach()).pow(2).sum(-1)/width
    loss = error.pow(2).sum(-1)/width+w*leak+l1*clutter_x.sum(-1)+lam_inv*inv+config.SAE_LAMBDA_AUX*aux_loss(sae,a_c,error.detach(),dead)
    return loss.mean(),(task_c>0).any(0)|(task_x>0).any(0)


def score(sae,val,val_weights,mean,scale):
    """The validation number early stopping and the choice use: the leak loss of the full clutter edit or the rebuild error"""
    if sae.clutter:
        return leak_loss(SlotEdit(sae,mean,scale,clutter_slots(sae),0),val,val_weights,scale)[0]
    total = 0.0
    with torch.no_grad():
        for i in batches(len(val["x"]),SIZE):
            x = (val["x"][i].float()-mean)*scale
            task,_,_ = sae.codes(x)
            total += float((x-sae.task_out(task)).pow(2).sum())
    return total/len(val["x"])/val["x"].shape[1]


def train(p,weights,val,val_weights,mean,scale,setting,seed=0,epochs=None,batch=None):
    """Train one autoencoder of the grid with early stopping on validation unless the epochs are given"""
    width = p["x"].shape[1]
    device = p["x"].device
    torch.manual_seed(seed)
    sae = SAE(width,setting["task"],config.SAE_K,setting["clutter"]).to(device)
    optimiser = torch.optim.Adam(sae.parameters(),lr=config.SAE_LR)
    generator = torch.Generator().manual_seed(seed)
    size = batch or config.BATCH
    warmup = config.SAE_INV_WARMUP*math.ceil(len(p["x"])/size)*config.MAX_EPOCHS
    # steps since each task slot last fired
    since = torch.zeros(setting["task"],device=device)
    best = (float("inf"),0,None)
    history = []
    step = 0
    for epoch in range(1,(epochs or config.MAX_EPOCHS)+1):
        sae.train()
        for i in batches(len(p["x"]),size,generator):
            x = (p["x"][i].float()-mean)*scale
            c = (p["c"][i].float()-mean)*scale
            lam_inv = config.SAE_LAMBDA_INV*min(max((step-warmup)/warmup,0.0),1.0)
            loss,fired = batch_loss(sae,x,c,weights[i],setting["l1"],lam_inv,since>=config.SAE_DEAD_STEPS)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            sae.unit_columns()
            since += 1
            since[fired] = 0
            step += 1
        sae.eval()
        if epochs is not None:
            continue
        value = score(sae,val,val_weights,mean,scale)
        history.append(value)
        if value<best[0]:
            best = (value,epoch,{k:v.detach().cpu().clone() for k,v in sae.state_dict().items()})
        if epoch-best[1]>=config.PATIENCE:
            break
    if epochs is None:
        sae.load_state_dict(best[2])
    return sae,(epochs or best[1]),history


def slot_means(sae,p,mean,scale):
    """Mean activation of every slot on the tokens of cluttered pictures and on the tokens of clean pictures"""
    sums = {"cluttered":0.0,"clean":0.0}
    counts = {"cluttered":0,"clean":0}
    with torch.no_grad():
        for i in batches(len(p["x"]),SIZE):
            task,clutter,_ = sae.codes((p["x"][i].float()-mean)*scale)
            z = torch.cat([task,clutter],1)
            clean = p["version"][i]==0
            sums["clean"] += z[clean].sum(0)
            sums["cluttered"] += z[~clean].sum(0)
            counts["clean"] += int(clean.sum())
            counts["cluttered"] += int((~clean).sum())
    return {name:(sums[name]/counts[name]).cpu() for name in sums}


def describe(sae,val,val_weights,mean,scale):
    """Validation numbers of one autoencoder: rebuild error dead slots clutter activity and leak explained by square type"""
    width = val["x"].shape[1]
    sums = {"clean_error":0.0,"clean_size":0.0,"clean_l1":0.0,"clean_active":0.0,"cluttered_l1":0.0,"inv":0.0}
    leak = {t:[0.0,0.0] for t in range(len(TYPE_NAMES))}
    fired = torch.zeros(sae.task+sae.clutter,dtype=torch.bool,device=val["x"].device)
    n_clean = 0
    n_cluttered = 0
    with torch.no_grad():
        for i in batches(len(val["x"]),SIZE):
            x = (val["x"][i].float()-mean)*scale
            c = (val["c"][i].float()-mean)*scale
            task,clutter,_ = sae.codes(x)
            fired |= (torch.cat([task,clutter],1)>0).any(0)
            clean = val["version"][i]==0
            n_clean += int(clean.sum())
            n_cluttered += int((~clean).sum())
            sums["clean_error"] += float((x-sae.task_out(task))[clean].pow(2).sum())
            sums["clean_size"] += float(x[clean].pow(2).sum())
            if not sae.clutter:
                continue
            sums["clean_l1"] += float(clutter[clean].sum())
            sums["clean_active"] += float((clutter[clean]>0).any(1).sum())
            sums["cluttered_l1"] += float(clutter[~clean].sum())
            task_c,_,_ = sae.codes(c)
            sums["inv"] += float((task-task_c)[~clean].pow(2).sum())
            truth = x-c
            left = truth-sae.clutter_out(clutter)
            for t in leak:
                pick = (~clean)&(val["type"][i]==t)
                leak[t][0] += float(left[pick].pow(2).sum())
                leak[t][1] += float(truth[pick].pow(2).sum())
    out = {"val_score":score(sae,val,val_weights,mean,scale),"clean_error":sums["clean_error"]/n_clean/width,
           "clean_left":sums["clean_error"]/sums["clean_size"],"dead_task":float((~fired[:sae.task]).float().mean())}
    if sae.clutter:
        loss,clean_edit = leak_loss(SlotEdit(sae,mean,scale,clutter_slots(sae),0),val,val_weights,scale)
        out.update({"val_leak_loss":loss,"clean_edit":clean_edit,"dead_clutter":float((~fired[sae.task:]).float().mean()),
                    "clutter_l1_clean":sums["clean_l1"]/n_clean,"clutter_active_clean":sums["clean_active"]/n_clean,
                    "clutter_l1_cluttered":sums["cluttered_l1"]/n_cluttered,"inv":sums["inv"]/n_cluttered/width})
        for t,(left,total) in leak.items():
            out[f"leak_explained_{TYPE_NAMES[t]}"] = 1-left/total if total>0 else float("nan")
    return out


def state(sae,mean,scale,setting,epochs):
    """Everything needed to rebuild a trained autoencoder"""
    return {"kind":"sae","setting":setting,"epochs":epochs,"k":sae.k,"weights":{k:v.cpu() for k,v in sae.state_dict().items()},
            "mean":mean.cpu(),"scale":scale}


def load(path):
    """Load a saved autoencoder with its normalisation and setting"""
    saved = torch.load(path,weights_only=True)
    assert saved["kind"]=="sae",f"{path} is not an autoencoder"
    sae = SAE(saved["mean"].shape[0],saved["setting"]["task"],saved["k"],saved["setting"]["clutter"])
    sae.load_state_dict(saved["weights"])
    return sae.eval(),saved
