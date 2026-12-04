import torch

from untangle import config


class Editor:
    """An edit that subtracts a predicted leak from the notes in full precision and keeps their type"""

    def __call__(self,notes,clean):
        h = notes.float()
        return (h-self.delta(h)).to(notes.dtype)


class Nothing:
    """The edit that changes nothing so its row must equal the plain row exactly"""

    def __call__(self,notes,clean):
        return notes


class Oracle:
    """The edit that gives every image token its clean twin which is the best any edit at this layer can do"""

    def __call__(self,notes,clean):
        return clean


class Ablate(Editor):
    """Linear editor a which ablates the top leak directions of the notes to the clean mean"""

    def __init__(self,directions,clean_mean):
        self.directions = directions
        self.clean_mean = clean_mean

    def delta(self,h):
        u = self.directions.to(h.device)
        return ((h-self.clean_mean.to(h.device))@u)@u.T

    def state(self):
        return {"kind":"ablate","directions":self.directions.cpu(),"clean_mean":self.clean_mean.cpu()}


class Ridge(Editor):
    """Linear editor b which predicts the leak with a reduced rank ridge regression"""

    def __init__(self,weight,bias,mean,scale):
        self.weight = weight
        self.bias = bias
        self.mean = mean
        self.scale = scale

    def delta(self,h):
        x = (h-self.mean.to(h.device))*self.scale
        return (x@self.weight.to(h.device).T+self.bias.to(h.device))/self.scale

    def state(self):
        return {"kind":"ridge","weight":self.weight.cpu(),"bias":self.bias.cpu(),"mean":self.mean.cpu(),"scale":self.scale}


class MLP(Editor):
    """The denoiser which predicts the leak with a two layer network"""

    def __init__(self,net,mean,scale):
        self.net = net
        self.mean = mean
        self.scale = scale

    def delta(self,h):
        self.net.to(h.device)
        return self.net((h-self.mean.to(h.device))*self.scale)/self.scale

    def state(self):
        return {"kind":"mlp","net":{k:v.cpu() for k,v in self.net.state_dict().items()},"mean":self.mean.cpu(),"scale":self.scale}


class Random(Editor):
    """A control that moves every token as far as another editor would but in a random direction"""

    def __init__(self,base,seed):
        self.base = base
        self.seed = seed

    def delta(self,h):
        size = self.base.delta(h).norm(dim=-1,keepdim=True)
        generator = torch.Generator(device=h.device).manual_seed(self.seed)
        direction = torch.randn(h.shape,generator=generator,device=h.device,dtype=h.dtype)
        return direction/direction.norm(dim=-1,keepdim=True)*size


class Only(Editor):
    """Another editor's edit made only on the chosen image tokens so the others keep their notes"""

    def __init__(self,base,keep):
        self.base = base
        self.keep = keep

    def delta(self,h):
        return self.base.delta(h)*self.keep.to(h.device)[:,None].to(h.dtype)


def mlp_net(width):
    """The two layer network of the denoiser whose last layer starts at zero so it starts as no edit"""
    net = torch.nn.Sequential(torch.nn.Linear(width,config.MLP_HIDDEN),torch.nn.GELU(),torch.nn.Linear(config.MLP_HIDDEN,width))
    torch.nn.init.zeros_(net[2].weight)
    torch.nn.init.zeros_(net[2].bias)
    return net


def load(path):
    """Load a saved editor"""
    state = torch.load(path,weights_only=True)
    if state["kind"]=="ablate":
        return Ablate(state["directions"],state["clean_mean"])
    if state["kind"]=="ridge":
        return Ridge(state["weight"],state["bias"],state["mean"],state["scale"])
    assert state["kind"]=="mlp",f"unknown editor {state['kind']}"
    net = mlp_net(state["mean"].shape[0])
    net.load_state_dict(state["net"])
    return MLP(net.eval(),state["mean"],state["scale"])
