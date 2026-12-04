import torch

from tangle import data
from tangle import hooks
from tangle import model as qwen
from untangle import editors
from untangle import fitting
from untangle.hooks import Editing
from untangle.pairs import normaliser
from untangle.pairs import type_weights


def test_edit_rows_take_the_right_notes(processor,tiny,scene):
    """An edit row copies its source before the layer and gets its editor's notes at the layer"""
    model,_ = tiny
    first,pictures = scene
    row = first["rows"][2]
    m = data.masks(pictures[0],pictures[2],data.objects_of(row))
    parts = {"object":m["object"],"background":m["background"],"clutter":m["clutter"]}
    layer = 3
    names = ["clean","cluttered","nothing","oracle","shift","cut_all"]
    shift = lambda notes,clean:(notes.float()+1).to(notes.dtype)
    edits = [None,None,(1,editors.Nothing()),(1,editors.Oracle()),(1,shift),None]
    plans = [None]*5+[{"when":layer,"object":0,"background":0,"clutter":0}]
    prompt = qwen.prompt_text(processor,first["rows"][0]["question"],"apple:")
    inputs = qwen.batch_inputs(model,processor,prompt,[pictures[0]]+[pictures[2]]*(len(names)-1))
    positions = qwen.image_positions(model,inputs["input_ids"])
    edit = Editing(model,positions,edits,layer,keep=True)
    with edit,hooks.Surgery(model,positions,plans,parts,seed=1),hooks.Recorder(model,positions,len(names)) as rec,torch.no_grad():
        logits = model(**inputs,logits_to_keep=4).logits
    r = {n:i for i,n in enumerate(names)}
    for k in range(layer):
        for name in ["nothing","oracle","shift"]:
            assert torch.equal(rec.llm[k][r[name]],rec.llm[k][1])
    assert torch.equal(rec.llm[layer][r["nothing"]],rec.llm[layer][1])
    assert torch.equal(rec.llm[layer][r["oracle"]],rec.llm[layer][0])
    assert torch.equal(rec.llm[layer][r["shift"]],rec.llm[layer][1]+1)
    # the oracle edit is part 1's swap with clean notes on every square at the same layer
    # exactly up to the layer and then up to the rounding of each row's place in the cpu batch
    for k in range(len(rec.llm)):
        if k<=layer:
            assert torch.equal(rec.llm[k][r["oracle"]],rec.llm[k][r["cut_all"]])
        else:
            assert torch.allclose(rec.llm[k][r["oracle"]],rec.llm[k][r["cut_all"]],atol=1e-5)
    assert torch.allclose(logits[r["nothing"]],logits[1],atol=1e-5)
    assert torch.allclose(logits[r["oracle"]],logits[r["cut_all"]],atol=1e-5)
    assert not torch.allclose(logits[r["shift"]],logits[1],atol=1e-5)
    # the notes kept inside the hook give back the edit when the editor runs on them offline
    notes,first,edited = edit.kept[r["shift"]]
    assert torch.equal(notes,rec.llm[layer][1]) and torch.equal(first,rec.llm[layer][0]) and torch.equal(edited,shift(notes,None))


def synthetic_pairs(n=4000,width=32,seed=0):
    """Clean tokens in one half of the space and a leak along one direction outside it"""
    g = torch.Generator().manual_seed(seed)
    clean = torch.zeros(n,width)
    clean[:,:16] = torch.randn(n,16,generator=g)+2
    leak = torch.zeros(n,width)
    leak[:,20] = 3*torch.randn(n,generator=g)
    clean_types = torch.randint(0,2,(n,),generator=g)
    clutter_types = torch.randint(0,3,(n,),generator=g)
    return {
        "x":torch.cat([clean+leak,clean]).half(),
        "c":torch.cat([clean,clean]).half(),
        "type":torch.cat([clutter_types,clean_types]),
        "version":torch.cat([torch.ones(n,dtype=torch.long),torch.zeros(n,dtype=torch.long)]),
    }


def test_editors_recover_a_known_leak():
    """The linear editors find a leak that lies along one direction and leave clean tokens alone"""
    train = synthetic_pairs(seed=0)
    val = synthetic_pairs(seed=1)
    type_weight = type_weights(train)
    weights = type_weight[train["type"]]
    val_weights = type_weight[val["type"]]
    # each square type carries the same share of the weighted squared leak
    leak = (train["x"].float()-train["c"].float()).pow(2).sum(-1)
    shares = torch.stack([(weights*leak)[train["type"]==t].sum() for t in range(3)])
    assert torch.allclose(shares,shares.mean().expand(3),rtol=1e-4)
    mean,scale = normaliser(train["x"])
    nothing_loss,nothing_clean = fitting.leak_loss(editors.Ridge(torch.zeros(32,32),torch.zeros(32),mean,scale),val,val_weights,scale)
    assert nothing_loss>0.1 and nothing_clean==0
    ablate = dict(fitting.fit_ablate(train,weights))
    loss,clean_edit = fitting.leak_loss(ablate["k=1"],val,val_weights,scale)
    assert loss<1e-4*nothing_loss and clean_edit<1e-2
    ridge = dict(fitting.fit_ridge(train,weights,mean,scale))
    loss,clean_edit = fitting.leak_loss(ridge["rank=16 strength=0.001"],val,val_weights,scale)
    assert loss<1e-2*nothing_loss and clean_edit<0.05
    mlp,epochs,history = fitting.fit_mlp(train,weights,val,val_weights,mean,scale)
    assert epochs>=1 and min(history)<nothing_loss


def test_saved_editors_load_back(tmp_path):
    """An editor saved and loaded again gives the same edit"""
    train = synthetic_pairs()
    weights = type_weights(train)[train["type"]]
    mean,scale = normaliser(train["x"])
    h = train["x"][:50]
    for name,editor in [fitting.fit_ablate(train,weights)[0],fitting.fit_ridge(train,weights,mean,scale)[0],("mlp",fitting.fit_mlp(train,weights,train,weights,mean,scale,epochs=1)[0])]:
        torch.save(editor.state(),tmp_path/"e.pt")
        again = editors.load(tmp_path/"e.pt")
        assert torch.equal(again(h,None),editor(h,None)),name


def test_rows_with_their_own_layers(processor,tiny,scene):
    """Edit rows of one batch at different layers each copy their source up to their own layer and change it there"""
    model,_ = tiny
    first,pictures = scene
    prompt = qwen.prompt_text(processor,first["rows"][0]["question"],"apple:")
    inputs = qwen.batch_inputs(model,processor,prompt,[pictures[0]]+[pictures[2]]*3)
    positions = qwen.image_positions(model,inputs["input_ids"])
    plus = lambda size:(lambda notes,clean:(notes.float()+size).to(notes.dtype))
    edit = Editing(model,positions,[None,None,(1,plus(1),3),(1,plus(2),4)],3)
    with edit,hooks.Recorder(model,positions,4) as rec,torch.no_grad():
        model(**inputs,logits_to_keep=1)
    for k in range(3):
        assert torch.equal(rec.llm[k][2],rec.llm[k][1]) and torch.equal(rec.llm[k][3],rec.llm[k][1])
    assert torch.equal(rec.llm[3][2],rec.llm[3][1]+1)
    assert torch.equal(rec.llm[3][3],rec.llm[3][1])
    assert torch.equal(rec.llm[4][3],rec.llm[4][1]+2)
    assert not torch.allclose(rec.llm[4][2],rec.llm[4][1],atol=1e-5)
