from tangle.hooks import hidden_of
from tangle.hooks import parts_of
from tangle.hooks import with_hidden
from tangle.model import family_of


class Editing:
    """Give every edit row of a batch the image notes of its source row changed by its editor at one decoder layer"""

    def __init__(self,model,positions,rows,layer,keep=False):
        # rows has one entry per batch row and an edit row holds its source row and its editor and may name its own layer
        # an editor takes the source notes and the notes of row 0 and gives the new notes
        # gemma also feeds every layer an input built from the starting notes which this hook does not edit
        assert family_of(model)=="qwen","the edit hook is written for qwen"
        self.model = model
        self.positions = positions
        self.rows = rows
        self.layer = layer
        self.layers = [None if row is None else (row[2] if len(row)>2 else layer) for row in rows]
        self.last = max([l for l in self.layers if l is not None],default=-1)
        self.keep = keep
        self.kept = {}
        self.handles = []

    def before_layer(self,i):
        """Make the hook that copies the source notes before the edit layer and edits them at it"""
        def hook(module,args,kwargs):
            hidden = hidden_of(args,kwargs)
            # only the first pass over the prompt carries the image tokens and nothing changes after the last edit layer
            if hidden.shape[1]==1 or i>self.last:
                return None
            positions = self.positions.to(hidden.device)
            hidden = hidden.clone()
            for r,row in enumerate(self.rows):
                if row is None or i>self.layers[r]:
                    continue
                source,editor = row[:2]
                notes = hidden[source,positions]
                if i<self.layers[r]:
                    # copying the source notes exactly so the row carries no rounding of its own before the edit
                    hidden[r,positions] = notes
                    continue
                first = hidden[0,positions]
                out = editor(notes,first)
                assert out.shape==notes.shape and out.dtype==notes.dtype,"an editor must keep the shape and type of the notes"
                hidden[r,positions] = out
                if self.keep:
                    self.kept[r] = (notes.clone(),first.clone(),out.clone())
            return with_hidden(args,kwargs,hidden)
        return hook

    def __enter__(self):
        _,language = parts_of(self.model)
        for i,layer in enumerate(language.layers):
            self.handles.append(layer.register_forward_pre_hook(self.before_layer(i),with_kwargs=True))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:
            handle.remove()
        # the same hook is entered again for the scoring pass
        self.handles = []


class Gradients:
    """Keep the residual entering each chosen decoder layer so a backward pass leaves its gradient there"""

    def __init__(self,model,layers):
        self.model = model
        self.layers = sorted(layers)
        self.kept = {}
        self.handles = []

    def before_layer(self,i):
        """Make the hook that starts the graph at the first chosen layer and keeps the gradient at the others"""
        def hook(module,args,kwargs):
            hidden = hidden_of(args,kwargs)
            if i==self.layers[0]:
                # the model's weights are frozen so the graph starts here
                hidden = hidden.detach().requires_grad_(True)
                self.kept[i] = hidden
                return with_hidden(args,kwargs,hidden)
            hidden.retain_grad()
            self.kept[i] = hidden
            return None
        return hook

    def __enter__(self):
        _,language = parts_of(self.model)
        for i in self.layers:
            self.handles.append(language.layers[i].register_forward_pre_hook(self.before_layer(i),with_kwargs=True))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:
            handle.remove()
        self.handles = []
