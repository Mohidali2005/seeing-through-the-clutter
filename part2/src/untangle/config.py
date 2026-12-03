# part 2 runs the main model on the main dataset of part 1
MODEL = "qwen4b"
DATASET = "objects"

# the edit sits in the residual stream entering this decoder layer and the second choice is kept for the layer pick
LAYER = 16
ALT_LAYER = 20
# the ceiling rows give clean notes at one of these layers only to the untouched squares or to all squares
CEILING_LAYERS = [LAYER,ALT_LAYER]
# activations at this layer are compared with the means saved by part 1 for the first scenes
CHECK_LAYER = 18
CHECK_SCENES = 20

# the cross fit test splits the scenes outside validation into folds of equal size
FOLDS = 5
FOLD_SEED = 0
