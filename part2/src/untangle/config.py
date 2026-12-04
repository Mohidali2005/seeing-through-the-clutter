import os

# part 2 runs the main model on the main dataset of part 1
MODEL = "qwen4b"
DATASET = "objects"

# the edit sits in the residual stream entering this decoder layer and the second choice is kept for the layer pick
# the cpu tests use a tiny model with fewer layers so they set their own layers through these variables
LAYER = int(os.environ.get("UNTANGLE_LAYER","16"))
ALT_LAYER = int(os.environ.get("UNTANGLE_ALT_LAYER","20"))
# activations at this layer are compared with the means saved by part 1 for the first scenes
CHECK_LAYER = int(os.environ.get("UNTANGLE_CHECK_LAYER","18"))
CHECK_SCENES = 20
# the notes inside a batch may differ from the saved ones by this share from rounding while one layer moves them far more
INPUT_GAP = 3e-2

# the ceiling rows give clean notes at one of these layers only to the untouched squares or to all squares
CEILING_LAYERS = [LAYER,ALT_LAYER]
# the activations kept for the editors
ACT_LAYERS = [LAYER,ALT_LAYER]

# the cross fit test splits the scenes outside validation into folds of equal size
FOLDS = 5
FOLD_SEED = 0

# settings each cheap editor chooses from on validation
ABLATE_K = [1,4,16,64]
RIDGE_RANKS = [16,64,256]
# ridge strength as a share of the mean variance of the normalised notes
RIDGE_STRENGTHS = [1e-3,1e-2,1e-1]
MLP_HIDDEN = 2048
MLP_LR = 1e-4
# training of every network editor
BATCH = 4096
MAX_EPOCHS = 50
PATIENCE = 3
# an editor is quiet when its mean edit on clean tokens is below this share of the mean leak on cluttered background tokens
QUIET = 0.05

# the rows the evaluation gives cluttered pictures and clean pictures in each stage
EVAL_ROWS = {
    "editors":{"cluttered":["nothing","oracle","lin_a","lin_b","mlp","mlp_random"],"clean":["nothing","lin_a","lin_b","mlp"]},
}
