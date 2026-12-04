# Part 2 run checks: part2\runs\kaggle_editors_probe_02\results

- mode editorsprobe, commit aeee542a5b, gpus Tesla T4, 580.178.04, 15360 MiB
Tesla T4, 580.178.04, 15360 MiB
- packages: accelerate                            1.15.0
huggingface_hub                       1.33.0
numpy                                 2.1.3
pillow                                13.0.0
safetensors                           0.8.0
tokenizers                            0.23.3
torch                                 2.11.0+cu130
torchvision                           0.26.0+cu130
transformers                          5.22.1

| step | exit codes | minutes | chunks |
|---|---|---|---|
| fetch data | [0] | 0.15 |  |
| fetch qwen4b | [0] | 0.53 |  |
| acts | [0, 0] | 1.09 | 4/4 |
| fit | [0] | 0.19 | 1/1 |
| evaluate | [0, 0] | 0.78 | 4/4 |

## Activations qwen4b objects: 4 scenes in 4 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0
- background means at layer 18 against part 1's notes, 16 cluttered pictures: largest difference 0.0 (must be 0)

## Editors fitted at layer 16 on 3 training scenes (3,840 pairs)
- lin_a: k=1, validation leak loss 0.6446, mean edit on clean tokens 6.661 (not quiet: no setting was quiet so the quietest was taken)
- lin_b: rank=16 strength=0.1, validation leak loss 0.4781, mean edit on clean tokens 7.538 (not quiet: no setting was quiet so the quietest was taken)
- mlp: epochs=50, validation leak loss 0.4259, mean edit on clean tokens 6.455 (not quiet: no setting was quiet so the quietest was taken)

## Evaluation editors on qwen4b objects: 5 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 23 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 1.04e-02 (must be below 3e-02)
- edit from the saved notes against the edit inside the model: largest difference 1.31e-02 (reported)
- every difference is a share of the size of the notes
- oracle answers equal the ceiling run's cut16_all answers: 100.00% of 4 pictures

## Verdict

- PASS: two passes of the same clean picture are identical
- PASS: no non finite activations
- PASS: layer 18 means equal part 1's notes
- PASS: nothing removed equals the plain row
- PASS: every answer parsed
- PASS: the edit inside the model is the editor's own output
- PASS: the editors see the notes they were fitted on
- PASS: oracle matches the ceiling row on at least 99% of pictures

**All checks pass.**

