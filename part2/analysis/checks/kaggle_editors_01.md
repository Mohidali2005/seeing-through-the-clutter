# Part 2 run checks: part2\runs\kaggle_editors_01\results

- mode editors, commit aeee542a5b, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch data | [0] | 0.14 |  |
| fetch qwen4b | [0] | 0.59 |  |
| acts | [0, 0] | 9.95 | 25/25 |
| fit | [0] | 7.23 | 1/1 |
| evaluate | [0, 0] | 26.18 | 25/25 |

## Activations qwen4b objects: 500 scenes in 25 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0
- background means at layer 18 against part 1's notes, 80 cluttered pictures: largest difference 0.0 (must be 0)

## Editors fitted at layer 16 on 350 training scenes (448,000 pairs)
- lin_a: k=1, validation leak loss 0.6500, mean edit on clean tokens 6.566 (not quiet: no setting was quiet so the quietest was taken)
- lin_b: rank=16 strength=0.1, validation leak loss 0.4364, mean edit on clean tokens 4.536 (not quiet: no setting was quiet so the quietest was taken)
- mlp: epochs=46, validation leak loss 0.2701, mean edit on clean tokens 5.226 (not quiet: no setting was quiet so the quietest was taken)

## Evaluation editors on qwen4b objects: 375 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 460 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 3.63e-02, median 6.86e-03 (reported)
- edit from the saved notes against the edit inside the model: largest difference 3.81e-02 (reported)
- every difference is a share of the size of the notes
- oracle answers equal the ceiling run's cut16_all answers: 100.00% of 300 pictures
- oracle log p of the right answer against the ceiling run's cut16_all: largest difference 0.0 (must be 0)

## Verdict

- PASS: two passes of the same clean picture are identical
- PASS: no non finite activations
- PASS: layer 18 means equal part 1's notes
- PASS: nothing removed equals the plain row
- PASS: every answer parsed
- PASS: the edit inside the model is the editor's own output
- PASS: oracle matches the ceiling row on at least 99% of pictures
- PASS: the hook acts at the edit layer on the image tokens: oracle log p equals the ceiling row exactly

**All checks pass.**

