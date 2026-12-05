# Part 2 run checks: part2\runs\kaggle_test_01\results

- mode test, commit 7e10dccc59, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch data | [0] | 0.19 |  |
| fetch qwen4b | [0] | 0.63 |  |
| acts | [0, 0] | 9.76 | 25/25 |
| crossfit | [0, 0] | 177.15 | 15/15 |
| mechanism | [0, 0] | 0.51 | 25/25 |
| test | [0, 0] | 181.16 | 25/25 |

## Activations qwen4b objects: 500 scenes in 25 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0
- background means at layer 18 against part 1's notes, 80 cluttered pictures: largest difference 0.0 (must be 0)

## Cross fit qwen4b objects: 15 of 15 jobs
- fold 0 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 5.29 min, validation leak loss lin_a 0.6457, lin_b 0.4329, mlp 0.2689
- fold 0 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 21.85 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 1.024 (quiet below 1.364), clean tokens with a clutter slot active 37.6%, dead task slots 40.0%
- fold 0 plain: 340 training scenes (435,200 pairs), 85 test scenes, 38.66 min, 50 epochs, validation rebuild error 0.1085, mean edit on clean validation tokens 5.09
- fold 1 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 5.11 min, validation leak loss lin_a 0.6453, lin_b 0.4338, mlp 0.2699
- fold 1 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 22.27 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 1.047 (quiet below 1.364), clean tokens with a clutter slot active 38.1%, dead task slots 45.0%
- fold 1 plain: 340 training scenes (435,200 pairs), 85 test scenes, 37.46 min, 50 epochs, validation rebuild error 0.1085, mean edit on clean validation tokens 5.022
- fold 2 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 5.29 min, validation leak loss lin_a 0.6444, lin_b 0.4336, mlp 0.2698
- fold 2 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 21.99 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 1.058 (quiet below 1.364), clean tokens with a clutter slot active 38.0%, dead task slots 47.9%
- fold 2 plain: 340 training scenes (435,200 pairs), 85 test scenes, 38.72 min, 50 epochs, validation rebuild error 0.1085, mean edit on clean validation tokens 3.962
- fold 3 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 5.1 min, validation leak loss lin_a 0.6455, lin_b 0.4344, mlp 0.2703
- fold 3 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 22.25 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 1.038 (quiet below 1.364), clean tokens with a clutter slot active 37.7%, dead task slots 42.8%
- fold 3 plain: 340 training scenes (435,200 pairs), 85 test scenes, 37.31 min, 50 epochs, validation rebuild error 0.1085, mean edit on clean validation tokens 4.699
- fold 4 cheap: 340 training scenes (435,200 pairs), 85 test scenes, 5.26 min, validation leak loss lin_a 0.6444, lin_b 0.4329, mlp 0.2691
- fold 4 partitioned: 340 training scenes (435,200 pairs), 85 test scenes, 22.03 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 1.06 (quiet below 1.364), clean tokens with a clutter slot active 39.2%, dead task slots 43.5%
- fold 4 plain: 340 training scenes (435,200 pairs), 85 test scenes, 39.03 min, 50 epochs, validation rebuild error 0.1081, mean edit on clean validation tokens 3.513

## Mechanism qwen4b objects: 1700 cluttered and 425 clean pictures
- every leak and clean activity value is finite: True

## Evaluation test on qwen4b objects: 2125 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 760 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 4.82e-02, median 6.75e-03 (reported)
- edit from the saved notes against the edit inside the model: largest difference 4.84e-02 (reported)
- every difference is a share of the size of the notes
- the test edits 425 of the 425 recorded scenes outside validation, every picture and row once: True, every row with its scene's fold: True
- plain answers against the part 1 full run on 1700 cluttered pictures: clean 100.00%, cluttered 99.65%
- oracle answers equal the ceiling run's cut16_all answers: 100.00% of 1700 pictures
- oracle log p of the right answer against the ceiling run's cut16_all: largest difference 0.0 (must be 0)

## Verdict

- PASS: two passes of the same clean picture are identical
- PASS: no non finite activations
- PASS: layer 18 means equal part 1's notes
- PASS: every job of the cross fit finished
- PASS: no editor was trained on a scene it edits or on a validation scene
- PASS: every fold's autoencoder is quiet on clean tokens at the chosen alpha before the test
- PASS: every number of the cross fit is finite
- PASS: every mechanism value is finite
- PASS: nothing removed equals the plain row
- PASS: every answer parsed
- PASS: the edit inside the model is the editor's own output
- PASS: the test edits every scene outside validation once with its own fold's editors
- PASS: plain answers of the evaluation match part 1 on at least 99% of images
- PASS: oracle matches the ceiling row on at least 99% of pictures
- PASS: the hook acts at layer 16 on the image tokens: oracle log p equals the ceiling row exactly

**All checks pass.**

