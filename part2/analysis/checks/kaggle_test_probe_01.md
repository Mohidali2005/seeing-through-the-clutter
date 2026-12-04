# Part 2 run checks: part2\runs\kaggle_test_probe_01\results

- mode testprobe, commit 7e10dccc59, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch data | [0] | 0.23 |  |
| fetch qwen4b | [0] | 0.57 |  |
| acts | [0, 0] | 1.03 | 6/6 |
| crossfit | [0, 0] | 1.87 | 15/15 |
| mechanism | [0, 0] | 0.12 | 6/6 |
| test | [0, 0] | 3.03 | 6/6 |

## Activations qwen4b objects: 6 scenes in 6 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0
- background means at layer 18 against part 1's notes, 24 cluttered pictures: largest difference 0.0 (must be 0)

## Cross fit qwen4b objects: 15 of 15 jobs
- fold 0 cheap: 4 training scenes (5,120 pairs), 1 test scenes, 0.13 min, validation leak loss lin_a 0.6936, lin_b 0.4886, mlp 0.4330
- fold 0 partitioned: 4 training scenes (5,120 pairs), 1 test scenes, 0.23 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 2.713 (quiet below 1.346), clean tokens with a clutter slot active 100.0%, dead task slots 17.2%
- fold 0 plain: 4 training scenes (5,120 pairs), 1 test scenes, 0.31 min, 50 epochs, validation rebuild error 0.3658, mean edit on clean validation tokens 1.01
- fold 1 cheap: 4 training scenes (5,120 pairs), 1 test scenes, 0.13 min, validation leak loss lin_a 0.7237, lin_b 0.5030, mlp 0.4462
- fold 1 partitioned: 4 training scenes (5,120 pairs), 1 test scenes, 0.21 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 2.712 (quiet below 1.346), clean tokens with a clutter slot active 100.0%, dead task slots 15.2%
- fold 1 plain: 4 training scenes (5,120 pairs), 1 test scenes, 0.31 min, 50 epochs, validation rebuild error 0.3620, mean edit on clean validation tokens 1.143
- fold 2 cheap: 4 training scenes (5,120 pairs), 1 test scenes, 0.13 min, validation leak loss lin_a 0.6712, lin_b 0.4704, mlp 0.4144
- fold 2 partitioned: 4 training scenes (5,120 pairs), 1 test scenes, 0.21 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 2.856 (quiet below 1.346), clean tokens with a clutter slot active 100.0%, dead task slots 16.2%
- fold 2 plain: 4 training scenes (5,120 pairs), 1 test scenes, 0.31 min, 50 epochs, validation rebuild error 0.3509, mean edit on clean validation tokens 1.254
- fold 3 cheap: 4 training scenes (5,120 pairs), 1 test scenes, 0.14 min, validation leak loss lin_a 0.7094, lin_b 0.4982, mlp 0.4439
- fold 3 partitioned: 4 training scenes (5,120 pairs), 1 test scenes, 0.23 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 2.901 (quiet below 1.346), clean tokens with a clutter slot active 100.0%, dead task slots 14.6%
- fold 3 plain: 4 training scenes (5,120 pairs), 1 test scenes, 0.33 min, 50 epochs, validation rebuild error 0.3510, mean edit on clean validation tokens 1.218
- fold 4 cheap: 4 training scenes (5,120 pairs), 1 test scenes, 0.14 min, validation leak loss lin_a 0.6813, lin_b 0.4820, mlp 0.4267
- fold 4 partitioned: 4 training scenes (5,120 pairs), 1 test scenes, 0.24 min, 41 epochs, mean edit on clean validation tokens at alpha -0.5 2.879 (quiet below 1.346), clean tokens with a clutter slot active 100.0%, dead task slots 17.2%
- fold 4 plain: 4 training scenes (5,120 pairs), 1 test scenes, 0.35 min, 50 epochs, validation rebuild error 0.3567, mean edit on clean validation tokens 1.348

## Mechanism qwen4b objects: 20 cluttered and 5 clean pictures
- every leak and clean activity value is finite: True

## Evaluation test on qwen4b objects: 25 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 190 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 2.16e-02, median 6.61e-03 (reported)
- edit from the saved notes against the edit inside the model: largest difference 2.27e-02 (reported)
- every difference is a share of the size of the notes
- the test edits 5 of the 5 recorded scenes outside validation, every picture and row once: True, every row with its scene's fold: True
- plain answers against the part 1 full run on 20 cluttered pictures: clean 100.00%, cluttered 100.00%
- oracle answers equal the ceiling run's cut16_all answers: 100.00% of 20 pictures
- oracle log p of the right answer against the ceiling run's cut16_all: largest difference 0.0 (must be 0)

## Verdict

- PASS: two passes of the same clean picture are identical
- PASS: no non finite activations
- PASS: layer 18 means equal part 1's notes
- PASS: every job of the cross fit finished
- PASS: no editor was trained on a scene it edits or on a validation scene
- FAIL: every fold's autoencoder is quiet on clean tokens at the chosen alpha before the test
- PASS: every number of the cross fit is finite
- PASS: every mechanism value is finite
- PASS: nothing removed equals the plain row
- PASS: every answer parsed
- PASS: the edit inside the model is the editor's own output
- PASS: the test edits every scene outside validation once with its own fold's editors
- PASS: plain answers of the evaluation match part 1 on at least 99% of images
- PASS: oracle matches the ceiling row on at least 99% of pictures
- PASS: the hook acts at layer 16 on the image tokens: oracle log p equals the ceiling row exactly

**At least one check failed: read no result.**

