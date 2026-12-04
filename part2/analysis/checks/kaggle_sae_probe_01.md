# Part 2 run checks: part2\runs\kaggle_sae_probe_01\results

- mode saeprobe, commit 62a47dbd2e, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch qwen4b | [0] | 0.67 |  |
| acts | [0, 0] | 0.91 | 4/4 |
| fitsae | [0, 0] | 1.36 | 8/8 |
| choose | [0] | 0.37 | 1/1 |
| attrib | [0, 0] | 0.38 | 4/4 |
| rank | [0] | 0.0 | 1/1 |
| ablate | [0, 0] | 1.07 | 4/4 |
| sweep | [0, 0] | 2.69 | 4/4 |

## Activations qwen4b objects: 4 scenes in 4 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0
- background means at layer 18 against part 1's notes, 16 cluttered pictures: largest difference 0.0 (must be 0)

## Autoencoders qwen4b objects layer16
- part128_0.0003: 50 epochs on 3,840 pairs, validation score 0.4623, dead task slots 17.4%, mean edit on clean tokens 2.932 (quiet below 1.346), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%
- part128_0.001: 50 epochs on 3,840 pairs, validation score 0.4680, dead task slots 17.6%, mean edit on clean tokens 2.245 (quiet below 1.346), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%
- part128_0.003: 50 epochs on 3,840 pairs, validation score 0.4801, dead task slots 17.4%, mean edit on clean tokens 2.018 (quiet below 1.346), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%
- part256_0.0003: 50 epochs on 3,840 pairs, validation score 0.4481, dead task slots 17.5%, mean edit on clean tokens 3.673 (quiet below 1.346), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%
- part256_0.001: 50 epochs on 3,840 pairs, validation score 0.4557, dead task slots 17.5%, mean edit on clean tokens 2.941 (quiet below 1.346), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%
- part256_0.003: 50 epochs on 3,840 pairs, validation score 0.4712, dead task slots 17.7%, mean edit on clean tokens 2.793 (quiet below 1.346), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%
- plain4096: 50 epochs on 3,840 pairs, validation score 0.4497, dead task slots 14.7%
- plain8192: 50 epochs on 3,840 pairs, validation score 0.4408, dead task slots 32.5%
- chosen: partitioned part128_0.003 (not quiet), plain plain8192, candidate clutter slots per layer {'16': 127, '20': 82}

## Autoencoders qwen4b objects layer20
- part128_0.003: 50 epochs on 3,840 pairs, validation score 0.1888, dead task slots 34.3%, mean edit on clean tokens 10.37 (quiet below 3.66), dead clutter slots 0.0%, clean tokens with a clutter slot active 100.0%

## Ranking qwen4b objects
- attribution on 4 pictures, gradients not finite even unscaled (must be 0): 0
- direct ablation of the top 16 slots per layer: 128 rows, all log probabilities finite: True

## Evaluation sweep on qwen4b objects: 5 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 158 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 3.60e-02, median 7.05e-03 (reported)
- edit from the saved notes against the edit inside the model: largest difference 2.66e-01 (reported)
- every difference is a share of the size of the notes
- oracle16 answers equal the ceiling run's cut16_all answers: 100.00% of 4 pictures
- oracle16 log p of the right answer against the ceiling run's cut16_all: largest difference 0.0 (must be 0)
- oracle20 answers equal the ceiling run's cut20_all answers: 100.00% of 4 pictures
- oracle20 log p of the right answer against the ceiling run's cut20_all: largest difference 0.0 (must be 0)

## Verdict

- PASS: two passes of the same clean picture are identical
- PASS: no non finite activations
- PASS: layer 18 means equal part 1's notes
- PASS: the validation numbers of part128_0.0003 at layer16 are finite
- PASS: the validation numbers of part128_0.001 at layer16 are finite
- PASS: the validation numbers of part128_0.003 at layer16 are finite
- PASS: the validation numbers of part256_0.0003 at layer16 are finite
- PASS: the validation numbers of part256_0.001 at layer16 are finite
- PASS: the validation numbers of part256_0.003 at layer16 are finite
- PASS: the validation numbers of plain4096 at layer16 are finite
- PASS: the validation numbers of plain8192 at layer16 are finite
- PASS: the validation numbers of part128_0.003 at layer20 are finite
- PASS: every attribution gradient and gain is finite
- PASS: every direct ablation log probability is finite
- PASS: nothing removed equals the plain row
- PASS: every answer parsed
- PASS: the edit inside the model is the editor's own output
- PASS: oracle16 matches the ceiling row on at least 99% of pictures
- PASS: the hook acts at layer 16 on the image tokens: oracle16 log p equals the ceiling row exactly
- PASS: oracle20 matches the ceiling row on at least 99% of pictures
- PASS: the hook acts at layer 20 on the image tokens: oracle20 log p equals the ceiling row exactly

**All checks pass.**

