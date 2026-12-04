# Part 2 run checks: part2\runs\kaggle_sae_01\results

- mode sae, commit 62a47dbd2e, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch qwen4b | [0] | 0.56 |  |
| acts | [0, 0] | 10.59 | 25/25 |
| fitsae | [0, 0] | 119.48 | 8/8 |
| choose | [0] | 5.75 | 1/1 |
| attrib | [0, 0] | 2.11 | 25/25 |
| rank | [0] | 0.0 | 1/1 |
| ablate | [0, 0] | 38.43 | 25/25 |
| sweep | [0, 0] | 121.81 | 25/25 |

## Activations qwen4b objects: 500 scenes in 25 chunk files
- largest difference between two passes of the same clean picture (must be 0): 0.0
- non finite values at the edit layers (must be 0): 0
- background means at layer 18 against part 1's notes, 80 cluttered pictures: largest difference 0.0 (must be 0)

## Autoencoders qwen4b objects layer16
- part128_0.0003: 42 epochs on 448,000 pairs, validation score 0.3387, dead task slots 44.8%, mean edit on clean tokens 2.193 (quiet below 1.364), dead clutter slots 0.0%, clean tokens with a clutter slot active 91.4%
- part128_0.001: 48 epochs on 448,000 pairs, validation score 0.3471, dead task slots 43.4%, mean edit on clean tokens 1.429 (quiet below 1.364), dead clutter slots 0.0%, clean tokens with a clutter slot active 71.1%
- part128_0.003: 48 epochs on 448,000 pairs, validation score 0.3680, dead task slots 46.5%, mean edit on clean tokens 0.6086 (quiet below 1.364), dead clutter slots 0.0%, clean tokens with a clutter slot active 33.0%
- part256_0.0003: 46 epochs on 448,000 pairs, validation score 0.3180, dead task slots 42.1%, mean edit on clean tokens 2.466 (quiet below 1.364), dead clutter slots 0.0%, clean tokens with a clutter slot active 95.5%
- part256_0.001: 48 epochs on 448,000 pairs, validation score 0.3262, dead task slots 41.8%, mean edit on clean tokens 1.607 (quiet below 1.364), dead clutter slots 0.0%, clean tokens with a clutter slot active 76.8%
- part256_0.003: 41 epochs on 448,000 pairs, validation score 0.3489, dead task slots 44.3%, mean edit on clean tokens 0.6592 (quiet below 1.364), dead clutter slots 0.0%, clean tokens with a clutter slot active 37.9%
- plain4096: 50 epochs on 448,000 pairs, validation score 0.1143, dead task slots 2.4%
- plain8192: 50 epochs on 448,000 pairs, validation score 0.1082, dead task slots 3.7%
- chosen: partitioned part256_0.003 (quiet), plain plain8192, candidate clutter slots per layer {'16': 256, '20': 121}

## Autoencoders qwen4b objects layer20
- part256_0.003: 6 epochs on 448,000 pairs, validation score 0.5774, dead task slots 0.7%, mean edit on clean tokens 23.93 (quiet below 4.464), dead clutter slots 0.0%, clean tokens with a clutter slot active 97.9%

## Ranking qwen4b objects
- attribution on 300 pictures, gradients not finite even unscaled (must be 0): 0
- direct ablation of the top 16 slots per layer: 9600 rows, all log probabilities finite: True

## Evaluation sweep on qwen4b objects: 375 pictures
- largest logit gap of the nothing row against its plain row (must be 0): 0.0
- nothing answers equal the plain answers: 100.00%
- parsed answers: 100.00%
- edit inside the model against the editor run outside it on the same notes, 3160 rows: largest difference 0.00e+00 (must be 0)
- saved notes against the notes inside the batch: largest difference 9.37e-01, median 7.05e-03 (reported)
- edit from the saved notes against the edit inside the model: largest difference 2.36e+00 (reported)
- every difference is a share of the size of the notes
- oracle16 answers equal the ceiling run's cut16_all answers: 100.00% of 300 pictures
- oracle16 log p of the right answer against the ceiling run's cut16_all: largest difference 0.0 (must be 0)
- oracle20 answers equal the ceiling run's cut20_all answers: 100.00% of 300 pictures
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
- PASS: the validation numbers of part256_0.003 at layer20 are finite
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

