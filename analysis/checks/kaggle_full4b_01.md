# Run checks: runs\kaggle_full4b_01\results

- mode full4b, commit d7ce899e52, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch data | [0] | 0.16 |  |
| fetch qwen4b | [0] | 0.52 |  |
| qwen4b notes:objects | [0, 0] | 9.67 | 25/25 |
| qwen4b swap:objects | [0, 0] | 197.98 | 25/25 |
| qwen4b notes:shapes | [0, 0] | 7.47 | 25/25 |
| qwen4b notes:hard | [0, 0] | 16.79 | 25/25 |
| qwen4b swap:shapes | [0, 0] | 82.2 | 25/25 |
| qwen4b swap:hard | [0, 0] | 246.73 | 25/25 |

## Notes qwen4b hard: 4500 cluttered images
- untouched patches whose patch embedding changed (must be 0): 0
- patches where png and processor disagree (must be 0): 0
- largest difference between two runs of the same clean picture (0 means exact): 0.0
- non finite values (must be 0): 0
- mean leak on object squares at the hand over x 1000: 47.517

## Notes qwen4b objects: 2000 cluttered images
- untouched patches whose patch embedding changed (must be 0): 0
- patches where png and processor disagree (must be 0): 0
- largest difference between two runs of the same clean picture (0 means exact): 0.0
- non finite values (must be 0): 0
- mean leak on object squares at the hand over x 1000: 73.260

## Notes qwen4b shapes: 1500 cluttered images
- untouched patches whose patch embedding changed (must be 0): 0
- patches where png and processor disagree (must be 0): 0
- largest difference between two runs of the same clean picture (0 means exact): 0.0
- non finite values (must be 0): 0
- mean leak on object squares at the hand over x 1000: 26.706

## Swap qwen4b hard: 4500 cluttered images
- largest logit gap A vs plain cluttered: 0.0
- largest logit gap D vs plain clean: 0.0
- A answers equal plain cluttered answers: 100.00%
- D answers equal plain clean answers: 100.00%
- parsed answers: 100.00%
- greedy path equals gold agrees with the scorer (plain rows): 99.97%

| version | images | our accuracy % | study 3 % |
|---|---|---|---|
| clean | 500 | 42.2 | 42.2 |
| wrong_color | 500 | 8.4 | 8.4 |
| lookalikes | 500 | 3.2 | 3.2 |
| text_traps | 500 | 28.0 | 28.0 |
| everything | 500 | 0.4 | 0.4 |
| squiggles_2 | 500 | 36.4 | 36.4 |
| squiggles_4 | 500 | 31.6 | 31.6 |
| squiggles_8 | 500 | 26.4 | 26.0 |
| squiggles_16 | 500 | 30.2 | 30.4 |
| other_shapes | 500 | 17.4 | 17.4 |

## Swap qwen4b objects: 2000 cluttered images
- largest logit gap A vs plain cluttered: 0.0
- largest logit gap D vs plain clean: 0.0
- A answers equal plain cluttered answers: 100.00%
- D answers equal plain clean answers: 100.00%
- parsed answers: 100.00%
- greedy path equals gold agrees with the scorer (plain rows): 99.90%

| version | images | our accuracy % | study 3 % |
|---|---|---|---|
| clean | 500 | 97.2 | 97.2 |
| random_objects | 500 | 89.8 | 90.0 |
| lookalikes | 500 | 31.0 | 31.2 |
| text_traps | 500 | 56.6 | 57.0 |
| everything | 500 | 12.4 | 12.6 |

## Swap qwen4b shapes: 1500 cluttered images
- largest logit gap A vs plain cluttered: 0.0
- largest logit gap D vs plain clean: 0.0
- A answers equal plain cluttered answers: 100.00%
- D answers equal plain clean answers: 100.00%
- parsed answers: 100.00%
- greedy path equals gold agrees with the scorer (plain rows): 99.90%

| version | images | our accuracy % | study 3 % |
|---|---|---|---|
| clean | 500 | 45.4 | 45.0 |
| squiggles | 500 | 28.6 | 28.8 |
| blobs | 500 | 2.8 | 2.8 |
| lookalikes | 500 | 3.4 | 3.4 |

