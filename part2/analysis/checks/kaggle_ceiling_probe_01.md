# Part 2 run checks: part2\runs\kaggle_ceiling_probe_01\results

- mode ceilingprobe, commit df28abfa2b, gpus Tesla T4, 580.178.04, 15360 MiB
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
| fetch data | [0] | 0.17 |  |
| fetch qwen4b | [0] | 0.64 |  |
| ceiling | [0, 0] | 1.29 | 2/2 |

## Ceiling qwen4b objects: 8 cluttered images
- largest logit gap A vs plain cluttered (must be 0): 0.0
- largest logit gap D vs plain clean (must be 0): 0.0
- A answers equal plain cluttered answers: 100.00%
- D answers equal plain clean answers: 100.00%
- parsed answers: 100.00%
- non finite log probabilities (must be 0): 0
- answers that hit the 64 token cap: 0
- greedy path equals gold agrees with the scorer (plain rows): 100.00%

| version | images | clean % | cluttered % |
|---|---|---|---|
| random_objects | 2 | 100.0 | 100.0 |
| lookalikes | 2 | 100.0 | 50.0 |
| text_traps | 2 | 100.0 | 50.0 |
| everything | 2 | 100.0 | 0.0 |

### Against the part 1 full run (same images)
- plain clean answers equal part 1: 100.00%
- plain cluttered answers equal part 1: 100.00%
- cut16_U log p gain over A 0.318 nats against part 1's cut_16 0.318 (largest per image difference 0.0000)
- cut20_U log p gain over A 0.924 nats against part 1's cut_20 0.924 (largest per image difference 0.0000)

## Verdict

- PASS: A equals plain cluttered
- PASS: D equals plain clean
- PASS: every answer parsed
- PASS: no non finite values
- PASS: plain answers match part 1 on at least 99% of images
- PASS: cut16_U gain within 0.05 nats of part 1
- PASS: cut20_U gain within 0.05 nats of part 1

**All checks pass.**

