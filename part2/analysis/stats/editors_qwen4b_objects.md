# Cheap editors at layer 16: qwen4b on objects

300 cluttered and 75 clean validation pictures from 75 scenes. Each editor is put into the model at the residual entering the edit layer, on all 256 image tokens. A is the plain cluttered picture and D the plain clean one. Ranges: 95%, bootstrap over scenes.

## Gate G2 (fixed in RULES.md before any data)

MLP denoiser against A on the validation scenes: accuracy 35.7 [29.7, 41.7] points (point estimate must be above 0), log p 5.88 [5.02, 6.74] nats (range must be above 0) -> **pass**

## Settings chosen on validation (rule 9.4)

Training pairs 448,000 from 350 scenes; type weights object 5.6, background 0.484, clutter 1.32; a quiet edit stays below 1.364 on clean tokens.

| editor | setting | validation leak loss | mean edit on clean tokens | quiet | chosen |
|---|---|---|---|---|---|
| lin_a | k=1 | 0.6500 | 6.566 | False | yes |
| lin_a | k=4 | 0.7315 | 13.92 | False |  |
| lin_a | k=16 | 0.9126 | 20.8 | False |  |
| lin_a | k=64 | 1.0913 | 25.74 | False |  |
| lin_b | rank=16 strength=0.001 | 0.4334 | 4.83 | False |  |
| lin_b | rank=64 strength=0.001 | 0.3734 | 6.564 | False |  |
| lin_b | rank=256 strength=0.001 | 0.3346 | 8.285 | False |  |
| lin_b | rank=16 strength=0.01 | 0.4333 | 4.682 | False |  |
| lin_b | rank=64 strength=0.01 | 0.3732 | 6.401 | False |  |
| lin_b | rank=256 strength=0.01 | 0.3342 | 8.089 | False |  |
| lin_b | rank=16 strength=0.1 | 0.4364 | 4.536 | False | yes |
| lin_b | rank=64 strength=0.1 | 0.3780 | 6.259 | False |  |
| lin_b | rank=256 strength=0.1 | 0.3410 | 7.742 | False |  |
| mlp | epochs=46 | 0.2701 | 5.226 | False | yes |

## Leak at the edit layer by square type (training scenes)

| version | type | tokens | mean squared leak | mean 1 − cos | share of the squared leak % |
|---|---|---|---|---|---|
| clean | object | 14,572 | 0 | -0.0000 | 0.0 |
| clean | background | 75,028 | 0 | -0.0000 | 0.0 |
| random_objects | object | 14,502 | 204.6 | 0.0407 | 0.9 |
| random_objects | background | 67,968 | 807.1 | 0.1833 | 16.1 |
| random_objects | clutter | 7,130 | 2437 | 0.4790 | 5.1 |
| lookalikes | object | 14,497 | 252 | 0.0502 | 1.1 |
| lookalikes | background | 67,377 | 825.7 | 0.1900 | 16.3 |
| lookalikes | clutter | 7,726 | 2312 | 0.4661 | 5.2 |
| text_traps | object | 14,511 | 264.4 | 0.0538 | 1.1 |
| text_traps | background | 70,869 | 730.8 | 0.1766 | 15.2 |
| text_traps | clutter | 4,220 | 2175 | 0.5234 | 2.7 |
| everything | object | 14,366 | 683.6 | 0.1403 | 2.9 |
| everything | background | 56,233 | 1286 | 0.2981 | 21.2 |
| everything | clutter | 19,001 | 2187 | 0.4815 | 12.2 |

## Cluttered pictures, pooled

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 48.3 [43.0, 53.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 98.3 [96.3, 99.7] | 50.0 [44.7, 55.3] | 1e-42 | 7.47 [6.43, 8.51] | 99.3 [94.8, 105.0] |
| lin_a | 41.0 [36.3, 46.0] | -7.3 [-10.3, -4.3] | 4.8e-07 | -1.16 [-1.47, -0.85] | -14.6 [-22.3, -8.3] |
| lin_b | 52.7 [47.7, 57.7] | 4.3 [1.3, 7.3] | 0.024 | 0.89 [0.45, 1.34] | 8.6 [2.9, 14.4] |
| mlp | 84.0 [79.0, 88.7] | 35.7 [29.7, 41.7] | 2.1e-27 | 5.88 [5.02, 6.74] | 70.9 [60.8, 81.3] |
| mlp_random | 46.3 [41.0, 51.7] | -2.0 [-5.7, 1.7] | 0.34 | 1.31 [0.85, 1.78] | -4.0 [-12.0, 3.3] |

## Cluttered pictures, everything

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 9.3 [2.7, 16.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.0 [90.7, 100.0] | 86.7 [78.7, 93.3] | 5.4e-20 | 14.09 [12.09, 16.16] | 97.0 [91.0, 103.0] |
| lin_a | 6.7 [1.3, 13.3] | -2.7 [-6.7, 0.0] | 0.5 | -1.59 [-2.20, -0.98] | -3.0 [-7.9, 0.0] |
| lin_b | 17.3 [9.3, 26.7] | 8.0 [1.3, 16.0] | 0.07 | 1.89 [0.90, 2.91] | 9.0 [1.5, 17.2] |
| mlp | 65.3 [54.7, 76.0] | 56.0 [45.3, 66.7] | 4.5e-13 | 10.35 [8.67, 12.02] | 62.7 [50.7, 74.6] |
| mlp_random | 12.0 [5.3, 20.0] | 2.7 [-5.3, 10.7] | 0.75 | 3.98 [3.02, 4.94] | 3.0 [-6.4, 11.9] |

## Cluttered pictures, lookalikes

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 29.3 [18.7, 40.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 100.0 [100.0, 100.0] | 70.7 [60.0, 81.3] | 2.2e-16 | 11.18 [9.00, 13.36] | 101.9 [100.0, 106.7] |
| lin_a | 22.7 [13.3, 32.0] | -6.7 [-12.0, -1.3] | 0.062 | -0.46 [-1.00, 0.06] | -9.6 [-20.0, -1.8] |
| lin_b | 24.0 [14.7, 33.3] | -5.3 [-13.3, 1.3] | 0.29 | -0.32 [-1.28, 0.65] | -7.7 [-20.4, 1.9] |
| mlp | 77.3 [68.0, 86.7] | 48.0 [34.7, 61.3] | 1.7e-08 | 8.85 [6.71, 11.02] | 69.2 [53.7, 83.3] |
| mlp_random | 24.0 [14.7, 33.3] | -5.3 [-10.7, -1.3] | 0.12 | 0.38 [-0.40, 1.17] | -7.7 [-16.7, -1.7] |

## Cluttered pictures, random_objects

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 90.7 [84.0, 97.3] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [nan, nan] |
| oracle | 98.7 [96.0, 100.0] | 8.0 [1.3, 16.0] | 0.07 | 0.45 [0.11, 0.87] | 100.0 [nan, nan] |
| lin_a | 84.0 [76.0, 92.0] | -6.7 [-13.3, -1.3] | 0.062 | -0.63 [-1.06, -0.27] | -83.3 [-500.0, -14.3] |
| lin_b | 93.3 [86.7, 98.7] | 2.7 [0.0, 6.7] | 0.5 | 0.32 [0.04, 0.67] | 33.3 [nan, nan] |
| mlp | 98.7 [96.0, 100.0] | 8.0 [1.3, 16.0] | 0.07 | 0.27 [-0.31, 0.79] | 100.0 [nan, nan] |
| mlp_random | 85.3 [77.3, 93.3] | -5.3 [-12.0, 0.0] | 0.22 | -0.36 [-0.93, 0.15] | -66.7 [nan, nan] |

## Cluttered pictures, text_traps

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 64.0 [53.3, 74.7] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 98.7 [96.0, 100.0] | 34.7 [24.0, 45.3] | 2.2e-07 | 4.16 [2.60, 5.85] | 100.0 [89.3, 112.5] |
| lin_a | 50.7 [40.0, 61.3] | -13.3 [-21.3, -6.7] | 0.002 | -1.94 [-2.65, -1.30] | -38.5 [-77.3, -15.2] |
| lin_b | 76.0 [66.7, 85.3] | 12.0 [4.0, 20.0] | 0.012 | 1.68 [0.79, 2.69] | 34.6 [13.6, 56.5] |
| mlp | 94.7 [89.3, 98.7] | 30.7 [21.3, 41.3] | 2.4e-07 | 4.04 [2.59, 5.62] | 88.5 [72.7, 104.8] |
| mlp_random | 64.0 [53.3, 74.7] | 0.0 [-6.7, 6.7] | 1 | 1.25 [0.47, 2.12] | 0.0 [-24.1, 20.0] |

## Clean pictures (an edit must not make them worse)

| run | accuracy % | minus plain clean (points) | McNemar p | log p minus plain clean (nats) |
|---|---|---|---|---|
| nothing | 98.7 [96.0, 100.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| lin_a | 94.7 [89.3, 98.7] | -4.0 [-9.3, 0.0] | 0.25 | -0.26 [-0.54, -0.03] |
| lin_b | 100.0 [100.0, 100.0] | 1.3 [0.0, 4.0] | 1 | 0.02 [-0.01, 0.06] |
| mlp | 100.0 [100.0, 100.0] | 1.3 [0.0, 4.0] | 1 | 0.02 [0.00, 0.06] |

