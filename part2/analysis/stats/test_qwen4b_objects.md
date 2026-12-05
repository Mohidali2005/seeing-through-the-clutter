# The test: qwen4b on objects

1700 cluttered and 425 clean pictures from 425 scenes, every scene outside validation edited once by editors trained on the other 4 folds. A is the plain cluttered picture and D the plain clean one. Ranges: 95%, 10,000 bootstrap resamples over scenes.

## Primary test (RULES section 2, fixed before any data)

Gap closed by the partitioned SAE edit (layer 16, every clutter slot, alpha -0.5), pooled over the four cluttered versions: **37.0 [33.0, 41.1]%** of the gap; accuracy 65.7 [63.4, 67.9]% against A 47.4 [45.0, 49.8]%. Success needs the range above 0: **success**.

## Required comparison and the outcome table (RULES sections 3 and 5)

| comparison | accuracy difference (points) | McNemar p | log p difference (nats) | range above 0 |
|---|---|---|---|---|
| sae minus sae_random | 18.4 [16.2, 20.5] | 7.7e-60 | 2.80 [2.50, 3.11] | yes |
| sae minus lin_a | 26.1 [23.6, 28.5] | 4.9e-95 | 5.39 [4.96, 5.81] | yes |
| sae minus lin_b | 13.0 [11.0, 15.1] | 1.5e-36 | 2.65 [2.36, 2.95] | yes |
| sae minus plain_sae | 21.5 [19.4, 23.7] | 9.1e-70 | 4.89 [4.52, 5.27] | yes |
| sae minus mlp | -18.4 [-20.6, -16.4] | 1.9e-67 | -2.02 [-2.27, -1.77] | no |

Gap closed above 0: yes; beats the norm matched random edit: yes; beats both linear editors: yes; ceiling (oracle) clearly above A: yes.

**Reading: Sparse clutter slots untangle the clutter. RQ3: yes.**

## Share of the ceiling reached

- the all token edit against the oracle (clean notes on all 256 tokens at layer 16): 37.3 [33.3, 41.3]%
- the untouched only edit against stage 1's cut16_U on the same pictures: 5.4 [-5.7, 15.3]% (cut16_U itself closes 35.2 [31.0, 39.4]% of the gap)

## Cluttered pictures, pooled (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 47.4 [45.0, 49.8] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.6 [95.1, 97.9] | 49.2 [46.6, 51.8] | 2.3e-234 | 7.30 [6.82, 7.78] | 99.3 [97.6, 101.0] |
| sae | 65.7 [63.4, 67.9] | 18.4 [16.1, 20.7] | 1.1e-50 | 4.17 [3.77, 4.57] | 37.0 [33.0, 41.1] |
| sae_random | 47.4 [45.1, 49.6] | 0.0 [-1.4, 1.5] | 1 | 1.37 [1.16, 1.58] | 0.0 [-3.0, 2.9] |
| sae_untouched | 48.3 [46.0, 50.6] | 0.9 [-0.9, 2.8] | 0.33 | 0.61 [0.37, 0.86] | 1.9 [-1.9, 5.6] |
| mlp | 84.1 [82.2, 86.1] | 36.8 [34.0, 39.5] | 4.2e-147 | 6.19 [5.73, 6.64] | 74.1 [69.5, 79.0] |
| lin_a | 39.6 [37.2, 42.1] | -7.7 [-9.2, -6.3] | 3.5e-30 | -1.22 [-1.37, -1.06] | -15.5 [-18.9, -12.4] |
| lin_b | 52.7 [50.5, 54.9] | 5.4 [3.4, 7.4] | 4.9e-08 | 1.52 [1.23, 1.81] | 10.8 [6.9, 14.5] |
| plain_sae | 44.2 [42.1, 46.3] | -3.2 [-5.2, -1.2] | 0.00085 | -0.72 [-1.05, -0.40] | -6.4 [-10.8, -2.3] |

## Cluttered pictures, everything (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 12.9 [9.9, 16.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.2 [94.4, 97.9] | 83.3 [79.5, 86.8] | 4.9e-105 | 13.36 [12.51, 14.21] | 99.2 [97.2, 101.1] |
| sae | 41.2 [36.7, 45.9] | 28.2 [23.3, 33.2] | 6.8e-25 | 8.33 [7.58, 9.08] | 33.6 [28.1, 39.1] |
| sae_random | 13.9 [10.6, 17.2] | 0.9 [-1.9, 3.8] | 0.63 | 3.59 [3.11, 4.07] | 1.1 [-2.3, 4.4] |
| sae_untouched | 18.4 [14.8, 22.1] | 5.4 [1.9, 9.2] | 0.0059 | 2.27 [1.76, 2.80] | 6.4 [2.2, 10.8] |
| mlp | 65.9 [61.4, 70.4] | 52.9 [48.0, 57.9] | 2.1e-60 | 10.70 [9.87, 11.50] | 63.0 [57.6, 68.6] |
| lin_a | 8.5 [5.9, 11.3] | -4.5 [-6.6, -2.6] | 3.8e-06 | -1.42 [-1.68, -1.16] | -5.3 [-8.0, -3.0] |
| lin_b | 17.4 [13.9, 21.2] | 4.5 [1.2, 7.8] | 0.014 | 2.92 [2.33, 3.50] | 5.3 [1.4, 9.2] |
| plain_sae | 10.6 [7.8, 13.6] | -2.4 [-5.2, 0.5] | 0.14 | -0.14 [-0.73, 0.47] | -2.8 [-6.4, 0.6] |

## Cluttered pictures, lookalikes (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 31.3 [26.8, 35.8] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.2 [94.4, 97.9] | 64.9 [60.2, 69.6] | 4.1e-80 | 9.87 [8.97, 10.76] | 98.9 [97.5, 100.0] |
| sae | 41.4 [36.7, 46.1] | 10.1 [4.9, 15.3] | 0.00017 | 3.52 [2.72, 4.33] | 15.4 [7.9, 22.4] |
| sae_random | 23.3 [19.3, 27.3] | -8.0 [-10.8, -5.2] | 5.7e-08 | -0.14 [-0.50, 0.22] | -12.2 [-17.3, -7.6] |
| sae_untouched | 24.7 [20.7, 28.7] | -6.6 [-10.4, -2.8] | 0.00091 | -0.72 [-1.27, -0.16] | -10.0 [-16.6, -4.1] |
| mlp | 78.1 [74.1, 81.9] | 46.8 [40.9, 52.7] | 3.7e-41 | 8.23 [7.32, 9.16] | 71.3 [64.4, 77.9] |
| lin_a | 24.2 [20.2, 28.2] | -7.1 [-9.9, -4.5] | 6e-07 | -1.00 [-1.28, -0.73] | -10.8 [-15.7, -6.5] |
| lin_b | 25.9 [21.6, 29.9] | -5.4 [-9.4, -1.4] | 0.013 | -0.15 [-0.71, 0.40] | -8.2 [-15.0, -2.0] |
| plain_sae | 21.4 [17.6, 25.4] | -9.9 [-14.1, -5.6] | 1.1e-05 | -1.98 [-2.57, -1.40] | -15.1 [-22.6, -8.3] |

## Cluttered pictures, random_objects (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 89.4 [86.4, 92.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 97.2 [95.5, 98.6] | 7.8 [4.9, 10.8] | 2.5e-07 | 0.60 [0.35, 0.87] | 103.1 [100.0, 112.5] |
| sae | 90.8 [88.0, 93.4] | 1.4 [-1.4, 4.2] | 0.42 | 0.24 [0.03, 0.45] | 18.8 [-25.0, 50.0] |
| sae_random | 86.1 [82.8, 89.4] | -3.3 [-5.4, -1.2] | 0.0043 | -0.02 [-0.17, 0.12] | -43.8 [-96.0, -13.8] |
| sae_untouched | 89.9 [87.1, 92.7] | 0.5 [-2.4, 3.5] | 0.87 | 0.20 [-0.01, 0.42] | 6.2 [-42.9, 40.5] |
| mlp | 97.6 [96.0, 99.1] | 8.2 [5.2, 11.3] | 3.6e-07 | 0.60 [0.33, 0.87] | 109.4 [83.3, 146.7] |
| lin_a | 81.6 [77.9, 85.2] | -7.8 [-10.6, -5.2] | 2.1e-09 | -0.69 [-0.88, -0.51] | -103.1 [-194.4, -57.5] |
| lin_b | 93.9 [91.5, 96.0] | 4.5 [1.9, 7.3] | 0.0013 | 0.38 [0.21, 0.56] | 59.4 [30.2, 92.3] |
| plain_sae | 95.1 [92.9, 96.9] | 5.6 [2.8, 8.5] | 0.00012 | 0.51 [0.29, 0.73] | 75.0 [48.1, 104.0] |

## Cluttered pictures, text_traps (exact McNemar against A)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 55.8 [51.1, 60.5] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 96.7 [95.1, 98.4] | 40.9 [36.0, 45.6] | 1.3e-48 | 5.36 [4.61, 6.14] | 99.4 [95.2, 103.9] |
| sae | 89.4 [86.4, 92.2] | 33.6 [28.9, 38.4] | 1.2e-37 | 4.60 [3.91, 5.32] | 81.7 [74.6, 89.0] |
| sae_random | 66.1 [61.6, 70.6] | 10.4 [6.8, 14.1] | 3.6e-08 | 2.06 [1.64, 2.47] | 25.1 [17.1, 33.1] |
| sae_untouched | 60.2 [55.8, 64.7] | 4.5 [0.9, 8.0] | 0.02 | 0.69 [0.34, 1.06] | 10.9 [2.3, 18.8] |
| mlp | 94.8 [92.7, 96.7] | 39.1 [34.4, 43.8] | 1.9e-47 | 5.22 [4.49, 5.99] | 94.9 [89.1, 101.0] |
| lin_a | 44.2 [39.5, 48.9] | -11.5 [-15.1, -8.0] | 5.4e-11 | -1.75 [-2.10, -1.42] | -28.0 [-39.1, -18.7] |
| lin_b | 73.6 [69.4, 77.6] | 17.9 [13.4, 22.4] | 7.2e-14 | 2.94 [2.41, 3.49] | 43.4 [34.1, 52.3] |
| plain_sae | 49.6 [44.9, 54.4] | -6.1 [-10.6, -1.9] | 0.0073 | -1.27 [-1.88, -0.65] | -14.9 [-27.1, -4.5] |

## Clean pictures (RULES section 4: the upper end of the drop's range stays below 2 points)

| run | accuracy % | minus plain clean (points) | McNemar p | log p minus plain clean (nats) |
|---|---|---|---|---|
| nothing | 96.9 [95.3, 98.4] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| sae | 97.9 [96.5, 99.1] | 0.9 [0.2, 1.9] | 0.12 | 0.03 [-0.00, 0.08] |
| sae_random | 96.7 [94.8, 98.4] | -0.2 [-1.2, 0.5] | 1 | -0.00 [-0.02, 0.02] |
| lin_a | 94.4 [92.0, 96.5] | -2.6 [-4.2, -0.9] | 0.0034 | -0.26 [-0.40, -0.14] |
| lin_b | 98.4 [97.2, 99.5] | 1.4 [0.0, 2.8] | 0.11 | 0.07 [-0.03, 0.18] |
| plain_sae | 98.4 [96.9, 99.5] | 1.4 [-0.2, 3.1] | 0.15 | 0.04 [-0.10, 0.17] |
| mlp | 98.6 [97.4, 99.5] | 1.6 [0.0, 3.3] | 0.092 | 0.06 [-0.05, 0.18] |

Drop of the SAE edit on the 425 clean pictures: -0.9 [-1.9, -0.2] points -> **holds**

## The official test split alone (75 scenes)

| run | accuracy % | minus A (points) | McNemar p | log p minus A (nats) | share of the gap % |
|---|---|---|---|---|---|
| nothing | 52.0 [46.7, 57.3] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] | 0.0 [0.0, 0.0] |
| oracle | 99.0 [97.7, 100.0] | 47.0 [41.3, 52.3] | 2.6e-41 | 6.73 [5.67, 7.84] | 97.9 [95.3, 100.0] |
| sae | 64.7 [59.0, 70.3] | 12.7 [6.7, 18.7] | 1.5e-05 | 3.05 [2.16, 3.99] | 26.4 [14.5, 37.1] |
| sae_random | 51.7 [46.3, 57.0] | -0.3 [-3.7, 3.0] | 1 | 1.10 [0.66, 1.56] | -0.7 [-8.1, 6.1] |
| sae_untouched | 47.7 [42.7, 53.0] | -4.3 [-8.3, -0.3] | 0.035 | -0.25 [-0.85, 0.37] | -9.0 [-18.4, -0.7] |
| mlp | 81.3 [76.7, 86.0] | 29.3 [22.3, 36.3] | 1.1e-17 | 5.21 [4.12, 6.30] | 61.1 [50.3, 71.0] |
| lin_a | 43.7 [38.3, 49.3] | -8.3 [-11.3, -5.3] | 6e-08 | -1.28 [-1.65, -0.95] | -17.4 [-24.8, -11.0] |
| lin_b | 49.3 [44.3, 54.3] | -2.7 [-6.7, 1.3] | 0.28 | 0.30 [-0.34, 0.95] | -5.6 [-14.7, 2.6] |
| plain_sae | 40.3 [35.3, 45.7] | -11.7 [-15.7, -7.7] | 7.9e-08 | -2.10 [-2.85, -1.35] | -24.3 [-35.1, -15.3] |

## Over and under counting (share of pictures whose total count is too high or too low)

| run | cluttered over % | cluttered under % | clean over % | clean under % |
|---|---|---|---|---|
| clean | 2.8 | 0.2 | 2.8 | 0.2 |
| cluttered | 52.6 | 0.1 |  |  |
| nothing | 52.6 | 0.1 | 2.8 | 0.2 |
| oracle | 3.1 | 0.3 |  |  |
| sae | 33.8 | 0.3 | 1.9 | 0.2 |
| sae_random | 52.6 | 0.0 | 2.8 | 0.5 |
| sae_untouched | 51.2 | 0.3 |  |  |
| mlp | 13.6 | 2.3 | 0.7 | 0.7 |
| lin_a | 60.4 | 0.0 | 5.6 | 0.0 |
| lin_b | 47.2 | 0.1 | 0.9 | 0.7 |
| plain_sae | 55.4 | 0.2 | 1.2 | 0.5 |

## Per fold (cluttered pictures)

| fold | scenes | A % | D % | sae % | mlp % | sae share of the gap % |
|---|---|---|---|---|---|---|
| 0 | 85 | 47.6 | 98.8 | 66.2 | 80.0 | 36.2 |
| 1 | 85 | 46.8 | 96.5 | 65.6 | 84.4 | 37.9 |
| 2 | 85 | 50.9 | 92.9 | 65.3 | 85.9 | 34.3 |
| 3 | 85 | 45.6 | 98.8 | 63.5 | 85.3 | 33.7 |
| 4 | 85 | 45.9 | 97.6 | 67.9 | 85.0 | 42.6 |

## Leak left after the edit (1 − cos with the clean twin, pooled over the tokens of each square type)

| edit | object | background | clutter | object left % | background left % | clutter left % |
|---|---|---|---|---|---|---|
| none | 0.0731 | 0.2112 | 0.4827 | 100 | 100 | 100 |
| sae | 0.0436 | 0.1696 | 0.3253 | 59.7 | 80.3 | 67.4 |
| sae_random | 0.1245 | 0.2388 | 0.6061 | 170.4 | 113.1 | 125.6 |
| lin_a | 0.0943 | 0.2113 | 0.4764 | 129.1 | 100.0 | 98.7 |
| lin_b | 0.0538 | 0.1828 | 0.3800 | 73.6 | 86.6 | 78.7 |
| plain_sae | 0.0875 | 0.1852 | 0.3884 | 119.7 | 87.7 | 80.5 |
| mlp | 0.0322 | 0.1285 | 0.2374 | 44.1 | 60.9 | 49.2 |

## Version information left: part 1's probe 2 on the mean change of the untouched squares (chance 25.0%)

| change read | accuracy % |
|---|---|
| h − h_c (no edit) | 99.9 [99.8, 100.0] |
| sae: h′ − h_c | 99.9 [99.7, 100.0] |
| sae_random: h′ − h_c | 100.0 [100.0, 100.0] |
| lin_a: h′ − h_c | 99.9 [99.8, 100.0] |
| lin_b: h′ − h_c | 99.9 [99.8, 100.0] |
| plain_sae: h′ − h_c | 99.9 [99.8, 100.0] |
| mlp: h′ − h_c | 98.4 [97.7, 98.9] |

## Clutter block on the clean test pictures (425 pictures)

| fold | clean tokens with a clutter slot active % | mean clutter L1 | mean edit on clean tokens |
|---|---|---|---|
| 0 | 36.0 | 1.343 | 0.9176 |
| 1 | 37.6 | 1.453 | 0.9949 |
| 2 | 37.4 | 1.439 | 0.9983 |
| 3 | 35.7 | 1.304 | 0.9017 |
| 4 | 38.6 | 1.462 | 0.9896 |

## Editors trained per fold (validation numbers, reported only)

| fold | training scenes | SAE epochs | SAE mean edit on clean tokens (quiet below) | SAE clutter active on clean % | SAE dead task % | plain rebuild error | MLP leak loss | minutes (SAE / plain / cheap) |
|---|---|---|---|---|---|---|---|---|
| 0 | 340 | 41 | 1.024 (1.364) | 37.6 | 40.0 | 0.1085 | 0.2689 | 21.85 / 38.66 / 5.29 |
| 1 | 340 | 41 | 1.047 (1.364) | 38.1 | 45.0 | 0.1085 | 0.2699 | 22.27 / 37.46 / 5.11 |
| 2 | 340 | 41 | 1.058 (1.364) | 38.0 | 47.9 | 0.1085 | 0.2698 | 21.99 / 38.72 / 5.29 |
| 3 | 340 | 41 | 1.038 (1.364) | 37.7 | 42.8 | 0.1085 | 0.2703 | 22.25 / 37.31 / 5.1 |
| 4 | 340 | 41 | 1.06 (1.364) | 39.2 | 43.5 | 0.1081 | 0.2691 | 22.03 / 39.03 / 5.26 |

