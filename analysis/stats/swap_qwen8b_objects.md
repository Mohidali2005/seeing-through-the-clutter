# Swap test: qwen8b on objects

2000 cluttered images from 500 scenes. Ranges: 95%, 10,000 bootstrap resamples over scenes.

## pooled

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 98.2 [97.0, 99.2] | 40.5 [38.2, 42.8] | 5.5e-229 | 5.28 [4.90, 5.67] |
| cluttered | 57.7 [55.5, 59.9] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 57.7 [55.5, 59.9] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 85.2 [83.2, 87.1] | 27.5 [25.4, 29.6] | 8.7e-132 | 3.98 [3.64, 4.33] |
| C | 63.4 [61.2, 65.6] | 5.8 [4.3, 7.2] | 5.4e-16 | 1.04 [0.84, 1.23] |
| D | 98.2 [97.0, 99.2] | 40.5 [38.2, 42.8] | 5.5e-229 | 5.28 [4.90, 5.67] |
| B_obj | 58.1 [56.0, 60.3] | 0.4 [-0.8, 1.7] | 0.48 | 0.24 [0.11, 0.37] |
| B_bg | 78.8 [76.6, 80.9] | 21.1 [18.9, 23.2] | 4.3e-88 | 3.20 [2.84, 3.56] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 67.9 [63.8, 71.9] %
- leak effect, average of B - A and D - C: 31.1 [29.2, 33.0] points
- clutter effect, average of C - A and D - B: 9.4 [8.1, 10.6] points

## everything

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 98.2 [97.0, 99.2] | 75.4 [71.6, 79.0] | 6.2e-112 | 9.87 [9.12, 10.64] |
| cluttered | 22.8 [19.2, 26.4] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 22.8 [19.2, 26.4] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 67.0 [62.8, 71.0] | 44.2 [39.6, 48.8] | 3.1e-59 | 6.64 [5.94, 7.35] |
| C | 35.6 [31.4, 39.8] | 12.8 [9.2, 16.4] | 6.2e-12 | 2.62 [2.13, 3.12] |
| D | 98.2 [97.0, 99.2] | 75.4 [71.6, 79.0] | 6.2e-112 | 9.87 [9.12, 10.64] |
| B_obj | 23.4 [19.8, 27.2] | 0.6 [-2.4, 3.6] | 0.79 | 0.48 [0.16, 0.79] |
| B_bg | 53.0 [48.6, 57.4] | 30.2 [25.8, 34.6] | 1.9e-34 | 4.85 [4.13, 5.57] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 58.6 [53.3, 63.8] %
- leak effect, average of B - A and D - C: 53.4 [49.9, 56.9] points
- clutter effect, average of C - A and D - B: 22.0 [19.2, 24.8] points

## lookalikes

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 98.2 [97.0, 99.2] | 62.8 [58.6, 67.0] | 4.7e-93 | 8.83 [8.02, 9.66] |
| cluttered | 35.4 [31.2, 39.6] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 35.4 [31.2, 39.6] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 88.8 [86.0, 91.4] | 53.4 [48.8, 58.0] | 1.3e-71 | 7.92 [7.12, 8.73] |
| C | 38.0 [33.8, 42.2] | 2.6 [0.0, 5.2] | 0.079 | 0.61 [0.29, 0.93] |
| D | 98.2 [97.0, 99.2] | 62.8 [58.6, 67.0] | 4.7e-93 | 8.83 [8.02, 9.66] |
| B_obj | 37.0 [32.8, 41.2] | 1.6 [-0.8, 4.0] | 0.24 | 0.51 [0.23, 0.79] |
| B_bg | 79.0 [75.4, 82.6] | 43.6 [38.6, 48.4] | 3.2e-50 | 6.73 [5.89, 7.58] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 85.0 [80.7, 89.0] %
- leak effect, average of B - A and D - C: 56.8 [52.7, 60.9] points
- clutter effect, average of C - A and D - B: 6.0 [4.2, 7.9] points

## random_objects

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 98.2 [97.0, 99.2] | 5.4 [3.2, 7.6] | 1.4e-06 | 0.50 [0.31, 0.71] |
| cluttered | 92.8 [90.4, 95.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 92.8 [90.4, 95.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 98.2 [97.0, 99.2] | 5.4 [3.2, 7.6] | 3.5e-06 | 0.44 [0.24, 0.67] |
| C | 90.6 [88.0, 93.0] | -2.2 [-3.8, -0.6] | 0.013 | -0.14 [-0.23, -0.06] |
| D | 98.2 [97.0, 99.2] | 5.4 [3.2, 7.6] | 1.4e-06 | 0.50 [0.31, 0.71] |
| B_obj | 94.2 [92.0, 96.2] | 1.4 [-0.2, 3.2] | 0.17 | 0.14 [0.02, 0.27] |
| B_bg | 97.0 [95.4, 98.4] | 4.2 [2.2, 6.2] | 4.9e-05 | 0.36 [0.17, 0.58] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 100.0 [85.2, 116.7] %
- leak effect, average of B - A and D - C: 6.5 [4.3, 8.8] points
- clutter effect, average of C - A and D - B: -1.1 [-2.1, -0.2] points

## text_traps

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 98.2 [97.0, 99.2] | 18.4 [14.8, 22.0] | 6.4e-24 | 1.92 [1.48, 2.37] |
| cluttered | 79.8 [76.2, 83.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 79.8 [76.2, 83.2] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 86.8 [83.8, 89.8] | 7.0 [4.0, 10.0] | 1.6e-05 | 0.92 [0.59, 1.26] |
| C | 89.6 [86.8, 92.2] | 9.8 [7.2, 12.6] | 3.2e-13 | 1.05 [0.78, 1.34] |
| D | 98.2 [97.0, 99.2] | 18.4 [14.8, 22.0] | 6.4e-24 | 1.92 [1.48, 2.37] |
| B_obj | 78.0 [74.2, 81.6] | -1.8 [-3.6, 0.0] | 0.078 | -0.17 [-0.32, -0.01] |
| B_bg | 86.2 [83.0, 89.2] | 6.4 [3.4, 9.6] | 5.8e-05 | 0.85 [0.53, 1.18] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 38.0 [23.5, 51.6] %
- leak effect, average of B - A and D - C: 7.8 [5.4, 10.2] points
- clutter effect, average of C - A and D - B: 10.6 [8.3, 12.9] points

## Checks

- A answers equal the plain cluttered answers: 100.00% (largest logit difference 0.0)
- D answers equal the plain clean answers: 100.00% (largest logit difference 0.0)
- parsed answers: 100.00%
- answers that hit the 64 token cap: 0
- greedy path equals the correct answer agrees with the scorer on the plain cluttered rows: 99.95%

