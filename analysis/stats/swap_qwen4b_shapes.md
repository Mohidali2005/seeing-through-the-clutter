# Swap test: qwen4b on shapes

1500 cluttered images from 500 scenes. Ranges: 95%, 10,000 bootstrap resamples over scenes.

## pooled

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 45.4 [41.0, 49.8] | 33.8 [29.7, 37.9] | 2.2e-110 | 6.70 [6.14, 7.26] |
| cluttered | 11.6 [10.0, 13.3] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 11.6 [10.0, 13.3] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 42.2 [38.1, 46.5] | 30.6 [26.7, 34.5] | 8.5e-96 | 6.29 [5.74, 6.84] |
| C | 11.8 [10.1, 13.5] | 0.2 [-0.7, 1.1] | 0.78 | 0.74 [0.57, 0.90] |
| D | 45.4 [41.0, 49.8] | 33.8 [29.7, 37.9] | 2.2e-110 | 6.70 [6.14, 7.26] |
| B_obj | 11.1 [9.5, 12.8] | -0.5 [-1.0, 0.1] | 0.14 | -0.12 [-0.21, -0.04] |
| B_bg | 43.9 [39.7, 48.1] | 32.3 [28.3, 36.2] | 8.7e-103 | 6.57 [6.03, 7.11] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 90.5 [84.7, 96.6] %
- leak effect, average of B - A and D - C: 32.1 [28.3, 36.0] points
- clutter effect, average of C - A and D - B: 1.7 [0.6, 2.8] points

## blobs

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 45.4 [41.0, 49.8] | 42.6 [38.2, 47.2] | 6.7e-58 | 9.36 [8.70, 10.02] |
| cluttered | 2.8 [1.4, 4.4] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 2.8 [1.4, 4.4] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 42.8 [38.4, 47.2] | 40.0 [35.6, 44.6] | 4e-54 | 8.85 [8.17, 9.51] |
| C | 2.6 [1.4, 4.0] | -0.2 [-1.0, 0.4] | 1 | 0.87 [0.65, 1.10] |
| D | 45.4 [41.0, 49.8] | 42.6 [38.2, 47.2] | 6.7e-58 | 9.36 [8.70, 10.02] |
| B_obj | 2.6 [1.4, 4.2] | -0.2 [-0.6, 0.0] | 1 | -0.36 [-0.50, -0.22] |
| B_bg | 43.6 [39.2, 48.0] | 40.8 [36.2, 45.2] | 2.8e-55 | 9.20 [8.55, 9.84] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 93.9 [88.3, 99.6] %
- leak effect, average of B - A and D - C: 41.4 [37.2, 45.7] points
- clutter effect, average of C - A and D - B: 1.2 [-0.1, 2.5] points

## lookalikes

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 45.4 [41.0, 49.8] | 42.0 [37.6, 46.6] | 3.9e-55 | 9.54 [8.74, 10.34] |
| cluttered | 3.4 [2.0, 5.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 3.4 [2.0, 5.0] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 40.4 [36.2, 44.8] | 37.0 [32.6, 41.4] | 5.7e-48 | 9.18 [8.40, 9.98] |
| C | 4.4 [2.6, 6.2] | 1.0 [-0.2, 2.2] | 0.18 | 0.97 [0.74, 1.21] |
| D | 45.4 [41.0, 49.8] | 42.0 [37.6, 46.6] | 3.9e-55 | 9.54 [8.74, 10.34] |
| B_obj | 3.0 [1.6, 4.6] | -0.4 [-1.0, 0.0] | 0.5 | 0.20 [0.10, 0.30] |
| B_bg | 42.6 [38.2, 47.0] | 39.2 [34.6, 43.8] | 4.1e-51 | 9.48 [8.71, 10.26] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 88.1 [81.9, 94.5] %
- leak effect, average of B - A and D - C: 39.0 [34.8, 43.3] points
- clutter effect, average of C - A and D - B: 3.0 [1.5, 4.5] points

## squiggles

| run | accuracy % | minus A (points) | McNemar p | log p minus A |
|---|---|---|---|---|
| clean | 45.4 [41.0, 49.8] | 16.8 [12.2, 21.6] | 9.3e-12 | 1.19 [0.67, 1.73] |
| cluttered | 28.6 [24.6, 32.8] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| A | 28.6 [24.6, 32.8] | 0.0 [0.0, 0.0] | 1 | 0.00 [0.00, 0.00] |
| B | 43.4 [39.0, 47.8] | 14.8 [10.0, 19.6] | 2e-09 | 0.85 [0.33, 1.38] |
| C | 28.4 [24.4, 32.4] | -0.2 [-2.6, 2.4] | 1 | 0.36 [0.19, 0.54] |
| D | 45.4 [41.0, 49.8] | 16.8 [12.2, 21.6] | 9.3e-12 | 1.19 [0.67, 1.73] |
| B_obj | 27.8 [23.8, 31.8] | -0.8 [-2.4, 0.6] | 0.42 | -0.22 [-0.34, -0.10] |
| B_bg | 45.4 [41.0, 50.0] | 16.8 [12.0, 21.6] | 2.5e-11 | 1.03 [0.52, 1.55] |

- share of the clean gap won back by removing the leak, (B - A) / (D - A): 88.1 [75.7, 100.0] %
- leak effect, average of B - A and D - C: 15.9 [11.4, 20.4] points
- clutter effect, average of C - A and D - B: 0.9 [-0.6, 2.4] points

## Checks

- A answers equal the plain cluttered answers: 100.00% (largest logit difference 0.0)
- D answers equal the plain clean answers: 100.00% (largest logit difference 0.0)
- parsed answers: 100.00%
- answers that hit the 64 token cap: 0
- greedy path equals the correct answer agrees with the scorer on the plain cluttered rows: 100.00%

