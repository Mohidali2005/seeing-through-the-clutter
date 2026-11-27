# Leak test: qwen4b on hard

4500 cluttered images from 500 scenes. Leak = 1 - cosine between clean and cluttered notes of untouched squares.

## Checks

- untouched patches whose patch embedding changed (must be 0): 0
- patches where pixel and processor untouched disagree (must be 0): 0
- largest difference between the two clean copies (0 means the gpu is exact): 0.0
- non finite values in the notes (must be 0): 0
- largest leak at the patch embedding on untouched patches (must be 0): 0.0

## Leak on object squares by version (mean x 1000)

| version | vision 12 | hand over | llm 8 | llm 18 | llm 36 |
|---|---|---|---|---|---|
| wrong_color | 6.36 [6.02, 6.72] | 17.73 [16.62, 18.90] | 9.60 [8.97, 10.26] | 11.31 [10.59, 12.05] | 35.90 [34.42, 37.43] |
| lookalikes | 6.40 [6.06, 6.78] | 17.56 [16.45, 18.70] | 9.96 [9.32, 10.62] | 11.38 [10.64, 12.13] | 34.55 [33.10, 36.04] |
| text_traps | 9.34 [8.75, 9.97] | 97.17 [87.83, 106.91] | 34.54 [31.77, 37.47] | 73.86 [67.25, 80.70] | 168.98 [157.35, 180.96] |
| everything | 23.22 [22.27, 24.24] | 140.56 [130.84, 150.74] | 60.21 [56.91, 63.70] | 104.49 [97.57, 111.71] | 213.32 [202.28, 224.53] |
| squiggles_2 | 4.65 [4.43, 4.88] | 20.97 [19.26, 22.84] | 9.07 [8.49, 9.69] | 13.14 [12.05, 14.32] | 42.57 [39.89, 45.47] |
| squiggles_4 | 8.03 [7.67, 8.40] | 36.75 [34.05, 39.56] | 16.41 [15.41, 17.43] | 24.53 [22.68, 26.48] | 69.14 [64.92, 73.51] |
| squiggles_8 | 12.86 [12.30, 13.44] | 43.56 [40.82, 46.43] | 22.80 [21.57, 24.08] | 29.66 [27.60, 31.85] | 77.76 [73.40, 82.29] |
| squiggles_16 | 17.14 [16.44, 17.86] | 46.72 [44.48, 49.04] | 28.18 [26.85, 29.55] | 31.34 [29.65, 33.11] | 79.61 [76.17, 83.19] |
| other_shapes | 6.38 [6.08, 6.69] | 16.58 [15.63, 17.60] | 9.54 [8.98, 10.16] | 10.99 [10.35, 11.68] | 34.73 [33.46, 36.09] |

## Same spots, different look (object leak at the hand over, paired by scene, x 1000)

| comparison | difference |
|---|---|
| squiggles_4 minus squiggles_2 | 15.78 [13.82, 17.91] |
| squiggles_8 minus squiggles_4 | 6.81 [4.95, 8.73] |
| squiggles_16 minus squiggles_8 | 3.16 [1.50, 4.76] |
| other_shapes minus squiggles_16 | -30.14 [-31.95, -28.40] |

## Leak at the hand over against distance to the nearest clutter square (mean x 1000)

| distance in squares | untouched squares | leak |
|---|---|---|
| 1 to 1 | 205378 | 487.65 |
| 2 to 2 | 210178 | 293.82 |
| 3 to 3 | 180379 | 212.07 |
| 4 to 5 | 248880 | 167.23 |
| 6 to 99 | 201575 | 129.29 |
