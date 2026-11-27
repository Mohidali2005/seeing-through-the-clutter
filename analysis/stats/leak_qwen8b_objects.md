# Leak test: qwen8b on objects

2000 cluttered images from 500 scenes. Leak = 1 - cosine between clean and cluttered notes of untouched squares.

## Checks

- untouched patches whose patch embedding changed (must be 0): 0
- patches where pixel and processor untouched disagree (must be 0): 0
- largest difference between the two clean copies (0 means the gpu is exact): 0.0
- non finite values in the notes (must be 0): 0
- largest leak at the patch embedding on untouched patches (must be 0): 0.0

## Leak on object squares by version (mean x 1000)

| version | vision 13 | hand over | llm 8 | llm 18 | llm 36 |
|---|---|---|---|---|---|
| random_objects | 14.03 [13.41, 14.66] | 42.43 [40.55, 44.28] | 20.34 [19.42, 21.26] | 48.09 [46.22, 49.93] | 184.01 [178.29, 189.66] |
| lookalikes | 17.06 [16.29, 17.84] | 51.46 [49.17, 53.73] | 24.38 [23.27, 25.47] | 59.41 [57.09, 61.68] | 208.88 [202.76, 214.84] |
| text_traps | 4.38 [4.09, 4.69] | 43.97 [42.13, 45.85] | 20.22 [19.38, 21.10] | 59.53 [57.60, 61.50] | 221.49 [216.04, 227.05] |
| everything | 36.22 [34.90, 37.54] | 160.88 [156.05, 165.73] | 78.06 [75.64, 80.48] | 151.16 [147.45, 154.84] | 383.43 [376.93, 389.80] |

## Leak at the hand over against distance to the nearest clutter square (mean x 1000)

| distance in squares | untouched squares | leak |
|---|---|---|
| 1 to 1 | 100684 | 549.80 |
| 2 to 2 | 94018 | 338.48 |
| 3 to 3 | 75289 | 260.08 |
| 4 to 5 | 101024 | 226.43 |
| 6 to 99 | 86610 | 184.49 |
