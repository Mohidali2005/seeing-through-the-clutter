# Leak test: qwen4b on objects

2000 cluttered images from 500 scenes. Leak = 1 - cosine between clean and cluttered notes of untouched squares.

## Checks

- untouched patches whose patch embedding changed (must be 0): 0
- patches where pixel and processor untouched disagree (must be 0): 0
- largest difference between the two clean copies (0 means the gpu is exact): 0.0
- non finite values in the notes (must be 0): 0
- largest leak at the patch embedding on untouched patches (must be 0): 0.0

## Leak on object squares by version (mean x 1000)

| version | vision 12 | hand over | llm 8 | llm 18 | llm 36 |
|---|---|---|---|---|---|
| random_objects | 9.12 [8.66, 9.58] | 45.38 [42.73, 48.13] | 20.48 [19.33, 21.67] | 50.78 [48.45, 53.07] | 160.73 [155.32, 166.00] |
| lookalikes | 12.75 [12.11, 13.37] | 54.37 [51.15, 57.59] | 26.03 [24.58, 27.48] | 62.71 [60.04, 65.35] | 182.81 [177.06, 188.28] |
| text_traps | 2.25 [2.12, 2.38] | 60.99 [57.65, 64.47] | 20.30 [19.36, 21.28] | 64.53 [62.23, 66.92] | 202.91 [197.79, 208.05] |
| everything | 24.93 [23.92, 25.93] | 157.40 [151.30, 163.56] | 70.80 [68.19, 73.39] | 160.62 [156.48, 164.67] | 365.21 [359.04, 371.30] |

## Leak at the hand over against distance to the nearest clutter square (mean x 1000)

| distance in squares | untouched squares | leak |
|---|---|---|
| 1 to 1 | 100684 | 546.35 |
| 2 to 2 | 94018 | 317.88 |
| 3 to 3 | 75289 | 222.50 |
| 4 to 5 | 101024 | 179.85 |
| 6 to 99 | 86610 | 141.83 |
