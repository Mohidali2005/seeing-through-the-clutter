# Leak test: qwen4b on shapes

1500 cluttered images from 500 scenes. Leak = 1 - cosine between clean and cluttered notes of untouched squares.

## Checks

- untouched patches whose patch embedding changed (must be 0): 0
- patches where pixel and processor untouched disagree (must be 0): 0
- largest difference between the two clean copies (0 means the gpu is exact): 0.0
- non finite values in the notes (must be 0): 0
- largest leak at the patch embedding on untouched patches (must be 0): 0.0

## Leak on object squares by version (mean x 1000)

| version | vision 12 | hand over | llm 8 | llm 18 | llm 36 |
|---|---|---|---|---|---|
| squiggles | 5.78 [5.48, 6.08] | 21.07 [19.75, 22.40] | 11.93 [11.16, 12.72] | 14.42 [13.49, 15.35] | 42.17 [40.19, 44.16] |
| blobs | 9.17 [8.72, 9.61] | 29.24 [27.57, 30.91] | 17.09 [16.09, 18.09] | 19.95 [18.80, 21.10] | 53.34 [51.00, 55.66] |
| lookalikes | 9.11 [8.64, 9.58] | 30.14 [28.33, 32.00] | 17.01 [15.98, 18.09] | 20.00 [18.80, 21.23] | 53.75 [51.31, 56.21] |

## Same spots, different look (object leak at the hand over, paired by scene, x 1000)

| comparison | difference |
|---|---|
| blobs minus squiggles | 8.17 [7.33, 9.01] |
| lookalikes minus blobs | 0.90 [0.12, 1.70] |

## Leak at the hand over against distance to the nearest clutter square (mean x 1000)

| distance in squares | untouched squares | leak |
|---|---|---|
| 1 to 1 | 77490 | 455.11 |
| 2 to 2 | 75316 | 226.35 |
| 3 to 3 | 58789 | 146.70 |
| 4 to 5 | 74462 | 118.06 |
| 6 to 99 | 58919 | 93.16 |
