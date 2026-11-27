# Link test: qwen4b on objects

Logistic regression of a right answer on the leak at the hand over (per standard deviation), with clutter version, clutter squares and number of targets held fixed; 2000 pictures, ranges clustered by scene.

- leak coefficient (log odds per SD): -0.463 [-0.672, -0.253], odds ratio 0.63
- negative means more leak goes with more wrong answers

| version | mean leak x 1000 when right | when wrong |
|---|---|---|
| random_objects | 45.97 | 40.18 |
| lookalikes | 49.78 | 56.43 |
| text_traps | 54.83 | 69.03 |
| everything | 131.80 | 161.02 |
