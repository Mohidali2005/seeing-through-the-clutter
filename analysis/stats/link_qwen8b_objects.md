# Link test: qwen8b on objects

Logistic regression of a right answer on the leak at the hand over (per standard deviation), with clutter version, clutter squares and number of targets held fixed; 2000 pictures, ranges clustered by scene.

- leak coefficient (log odds per SD): -0.570 [-0.867, -0.273], odds ratio 0.57
- negative means more leak goes with more wrong answers

| version | mean leak x 1000 when right | when wrong |
|---|---|---|
| random_objects | 41.96 | 48.40 |
| lookalikes | 47.35 | 53.71 |
| text_traps | 41.43 | 53.99 |
| everything | 140.65 | 166.85 |
