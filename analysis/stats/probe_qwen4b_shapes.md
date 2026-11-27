# Read back probes: qwen4b on shapes

Probe 1 tells clean from cluttered notes of the same thing (50% is guessing). Five folds grouped by scene, ranges from scene bootstrap.

| layer | object notes % | background notes % |
|---|---|---|
| patch embedding | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| vision 6 | 95.7 [95.2, 96.3] | 99.5 [99.2, 99.7] |
| vision 12 | 97.7 [97.3, 98.1] | 100.0 [99.9, 100.0] |
| vision 18 | 99.6 [99.5, 99.7] | 100.0 [100.0, 100.0] |
| vision 24 | 99.3 [99.1, 99.5] | 99.9 [99.8, 100.0] |
| hand over | 98.0 [97.7, 98.4] | 99.8 [99.6, 99.9] |
| llm 3 | 98.3 [97.9, 98.6] | 99.9 [99.7, 100.0] |
| llm 6 | 98.1 [97.8, 98.4] | 99.9 [99.7, 100.0] |
| llm 8 | 97.9 [97.5, 98.2] | 99.9 [99.7, 100.0] |
| llm 12 | 97.5 [97.0, 97.9] | 99.9 [99.7, 100.0] |
| llm 18 | 96.6 [96.1, 97.1] | 99.8 [99.6, 99.9] |
| llm 24 | 95.7 [95.1, 96.2] | 99.8 [99.6, 99.9] |
| llm 30 | 94.1 [93.5, 94.8] | 99.8 [99.5, 99.9] |
| llm 36 | 94.0 [93.3, 94.7] | 99.4 [99.1, 99.7] |

Probe 2 names the clutter version from the change in object notes (chance 33.3%).

| layer | accuracy % |
|---|---|
| patch embedding | 33.3 [33.3, 33.3] |
| vision 6 | 99.4 [99.1, 99.6] |
| vision 12 | 99.7 [99.5, 99.8] |
| vision 18 | 99.9 [99.8, 100.0] |
| vision 24 | 99.7 [99.5, 99.8] |
| hand over | 99.1 [98.8, 99.4] |
| llm 3 | 99.7 [99.5, 99.9] |
| llm 6 | 99.6 [99.4, 99.8] |
| llm 8 | 99.5 [99.3, 99.7] |
| llm 12 | 99.4 [99.2, 99.6] |
| llm 18 | 98.6 [98.2, 98.9] |
| llm 24 | 97.7 [97.2, 98.1] |
| llm 30 | 96.4 [95.9, 96.9] |
| llm 36 | 94.9 [94.2, 95.6] |

Check: probe 1 at the patch embedding must be exactly 50%: 50.0000%

