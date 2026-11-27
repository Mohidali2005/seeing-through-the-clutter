# Read back probes: qwen4b on hard

Probe 1 tells clean from cluttered notes of the same thing (50% is guessing). Five folds grouped by scene, ranges from scene bootstrap.

| layer | object notes % | background notes % |
|---|---|---|
| patch embedding | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| vision 6 | 97.2 [96.8, 97.5] | 99.7 [99.5, 99.8] |
| vision 12 | 99.1 [98.9, 99.2] | 100.0 [99.9, 100.0] |
| vision 18 | 99.8 [99.7, 99.8] | 100.0 [100.0, 100.0] |
| vision 24 | 99.7 [99.6, 99.8] | 99.9 [99.9, 100.0] |
| hand over | 99.0 [98.8, 99.1] | 100.0 [99.9, 100.0] |
| llm 3 | 99.1 [98.9, 99.2] | 99.9 [99.8, 100.0] |
| llm 6 | 99.0 [98.9, 99.2] | 99.9 [99.8, 100.0] |
| llm 8 | 99.0 [98.8, 99.1] | 99.9 [99.9, 100.0] |
| llm 12 | 98.7 [98.5, 98.9] | 99.9 [99.9, 100.0] |
| llm 18 | 98.1 [97.8, 98.3] | 99.9 [99.8, 100.0] |
| llm 24 | 97.3 [97.0, 97.6] | 99.9 [99.9, 100.0] |
| llm 30 | 96.5 [96.1, 96.8] | 99.7 [99.6, 99.9] |
| llm 36 | 97.2 [96.8, 97.5] | 99.6 [99.4, 99.7] |

Probe 2 names the clutter version from the change in object notes (chance 11.1%).

| layer | accuracy % |
|---|---|
| patch embedding | 11.1 [11.1, 11.1] |
| vision 6 | 98.3 [98.0, 98.6] |
| vision 12 | 99.3 [99.1, 99.4] |
| vision 18 | 99.5 [99.4, 99.6] |
| vision 24 | 99.3 [99.1, 99.4] |
| hand over | 98.1 [97.8, 98.3] |
| llm 3 | 98.8 [98.5, 99.0] |
| llm 6 | 98.6 [98.4, 98.8] |
| llm 8 | 98.6 [98.3, 98.8] |
| llm 12 | 98.2 [97.9, 98.5] |
| llm 18 | 96.8 [96.4, 97.1] |
| llm 24 | 94.4 [93.9, 94.9] |
| llm 30 | 91.9 [91.3, 92.4] |
| llm 36 | 88.8 [88.0, 89.5] |

Check: probe 1 at the patch embedding must be exactly 50%: 50.0000%

