# Read back probes: qwen4b on objects

Probe 1 tells clean from cluttered notes of the same thing (50% is guessing). Five folds grouped by scene, ranges from scene bootstrap.

| layer | object notes % | background notes % |
|---|---|---|
| patch embedding | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| vision 6 | 96.8 [96.5, 97.2] | 99.6 [99.3, 99.8] |
| vision 12 | 98.7 [98.5, 98.9] | 99.9 [99.8, 100.0] |
| vision 18 | 99.3 [99.1, 99.4] | 100.0 [99.9, 100.0] |
| vision 24 | 99.7 [99.5, 99.8] | 100.0 [99.9, 100.0] |
| hand over | 99.2 [99.0, 99.4] | 99.9 [99.8, 100.0] |
| llm 3 | 98.9 [98.7, 99.0] | 99.9 [99.8, 100.0] |
| llm 6 | 99.0 [98.8, 99.2] | 100.0 [99.9, 100.0] |
| llm 8 | 99.1 [99.0, 99.3] | 99.9 [99.8, 100.0] |
| llm 12 | 99.2 [99.0, 99.3] | 99.9 [99.8, 100.0] |
| llm 18 | 98.5 [98.2, 98.7] | 99.9 [99.8, 100.0] |
| llm 24 | 98.0 [97.7, 98.3] | 99.9 [99.8, 100.0] |
| llm 30 | 97.2 [96.9, 97.5] | 99.9 [99.8, 100.0] |
| llm 36 | 97.7 [97.4, 98.0] | 99.9 [99.8, 100.0] |

Probe 2 names the clutter version from the change in object notes (chance 25.0%).

| layer | accuracy % |
|---|---|
| patch embedding | 25.0 [25.0, 25.0] |
| vision 6 | 99.4 [99.1, 99.6] |
| vision 12 | 99.7 [99.6, 99.8] |
| vision 18 | 99.9 [99.8, 100.0] |
| vision 24 | 100.0 [100.0, 100.0] |
| hand over | 99.7 [99.6, 99.8] |
| llm 3 | 99.8 [99.7, 99.9] |
| llm 6 | 99.8 [99.7, 99.9] |
| llm 8 | 99.8 [99.7, 99.9] |
| llm 12 | 99.7 [99.6, 99.9] |
| llm 18 | 99.0 [98.8, 99.2] |
| llm 24 | 98.5 [98.2, 98.8] |
| llm 30 | 97.1 [96.7, 97.5] |
| llm 36 | 97.3 [96.8, 97.7] |

Check: probe 1 at the patch embedding must be exactly 50%: 50.0000%

## Primary test (fixed before any data)

Is it there? Probe 1 on object notes at the hand over, pooled: 99.2 [99.0, 99.4] % -> **yes**

