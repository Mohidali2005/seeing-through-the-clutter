# Read back probes: qwen8b on objects

Probe 1 tells clean from cluttered notes of the same thing (50% is guessing). Five folds grouped by scene, ranges from scene bootstrap.

| layer | object notes % | background notes % |
|---|---|---|
| patch embedding | 50.0 [50.0, 50.0] | 50.0 [50.0, 50.0] |
| vision 7 | 97.6 [97.3, 97.9] | 99.7 [99.5, 99.8] |
| vision 14 | 98.9 [98.6, 99.1] | 100.0 [99.9, 100.0] |
| vision 20 | 99.1 [98.9, 99.2] | 100.0 [100.0, 100.0] |
| vision 27 | 99.2 [99.0, 99.4] | 100.0 [99.9, 100.0] |
| hand over | 97.9 [97.7, 98.2] | 99.8 [99.6, 99.9] |
| llm 3 | 98.5 [98.3, 98.8] | 99.7 [99.5, 99.9] |
| llm 6 | 98.8 [98.6, 99.1] | 99.8 [99.6, 99.9] |
| llm 8 | 98.9 [98.6, 99.1] | 99.8 [99.6, 99.9] |
| llm 12 | 99.1 [98.9, 99.2] | 99.8 [99.6, 99.9] |
| llm 18 | 98.6 [98.3, 98.8] | 99.7 [99.5, 99.9] |
| llm 24 | 97.9 [97.6, 98.2] | 99.8 [99.6, 99.9] |
| llm 30 | 97.7 [97.4, 98.0] | 99.8 [99.7, 100.0] |
| llm 36 | 98.1 [97.8, 98.3] | 99.9 [99.8, 100.0] |

Probe 2 names the clutter version from the change in object notes (chance 25.0%).

| layer | accuracy % |
|---|---|
| patch embedding | 25.0 [25.0, 25.0] |
| vision 7 | 99.5 [99.3, 99.7] |
| vision 14 | 99.7 [99.5, 99.8] |
| vision 20 | 99.8 [99.7, 99.9] |
| vision 27 | 99.8 [99.6, 99.9] |
| hand over | 98.8 [98.5, 99.0] |
| llm 3 | 99.7 [99.6, 99.8] |
| llm 6 | 99.7 [99.6, 99.8] |
| llm 8 | 99.7 [99.6, 99.8] |
| llm 12 | 99.8 [99.7, 99.9] |
| llm 18 | 99.1 [98.9, 99.4] |
| llm 24 | 98.1 [97.7, 98.5] |
| llm 30 | 97.8 [97.5, 98.2] |
| llm 36 | 98.3 [97.9, 98.6] |

Check: probe 1 at the patch embedding must be exactly 50%: 50.0000%

