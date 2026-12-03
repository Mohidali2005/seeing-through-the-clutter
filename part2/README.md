# Part 2: untangling the clutter

Part 1 showed that clutter leaks into the image tokens of Qwen3-VL-4B and causes wrong answers, mostly through the
background tokens and inside the language model around layers 16 to 20. Part 2 answers RQ3: can an autoencoder whose
clutter slots are fixed in advance remove that leak at layer 16 and raise accuracy?

- The plan: [docs/plan_v2.docx](docs/plan_v2.docx) (Maryam Zafar, v2, approved by the team).
- The frozen decision rules, gates and settled details: [RULES.md](RULES.md). Read this before any result.
- The cross-fit folds: [folds.csv](folds.csv) (scene id, split, fold 0 to 4 or `val`).

## Stages

Every stage that uses the GPU runs first as a 2-scene probe, then in full. Every run gets a health report in
`analysis/checks/` and no number is read before its checks pass.

| Stage | What | GPU | Status |
|---|---|---|---|
| 0 | Folder, frozen rules, folds | none | done |
| 1 | Ceiling run: clean notes at layer 16 or 20 only, untouched squares or all squares, real answers, 500 scenes; gate G1 | ~2 h | next |
| 2 | Record activations at layers 16 and 20; leak table by square type; linear editors and MLP denoiser; gate G2 | ~1.5 h | |
| 3 | Train the partitioned SAE and the plain SAE; rank clutter slots; pick k, α and the layer on validation; freeze | ~3.5 h | |
| 4 | The test, once: 5-fold cross-fit over 425 scenes, 1,700 cluttered and 425 clean images | ~5 h | |
| 5 | Analysis: primary test, outcome table, mechanism checks | none | |
| 6 | Optional: leave-one-version-out, Qwen3-VL-8B, Gemma 4 E4B, Shapes and Hard | 2 to 10 h | |

## Folders

| Folder | What |
|---|---|
| `src/untangle/` | The Part 2 package. It imports the shared parts (model loading, data, masks, hooks) from Part 1's `tangle` package, which stays unchanged. |
| `tests/` | CPU tests with a tiny random Qwen3-VL and the real processor. |
| `kaggle/` | The launcher for the Kaggle runs (the same kernel as Part 1, so the same pinned environment). |
| `analysis/` | Health reports (`checks/`), result tables (`stats/`) and figures (`figures/`). |
| `runs/` | Raw Kaggle downloads. Not committed. |

## Running the tests

From the repo root, with the environment used for Part 1:

    python -X utf8 -m pytest -p no:warnings

This runs the Part 1 tests and the Part 2 tests. The tests need the datasets in `data/` (see the main README).
