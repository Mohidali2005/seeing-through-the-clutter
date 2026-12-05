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
| 1 | Ceiling run: clean notes at layer 16 or 20 only, untouched squares or all squares, real answers, 500 scenes; gate G1 | 2.0 h | done 2026-12-04: G1 **pass** ([stats](analysis/stats/ceiling_qwen4b_objects.md), [checks](analysis/checks/kaggle_ceiling_01.md)) |
| 2 | Record activations at layers 16 and 20; leak table by square type; linear editors and MLP denoiser; gate G2 | 0.8 h | done 2026-12-04: G2 **pass** ([stats](analysis/stats/editors_qwen4b_objects.md), [checks](analysis/checks/kaggle_editors_01.md)) |
| 3 | Train the partitioned SAE and the plain SAE; rank clutter slots; pick k, α and the layer on validation; freeze | 5.0 h | done 2026-12-05: layer 16, every clutter slot, α = −0.5; settings frozen ([stats](analysis/stats/sweep_qwen4b_objects.md), [checks](analysis/checks/kaggle_sae_01.md), [RULES section 10](RULES.md)) |
| 4 | The test, once: 5-fold cross-fit over 425 scenes, 1,700 cluttered and 425 clean images | 6.2 h | done 2026-12-05: **success**, gap closed 37.0 [33.0, 41.1]%; RQ3 yes ([stats](analysis/stats/test_qwen4b_objects.md), [checks](analysis/checks/kaggle_test_01.md)) |
| 5 | Analysis: primary test, outcome table, mechanism checks | none | |
| 6 | Optional: leave-one-version-out, Qwen3-VL-8B, Gemma 4 E4B, Shapes and Hard | 2 to 10 h | |

## Results so far

**Stage 1, ceiling of a one-layer edit** (Qwen3-VL-4B, Objects, 2,000 cluttered pictures, all four versions pooled).
A is the plain cluttered picture (47.5%), D the plain clean one (97.2%).

| Clean notes given at one layer only | Accuracy % | Share of D − A % |
|---|---|---|
| Layer 16, all 256 image tokens (`cut16_all`) | 96.9 | 99.3 |
| Layer 16, untouched squares only (`cut16_U`) | 65.3 | 35.8 |
| Layer 20, all image tokens (`cut20_all`) | 78.3 | 62.0 |
| Layer 20, untouched squares only (`cut20_U`) | 61.4 | 28.0 |

A perfect edit of the image tokens at layer 16 brings every version back to the clean level, text traps included.
At a single layer, most of that comes from the clutter squares themselves; the untouched squares alone give about a
third. By layer 20 the question has already read much of the clutter. Gate G1 (validation scenes): `cut16_all` − A
= +50.0 [44.7, 55.3] points, log p +7.47 [6.43, 8.51] nats, so it passes.

**Stage 2, cheap editors at layer 16** (fitted on the 350 training scenes, 448,000 token pairs; evaluated on the 75
validation scenes: 300 cluttered and 75 clean pictures). Each editor sees only the cluttered notes and must predict
and remove the leak on all 256 image tokens; none sees the clean twin at test time.

| Editor (cluttered pictures, pooled) | Accuracy % | Minus A (points) | Share of D − A % |
|---|---|---|---|
| None (A) | 48.3 | 0 | 0 |
| Oracle: clean notes at layer 16 | 98.3 | +50.0 [44.7, 55.3] | 99.3 |
| Ablate to the clean mean (`lin_a`, k = 1) | 41.0 | −7.3 [−10.3, −4.3] | −14.6 |
| Reduced-rank ridge (`lin_b`, rank 16) | 52.7 | +4.3 [1.3, 7.3] | 8.6 |
| MLP denoiser | 84.0 | +35.7 [29.7, 41.7] | 70.9 |
| Random edit of the MLP's size | 46.3 | −2.0 [−5.7, 1.7] | −4.0 |

The MLP denoiser closes 71% of the gap: 62.7% on everything, 69.2% on look-alikes, 88.5% on text traps. It does not
hurt clean pictures (98.7% to 100%). The linear editors barely help, so the leak is not a low-rank direction
that a linear map can subtract. A random edit of the same size does not raise accuracy, although it raises the log
probability a little (+1.31 [0.85, 1.78] nats). Gate G2 (MLP − A on validation): +35.7 points, log p
+5.88 [5.02, 6.74] nats, so it passes and the SAE stage goes ahead. The MLP (71%) shows how much a per-token
edit learned from training pairs can recover at this layer; the SAE's required comparison is still the norm-matched
random edit (RULES section 3), and the outcome table reads it against the linear editors. No editor reached the
quiet threshold on clean tokens, so each family's quietest setting was taken (rule 9.4). The MLP's best validation
epoch was 46 of the 50 allowed.

**Stage 3, autoencoders and the choice of k, α and layer** (trained on the 350 training scenes; chosen on the same 75
validation scenes as stage 2). Six partitioned SAEs and two plain SAEs were trained at layer 16. Only the two settings
with λ₁ = 3e-3 were quiet on clean tokens; rule 9.4 took the one with 256 clutter slots (lower validation leak loss).
Its clutter block explains 44% of the leak on object squares, 24% on background squares and 48% on clutter squares.
The clutter slots were ranked by attribution, which agrees with direct ablation of the top 16 (Spearman 0.84 at layer
16). The sweep then switched off the top k slots, keeping the share α of each:

| Edit (cluttered pictures, pooled) | Accuracy % | Minus A (points) | Share of D − A % |
|---|---|---|---|
| None (A) | 48.3 | 0 | 0 |
| Oracle at layer 16 | 98.3 | +50.0 [44.7, 55.3] | 99.3 |
| Layer 16, every clutter slot, α = 0 (the trained edit) | 56.3 | +8.0 [3.3, 12.7] | 15.9 |
| **Layer 16, every clutter slot, α = −0.5 (chosen)** | **70.7** | **+22.3 [17.0, 27.7]** | **44.4** |
| Layer 16, top 64 slots, α = −0.5 | 59.7 | +11.3 [7.0, 16.0] | 22.5 |
| Layer 20, top 64 slots, α = −0.5 (best at layer 20) | 63.7 | +15.3 [11.0, 20.0] | 30.5 |

The chosen edit's share of the gap by version: everything 49%, look-alikes 25%, text traps 73% (random objects has
little to win: A is 90.7%). Clean pictures go from 98.7% to 100%. Removing the predicted leak 1.5 times (α = −0.5)
works much better than removing it once, so the clutter block most likely under-predicts the leak; α = −0.5 is the
end of the grid, which was not widened after the data. On these validation pictures the SAE edit sits between the
ridge editor (+4.3) and the MLP denoiser (+35.7). These are validation numbers used to choose the settings, not the
test: the test (stage 4) trains every editor again on each fold and edits scenes it never saw. The frozen settings
are in [RULES.md](RULES.md) section 10.

**Stage 4, the test** (run once with the frozen settings). Five-fold cross-fit over the 425 scenes outside
validation: each fold's editors were trained again on the other 340 scenes and edited only their own 85, so every one
of the 1,700 cluttered and 425 clean pictures was edited by editors that never saw its scene. Every built-in check
passed before any result was read, including the quiet check (each fold's SAE edits clean tokens by 1.02 to 1.06,
limit 1.364) and the exact match of the oracle row with stage 1's `cut16_all` on all 1,700 pictures. The analysis
script was written before the run.

| Edit (1,700 cluttered pictures, pooled) | Accuracy % | Minus A (points) | Share of D − A % |
|---|---|---|---|
| None (A) | 47.4 | 0 | 0 |
| Oracle: clean notes at layer 16 | 96.6 | +49.2 [46.6, 51.8] | 99.3 |
| **Partitioned SAE, every clutter slot, α = −0.5** | **65.7** | **+18.4 [16.1, 20.7]** | **37.0 [33.0, 41.1]** |
| Random edit of the SAE edit's size | 47.4 | 0.0 [−1.4, 1.5] | 0.0 |
| SAE edit on the untouched squares only | 48.3 | +0.9 [−0.9, 2.8] | 1.9 |
| Ablate to the clean mean (`lin_a`) | 39.6 | −7.7 [−9.2, −6.3] | −15.5 |
| Reduced-rank ridge (`lin_b`) | 52.7 | +5.4 [3.4, 7.4] | 10.8 |
| Plain SAE, top 256 features, α = −0.5 | 44.2 | −3.2 [−5.2, −1.2] | −6.4 |
| MLP denoiser | 84.1 | +36.8 [34.0, 39.5] | 74.1 |

- **Primary test (RULES section 2): success.** The 95% range of gap closed, 33.0% to 41.1%, is above 0.
- **Required comparison (section 3): holds.** SAE minus the random edit is +18.4 [16.2, 20.5] points (log p +2.80
  [2.50, 3.11] nats). The SAE also beats both linear editors (+26.1 and +13.0 points) and the plain SAE (+21.5).
  Section 5 therefore reads: **sparse clutter slots untangle the clutter; RQ3: yes.**
- **Clean pictures (section 4): hold.** The SAE edit moves the 425 clean pictures from 96.9% to 97.9%; the accuracy
  drop is −0.9 [−1.9, −0.2] points, so its upper end is below 2.
- **By version** (SAE share of the gap; MLP in brackets): text traps 81.7% (94.9%), everything 33.6% (63.0%),
  look-alikes 15.4% (71.3%), random objects 18.8% with a range across 0 (A is already 89.4%). This is the reverse of
  the prediction in section 4 (look-alikes most, text traps least): the clutter slots capture text well and
  look-alikes poorly.
- **The official 75-scene test split alone:** SAE 64.7% against A 52.0%, 26.4 [14.5, 37.1]% of the gap.
- **Per fold:** 33.7% to 42.6% of the gap, so no single fold carries the result.
- **The MLP denoiser does better** (+18.4 points over the SAE). The SAE recovers about half of what a dense per-token
  editor at the same layer recovers. Its advantage is that the edit is made of named, sparse clutter slots.

**Mechanism (section 8, no extra model run).** The SAE edit removes 40% of the leak on object squares, 20% on
background squares and 33% on clutter squares (1 − cos with the clean twin; the MLP removes 56%, 39% and 51%). Almost
all of its accuracy gain comes from the edit on the clutter squares: restricted to the untouched squares it gives +0.9
points, 5.4 [−5.7, 15.3]% of what `cut16_U` (clean untouched notes, 35.2% of the gap) reaches. Part 1 found the
harmful leak mostly in the background tokens, and this SAE does not remove it. Part 1's probe 2 still names the
version from the edited change on the untouched squares 99.9% of the time (98.4% after the MLP), so the version
information is not removed, only reduced. The clutter block is active on 36% to 39% of clean tokens in every fold.

**Caveats.** α = −0.5 is the end of the stage 3 grid (the edit removes the predicted leak 1.5 times, which suggests
the clutter block under-predicts the leak); about 40% to 48% of task slots are dead in every fold; one model (Qwen3-VL-4B)
on one dataset (Objects).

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
