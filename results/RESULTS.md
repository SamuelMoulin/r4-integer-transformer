# Results (transcribed from the notebook logs)

All values in bit/byte unless stated. One NVIDIA A100, November 2026. See the technical note for definitions.

## R4a-bis: memorization of a 2,619-byte text (sliding evaluation, 2,618 scored bytes)

| Configuration | bit/byte | Exact | Greedy bytes before first error |
|---|---|---|---|
| Integer reversible | 0.0082 | 99.89 % | 256 / 256 |
| Integer standard | 0.0077 | 99.81 % | 256 / 256 |
| Float32 reversible | 0.0143 | 99.73 % | not measured |
| Float32 standard | 0.0071 | 99.85 % | not measured |

Integrity: x0 reconstruction and stored = reconstructed gradients (36 tensors) bit-exact at all control points; 0 / 112,000 exponent mismatches; 0 floating-point tensors on a full step; identical 50-step hashes.

## R4b: French Wikipedia, 4,000 steps, test split (198,937 bytes)

| Group | Seed 0 | Seed 1 | Seed 2 | Mean ± sd | s/step | Peak MiB |
|---|---|---|---|---|---|---|
| A integer reversible | 2.3797 | 2.6347 | 2.4278 | 2.4807 ± 0.1355 | 0.238 | 451 |
| C integer standard | 2.5965 | 2.8574 | 2.5341 | 2.6627 ± 0.1715 | 0.193 | 1158 |
| D BF16 reversible | 2.4547 | 2.6398 | 2.6477 | 2.5808 ± 0.1092 | 0.015 | 157 |
| D-std BF16 standard | 2.5077 | 2.8441 | 2.4629 | 2.6049 ± 0.2084 | 0.014 | 145 |

Pre-registered rule (threshold max(0.02, 2 s)): A − D = −0.100 (threshold 0.246), C − D-std = +0.058 (0.382), A − C = −0.182 (0.309): parity in all three.
Integrity: 12,000 / 12,000 per-step reconstructions; control B hash = A hash after 20 steps (182b227faed1012e); no overflow, no all-zero tensor.


## R4b-confirm: 8 new paired seeds (10–17), frozen engine

| Group | Mean test | Median | Min | Max |
|---|---|---|---|---|
| A integer reversible | 2.633 | 2.638 | 2.339 | 3.082 |
| C integer standard | 2.737 | 2.574 | 2.408 | 3.274 |
| D BF16 reversible | 2.459 | 2.449 | 2.337 | 2.607 |
| D-std BF16 standard | 2.590 | 2.571 | 2.488 | 2.731 |

Primary, d = A − C: −0.104 bit/byte, 95 % CI [−0.372, +0.164], 6/8 negative → inconclusive. Secondary: D − D-std = −0.131 [−0.221, −0.040]; A − D = +0.174 [+0.006, +0.342].

## R4d: diagnostic study

E1: of the 7 integer runs with a late plateau escape (after step 1,500), 6 are also late in BF16 started from the same weights. Integer − BF16 from the same weights, 16 pairs: escape step median −38; test loss −0.029 bit/byte, 95 % CI [−0.172, +0.114]. BF16 from integer weights − BF16 from its own weights: +0.190 [+0.007, +0.372]. Intervals take the seed as the independent unit (A and C of a seed share their initial weights; their differences are averaged per seed, Student, 7 df).
E2: 5 replays reproduce the original per-step losses exactly; R_dead = 0.000; zero-momentum share 0.034 (late) vs 0.032 (healthy); activation effective bits within 0.5 bit.

## R5 (note v1.1, §5.10): late-MLP silence, Lion asymmetry, warm-up schedule

Same corpus, recipe and 4,000-step schedule as R4b-confirm. Engine `src/r5_entier.py` (SHA-256 83c77287da13e242…) = R4 engine + options off by default; twin `src/r5_jumeau.py` (af1d0c6b83fce49b…). A = integer reversible, D = BF16 reversible. Paired Student 95 % intervals, seed as the unit.

**R5a, silence at step 4,000** (share of MLP neurons with no positive pre-activation on a fixed 1,024-byte validation batch; blocks 0–3):

| Run | b0 | b1 | b2 | b3 |
|---|---|---|---|---|
| A10 | 0 % | 8.9 % | 99.9 % | 100 % |
| D10 | 0.6 % | 2.2 % | 99.9 % | 100 % |
| C10 | 0 % | 40.8 % | 66.3 % | 75.0 % |
| D-std10 | 0 % | 27.7 % | 61.8 % | 73.0 % |
| A13 | 0 % | 90.7 % | 99.2 % | 99.6 % |
| D13 | 0 % | 35.8 % | 99.8 % | 99.9 % |
| C13 | 0 % | 39.5 % | 61.4 % | 74.2 % |
| D-std13 | 0 % | 32.0 % | 84.6 % | 65.9 % |

Integer replays reproduce the R4b-confirm test losses exactly. Lion asymmetry: in integer runs all 21–39 M instances of the stuck regime (zero gradient, momentum in [−99, −1]) moved up; over the last 1,000 steps 85–96 % of zero-gradient movers went up (BF16: 49.8–51.3 %).

**BF16 interventions** (Δ test vs D, bit/byte):

| Study | Intervention | Seeds | Δ, 95 % CI |
|---|---|---|---|
| R5b | swap stream roles in odd blocks | 10–17 | +0.849 [+0.683, +1.016] |
| R5c | MLPs 0–1 × 1/4 | 10–17 | +0.612 [+0.349, +0.875] |
| R5c | MLPs 2–3 × 4 (R) | 10–17 | −0.067 [−0.161, +0.027] |
| R5d | MLPs 2–3 × 4 (R) | 10–25 | −0.126 [−0.197, −0.055] (new seeds 18–25 alone: −0.185 [−0.296, −0.074]) |
| R5d | MLPs 2–3 removed from the start | 10–25 | +0.429 [+0.324, +0.534] |
| R5g | × 4 until step 1,500, then down to × 1 at 2,000 (early) | 10–25 | −0.126 [−0.198, −0.054]; early − R: +0.0001 [−0.006, +0.007] |
| R5g | × 1, then up to × 4 at 2,000 (late) | 10–25 | +0.0005 [−0.016, +0.017] |

R5c: removing the silent MLPs 2–3 after training changes the test loss by +0.0000 to +0.0085 (10/10 runs); removing attention 2–3 costs +0.19 to +30.

**R5e, coefficient scan** (BF16, seeds 10–25):

| Coefficient | Mean test | Median plateau escape | Block-1 MLP silent ≥ 90 % |
|---|---|---|---|
| × 1 | 2.5422 | 1,224.5 | 7/16 |
| × 2 | 2.4025 | 1,162.5 | 3/16 |
| × 4 | 2.4162 | 1,141.5 | 1/16 |
| × 8 | 2.6314 | 1,365.0 | 0/16 |
| × 16 | 2.7760 | 1,422.5 | 0/16 |

× 2 − × 4: −0.014 [−0.085, +0.058]; × 8 − × 4: +0.215 [+0.085, +0.345]; × 16 − × 4: +0.360 [+0.240, +0.480].

**Integer runs** (all: 4,000/4,000 exact reconstructions, no floating-point exception):

| Study | Comparison | Seeds | Δ, 95 % CI | Improved |
|---|---|---|---|---|
| R5f | constant × 4 − A | 10–13 | −0.048 [−0.428, +0.333] | 3/4 |
| R5f | Lion fix − A | 10–13 | +0.046 [−0.116, +0.209] | 2/4 |
| R5f | × 4 + Lion fix − Lion fix | 10–13 | −0.254 [−0.536, +0.027] | 4/4 |
| R5h | warm-up + Lion fix − A (primary) | 14–21 | −0.143 [−0.210, −0.077] | 8/8 |
| R5h | warm-up + Lion fix − A | 10–21 | −0.165 [−0.226, −0.104] | 12/12 |
| R5i | warm-up alone − A | 14–21 | −0.177 [−0.289, −0.066] | 7/8 |
| R5i | Lion fix, given the warm-up | 14–21 | +0.034 [−0.059, +0.126] | 3/8 |

Zero-gradient MLP input weights still moving at step 4,000 (R5h, seeds 14–21): A 2,362,505 of 5,204,736 (98 % upward); warm-up + Lion fix 172,243 of 4,235,785 (49 % upward).

R5f note: the integrity line printed by the notebook as run showed "✗" because it tested `zero_float == 0`, while that field counts the operations checked by the float detector (a float raises an exception). All 12 runs had 4,000/4,000 exact reconstructions and no exception; the published notebook carries the corrected test.

## Files provided

Raw outputs of the runs, as written by the notebooks (JSON, keys in French; see `GLOSSARY.md`):

| Path | Content |
|---|---|
| `runs/R4a_bis/bilan.json` | verdicts and final metrics of R4a-bis (integer and float32, both modes) |
| `runs/R4a_bis/telemetrie_rev.json`, `telemetrie_std.json` | per-step exponent of every tracked tensor (`exposants`), exponent change counts, Lion re-framing events (`lion`: step, tensor, old and new exponent, bits), per-step batch loss, evaluation curve, clipping and mismatch counters |
| `runs/R4b/bilan.json` | verdicts, decision-rule values and per-run metrics of R4b |
| `runs/R4b/course_<group>_<seed>.json` | one file per run: validation/test/train-subset loss and exact rate, time per step, peak memory, per-step reconstruction counts (`rec_ok`, `rec_ko`), exponent mismatches, clippings, Lion events, per-tensor exponent drift summary (`derive`), per-step batch loss, validation curve |
| `runs/R4b/controle_B.json` | stored-path control B: parameter hashes of B and A after 20 steps |
| `runs/R4b_confirm/` | `bilan.json` (pre-registered analysis) and one `course_<group>_<seed>.json` per run, seeds 10–17 |
| `runs/R5a/` … `runs/R5i/` | the outputs of each R5 notebook as downloaded (corpus files excluded): one JSON per run (test loss, final ablations, silence and branch-share history every 50 steps, zero-gradient drift counts, silent-neuron margins; per-step batch losses from R5c on; reconstruction counts for integer runs) and the notebook's `bilan.json` |
| `runs/R4d/` | E1 (`e1_*.json`, per-step losses and escape steps) and E2 (`e2_*.json`, per-step update counts, momentum zeros, MLP activity, effective bits) |

Trained master weights (`maitres_*.pt`, int64, 26 MB each) are not included; rerunning the notebooks regenerates them, and integer runs reproduce the same fingerprints.
