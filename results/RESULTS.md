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
| `runs/R4d/` | E1 (`e1_*.json`, per-step losses and escape steps) and E2 (`e2_*.json`, per-step update counts, momentum zeros, MLP activity, effective bits) |

Trained master weights (`maitres_*.pt`, int64, 26 MB each) are not included; rerunning the notebooks regenerates them, and integer runs reproduce the same fingerprints.
