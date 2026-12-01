# Glossary of identifiers

The code is published exactly as it ran, so identifiers and comments are in French. Main names:

| Identifier | Meaning |
|---|---|
| `r4_entier.py` | integer training engine (no floating point) |
| `r4_jumeau.py` | float reference ("twin"): aligned float64 twin and the float model `Modele` |
| `Echelles`, `cadrer` | scale manager; bring an accumulator back to 14 bits and record its exponent |
| `Q`, `FP` | quantized tensor (q, e); gradient (mantissa m, exponent e) |
| `decale(x, s)` | x · 2^-s with rounding |
| `mm`, `mm27` | exact integer matrix products (14×14 bits; 27×14 bits) |
| `initialiser`, `utilises` | integer initialization of masters; 14-bit copies used in products |
| `avant`, `arriere`, `inverser` | forward pass, backward pass, inversion of the reversible stack |
| `branche_F`, `branche_G` | attention branch and MLP branch of a block |
| `perte` | base-2 cross-entropy (bits) and its gradient |
| `Lion`, `pas_` | integer Lion optimizer, one optimizer step |
| `pas_apprentissage` | one training step |
| `evaluer_glissant` | sliding-window evaluation (bit/byte, exact predictions) |
| `generer` | greedy generation |
| `empreinte` | SHA-256 fingerprint of all masters |
| `SansFloat` | runtime detector that raises on any floating-point tensor |
| `P_FINES` | R4a-bis numerical fix (30-bit probabilities, 26-bit gradient mantissas); `False` reproduces R4a |
| `mode="rev"` / `"std"` | reversible / standard architecture |
| `reconstruire` | rebuild activations during backward instead of storing them |
| `rec_ok`, `rec_ko` | per-step bit-exact reconstructions of x0, successes / failures |
| `ecarts`, `verifies` | exponent mismatches / exponents compared during reconstruction |
| `ecretages`, `nuls` | 14-bit clippings / all-zero tensors |
| `bit/octet` | bit/byte |
| `r5_entier.py`, `r5_jumeau.py` | R5 engine and twin (note v1.1, §5.10): the R4 files plus options, all off by default |
| `ALTERNER` | swap the roles of the two streams in odd blocks (R5b) |
| `LION_SYM` | Lion momentum divisions truncated toward zero instead of rounded toward −∞ (the v1.0 erratum fix) |
| `COEF_G` | per-block coefficient on the MLP branch output: n·2^−k in the integer engine, a float in the twin |
| `ABLATION` | branches set to zero: evaluation only in the integer engine; also during training in the twin (R5d) |
| `PLAN`, `PLAN_E`, `plan_to`, `rampe` | coefficient schedule as a function of the step (float twin / integer engine) |
| `silence` | number of MLP neurons with no positive pre-activation on the probe batch, per block |
| `marges` | maximum pre-activation of each neuron on the probe batch |
| `partG`, `partF`, `rG`, `rF` | norm of a branch output relative to the stream it writes into / to its input |
| `derive_zero`, `derives` | counts of zero-gradient weights: total, moved, moved up (`up` = MLP input weights; `neg`/`pos` = momentum in [−99, −1] / [1, 99]) |
| `sortie_plateau` | first step where the 100-step moving average of the batch loss is below 3.30 bit/byte |
| `retrait`, `sans_G1`, `sans_G23`, `sans_F23` | test loss without the named branches |
| `graine`, `pas`, `pertes`, `courses` | seed, step, per-step batch losses, runs |
| `mort` (G1) | block-1 MLP silent on at least 90 % of its neurons at the end of a run |
| `bilan.json` | the pre-registered analysis written by the last cells of each notebook |

