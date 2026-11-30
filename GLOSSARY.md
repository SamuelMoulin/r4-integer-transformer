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
