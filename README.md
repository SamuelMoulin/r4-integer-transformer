# Fully integer training of a small reversible byte-level Transformer

Code, notebooks and results for the technical note *Fully Integer Training of a Small Reversible Byte-Level Transformer: a feasibility study* (Samuel Moulin, 2026).

**Technical note:** version 1.1, [doi:10.5281/zenodo.24726533](https://doi.org/10.5281/zenodo.24726533) (Zenodo; version 1.0: [doi:10.5281/zenodo.24673438](https://doi.org/10.5281/zenodo.24673438)). This repository, release v1.1, is the code and data described in its §8. Release v1.0 is the code of note version 1.0.

A 3.3M-parameter byte-level causal Transformer is trained from scratch with integer arithmetic only: initialization, constant tables, forward pass, loss, backpropagation and optimizer (Lion). In reversible mode, activations are rebuilt exactly during backpropagation, without stored side information. This is a small-scale feasibility study; the integer engine is a slow reference implementation (about 16× slower than BF16 on an A100).

Version 1.1 adds the R5 follow-up study (§5.10 of the note): the late MLPs of the reversible model fall silent early in training, in BF16 as in integer arithmetic; the v1.0 integer Lion rounds its momentum decay toward −∞, which makes zero-gradient weights drift upward (erratum, with a fix); and a warm-up schedule, multiplying the outputs of the last two MLPs by 4 during the first 1,500 steps only, lowers the held-out loss by 0.143 bit/byte (95 % CI [−0.210, −0.077], 8 new integer seeds) without changing the trained architecture. The schedule was chosen on the same test split that measures it, at one scale and on one corpus; it is not yet validated elsewhere.

## Contents

| Path | What it is |
|---|---|
| `src/r4_entier.py` | integer engine (version used in R4b) |
| `src/r4_jumeau.py` | float reference: aligned float64 twin, float/BF16 model |
| `notebooks/R4a_engine.ipynb` | R4a: first engine validation (embeds the engine version it ran) |
| `notebooks/R4a_bis.ipynb` | R4a-bis: gradient fix and memorization (embeds its engine version) |
| `notebooks/R4b_pilot.ipynb` | R4b: comparison with BF16 on French Wikipedia (embeds the engine in `src/`) |
| `notebooks/R4b_confirm.ipynb` | R4b-confirm: pre-registered confirmatory test, 8 new paired seeds |
| `notebooks/R4d_diagnostic.ipynb` | R4d: BF16 from the integer initial weights, and read-only instrumented replays |
| `src/r5_entier.py`, `src/r5_jumeau.py` | R5 engine and twin: the R4 files plus options (`ALTERNER`, `LION_SYM`, `COEF_G`, `ABLATION`), all off by default; with every option off they reproduce R4 exactly |
| `notebooks/R5a_mlp_silence.ipynb` … `R5i_warmup_without_Lion_fix.ipynb` | R5a–R5i: the nine follow-up studies of §5.10, each self-contained |
| `scripts/prepare_corpus.py` | rebuilds the R4b corpus and checks its fingerprints |
| `tests/test_r4_cpu.py`, `tests/test_r5_cpu.py` | quick CPU checks on a tiny configuration (R4 engine; R5 options) |
| `results/RESULTS.md` | numbers reported in the note |
| `GLOSSARY.md` | the code is published as it ran, with French identifiers; this file translates them |

## Reproducing

Each notebook is self-contained: it writes the engine files it needs, then runs. Use Google Colab or any machine with a CUDA GPU (A100 used, 40 GB is ample: peak use is under 2 GB; int8 matrix products via `torch._int_mm`), Python 3.10+, PyTorch 2.x (runs reported here: PyTorch 2.14.1, CUDA 13.0). R4b, R4b-confirm and R4d also need `datasets` and Internet access to Hugging Face. None of the notebooks needs Google Drive: outputs go to `/content/<folder>`, and the last cell downloads them as a zip.

1. **R4a** (optional, first engine validation, about 15 min): open `notebooks/R4a_engine.ipynb` and run all cells; outputs go to `/content/r4a`. It reproduces the R4a failure of the gradient criterion described in the note (§5.2).
2. **R4a-bis** (about 1 h): open `notebooks/R4a_bis.ipynb` and run all cells. Outputs go to `/content/r4abis`.
3. **R4b** (about 1 h 45): open `notebooks/R4b_pilot.ipynb` and run all cells. The corpus is rebuilt from `wikimedia/wikipedia` (20231101.fr) and its SHA-256 fingerprints are printed; they must equal `3412a641f4b2087b` (train), `867938a945eff027` (validation), `3b85486c993edb33` (test). Outputs go to `/content/r4b`.
4. **R4b-confirm** (about 4 h 15): open `notebooks/R4b_confirm.ipynb` and run all cells. Before training, it checks the frozen engine (`r4_entier.py` SHA-256 starting `991c284dbac97064`, `r4_jumeau.py` starting `1b1b113c232ca423`) and the corpus fingerprints, and stops if either differs. It then runs groups A, C, D and D-std on seeds 10 to 17 and writes one `course_<group>_<seed>.json` per run to `/content/r4bconf` as soon as that run ends. If the session drops, run all cells again: finished runs are read back, not redone, as long as `/content` survives. The analysis cell applies the pre-registered rule and prints the verdict (marked provisional until all 8 seeds are done) into `bilan.json`.
5. **R4d** (about 2 h): open `notebooks/R4d_diagnostic.ipynb` and run all cells. It performs the same engine and corpus checks, and embeds the per-step reference losses of R4b-confirm runs A13, C12, C16, A10 and C10. E1 (about 35 min) trains BF16 from the integer initial weights and from its own initialization on seeds 10 to 17, and prints the pre-registered verdict. E2 (about 85 min) replays the five integer runs with read-only instrumentation; each replay must print `trajectoire identique à R4b-confirm ✓`, otherwise it is excluded from the analysis. Outputs (`e1_*.json`, `e2_*.json`, `e1_bilan.json`, `e2_bilan.json`) go to `/content/r4d` and are resumable in the same way.
6. **CPU check**: `python tests/test_r4_cpu.py` (about 30 s on 2 CPU cores here; slower machines may take several minutes) and `python tests/test_r5_cpu.py` (about 2 min): R5 with options off equals R4 bit for bit, Lion fix, exact reconstruction under the warm-up schedule and under stream swapping.
7. **R5a–R5i** (note §5.10): open each notebook in `notebooks/` and run all cells; outputs go to `/content/r5a` … `/content/r5i` and are resumable like R4b-confirm. Times on an A100: R5a about 2 h, R5b about 2 h, R5c about 2 h 15, R5d about 1 h, R5e about 1 h, R5f about 3 h 15, R5g about 40 min, R5h about 5 h 40, R5i about 2 h 30. Each notebook checks the engine and corpus fingerprints before training. R5e, R5g and R5i first replay one reference run and compare it with the embedded value from an earlier study.

The raw outputs of every run reported in the note are in `results/runs/`, so steps 2 to 5 and 7 can be checked against them file by file.

Integer results are deterministic: the same seed gives the same master fingerprints. BF16 results depend on the GPU and library versions.

## Licences

Code: Apache License 2.0 (`LICENSE`). Documentation and the note: CC BY 4.0 (`LICENSE-docs.md`). The Wikipedia corpus is not redistributed.

## Citation

See `CITATION.cff`.
