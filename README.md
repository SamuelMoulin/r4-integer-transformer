# Fully integer training of a small reversible byte-level Transformer

Code, notebooks and results for the technical note *Fully Integer Training of a Small Reversible Byte-Level Transformer: a feasibility study* (Samuel Moulin, 2026).

**Technical note:** [doi:10.5281/zenodo.24673438](https://doi.org/10.5281/zenodo.24673438) (Zenodo). This repository, release v1.0, is the code and data described in its §8.

A 3.3M-parameter byte-level causal Transformer is trained from scratch with integer arithmetic only: initialization, constant tables, forward pass, loss, backpropagation and optimizer (Lion). In reversible mode, activations are rebuilt exactly during backpropagation, without stored side information. This is a small-scale feasibility study; the integer engine is a slow reference implementation (about 16× slower than BF16 on an A100).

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
| `scripts/prepare_corpus.py` | rebuilds the R4b corpus and checks its fingerprints |
| `tests/test_r4_cpu.py` | quick CPU checks on a tiny configuration |
| `results/RESULTS.md` | numbers reported in the note |
| `GLOSSARY.md` | the code is published as it ran, with French identifiers; this file translates them |

## Reproducing

Each notebook is self-contained: it writes the engine files it needs, then runs. Use Google Colab or any machine with a CUDA GPU (A100 used, 40 GB is ample: peak use is under 2 GB; int8 matrix products via `torch._int_mm`), Python 3.10+, PyTorch 2.x (runs reported here: PyTorch 2.14.1, CUDA 13.0). R4b, R4b-confirm and R4d also need `datasets` and Internet access to Hugging Face. None of the notebooks needs Google Drive: outputs go to `/content/<folder>`, and the last cell downloads them as a zip.

1. **R4a** (optional, first engine validation, about 15 min): open `notebooks/R4a_engine.ipynb` and run all cells; outputs go to `/content/r4a`. It reproduces the R4a failure of the gradient criterion described in the note (§5.2).
2. **R4a-bis** (about 1 h): open `notebooks/R4a_bis.ipynb` and run all cells. Outputs go to `/content/r4abis`.
3. **R4b** (about 1 h 45): open `notebooks/R4b_pilot.ipynb` and run all cells. The corpus is rebuilt from `wikimedia/wikipedia` (20231101.fr) and its SHA-256 fingerprints are printed; they must equal `3412a641f4b2087b` (train), `867938a945eff027` (validation), `3b85486c993edb33` (test). Outputs go to `/content/r4b`.
4. **R4b-confirm** (about 4 h 15): open `notebooks/R4b_confirm.ipynb` and run all cells. Before training, it checks the frozen engine (`r4_entier.py` SHA-256 starting `991c284dbac97064`, `r4_jumeau.py` starting `1b1b113c232ca423`) and the corpus fingerprints, and stops if either differs. It then runs groups A, C, D and D-std on seeds 10 to 17 and writes one `course_<group>_<seed>.json` per run to `/content/r4bconf` as soon as that run ends. If the session drops, run all cells again: finished runs are read back, not redone, as long as `/content` survives. The analysis cell applies the pre-registered rule and prints the verdict (marked provisional until all 8 seeds are done) into `bilan.json`.
5. **R4d** (about 2 h): open `notebooks/R4d_diagnostic.ipynb` and run all cells. It performs the same engine and corpus checks, and embeds the per-step reference losses of R4b-confirm runs A13, C12, C16, A10 and C10. E1 (about 35 min) trains BF16 from the integer initial weights and from its own initialization on seeds 10 to 17, and prints the pre-registered verdict. E2 (about 85 min) replays the five integer runs with read-only instrumentation; each replay must print `trajectoire identique à R4b-confirm ✓`, otherwise it is excluded from the analysis. Outputs (`e1_*.json`, `e2_*.json`, `e1_bilan.json`, `e2_bilan.json`) go to `/content/r4d` and are resumable in the same way.
6. **CPU check**: `python tests/test_r4_cpu.py` (about 30 s on 2 CPU cores here; slower machines may take several minutes).

The raw outputs of every run reported in the note are in `results/runs/`, so steps 2 to 5 can be checked against them file by file.

Integer results are deterministic: the same seed gives the same master fingerprints. BF16 results depend on the GPU and library versions.

## Licences

Code: Apache License 2.0 (`LICENSE`). Documentation and the note: CC BY 4.0 (`LICENSE-docs.md`). The Wikipedia corpus is not redistributed.

## Citation

See `CITATION.cff`.
