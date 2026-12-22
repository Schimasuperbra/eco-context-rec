# Recipient vegetation predicts plant naturalisation and informs invasion screening

Code, tests, reference summaries and figure scripts accompanying:

> Sun, P. & Holden, P. B. *Recipient vegetation predicts plant naturalisation and informs invasion screening* (2026). Preprint: `<PREPRINT_URL_OR_DOI>`.

This repository provides the species-embedding training code, context-based recommendation pipelines, statistical analyses, synthetic tests and figure-rendering scripts. 
## Setup

Use 64-bit CPython 3.10 in a fresh virtual environment. Clone this repository first:

```sh
git clone https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
cd <REPO_NAME>
```

Create and activate a virtual environment:

- **Windows (Command Prompt):** `py -3.10 -m venv .venv` then `.venv\Scripts\activate.bat`
- **Windows (PowerShell):** `py -3.10 -m venv .venv` then `.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `python3.10 -m venv .venv` then `source .venv/bin/activate`

## Quick start (code only, no data download required)

`test`, `tables` and `render` run directly from the repository contents:

```sh
python -m pip install -r requirements.txt
python paper.py test
python paper.py tables
```

To generate Figures 1–4 and Supplementary Figures 1–10 only (reads `reference/` directly and writes one 180-mm-wide vector PDF per figure):

```sh
python -m pip install -r requirements-figures.txt
python paper.py render
```

To verify code integrity against the included SHA-256 manifest:

```sh
python paper.py verify --code-only
```

## Full reproduction with supporting data

Download and extract the Zenodo supporting data archive so that `Data/embeddings/index.parquet` sits either beside the repository or at any chosen path passed via `--data-root`:

```text
<REPO_NAME>/   this repository (paper.py, source, tests, docs, figure assets, reference tables)
Data/          supporting archive from Zenodo (species vectors, matrices, fitted models, splits, scores)
output/        created on first use (keep outside both input directories)
```

After setup, the analyses use local files only. Rebuilding inputs from raw field and occurrence databases requires separate source downloads. Run commands from the repository root (if `Data/` is placed next to the repo, pass `--data-root ../Data`):

```sh
python paper.py --data-root ../Data verify
python paper.py --data-root ../Data demo
```

- `verify` uses the standard library to check each file against the SHA-256 manifest in its directory.
- `test` runs small synthetic checks.
- `demo` reconstructs the worked example in Victoria, Australia, and evaluates the three methods and three partitions for Albania, including a fresh CPU prediction (under one minute on the test workstation).

| Example | Expected result | Output location under `output/` |
|---|---|---|
| *Lantana camara* in Victoria | Plot 139332, 16 remaining residents, *Mirabilis jalapa* nearest, F ≈ 0.746390 and R ≈ 0.817059 | `geometry/case_FR.csv` and `geometry/case_residents.csv` |
| Albania, species held out, tier 1 | 19,523 candidates and 13 positives. PU-AUC ≈ 0.992130 for embeddings, 0.771614 for environmental predictors and 0.893567 for both | `demo/Albania_saved_scores.csv` |
| Fresh predictions in Albania | Nine evaluations with the same test sets; comparison records numerical differences from stored predictions | `validation/environment/tier1/comparison.json` |

### Analysis commands

Run any command below as `python paper.py [--data-root PATH] [--out DIR] <command>`:

| Command | Description | Output directory |
|---|---|---|
| `render` | Draw Figures 1–4 and Supplementary Figures 1–10 from reference statistics and drawing assets | `figures/` |
| `tables` | Recompute 32 summaries, curves and contrasts from reference observations, ranks and evaluation tables, including the genus bootstrap | `tables/` |
| `check-data` | Rebuild both training-set counts and regional coverage, then check all weight files, partitions and country labels | `corpus/` and `alignment/` |
| `regional` | Compute all 4,109 regional evaluations from stored scores or positive rank intervals and derive Supplementary Tables 3 and 4 | `regional/` |
| `screening` | Evaluate 83 countries over three repetitions, including four fitted ecological controls, and derive Supplementary Tables 6–8 and retrieval curves | `screening/` |
| `naturalisation` | Fit associations and compute country-block intervals using 8,273,654 eligible species–country pairs | `naturalisation/` |
| `geometry case` | Calculate focal-excluded F and R for Victoria | `geometry/` |
| `application --units AUS.VIC` | Predict both lists for Victoria with the fitted application models and check the worked example | `application/` |

Start with `regional` and `screening` to verify the prediction results reported in the paper; these commands preserve the original score ordering, including ties. Each analysis directory writes a `checks.json` recording comparisons against reference values (an exception stops a failed check), while fresh inference reports numerical differences separately. See [docs/WORKFLOW.md](docs/WORKFLOW.md) for whole-catalogue calculations, regional and country predictions, optional refits and source preparation.

## Fonts for figure rendering

Install Arial or Liberation Sans in regular, bold, italic and bold italic styles. The renderer searches common system font directories; you can also set `FIGURE_FONT_DIR` to a folder containing `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf` (or the corresponding `LiberationSans-*.ttf` files). Font substitution may affect line widths.

## Paths, options and compute environment

Place global options before the subcommand, keep outputs outside both input directories, and run without Python optimisation (`-O`):

```sh
python paper.py --help
python paper.py validate --help
python paper.py --data-root /path/to/Data --out run1 --device cpu demo
```

Use a distinct `--out` directory per rerun to preserve previous outputs. Training commands check for an existing fit before overwriting.

CPU is the default device. This release was tested on Windows with Python 3.10.9, 16 GB RAM and (for larger inference runs) an NVIDIA RTX 3090 with PyTorch 2.6.0 and CUDA 12.6; install a PyTorch build compatible with your platform. Saved-score analyses do not require a GPU and typically take seconds to a few minutes each on this workstation, whereas candidate-specific reclustering and training take considerably longer. Allow several GB of free disk space for installation and outputs (more for full individual prediction exports) and run large jobs one at a time.

Dependency files pin direct package versions for analysis, figures and historical control fits. Installation time and wheel availability vary by platform.

## Notes on reproducibility

The paper reports results from the supplied species vectors and original evaluation outputs; the two vector exports align row for row. The original full pretraining checkpoint and training log were not archived, so the repository provides training code and the compact corpus for fresh fits. Fresh training, clustering and floating-point inference may differ slightly across hardware and libraries. See [docs/WORKFLOW.md](docs/WORKFLOW.md) for observed tolerances, aggregation rules and reconstruction boundaries.

## Data provenance and licence

Field definitions, index conventions and dataset provenance are documented in `Data/README.md` and `Data/FILE_INDEX.csv` in the Zenodo archive. Please cite the accompanying paper and source datasets when using these materials. Third-party data and system fonts remain subject to their original providers' terms.

## Citation

```bibtex
@article{sun2026recipient,
  title   = {Recipient vegetation predicts plant naturalisation and informs invasion screening},
  author  = {Sun, Peng and Holden, Philip B.},
  year    = {2026},
  journal = {arXiv preprint},
  note    = {<PREPRINT_URL_OR_DOI>}
}
```