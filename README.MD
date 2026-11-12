# 🛰️ Hyperspectral Image (HSI) Classification Pipeline

An end-to-end, high-performance spatial-spectral framework for hyperspectral land-cover classification. The pipeline synergistically combines **Spectral Correlation Band Segmentation**, **Localized Subspace Extraction (PCA/FA)**, **Mutual Information Filtering (mRMR)**, **Metaheuristic Swarm Optimization (PSO)**, **3D Spatial Patch Modeling ($25 \times 25$)**, and an **Extremely Randomized Trees (ExtraTrees)** ensemble.

---

## 📋 Table of Contents
- [Architecture Overview](#-architecture-overview)
- [Directory Structure](#-directory-structure)
- [Environment Setup & Installation](#-environment-setup--installation)
- [Dataset Preparation](#-dataset-preparation)
- [Developer Testing & Execution Guide](#-developer-testing--execution-guide)
  - [1. Quick Verification (Smoke Test)](#1-quick-verification-smoke-test)
  - [2. Running the Complete Automated Test Suite](#2-running-the-complete-automated-test-suite)
  - [3. Command-Line Arguments & Flags](#3-command-line-arguments--flags)
  - [4. Incremental Checkpointing & Fault Tolerance](#4-incremental-checkpointing--fault-tolerance)
  - [5. Interactive Jupyter Notebooks](#5-interactive-jupyter-notebooks)
  - [6. LaTeX Document Compilation (Thesis Book & IEEE Journal)](#6-latex-document-compilation-thesis-book--ieee-journal)
- [Reproducibility & Parallelization Notes](#-reproducibility--parallelization-notes)

---

## 🏗️ Architecture Overview

The classification pipeline operates across six distinct, modular stages:
1. **Band Segmentation:** Partitions contiguous spectral bands into physical regions based on correlation boundaries.
2. **Localized Subspace Extraction:** Applies PCA or Factor Analysis independently per segment to preserve localized absorption dips.
3. **mRMR Information-Theoretic Filtering:** Ranks and filters features to maximize mutual information with class labels while minimizing inter-feature redundancy.
4. **Metaheuristic Swarm Optimization:** Explores non-linear feature synergies using Particle Swarm Optimization (PSO) guided by a multi-objective fitness function (accuracy vs. sparsity).
5. **3D Spatial-Spectral Patch Extraction:** Extracts symmetrically padded $25 \times 25$ spatial neighborhood cubes around labeled pixels.
6. **Classifier Training & Evaluation:** Trains an ExtraTrees ensemble under 5-Fold Stratified Cross-Validation and generates whole-scene thematic classification maps.

---

## 📁 Directory Structure

```text
codebase/
├── README.MD                            # Developer instructions and project guide
├── 2nd_defence_thesis.ipynb             # Interactive defense notebook (inline display only)
│
├── src/                                 # Core algorithmic engine and drivers
│   ├── data_loader.py                   # Multi-dataset loader (IP, PU, SA)
│   ├── pipeline.py                      # Segmentation, PCA/FA, mRMR, PSO, patch extraction
│   ├── experiments.py                   # 8 exhaustive empirical benchmarking studies
│   ├── run_all_analysis.py              # Main automated CLI driver script
│   ├── export_latex_tables.py           # LaTeX table & snippet exporter
│   ├── build_analysis_notebook.py       # Notebook generator utility
│   └── thesis_complete_analysis.ipynb   # Comprehensive experimental notebook
│
├── dataset/                             # Hyperspectral benchmark datasets (.mat files)
│   ├── indian_pines/                    # Indian_pines_corrected.mat, Indian_pines_gt.mat
│   ├── pavia_uni/                       # PaviaU.mat, PaviaU_gt.mat
│   └── salinas/                         # Salinas.mat, Salinas_gt.mat
│
├── result/                              # Auto-generated experiment artifacts
│   ├── indian_pines/                    # PNG figures, checkpoints/, tex/ tables
│   └── pavia_uni/                       # PU benchmark results
│
├── thesis_book/                         # Complete thesis book in Varendra University format
│   ├── fydp.tex                         # Master LaTeX document
│   ├── 0.0.title.tex - 0.5.abstract.tex # Front matter files
│   ├── 1.intro.tex - 6.conclusion.tex   # Chapters 1 to 6
│   ├── figures/ & tables/               # Publication figures and LaTeX tables
│   └── fydp.bib                         # Thesis bibliography
│
└── journal/                             # IEEE Transactions (IEEE Xplore) manuscript
    ├── IEEEtran.cls & IEEEtran.bst      # Official IEEE LaTeX class & style
    ├── main.tex                         # Two-column IEEE research paper
    ├── references.bib                   # IEEE-formatted citations
    └── figures/                         # High-resolution manuscript figures
```

---

## ⚙️ Environment Setup & Installation

### 1. Python Version
Ensure **Python 3.10+** (tested and verified on **Python 3.13**) is installed.

### 2. Virtual Environment
Create and activate an isolated virtual environment:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required scientific, machine learning, and optimization packages:
```bash
pip install numpy scipy scikit-learn pandas matplotlib seaborn mealpy mrmr_selection spectral openpyxl joblib
```

---

## 🗄️ Dataset Preparation

The pipeline expects hyperspectral benchmark datasets formatted as MATLAB `.mat` files under the `dataset/` directory:

| Dataset | Data File | Ground Truth File | Spatial Grid | Bands | Classes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Indian Pines** | `dataset/indian_pines/Indian_pines_corrected.mat` | `dataset/indian_pines/Indian_pines_gt.mat` | $145 \times 145$ | 200 (calibrated) | 16 |
| **Pavia University** | `dataset/pavia_uni/PaviaU.mat` | `dataset/pavia_uni/PaviaU_gt.mat` | $610 \times 340$ | 103 | 9 |
| **Salinas** | `dataset/salinas/Salinas.mat` | `dataset/salinas/Salinas_gt.mat` | $512 \times 217$ | 204 | 16 |

> **Note:** The loader automatically searches `dataset/<name>/`, `./dataset/<name>/`, and `../dataset/<name>/`.

---

## 🧪 Developer Testing & Execution Guide

### 1. Quick Verification (Smoke Test)
Run this lightweight command to verify that the environment, dataset loader, and scientific libraries function correctly:
```bash
python -c "from src.data_loader import load_dataset; X, y, names, norm = load_dataset('indian_pines'); print(f'✅ Dataset Loaded: {norm.upper()} | Cube: {X.shape} | Ground Truth: {y.shape} | Classes: {len(names)}')"
```
**Expected Output:**
```text
✅ Dataset Loaded: INDIAN_PINES | Cube: (145, 145, 200) | Ground Truth: (145, 145) | Classes: 16
```

---

### 2. Running the Complete Automated Test Suite
To execute the complete research analysis suite—including band segmentation, feature extraction sweeps, Cartesian heatmaps, optimizer benchmarks, spatial scaling, cross-ablation, sample efficiency, and carbon auditing:

```bash
# Run complete analysis on Indian Pines (default)
python src/run_all_analysis.py --dataset indian_pines

# Run complete analysis on Pavia University
python src/run_all_analysis.py --dataset pavia_uni

# Run complete analysis on Salinas
python src/run_all_analysis.py --dataset salinas
```

All results, high-resolution figures, and LaTeX tables will be written to `result/<dataset_name>/`.

---

### 3. Command-Line Arguments & Flags

The `run_all_analysis.py` script supports the following CLI options:

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--dataset` | `str` | `indian_pines` | Target dataset: `indian_pines`, `pavia_uni`, or `salinas` |
| `--output_root` | `str` | `result` | Destination directory for output figures, tables, and checkpoints |
| `--force` | `flag` | `False` | Force recomputation of all studies from scratch, ignoring cached checkpoints |

**Example with custom options:**
```bash
# Force full re-execution from scratch
python src/run_all_analysis.py --dataset indian_pines --force
```

---

### 4. Incremental Checkpointing & Fault Tolerance
Exhaustive Cartesian sweeps (e.g., 1,008 combinations for Stage 3B and Stage 4B) can require extended computation. The engine includes **built-in fault tolerance**:
- Checkpoints are saved incrementally as JSON files under `result/<dataset>/checkpoints/` after **every single completed combination**.
- If a run is interrupted (via `Ctrl+C`, power failure, or machine reboot), simply re-running the same command will **resume immediately** from the exact point of interruption without recomputing completed cells.
- To discard existing checkpoints and rerun everything afresh, pass `--force`.

---

### 5. Interactive Jupyter Notebooks

For interactive analysis, visual exploration, or presentation defenses:

1. **`src/thesis_complete_analysis.ipynb`:**
   - Full research notebook executing all 8 studies with interactive inline charts, heatmaps, and metric breakdowns.
2. **`2nd_defence_thesis.ipynb`:**
   - Designed specifically for thesis evaluation and defense.
   - **Zero File Creation:** Operates purely in-memory and renders all classification maps, confusion matrices, and tables inline via `display()` and `plt.show()` without generating `.xlsx` or `.png` files on disk.

To launch the notebooks:
```bash
jupyter notebook
```

---

### 6. LaTeX Document Compilation (Thesis Book & IEEE Journal)

Both document templates are structured to be 100% self-contained and compile out of the box with `pdflatex` and `bibtex`.

#### A. Compiling the Thesis Book (`thesis_book/`):
```bash
cd thesis_book
pdflatex -interaction=nonstopmode fydp.tex
bibtex fydp
pdflatex -interaction=nonstopmode fydp.tex
pdflatex -interaction=nonstopmode fydp.tex
```
*Output: `thesis_book/fydp.pdf`*

#### B. Compiling the IEEE Journal Manuscript (`journal/`):
```bash
cd journal
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
*Output: `journal/main.pdf`*

---

## ⚡ Reproducibility & Parallelization Notes

1. **Multi-Core Scaling:**
   - Top-level loops are parallelized across physical CPU cores using `joblib.Parallel(n_jobs=os.cpu_count(), return_as='generator')`.
   - Worker processes enforce `clf.n_jobs = 1` to prevent multi-threading lock contention and GIL starvation, ensuring near **100% CPU core utilization**.
2. **Deterministic Random Seeds:**
   - `RANDOM_STATE = 42` is fixed globally across all data splits, metaheuristic swarm initializations, and classifier forest estimators, ensuring bit-for-bit reproducibility.
3. **No Excel Dependency:**
   - In accordance with reproducible research standards, all analytical tables are exported directly as publication-ready `.tex` files, eliminating reliance on proprietary `.xlsx` spreadsheets.

