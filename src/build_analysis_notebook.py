"""
thesisSrc/build_analysis_notebook.py
====================================
Generates the comprehensive analysis-only Jupyter Notebook: thesis_complete_analysis.ipynb.
Includes all 9 analytical studies:
  - Study 1: Feature Extraction Method & Dimensionality Sweep (1 to 30 components: PCA vs FA, Global vs Segmented)
  - Study 2: Joint PCA x mRMR Cartesian Interaction Heatmap & 1D Sensitivity (1 to 29 features)
  - Study 3: Metaheuristic Optimizer Benchmark (PSO vs GA vs GWO vs MFO over 25 Epochs)
  - Study 4: Spatial Patch Window Size Sensitivity across Classifiers (W in 1..29 across ExtraTrees, RF, SVM, KNN)
  - Study 5: Comprehensive Architectural Cross-Ablation Study (5-Fold Cross-Validation on 9 Configurations)
  - Study 6: Classifier Benchmark (ExtraTrees vs RF vs SVM vs KNN via 5-Fold CV)
  - Study 7: Sample Efficiency Study (5% to 80%)
  - Study 8: Complexity & Green AI Carbon Footprint Audit
  - Study 9: Visualizations, Confusion Matrix & Spatial Thematic Map Reconstruction
  - Step 10: Generated Artifacts & LaTeX Verification
"""

import json

def build():
    cells = [
        {
            "cell_type": "markdown",
            "id": "header_cell",
            "metadata": {},
            "source": [
                "# 🔬 Thesis Comprehensive Ablation Studies & Analytical Benchmarks\n",
                "**Department of Computer Science and Engineering, Varendra University**  \n",
                "**Standards Compliance:** BAETE / Washington Accord (WP1–WP3, EA1–EA2, Green AI)\n",
                "\n",
                "---\n",
                "\n",
                "### 📌 Methodology & Scope of this Notebook\n",
                "> **Rigorous Evaluation Architecture:**  \n",
                "> - **K-Fold Cross-Validation (`StratifiedKFold`):** Strictly used for all model comparisons, architectural ablations, window size sweeps, and classifier benchmarks (reporting Mean $\\pm$ Std).  \n",
                "> - **Persistent Checkpointing:** Once any study result is generated, subsequent runs automatically load from cache (`checkpoints/*.json`) to avoid redundant recomputations. Pass `force=True` to re-execute.  \n",
                "> - **Zero Excel Footprint:** All tables (`.tex`) and figures (`.png`) are written **directly inside `result/[dataset_name]/`** and `result/[dataset_name]/tex/` (no `.xlsx` files generated).  \n",
                "\n",
                "### 🧪 Analytical Studies in this Notebook:\n",
                "1. **Study 1 (Feature Extraction Sweep 1 to 30):** Compares Global PCA, Segmented PCA, Global FA, and Segmented FA across $1$ to $30$ components.\n",
                "2. **Study 2 (Joint PCA $\\times$ mRMR Cartesian Interaction):** 2D landscape heatmap ($P \\in [1, 30] \\times K \\in [1, 29]$) and 1D feature relevance curve.\n",
                "3. **Study 3 (Metaheuristic Optimizer Benchmark):** Swarm & evolutionary optimization (PSO vs. GA vs. GWO vs. MFO) across **25 full epochs** comparing convergence curves, runtime, and subset sparsity.\n",
                "4. **Study 4 (Spatial Window Sweep across Classifiers):** Odd spatial window sizes $W \\in [1, 3, 5, 7, 9, 13, 17, 21, 25, 29]$ evaluated across ExtraTrees, RF, SVM, and KNN.\n",
                "5. **Study 5 (Comprehensive Architectural Cross-Ablation):** 9 progressive configurations evaluated strictly via 5-Fold Stratified Cross-Validation.\n",
                "6. **Study 6 (Classifier Benchmark):** In-depth comparison of ExtraTrees against RF, SVM (RBF), and KNN.\n",
                "7. **Study 7 (Sample Efficiency):** Data scarcity evaluation across training sample budgets ($5\\%, 10\\%, 15\\%, 20\\%, 25\\%, 50\\%, 80\\%$).\n",
                "8. **Study 8 (Green AI Audit):** Dimensionality compression rate, memory reduction, energy (kWh), and Bangladesh carbon footprint ($0.67$ kg $\\text{CO}_2$/kWh).\n",
                "9. **Study 9 (Visualizations):** Normalized Confusion Matrix, Per-class metrics bar chart, and full-scene Thematic Map reconstruction.\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "install_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Step 0.1: Package Installations\n",
                "!pip install --force-reinstall numpy==1.26.0\n",
                "!pip install spectral mrmr_selection mealpy scikit-learn seaborn matplotlib pandas scipy\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "imports_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Step 0.2: Enable Auto-Reload for Python modules (.py changes reload automatically)\n",
                "%load_ext autoreload\n",
                "%autoreload 2\n",
                "\n",
                "# Import Required Libraries\n",
                "import os\n",
                "import sys\n",
                "import time\n",
                "import warnings\n",
                "warnings.filterwarnings('ignore')\n",
                "\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "from IPython.display import Image, display\n",
                "\n",
                "# Enable thesisSrc module imports\n",
                "sys.path.insert(0, os.path.abspath('..'))\n",
                "\n",
                "from thesisSrc.data_loader import load_dataset\n",
                "from thesisSrc.pipeline import (\n",
                "    segment_bands,\n",
                "    apply_pca_to_cube,\n",
                "    apply_mrmr,\n",
                "    optimize_metaheuristic,\n",
                "    extract_spatial_patches\n",
                ")\n",
                "from thesisSrc.experiments import (\n",
                "    run_feature_extraction_comparison_study,\n",
                "    run_mrmr_sensitivity_study,\n",
                "    run_optimizer_benchmark,\n",
                "    run_optimizer_cartesian_study,\n",
                "    run_spatial_patch_classifier_sweep,\n",
                "    run_patch_cartesian_study,\n",
                "    run_ablation_study,\n",
                "    run_classifier_benchmark,\n",
                "    run_sample_efficiency_study,\n",
                "    run_complexity_and_carbon_analysis,\n",
                "    generate_thesis_visualizations\n",
                ")\n",
                "\n",
                "# Global Seed for Full Reproducibility\n",
                "RANDOM_STATE = 42\n",
                "np.random.seed(RANDOM_STATE)\n",
                "print(\"✅ Environment configured, auto-reload enabled, and thesis modules loaded!\")\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "data_load_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Step 1: Dataset Loading & Output Configuration\n",
                "DATASET_NAME = 'indian_pines'   # Options: 'indian_pines', 'pavia_uni', 'salinas'\n",
                "OUTPUT_ROOT = '../result'       # All results saved strictly inside result/[dataset_name]\n",
                "\n",
                "X, y, class_names, norm_name = load_dataset(DATASET_NAME, base_dir='../dataset')\n",
                "prefix = 'IP' if 'indian' in norm_name else ('PU' if 'pavia' in norm_name else 'SA')\n",
                "output_dir = os.path.join(OUTPUT_ROOT, norm_name)\n",
                "os.makedirs(output_dir, exist_ok=True)\n",
                "\n",
                "regions = segment_bands(X, dataset_name=norm_name)\n",
                "\n",
                "print(f\"Dataset: {norm_name.upper()}\")\n",
                "print(f\"HSI Cube Shape: {X.shape} (H x W x Bands)\")\n",
                "print(f\"Ground Truth Shape: {y.shape}\")\n",
                "print(f\"Total Labeled Samples: {np.sum(y > 0)}\")\n",
                "print(f\"Total Classes: {len(class_names)}\")\n",
                "print(f\"Spectral Segmentation: {len(regions)} regions ({[r.shape[2] for r in regions]} bands)\")\n",
                "print(f\"Results Output Folder: {os.path.abspath(output_dir)}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study1_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 1: Feature Extraction Method & Dimensionality Sweep (1 to 30 Components)\n",
                "# Compares Global PCA, Segmented PCA, Global FA, Segmented FA across 1..30 components\n",
                "df_extract = run_feature_extraction_comparison_study(\n",
                "    X, regions, y, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 FEATURE EXTRACTION SWEEP RESULTS (1 to 30 Components):\")\n",
                "print(df_extract.to_string(index=False))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_feature_extraction_comparison_1to30.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study2_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 2: Joint PCA x mRMR Cartesian Interaction Heatmap & 1D Sensitivity (1 to 29 Features)\n",
                "# Evaluates 2D parameter landscape across PCA (P) x mRMR (K) and 1D feature relevance\n",
                "df_mrmr_sens = run_mrmr_sensitivity_study(\n",
                "    regions, y, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 mRMR SENSITIVITY RESULTS (1 to 29 Features):\")\n",
                "print(df_mrmr_sens.to_string(index=False))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_pca_mrmr_heatmap.png\")))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_mrmr_sweep_1to29.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "prep_cubes_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Helper Step: Prepare standard segmented PCA + mRMR representation (P=10, K=15) and PSO cube\n",
                "pca_segs = [apply_pca_to_cube(reg, numComponents=10)[0] for reg in regions]\n",
                "concat_pca = np.concatenate(pca_segs, axis=2)\n",
                "mrmr_idx = apply_mrmr(concat_pca, y, K=15)\n",
                "mrmr_cube = concat_pca[:, :, mrmr_idx]\n",
                "\n",
                "pso_idx, _ = optimize_metaheuristic(mrmr_cube, y, method='PSO', n_features=15, epoch=5, pop=20)\n",
                "pso_cube = mrmr_cube[:, :, pso_idx]\n",
                "print(f\"Prepared mRMR Cube: {mrmr_cube.shape} | PSO Compact Cube: {pso_cube.shape}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study3_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 3: Metaheuristic Optimizer Benchmark (Feature Selection Search across 25 Epochs)\n",
                "# Compares swarm and evolutionary optimization algorithms (PSO, GA, GWO, MFO) over 25 epochs\n",
                "df_optimizer, optimizer_histories = run_optimizer_benchmark(\n",
                "    mrmr_cube, y, output_dir, prefix=prefix, epoch=25, pop=20, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 OPTIMIZER BENCHMARK RESULTS (25 Epochs):\")\n",
                "print(df_optimizer[['Optimizer', 'Selected Features Count', 'Search Runtime (s)', 'Mean OA (%)', 'Mean AA (%)', 'Mean Kappa', 'Mean F1 (%)']].to_string(index=False))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_optimizer_convergence_25epochs.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study3b_cartesian_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 3B: Full Cartesian Interaction: Extraction × mRMR × Metaheuristic Optimizers (5-Fold CV)\n",
                "df_opt_cart = run_optimizer_cartesian_study(\n",
                "    regions, y, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 OPTIMIZER CARTESIAN STUDY SUMMARY:\")\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_stage3_best_wins_heatmap_seg_pca.png\")))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_stage3_optimizer_win_counts.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study4_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 4: Spatial Patch Window Size Sensitivity Across Classifiers (Odd W in 1..29)\n",
                "# Evaluates ExtraTrees, Random Forest, SVM (RBF), and KNN via 5-Fold Cross-Validation\n",
                "df_patch_clf = run_spatial_patch_classifier_sweep(\n",
                "    pso_cube, y, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 SPATIAL WINDOW SWEEP ACROSS CLASSIFIERS RESULTS:\")\n",
                "print(df_patch_clf.to_string(index=False))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_spatial_patch_sweep_all_classifiers.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study4b_patch_cartesian_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 4B: Full Cartesian Interaction: Extraction × mRMR × Optimizer × Spatial Patches (5-Fold CV)\n",
                "df_patch_cart = run_patch_cartesian_study(\n",
                "    regions, y, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 SPATIAL PATCH CARTESIAN STUDY SUMMARY:\")\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_stage4_best_wins_heatmap_patch25.png\")))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_stage4_patch_growth_curve.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study5_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 5: Comprehensive Architectural Cross-Ablation Study (5-Fold CV on 9 Configurations)\n",
                "df_ablation, _, _, patches_full, y_full, df_full, y_te_all, y_pr_all = run_ablation_study(\n",
                "    X, y, regions, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 ABLATION STUDY RESULTS:\")\n",
                "print(df_ablation[['Configuration', 'Spectral Features', 'Spatial Context', 'Mean OA (%)', 'Std OA (%)', 'Mean AA (%)', 'Mean Kappa', 'Mean F1 (%)']].to_string(index=False))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study6_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 6: Classifier Comparison Benchmark (5-Fold Cross-Validation)\n",
                "# Evaluates ExtraTrees against Random Forest, SVM (RBF), and KNN (k=5) on the selected features\n",
                "df_classifiers = run_classifier_benchmark(patches_full, y_full, output_dir, prefix=prefix, force=False)\n",
                "\n",
                "print(\"\\n📋 CLASSIFIER BENCHMARK RESULTS:\")\n",
                "print(df_classifiers.to_string(index=False))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study7_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 7: Sample Efficiency Study Under Restricted Training Budgets (5% to 50%)\n",
                "df_samples = run_sample_efficiency_study(patches_full, y_full, output_dir, prefix=prefix, force=False)\n",
                "\n",
                "print(\"\\n📋 SAMPLE EFFICIENCY RESULTS:\")\n",
                "print(df_samples.to_string(index=False))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_sample_efficiency_curve.png\")))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study8_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 8: Complexity & Green AI Carbon Footprint Audit\n",
                "# Quantifies dimensionality reduction rate, memory savings, energy (kWh), and Bangladesh carbon emissions\n",
                "total_train_sec = df_full['Train Time (s)'].sum()\n",
                "df_carbon = run_complexity_and_carbon_analysis(\n",
                "    raw_bands=X.shape[2],\n",
                "    selected_bands=pso_cube.shape[2],\n",
                "    total_train_time_sec=total_train_sec,\n",
                "    output_dir=output_dir,\n",
                "    prefix=prefix,\n",
                "    force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 GREEN AI & CARBON AUDIT:\")\n",
                "print(df_carbon.to_string(index=False))\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "study9_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Study 9: Visualizations, Confusion Matrix & Spatial Map Reconstruction\n",
                "df_per_class = generate_thesis_visualizations(\n",
                "    y_te_all, y_pr_all, y, pso_cube, class_names, output_dir, prefix=prefix, force=False\n",
                ")\n",
                "\n",
                "print(\"\\n📋 PER-CLASS EVALUATION SUMMARY:\")\n",
                "print(df_per_class[['Class ID', 'Class Name', 'Samples', 'Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)']].to_string(index=False))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_confusion_matrix.png\")))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_per_class_metrics_barchart.png\")))\n",
                "display(Image(filename=os.path.join(output_dir, f\"{prefix}_classification_map.png\")))\n",
                "print(f\"\\n🎉 All thesis analytical artifacts successfully generated in: {os.path.abspath(output_dir)}\")\n"
            ]
        },
        {
            "cell_type": "code",
            "id": "latex_verify_cell",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": [
                "# Step 10: Generated Artifacts & LaTeX Verification\n",
                "# All tables (.tex) and figures (.png) are saved directly in result/[dataset_name]/\n",
                "tex_folder = os.path.join(output_dir, 'tex')\n",
                "print(f\"\\n📁 Generated LaTeX Tables (.tex) in: {os.path.abspath(tex_folder)}\")\n",
                "for f in sorted(os.listdir(tex_folder)):\n",
                "    if f.endswith('.tex'):\n",
                "        print(f\"  -> {f}\")\n",
                "\n",
                "print(f\"\\n🖼️ Generated Figures (.png) in: {os.path.abspath(output_dir)}\")\n",
                "for f in sorted(os.listdir(output_dir)):\n",
                "    if f.endswith('.png'):\n",
                "        print(f\"  -> {f}\")\n"
            ]
        }
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (.venv)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.10.11"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

    out_path = "thesisSrc/thesis_complete_analysis.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)

    print(f"Successfully wrote {out_path} with {len(cells)} cells.")

if __name__ == "__main__":
    build()
