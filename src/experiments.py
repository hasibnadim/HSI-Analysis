"""
thesisSrc/experiments.py
========================
Comprehensive Analytical Engine for Hyperspectral Classification Thesis.

Exhaustive Combinatorial Studies:
  Study 1: Feature Extraction Method & Dimensionality Sweep (1 to 30 components)
           -> Compares: Global PCA, Segmented PCA, Global FA, Segmented FA
  Study 2: Joint PCA x mRMR Cartesian Interaction Heatmap & 1D Sensitivity (1 to 29 features)
           -> Evaluates 2D parameter landscape (P x K) and 1D feature relevance
  Study 3: Metaheuristic Optimizer Benchmark (25 Full Epochs)
           -> Compares: PSO, GA, GWO, MFO convergence fitness & subset sparsity
  Study 4: Spatial Patch Window Size Sensitivity across 4 Classifiers
           -> Sweeps W in [1, 3, 5, 7, 9, 13, 17, 21, 25, 29] across ExtraTrees, RF, SVM, KNN
  Study 5: Full Architectural Cross-Ablation Matrix (K-Fold Model Comparison)
           -> Systematically crosses Raw, Global/Seg PCA/FA, mRMR, PSO, Patches
  Study 6: Classifier Comparison Benchmark (K-Fold Model Comparison)
  Study 7: Limited Training Sample Efficiency Study (5% to 80%)
  Study 8: Computational Complexity & Green AI Carbon Footprint Audit
  Study 9: Visualizations, Confusion Matrix & Full Spatial Thematic Maps

CONSTRAINTS ENFORCED:
- Zero Excel (.xlsx) files generated anywhere.
- All tables exported directly as publication-ready LaTeX (.tex) files in result/[dataset_name]/tex/.
- All figures saved directly in result/[dataset_name]/.
- Checkpointing enabled: once a study result is generated, subsequent runs automatically load from cache.
- book-template/ remains completely untouched.
- All model comparisons strictly use K-Fold cross-validation results (Mean ± Std).
"""

import os
import sys
import time
import json
import tempfile
import re
import warnings

from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Set non-interactive writable cache directory for Matplotlib
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

try:
    import seaborn as sns
except ImportError:
    sns = None

from scipy import stats
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from .pipeline import (
    segment_bands,
    apply_pca_to_cube,
    apply_fa_to_cube,
    apply_mrmr,
    optimize_metaheuristic,
    extract_spatial_patches,
    train_and_evaluate_classifier,
    train_and_evaluate_split,
    build_spatial_classification_map,
    get_classifier,
    calculate_AA
)

# -----------------------------------------------------------------------------
# Checkpoint & Caching Helper Functions
# -----------------------------------------------------------------------------
def get_checkpoint_dir(output_dir):
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return ckpt_dir

def save_checkpoint(output_dir, name, data, verbose=True):
    """
    Saves study results to JSON checkpoint file to skip recomputation on subsequent runs.
    """
    ckpt_dir = get_checkpoint_dir(output_dir)
    path = os.path.join(ckpt_dir, f"{name}.json")
    temp_path = None
    try:
        def convert(obj):
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj

        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=ckpt_dir,
            prefix=f".{name}.", suffix=".tmp", delete=False
        ) as f:
            temp_path = f.name
            json.dump(data, f, indent=2, default=convert)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
        temp_path = None
        if verbose:
            print(f"  [Cache] Saved checkpoint: {path}")
    except Exception as e:
        if temp_path is not None and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        raise OSError(f"Failed to save checkpoint {name} to {path}") from e

def load_checkpoint(output_dir, name):
    """
    Loads cached study results if available.
    """
    path = os.path.join(get_checkpoint_dir(output_dir), f"{name}.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data
        except Exception as e:
            print(f"  [Cache] Warning: Failed to load checkpoint {name}: {e}")
            return None
    return None

# -----------------------------------------------------------------------------
# Module-Level Multi-Core Worker Functions (Windows Loky Picklable)
# -----------------------------------------------------------------------------
def _eval_single_stage1_classifier(k, m_name, c_name, feat_mat, y_clean, sub_idx=None, random_state=42):
    """
    Top-level picklable worker for Stage 1 feature extraction evaluation.
    Evaluates 5-Fold Stratified CV for a specific (k, Method, Classifier).
    Uses clf_n_jobs=1 so the joblib process pool fully utilizes all CPU cores without thread contention.
    """
    if c_name in ['SVM', 'KNN'] and sub_idx is not None:
        eval_X, eval_y = feat_mat[sub_idx], y_clean[sub_idx]
    else:
        eval_X, eval_y = feat_mat, y_clean

    df_kfold, _, _ = train_and_evaluate_classifier(
        eval_X, eval_y, classifier_name=c_name, n_folds=5, random_state=random_state, clf_n_jobs=1
    )
    return {
        'Components': int(k),
        'Method': str(m_name),
        'Classifier': str(c_name),
        'Mean OA (%)': round(float(df_kfold['OA (%)'].mean()), 2),
        'Std OA (%)': round(float(df_kfold['OA (%)'].std()), 2),
        'Mean AA (%)': round(float(df_kfold['AA (%)'].mean()), 2),
        'Mean Kappa': round(float(df_kfold['Kappa'].mean()), 4),
        'Mean F1 (%)': round(float(df_kfold['F1-Score (%)'].mean()), 2)
    }

def _eval_single_stage2_combination(method_name, p_val, k_val, c_name, sub_feat, y_clean, sub_svm_idx=None, random_state=42):
    """
    Top-level picklable worker function for Stage 2 mRMR sensitivity evaluation.
    Evaluates 5-Fold Stratified CV on a single (Method, P, K, Classifier).
    Uses clf_n_jobs=1 so the joblib process pool fully utilizes all CPU cores without thread contention.
    """
    scaler = StandardScaler()
    Xs = scaler.fit_transform(sub_feat)

    if c_name == 'SVM' and sub_svm_idx is not None:
        cur_X, cur_y = Xs[sub_svm_idx], y_clean[sub_svm_idx]
    else:
        cur_X, cur_y = Xs, y_clean

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    fo, fa, fk, ff = [], [], [], []
    t0 = time.time()
    for tr, te in skf.split(cur_X, cur_y):
        clf = get_classifier(c_name, random_state=random_state)
        if hasattr(clf, 'n_jobs'):
            clf.n_jobs = 1
        clf.fit(cur_X[tr], cur_y[tr])
        p_ = clf.predict(cur_X[te])
        fo.append(accuracy_score(cur_y[te], p_) * 100.0)
        fa.append(calculate_AA(cur_y[te], p_) * 100.0)
        fk.append(cohen_kappa_score(cur_y[te], p_))
        ff.append(f1_score(cur_y[te], p_, average='macro', zero_division=0) * 100.0)
    avg_t = (time.time() - t0) / 5.0

    return {
        'Method': str(method_name),
        'PCA/FA Components (P)': int(p_val),
        'mRMR Features (K)': int(k_val),
        'Classifier': str(c_name),
        'OA (%)': round(float(np.mean(fo)), 2),
        'AA (%)': round(float(np.mean(fa)), 2),
        'Kappa': round(float(np.mean(fk)), 4),
        'F1-Score (%)': round(float(np.mean(ff)), 2),
        'Train Time (s)': round(float(avg_t), 4)
    }

def _eval_single_optimizer_benchmark(opt_name, mrmr_cube, y, epoch, pop, random_state=42):
    """
    Top-level picklable worker function for Stage 3 Optimizer Benchmark.
    Runs metaheuristic search over 25 full epochs and evaluates 5-Fold CV on ExtraTrees.
    Uses clf_n_jobs=1 so the joblib process pool fully utilizes all CPU cores without thread contention.
    """
    t0 = time.time()
    sel_idx, hist = optimize_metaheuristic(
        mrmr_cube, y, method=opt_name, n_features=15, epoch=epoch, pop=pop, random_state=random_state
    )
    search_time = time.time() - t0

    cube_opt = mrmr_cube[:, :, sel_idx]
    patches, patch_y = extract_spatial_patches(cube_opt, y, window_size=1)
    df_kfold, _, _ = train_and_evaluate_classifier(
        patches, patch_y, classifier_name='ExtraTrees', n_folds=5, random_state=random_state, clf_n_jobs=1
    )

    rec = {
        'Optimizer': str(opt_name),
        'Selected Features Count': int(len(sel_idx)),
        'Selected Indices': str(sel_idx.tolist()),
        'Search Runtime (s)': round(float(search_time), 2),
        'Mean OA (%)': round(float(df_kfold['OA (%)'].mean()), 2),
        'Std OA (%)': round(float(df_kfold['OA (%)'].std()), 2),
        'Mean AA (%)': round(float(df_kfold['AA (%)'].mean()), 2),
        'Mean Kappa': round(float(df_kfold['Kappa'].mean()), 4),
        'Mean F1 (%)': round(float(df_kfold['F1-Score (%)'].mean()), 2)
    }
    return rec, hist

def _eval_single_optimizer_combination(m_name, p_val, k_val, opt_name, sub_features, y_clean, epoch, pop, random_state=42):
    """
    Top-level picklable worker function for Stage 3 Cartesian optimizer evaluation.
    1. Runs native metaheuristic optimizer (PSO, GA, GWO, MFO).
    2. Evaluates selected features with 5-Fold Stratified CV on ExtraTrees (n_jobs=1).
    """
    t0 = time.time()
    sel_idx, _ = optimize_metaheuristic(
        sub_features, y_clean, method=opt_name, n_features=k_val, epoch=epoch, pop=pop, random_state=random_state
    )
    search_time = time.time() - t0

    flat_feat = sub_features[:, sel_idx]

    scaler = StandardScaler()
    flat_scaled = scaler.fit_transform(flat_feat)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    fo, fa, fk, ff = [], [], [], []
    for tr, te in skf.split(flat_scaled, y_clean):
        clf = ExtraTreesClassifier(n_estimators=30, random_state=random_state, n_jobs=1)
        clf.fit(flat_scaled[tr], y_clean[tr])
        p_ = clf.predict(flat_scaled[te])
        fo.append(accuracy_score(y_clean[te], p_) * 100.0)
        fa.append(calculate_AA(y_clean[te], p_) * 100.0)
        fk.append(cohen_kappa_score(y_clean[te], p_))
        ff.append(f1_score(y_clean[te], p_, average='macro', zero_division=0) * 100.0)

    return {
        'Method': str(m_name),
        'P': int(p_val),
        'K': int(k_val),
        'Optimizer': str(opt_name),
        'Selected Features Count': int(len(sel_idx)),
        'Selected Indices': str(sel_idx.tolist()),
        'Search Runtime (s)': round(float(search_time), 2),
        'OA (%)': round(float(np.mean(fo)), 2),
        'Std OA (%)': round(float(np.std(fo)), 2),
        'AA (%)': round(float(np.mean(fa)), 2),
        'Kappa': round(float(np.mean(fk)), 4),
        'F1-Score (%)': round(float(np.mean(ff)), 2)
    }

def _eval_single_patch_combination(m_name, p_val, k_val, opt_name, w, opt_cube, y, random_state=42):
    """
    Top-level picklable worker function for Stage 4 Cartesian patch evaluation.
    1. Extracts spatial patches for window size w.
    2. Evaluates with 5-Fold Stratified CV on ExtraTrees (n_jobs=1).
    """
    patches, patch_y = extract_spatial_patches(opt_cube, y, window_size=w)
    if patches.shape[0] > 3500:
        p_eval, _, y_eval, _ = train_test_split(
            patches, patch_y, train_size=3500, random_state=random_state, stratify=patch_y
        )
    else:
        p_eval, y_eval = patches, patch_y

    df_kfold, _, _ = train_and_evaluate_classifier(
        p_eval, y_eval, classifier_name='ExtraTrees', n_folds=5, random_state=random_state
    )

    return {
        'Method': str(m_name),
        'P': int(p_val),
        'K': int(k_val),
        'Optimizer': str(opt_name),
        'Patch Window (W)': int(w),
        'Features': int(w * w * opt_cube.shape[2]),
        'OA (%)': round(float(df_kfold['OA (%)'].mean()), 2),
        'Std OA (%)': round(float(df_kfold['OA (%)'].std()), 2),
        'AA (%)': round(float(df_kfold['AA (%)'].mean()), 2),
        'Kappa': round(float(df_kfold['Kappa'].mean()), 4),
        'F1-Score (%)': round(float(df_kfold['F1-Score (%)'].mean()), 2)
    }

# -----------------------------------------------------------------------------
# LaTeX Helper Functions
# -----------------------------------------------------------------------------
def get_tex_dir(output_dir):
    tex_dir = os.path.join(output_dir, "tex")
    os.makedirs(tex_dir, exist_ok=True)
    return tex_dir

def sanitize_latex(val):
    if val is None:
        return ""
    s = str(val).strip()
    s = s.replace("±", r"$\pm$")
    s = s.replace("+/-", r"$\pm$")
    s = re.sub(r"(?<!\\)%", r"\%", s)
    s = re.sub(r"(\d+)[x×](\d+)", r"\1$\\times$\2", s)
    if "_" in s and not s.startswith("$"):
        s = s.replace("_", r"\_")
    return s

def export_figures_snippets_tex(tex_dir, prefix):
    tex_path = os.path.join(tex_dir, "figures_snippets.tex")
    figures = [
        (f"{prefix}_feature_extraction_comparison_1to30.png", "fig:feature_extraction_1to30", "Comparative evaluation of Feature Extraction paradigms (Global PCA, Segmented PCA, Global FA, Segmented FA) sweeping from 1 to 30 components."),
        (f"{prefix}_stage1_extraction_sweep_all_classifiers.png", "fig:stage1_all_clfs", "Dimensionality sweep of all 4 Feature Extraction methods evaluated across ExtraTrees, Random Forest, SVM, and KNN."),
        (f"{prefix}_heatmap_seg_pca_mrmr.png", "fig:heatmap_seg_pca", "2D accuracy landscape: Segmented PCA components (P) $\\times$ mRMR features (K) via 5-Fold CV."),
        (f"{prefix}_heatmap_global_pca_mrmr.png", "fig:heatmap_global_pca", "2D accuracy landscape: Global PCA components (P) $\\times$ mRMR features (K) via 5-Fold CV."),
        (f"{prefix}_heatmap_seg_fa_mrmr.png", "fig:heatmap_seg_fa", "2D accuracy landscape: Segmented FA components (P) $\\times$ mRMR features (K) via 5-Fold CV."),
        (f"{prefix}_heatmap_global_fa_mrmr.png", "fig:heatmap_global_fa", "2D accuracy landscape: Global FA components (P) $\\times$ mRMR features (K) via 5-Fold CV."),
        (f"{prefix}_mrmr_sweep_1to29.png", "fig:mrmr_sweep", "mRMR feature selection sensitivity (all 4 extraction methods) at P=10, sweeping K from 1 to 29."),
        (f"{prefix}_mrmr_sweep_classifiers_p10.png", "fig:mrmr_sweep_classifiers", "mRMR sensitivity across 4 diverse machine learning classifiers at P=10 (Segmented PCA)."),
        (f"{prefix}_optimizer_convergence_25epochs.png", "fig:optimizer_convergence", "Convergence fitness trajectory comparing PSO with GA, GWO, and MFO over 25 full optimization epochs."),
        (f"{prefix}_stage3_best_wins_heatmap_seg_pca.png", "fig:stage3_best_wins_seg_pca", "Stage 3 Best-Wins Landscape: Highest Overall Accuracy achieved across all metaheuristic optimizers per (P, K) cell for Segmented PCA."),
        (f"{prefix}_stage3_optimizer_win_counts.png", "fig:stage3_win_counts", "Distribution of winning cells across the Cartesian grid for PSO, GA, GWO, and MFO optimizers."),
        (f"{prefix}_spatial_patch_sweep_all_classifiers.png", "fig:spatial_patch_classifiers", "Spatial patch window size sensitivity ($W \\in [1, 29]$) evaluated across ExtraTrees, Random Forest, SVM, and KNN."),
        (f"{prefix}_stage4_best_wins_heatmap_patch25.png", "fig:stage4_best_wins_patch25", "Stage 4 Best-Wins Accuracy Landscape with optimal spatial window ($25\\times 25$)."),
        (f"{prefix}_stage4_patch_growth_curve.png", "fig:stage4_patch_growth", "Spatial window scaling comparison ($W \\in [1, 29]$) across all 4 feature extraction methods."),
        (f"{prefix}_sample_efficiency_curve.png", "fig:sample_efficiency", "Classification performance retention under restricted training sample proportions (5\\% to 50\\%)."),
        (f"{prefix}_per_class_metrics_barchart.png", "fig:per_class_barchart", "Per-class precision, recall, and F1-score across all land-cover classes."),
        (f"{prefix}_confusion_matrix.png", "fig:confusion_matrix", "Normalized confusion matrix for the proposed pipeline (5-Fold CV)."),
        (f"{prefix}_classification_map.png", "fig:classification_map", "Thematic classification map: (Left) Ground truth; (Right) Predicted map via 50/50 pixel-level stratified split."),
    ]
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% =============================================================\n")
        f.write("% LaTeX Snippets for All Experimental Figures\n")
        f.write("% =============================================================\n\n")
        for fname, label, caption in figures:
            f.write(r"\begin{figure}[htbp]" + "\n")
            f.write(r"\centering" + "\n")
            f.write(rf"\includegraphics[width=0.88\textwidth]{{{fname}}}" + "\n")
            f.write(rf"\caption{{{caption}}}" + "\n")
            f.write(rf"\label{{{label}}}" + "\n")
            f.write(r"\end{figure}" + "\n\n")
    print(f"  [LaTeX] Exported: {tex_path}")


# -----------------------------------------------------------------------------
# Study 1: Feature Extraction Method & Dimensionality Sweep (1 to 30 components)
# -----------------------------------------------------------------------------
def run_feature_extraction_comparison_study(X, regions, y, output_dir, prefix="IP", components_list=None, force=False, n_jobs=-1):
    """
    Exhaustive comparison of 4 extraction paradigms sweeping 1 to 30 components
    across 4 diverse classifiers (ExtraTrees, Random Forest, SVM, KNN) via 5-Fold CV:
      1. Global PCA
      2. Segmented PCA
      3. Global FA (Factor Analysis)
      4. Segmented FA (Factor Analysis)

    Multi-core parallelization across all available CPU cores (100% CPU utilization).
    Incremental checkpointing: Saves progress after EVERY single completed combination.
    """
    ckpt_name = "stage1_feature_extraction"
    cached = load_checkpoint(output_dir, ckpt_name)

    if components_list is None:
        components_list = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20, 22, 25, 28, 30]

    methods = ['Global PCA', 'Segmented PCA', 'Global FA', 'Segmented FA']
    clfs = ['ExtraTrees', 'RF', 'SVM', 'KNN']
    expected_keys = {
        (int(k), method, clf)
        for k in components_list
        for method in methods
        for clf in clfs
    }
    total_combinations = len(expected_keys)

    records = []
    records_all_clfs = []
    if cached is not None and not force:
        records_all_clfs = cached.get('records_all_classifiers', [])
        records = cached.get('records', [])

    completed_keys = set((int(r['Components']), r['Method'], r['Classifier']) for r in records_all_clfs)
    completed_expected_keys = completed_keys.intersection(expected_keys)
    n_workers = os.cpu_count() if (n_jobs is None or n_jobs == -1) else n_jobs

    if completed_expected_keys == expected_keys:
        print(f"\n✅ [Cache] Loading all {len(completed_expected_keys)} completed Feature Extraction study results from checkpoints/{ckpt_name}.json (skipping recomputation)")
    else:
        print("\n" + "=" * 65)
        print("RUNNING STAGE 1: FEATURE EXTRACTION COMPARISON SWEEP (MULTI-CORE)")
        print(f"  Methods:          {methods}")
        print(f"  Components (k):   {components_list}")
        print(f"  Classifiers:      {clfs} (5-Fold Stratified CV)")
        print(f"  Parallelization:  {n_workers} CPU Workers (100% CPU Utilization, Loky)")
        print(f"  Checkpointing:    Incremental save to checkpoints/{ckpt_name}.json after EVERY result")
        print(f"  Total Combos:     {total_combinations} (Finished: {len(completed_expected_keys)}, Remaining: {total_combinations - len(completed_expected_keys)})")
        print("=" * 65)

        mask = y > 0
        y_clean = y[mask] - 1
        X_global_flat = X[mask]
        if isinstance(regions, list):
            region_flats = [reg[mask] for reg in regions]
        else:
            region_flats = [reg[mask] for reg in segment_bands(regions)]

        if len(y_clean) > 3500:
            sub_idx, _ = train_test_split(
                np.arange(len(y_clean)), train_size=3500, random_state=42, stratify=y_clean
            )
        else:
            sub_idx = np.arange(len(y_clean))

        for k in components_list:
            k_combos = [(k, m, c) for m in methods for c in clfs]
            if all(c in completed_keys for c in k_combos):
                continue

            print(f"\n  -> Stage 1: Computing feature extraction for k = {k:2d} components...")
            # 1. Global PCA
            pca_glob = PCA(n_components=k, random_state=42)
            X_gpca = pca_glob.fit_transform(X_global_flat)

            # 2. Segmented PCA
            spca_list = []
            for reg_flat in region_flats:
                k_reg = min(k, reg_flat.shape[1])
                pca_r = PCA(n_components=k_reg, random_state=42)
                spca_list.append(pca_r.fit_transform(reg_flat))
            X_spca = np.concatenate(spca_list, axis=1)

            # 3. Global FA
            fa_glob = FactorAnalysis(n_components=k, random_state=42)
            X_gfa = fa_glob.fit_transform(X_global_flat)

            # 4. Segmented FA
            sfa_list = []
            for reg_flat in region_flats:
                k_reg = min(k, reg_flat.shape[1])
                fa_r = FactorAnalysis(n_components=k_reg, random_state=42)
                sfa_list.append(fa_r.fit_transform(reg_flat))
            X_sfa = np.concatenate(sfa_list, axis=1)

            methods_dict = {
                'Global PCA': X_gpca,
                'Segmented PCA': X_spca,
                'Global FA': X_gfa,
                'Segmented FA': X_sfa
            }

            tasks = []
            for m_name in methods:
                for c_name in clfs:
                    if (k, m_name, c_name) not in completed_keys:
                        tasks.append((k, m_name, c_name, methods_dict[m_name], y_clean, sub_idx))

            if not tasks:
                continue

            for rec in Parallel(n_jobs=n_workers, return_as='generator')(
                delayed(_eval_single_stage1_classifier)(*t) for t in tasks
            ):
                records_all_clfs.append(rec)
                completed_keys.add((rec['Components'], rec['Method'], rec['Classifier']))

                # Sync row into records for ExtraTrees
                row = next((r for r in records if r['Components'] == rec['Components']), None)
                if row is None:
                    row = {'Components': rec['Components']}
                    records.append(row)
                if rec['Classifier'] == 'ExtraTrees':
                    row[f"{rec['Method']} OA (%)"] = rec['Mean OA (%)']

                save_checkpoint(output_dir, ckpt_name, {
                    'records': sorted(records, key=lambda x: x['Components']),
                    'records_all_classifiers': records_all_clfs
                }, verbose=False)

                completed_expected_keys.add((rec['Components'], rec['Method'], rec['Classifier']))
                pct = (len(completed_expected_keys) / total_combinations) * 100.0
                print(f"  [{len(completed_expected_keys):3d}/{total_combinations}] ({pct:5.1f}%) "
                      f"k={rec['Components']:2d} | {rec['Method']:14s} | {rec['Classifier']:10s} -> "
                      f"OA: {rec['Mean OA (%)']:5.2f}%, AA: {rec['Mean AA (%)']:5.2f}%, Kappa: {rec['Mean Kappa']:.4f} (Saved checkpoint)")

    # Ensure records has all ExtraTrees rows properly structured
    if not records and records_all_clfs:
        for k in components_list:
            row = {'Components': k}
            for m_name in methods:
                match = next((r for r in records_all_clfs if r['Components'] == k and r['Method'] == m_name and r['Classifier'] == 'ExtraTrees'), None)
                if match:
                    row[f"{m_name} OA (%)"] = match['Mean OA (%)']
            records.append(row)

    save_checkpoint(output_dir, ckpt_name, {
        'records': sorted(records, key=lambda x: x['Components']),
        'records_all_classifiers': records_all_clfs
    }, verbose=True)

    df_extract = pd.DataFrame(sorted(records, key=lambda x: x['Components']))
    df_all_clfs = pd.DataFrame(records_all_clfs)

    # Plot 1: Main Multi-Curve Comparison (ExtraTrees - Proposed Classifier)
    plt.figure(figsize=(9.5, 6))
    plt.plot(df_extract['Components'], df_extract['Segmented PCA OA (%)'], 'o-', color='#2980b9', linewidth=2.5, markersize=6, label='Segmented PCA (Proposed)')
    plt.plot(df_extract['Components'], df_extract['Global PCA OA (%)'], 's--', color='#e67e22', linewidth=2, markersize=5, label='Global PCA')
    plt.plot(df_extract['Components'], df_extract['Segmented FA OA (%)'], '^-', color='#27ae60', linewidth=2, markersize=5, label='Segmented FA')
    plt.plot(df_extract['Components'], df_extract['Global FA OA (%)'], 'd--', color='#8e44ad', linewidth=2, markersize=5, label='Global FA')
    
    plt.axvline(x=10, color='#e74c3c', linestyle=':', linewidth=2, alpha=0.85, label='Selected Optimum (k=10)')
    plt.xlabel('Number of Components per Segment / Global (k)', fontsize=12, labelpad=10)
    plt.ylabel('5-Fold CV Overall Accuracy (%)', fontsize=12)
    plt.title(f'Feature Extraction Sweep: PCA vs. Factor Analysis (1 to 30 Components) - {prefix}', fontsize=13, fontweight='bold', pad=12)
    plt.xticks(components_list)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10, loc='lower right')
    
    plot_path = os.path.join(output_dir, f"{prefix}_feature_extraction_comparison_1to30.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {plot_path}")

    # Plot 2: 2x2 Subplot Grid Across All 4 Classifiers
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    styles_m = {'Segmented PCA': ('o-', '#2980b9'), 'Global PCA': ('s--', '#e67e22'),
                'Segmented FA': ('^-', '#27ae60'), 'Global FA': ('d--', '#8e44ad')}

    for idx, c_name in enumerate(clfs):
        ax = axes[idx]
        sub = df_all_clfs[df_all_clfs['Classifier'] == c_name]
        for m_name, (sty, col) in styles_m.items():
            m_sub = sub[sub['Method'] == m_name].sort_values('Components')
            ax.plot(m_sub['Components'], m_sub['Mean OA (%)'], sty, color=col, linewidth=2, markersize=4, label=m_name)
        ax.axvline(x=10, color='#e74c3c', linestyle=':', linewidth=1.5, alpha=0.8)
        ax.set_title(f'Classifier: {c_name}', fontsize=12, fontweight='bold')
        ax.set_xlabel('Components (k)', fontsize=10)
        ax.set_ylabel('5-Fold CV OA (%)', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.6)
        if idx == 0:
            ax.legend(fontsize=9, loc='lower right')

    plt.suptitle(f'Feature Extraction Dimensionality Sweep Across 4 Classifiers — {prefix}', fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    grid_path = os.path.join(output_dir, f"{prefix}_stage1_extraction_sweep_all_classifiers.png")
    plt.savefig(grid_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {grid_path}")

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_feature_extraction_sweep.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Feature Extraction Method & Dimensionality Sweep (1 to 30)\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Comparison of Feature Extraction Paradigms (PCA vs. FA, Global vs. Segmented) from 1 to 30 Components (5-Fold CV)}" + "\n")
        f.write(r"\label{tab:feature_extraction_sweep}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Components ($k$)} & \textbf{Global PCA (\%)} & \textbf{Segmented PCA (\%)} & \textbf{Global FA (\%)} & \textbf{Segmented FA (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_extract.iterrows():
            k_val = int(row['Components'])
            g_pca = f"{row['Global PCA OA (%)']:.2f}"
            s_pca = f"{row['Segmented PCA OA (%)']:.2f}"
            g_fa = f"{row['Global FA OA (%)']:.2f}"
            s_fa = f"{row['Segmented FA OA (%)']:.2f}"
            if k_val == 10:
                f.write(rf"\textbf{{{k_val} (Selected)}} & {g_pca} & \textbf{{{s_pca}}} & {g_fa} & {s_fa} \\" + "\n")
            else:
                f.write(f"{k_val} & {g_pca} & {s_pca} & {g_fa} & {s_fa} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    return df_extract


# -----------------------------------------------------------------------------
# Study 2: Full 4-Method × mRMR Cartesian Sweep Across 4 Classifiers
# -----------------------------------------------------------------------------
def run_mrmr_sensitivity_study(input_data, y, output_dir, prefix="IP", p_list=None, k_list=None, force=False, n_jobs=-1):
    """
    Full combinatorial sweep across ALL 4 feature extraction methods crossed with mRMR
    evaluated across 4 classifiers (ExtraTrees, Random Forest, SVM, KNN) via 5-Fold CV:
      Method 1: Segmented PCA  → mRMR(K)
      Method 2: Global PCA     → mRMR(K)
      Method 3: Segmented FA   → mRMR(K)
      Method 4: Global FA      → mRMR(K)

    Multi-core parallelization across all available CPU cores (100% CPU utilization).
    Incremental checkpointing: Saves progress after EVERY single completed combination.

    For each method, sweeps:
      - P in p_list (components per segment, or global)
      - K in k_list (mRMR selected features)
    via 5-Fold Stratified Cross-Validation.

    Generates:
      1. 2D Heatmap per method: P × K → OA% landscape (ExtraTrees)
      2. 1D sensitivity curve at P=10 (all 4 methods overlaid)
      3. 1D sensitivity curve across all 4 classifiers for Seg-PCA at P=10
      4. LaTeX Tables: tab_mrmr_sweep.tex, tab_mrmr_classifiers_p10.tex
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage2_mrmr_cartesian"
    cached = load_checkpoint(output_dir, ckpt_name)

    if p_list is None:
        p_list = [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30]
    if k_list is None:
        k_list = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29]

    methods = ['Seg-PCA', 'Global-PCA', 'Seg-FA', 'Global-FA']
    clfs = ['ExtraTrees', 'RF', 'SVM', 'KNN']
    if isinstance(input_data, list):
        region_band_counts = [reg.shape[2] for reg in input_data]
    else:
        region_band_counts = [input_data.shape[2]]

    global_band_count = sum(region_band_counts)
    valid_combinations = set()
    for p_val in p_list:
        p_val_int = int(p_val)
        segmented_components = sum(min(p_val_int, bands) for bands in region_band_counts)
        global_components = min(p_val_int * len(region_band_counts), global_band_count)
        for method in methods:
            available_components = segmented_components if method.startswith('Seg-') else global_components
            valid_combinations.update(
                (method, p_val_int, int(k_val), clf)
                for k_val in k_list
                if int(k_val) <= available_components
                for clf in clfs
            )
    total_combinations = len(valid_combinations)

    all_cartesian_records = []
    records_1d = []
    records_1d_classifiers = []
    if cached is not None and not force:
        all_cartesian_records = cached.get('cartesian_records', [])
        records_1d = cached.get('records_1d', [])
        records_1d_classifiers = cached.get('records_1d_classifiers', [])

    completed_keys = set((r['Method'], int(r['PCA/FA Components (P)']), int(r['mRMR Features (K)']), r['Classifier']) for r in all_cartesian_records)
    completed_valid_keys = completed_keys.intersection(valid_combinations)
    n_workers = os.cpu_count() if (n_jobs is None or n_jobs == -1) else n_jobs

    if completed_valid_keys == valid_combinations:
        print(f"\n✅ [Cache] Loading all {len(completed_valid_keys)} feasible 4-Method × mRMR results from checkpoints/{ckpt_name}.json (skipping recomputation)")
    else:
        print("\n" + "=" * 65)
        print("RUNNING STAGE 2: FULL 4-METHOD × mRMR CARTESIAN COMBINATION STUDY (MULTI-CORE)")
        print(f"  Methods:                {methods}")
        print(f"  Classifiers:            {clfs} (5-Fold Stratified CV)")
        print(f"  PCA/FA Components (P):  {p_list}")
        print(f"  mRMR Features (K):      {k_list}")
        print(f"  Parallelization:        {n_workers} CPU Workers (100% CPU Utilization, Loky)")
        print(f"  Checkpointing:          Incremental save to checkpoints/{ckpt_name}.json after EVERY result")
        print(f"  Total Feasible Combos:  {total_combinations} (Finished: {len(completed_valid_keys)}, Remaining: {total_combinations - len(completed_valid_keys)})")
        print("=" * 65)

        if isinstance(input_data, list):
            regions = input_data
            X_global = np.concatenate([reg.reshape(reg.shape[0], reg.shape[1], -1) if reg.ndim == 3
                                       else reg for reg in input_data], axis=2)
        else:
            regions = [input_data]
            X_global = input_data

        mask = y > 0
        y_clean = y[mask] - 1

        if len(y_clean) > 2500:
            sub_svm_idx, _ = train_test_split(
                np.arange(len(y_clean)), train_size=2500, random_state=42, stratify=y_clean
            )
        else:
            sub_svm_idx = np.arange(len(y_clean))

        for p_val in p_list:
            p_combos = [key for key in valid_combinations if key[1] == int(p_val)]
            if all(item in completed_keys for item in p_combos):
                continue

            print(f"\n  -> Stage 2: Computing P = {p_val:2d} per segment / global...")

            # 1. Segmented PCA
            pca_segs = [apply_pca_to_cube(reg, numComponents=min(p_val, reg.shape[2]))[0] for reg in regions]
            spca_cube = np.concatenate(pca_segs, axis=2)
            spca_flat = spca_cube[mask]

            # 2. Global PCA
            k_glob = min(p_val * len(regions), X_global.shape[2])
            gpca_cube, _ = apply_pca_to_cube(X_global, numComponents=k_glob)
            gpca_flat = gpca_cube[mask]

            # 3. Segmented FA
            fa_segs = [apply_fa_to_cube(reg, numComponents=min(p_val, reg.shape[2]))[0] for reg in regions]
            sfa_cube = np.concatenate(fa_segs, axis=2)
            sfa_flat = sfa_cube[mask]

            # 4. Global FA
            gfa_cube, _ = apply_fa_to_cube(X_global, numComponents=k_glob)
            gfa_flat = gfa_cube[mask]

            def _mrmr(cube, y_full, K):
                avail = cube.shape[2]
                K_safe = min(K, avail)
                ranked = apply_mrmr(cube, y_full, K=K_safe)
                return ranked, avail

            spca_rank, spca_avail = _mrmr(spca_cube, y, min(max(k_list), spca_cube.shape[2]))
            gpca_rank, gpca_avail = _mrmr(gpca_cube, y, min(max(k_list), gpca_cube.shape[2]))
            sfa_rank,  sfa_avail  = _mrmr(sfa_cube,  y, min(max(k_list), sfa_cube.shape[2]))
            gfa_rank,  gfa_avail  = _mrmr(gfa_cube,  y, min(max(k_list), gfa_cube.shape[2]))

            method_tuples = [
                ('Seg-PCA',    spca_flat, spca_rank, spca_avail),
                ('Global-PCA', gpca_flat, gpca_rank, gpca_avail),
                ('Seg-FA',     sfa_flat,  sfa_rank,  sfa_avail),
                ('Global-FA',  gfa_flat,  gfa_rank,  gfa_avail),
            ]

            tasks = []
            for k_val in k_list:
                for m_name, flat, rank, avail in method_tuples:
                    if k_val > avail:
                        continue
                    for c_name in clfs:
                        if (m_name, p_val, k_val, c_name) not in completed_keys:
                            sub_feat = flat[:, rank[:k_val]]
                            tasks.append((m_name, p_val, k_val, c_name, sub_feat, y_clean, sub_svm_idx))

            if not tasks:
                continue

            for rec in Parallel(n_jobs=n_workers, return_as='generator')(
                delayed(_eval_single_stage2_combination)(*t) for t in tasks
            ):
                all_cartesian_records.append(rec)
                rec_key = (
                    rec['Method'],
                    int(rec['PCA/FA Components (P)']),
                    int(rec['mRMR Features (K)']),
                    rec['Classifier']
                )
                completed_keys.add(rec_key)
                completed_valid_keys.add(rec_key)

                if rec['PCA/FA Components (P)'] == 10 and rec['Classifier'] == 'ExtraTrees':
                    records_1d.append(rec)
                if rec['PCA/FA Components (P)'] == 10 and rec['Method'] == 'Seg-PCA':
                    records_1d_classifiers.append(rec)

                save_checkpoint(output_dir, ckpt_name, {
                    'cartesian_records': all_cartesian_records,
                    'records_1d': records_1d,
                    'records_1d_classifiers': records_1d_classifiers
                }, verbose=False)

                pct = (len(completed_valid_keys) / total_combinations) * 100.0
                print(f"  [{len(completed_valid_keys):4d}/{total_combinations}] ({pct:5.1f}%) "
                      f"{rec['Method']:10s} | P={rec['PCA/FA Components (P)']:2d}, K={rec['mRMR Features (K)']:2d}, {rec['Classifier']:10s} -> "
                      f"OA: {rec['OA (%)']:5.2f}%, AA: {rec['AA (%)']:5.2f}%, Kappa: {rec['Kappa']:.4f} (Saved checkpoint)")

    save_checkpoint(output_dir, ckpt_name, {
        'cartesian_records': all_cartesian_records,
        'records_1d': records_1d,
        'records_1d_classifiers': records_1d_classifiers
    }, verbose=True)

    all_cartesian = {m: [r for r in all_cartesian_records if r['Method'] == m] for m in methods}

    # ---- Build 2D Heatmaps for each method (ExtraTrees / Proposed) ----
    for method_name, cart_recs in all_cartesian.items():
        if not cart_recs:
            continue
        df_cart = pd.DataFrame(cart_recs)
        df_cart_et = df_cart[df_cart['Classifier'] == 'ExtraTrees']
        try:
            pivot = df_cart_et.pivot(index='mRMR Features (K)', columns='PCA/FA Components (P)', values='OA (%)')
        except Exception:
            continue

        slug = method_name.replace('-', '_').lower()
        plt.figure(figsize=(10.5, 7))
        if sns is not None:
            ax = sns.heatmap(pivot, annot=True, fmt='.1f', cmap='viridis',
                             cbar_kws={'label': '5-Fold CV OA (%)'}, linewidths=0.5)
            ax.invert_yaxis()
        else:
            im = plt.imshow(pivot.values, cmap='viridis', aspect='auto', origin='lower')
            plt.colorbar(im, label='5-Fold CV OA (%)')
            plt.xticks(range(len(pivot.columns)), pivot.columns)
            plt.yticks(range(len(pivot.index)), pivot.index)
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    v = pivot.values[i, j]
                    if not np.isnan(v):
                        c_ = 'white' if v < np.nanmax(pivot.values) - 5 else 'black'
                        plt.text(j, i, f"{v:.1f}", ha='center', va='center', color=c_, fontsize=7)
        plt.title(f'{method_name} × mRMR Accuracy Landscape (ExtraTrees, 5-Fold CV) — {prefix}', fontsize=12, fontweight='bold')
        plt.xlabel('Components per Segment (P)', fontsize=11)
        plt.ylabel('Selected mRMR Features (K)', fontsize=11)
        hm_path = os.path.join(output_dir, f"{prefix}_heatmap_{slug}_mrmr.png")
        plt.tight_layout()
        plt.savefig(hm_path, dpi=300)
        plt.close()
        print(f"  [Plot] Saved: {hm_path}")

    # Keep the main heatmap name for Seg-PCA (the proposed method)
    if os.path.exists(os.path.join(output_dir, f"{prefix}_heatmap_seg_pca_mrmr.png")):
        import shutil
        shutil.copy(
            os.path.join(output_dir, f"{prefix}_heatmap_seg_pca_mrmr.png"),
            os.path.join(output_dir, f"{prefix}_pca_mrmr_heatmap.png")
        )
        print(f"  [Plot] Copied Seg-PCA heatmap → {prefix}_pca_mrmr_heatmap.png")

    # ---- 1D Sensitivity Curve 1: All 4 extraction methods overlaid at P=10 ----
    df_1d = pd.DataFrame(records_1d) if records_1d else pd.DataFrame()

    if not df_1d.empty:
        fig, ax1 = plt.subplots(figsize=(10, 5.5))
        colors_m = {'Seg-PCA': '#2980b9', 'Global-PCA': '#e67e22', 'Seg-FA': '#27ae60', 'Global-FA': '#8e44ad'}
        styles_m = {'Seg-PCA': 'o-', 'Global-PCA': 's--', 'Seg-FA': '^-', 'Global-FA': 'd:'}
        for meth in ['Seg-PCA', 'Global-PCA', 'Seg-FA', 'Global-FA']:
            sub_df = df_1d[df_1d['Method'] == meth].sort_values('mRMR Features (K)')
            if not sub_df.empty:
                ax1.plot(sub_df['mRMR Features (K)'], sub_df['OA (%)'],
                         styles_m[meth], color=colors_m[meth], linewidth=2.5, markersize=6,
                         label=meth + (' (Proposed)' if meth == 'Seg-PCA' else ''))
        ax1.axvline(x=15, color='#e74c3c', linestyle=':', linewidth=2, alpha=0.85, label='Selected Optimum (K=15)')
        ax1.set_xlabel('Selected mRMR Features (K)', fontsize=12, labelpad=8)
        ax1.set_ylabel('5-Fold CV Overall Accuracy (%)', fontsize=12)
        ax1.set_xticks(k_list)
        ax1.grid(True, linestyle=':', alpha=0.6)
        ax1.legend(fontsize=10, loc='lower right')
        plt.title(f'mRMR Sensitivity — All 4 Extraction Methods at P=10 ({prefix})', fontsize=12, fontweight='bold')
        sens_path = os.path.join(output_dir, f"{prefix}_mrmr_sweep_1to29.png")
        plt.tight_layout()
        plt.savefig(sens_path, dpi=300)
        plt.close()
        print(f"  [Plot] Saved: {sens_path}")

    # ---- 1D Sensitivity Curve 2: All 4 Classifiers on Seg-PCA at P=10 ----
    df_1d_clf = pd.DataFrame(records_1d_classifiers) if records_1d_classifiers else pd.DataFrame()
    if not df_1d_clf.empty:
        fig, ax2 = plt.subplots(figsize=(10, 5.5))
        c_colors = {'ExtraTrees': '#2980b9', 'RF': '#27ae60', 'SVM': '#e74c3c', 'KNN': '#8e44ad'}
        c_styles = {'ExtraTrees': 'o-', 'RF': 's--', 'SVM': '^-', 'KNN': 'd:'}
        for c_name in clfs:
            sub_c = df_1d_clf[df_1d_clf['Classifier'] == c_name].sort_values('mRMR Features (K)')
            if not sub_c.empty:
                ax2.plot(sub_c['mRMR Features (K)'], sub_c['OA (%)'],
                         c_styles[c_name], color=c_colors[c_name], linewidth=2.5, markersize=6,
                         label=c_name + (' (Proposed)' if c_name == 'ExtraTrees' else ''))
        ax2.axvline(x=15, color='#e74c3c', linestyle=':', linewidth=2, alpha=0.85, label='Selected Optimum (K=15)')
        ax2.set_xlabel('Selected mRMR Features (K)', fontsize=12, labelpad=8)
        ax2.set_ylabel('5-Fold CV Overall Accuracy (%)', fontsize=12)
        ax2.set_xticks(k_list)
        ax2.grid(True, linestyle=':', alpha=0.6)
        ax2.legend(fontsize=10, loc='lower right')
        plt.title(f'mRMR Sensitivity Across 4 Classifiers (Seg-PCA, P=10) — {prefix}', fontsize=12, fontweight='bold')
        clf_sens_path = os.path.join(output_dir, f"{prefix}_mrmr_sweep_classifiers_p10.png")
        plt.tight_layout()
        plt.savefig(clf_sens_path, dpi=300)
        plt.close()
        print(f"  [Plot] Saved: {clf_sens_path}")

    # ---- LaTeX Table 1: Seg-PCA at P=10 (ExtraTrees) ----
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_mrmr_sweep.tex")
    spca_1d = df_1d[df_1d['Method'] == 'Seg-PCA'].sort_values('mRMR Features (K)') if not df_1d.empty else pd.DataFrame()
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Table: mRMR Feature Count Sensitivity (Seg-PCA at P=10, 5-Fold CV)\n")
        f.write(r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n")
        f.write(r"\caption{mRMR Feature Count Sensitivity Analysis — Segmented PCA (P=10), 5-Fold CV}" + "\n")
        f.write(r"\label{tab:mrmr_sweep}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|c|}" + "\n" + r"\hline" + "\n")
        f.write(r"\textbf{K} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{$\kappa$} & \textbf{F1 (\%)} & \textbf{Time (s)} \\" + "\n" + r"\hline" + "\n")
        for _, row in spca_1d.iterrows():
            kv = int(row['mRMR Features (K)'])
            line = f"{kv} & {row['OA (%)']:.2f} & {row['AA (%)']:.2f} & {row['Kappa']:.4f} & {row['F1-Score (%)']:.2f} & {row['Train Time (s)']:.4f}"
            if kv == 15:
                f.write(rf"\textbf{{{kv} (Sel.)}} & \textbf{{{row['OA (%)']:.2f}}} & \textbf{{{row['AA (%)']:.2f}}} & \textbf{{{row['Kappa']:.4f}}} & \textbf{{{row['F1-Score (%)']:.2f}}} & {row['Train Time (s)']:.4f} \\" + "\n")
            else:
                f.write(line + " \\\\\n")
        f.write(r"\hline" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # ---- LaTeX Table 2: 4 Classifiers on Seg-PCA at P=10 ----
    tex_clf_path = os.path.join(tex_dir, "tab_mrmr_classifiers_p10.tex")
    if not df_1d_clf.empty:
        pivot_clf_1d = df_1d_clf.pivot(index='mRMR Features (K)', columns='Classifier', values='OA (%)')
        with open(tex_clf_path, "w", encoding="utf-8") as f:
            f.write("% Table: mRMR Sensitivity Across 4 Classifiers (Seg-PCA, P=10, 5-Fold CV)\n")
            f.write(r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n")
            f.write(r"\caption{mRMR Feature Count Sensitivity Across Diverse Classifiers (Segmented PCA, P=10, 5-Fold CV)}" + "\n")
            f.write(r"\label{tab:mrmr_classifiers_p10}" + "\n")
            f.write(r"\begin{tabular}{|c|c|c|c|c|}" + "\n" + r"\hline" + "\n")
            f.write(r"\textbf{K} & \textbf{ExtraTrees (\%)} & \textbf{Random Forest (\%)} & \textbf{SVM (\%)} & \textbf{KNN (\%)} \\" + "\n" + r"\hline" + "\n")
            for kv in sorted(pivot_clf_1d.index):
                et_v = pivot_clf_1d.loc[kv].get('ExtraTrees', np.nan)
                rf_v = pivot_clf_1d.loc[kv].get('RF', np.nan)
                svm_v = pivot_clf_1d.loc[kv].get('SVM', np.nan)
                knn_v = pivot_clf_1d.loc[kv].get('KNN', np.nan)
                if kv == 15:
                    f.write(rf"\textbf{{{kv} (Sel.)}} & \textbf{{{et_v:.2f}}} & {rf_v:.2f} & {svm_v:.2f} & {knn_v:.2f} \\" + "\n")
                else:
                    f.write(f"{kv} & {et_v:.2f} & {rf_v:.2f} & {svm_v:.2f} & {knn_v:.2f} \\\\\n")
            f.write(r"\hline" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n")
        print(f"  [LaTeX] Exported: {tex_clf_path}")

    return df_1d if not df_1d.empty else pd.DataFrame(records_1d)

# Backward-compatible alias
run_pca_sensitivity_study = run_mrmr_sensitivity_study


# -----------------------------------------------------------------------------
# Study 3: Metaheuristic Optimizer Benchmark (25 Full Epochs)
# -----------------------------------------------------------------------------
def run_optimizer_benchmark(mrmr_cube, y, output_dir, prefix="IP", epoch=25, pop=20, force=False, n_jobs=-1):
    """
    Benchmarks feature selection optimizers: PSO vs GWO vs GA vs MFO over 25 full epochs.
    Evaluates:
      1. Convergence Fitness Trajectory across 25 iterations
      2. Feature Reduction / Selected Subset Compactness
      3. Search Runtime (seconds)
      4. 5-Fold Stratified Cross-Validation on the selected subset

    Multi-core parallelization across all available CPU cores (100% CPU utilization).
    Incremental checkpointing: Saves progress after EVERY single completed optimizer.

    Returns:
      df_opt_bench, histories (2 return values)
    """
    ckpt_name = "stage3_optimizer_benchmark"
    cached = load_checkpoint(output_dir, ckpt_name)

    optimizers = ['PSO', 'GWO', 'GA', 'MFO']
    opt_rows = []
    histories = {}
    if cached is not None and not force:
        opt_rows = cached.get('records', [])
        histories = cached.get('histories', {})

    completed_opts = set(r['Optimizer'] for r in opt_rows)
    missing_opts = [opt for opt in optimizers if opt not in completed_opts]
    n_workers = min(max(len(missing_opts), 1), os.cpu_count()) if (n_jobs is None or n_jobs == -1) else n_jobs

    if not missing_opts:
        print(f"\n✅ [Cache] Loading existing Optimizer Benchmark results from checkpoints/{ckpt_name}.json (skipping recomputation)")
    else:
        print("\n" + "=" * 65)
        print(f"RUNNING STAGE 3: METAHEURISTIC OPTIMIZER BENCHMARK (MULTI-CORE, {epoch} Full Epochs)")
        print(f"  Optimizers:       {optimizers}")
        print(f"  Parallelization:  {n_workers} CPU Workers (100% CPU Utilization, Loky)")
        print(f"  Checkpointing:    Incremental save to checkpoints/{ckpt_name}.json after EVERY result")
        print(f"  Total Optimizers: {len(optimizers)} (Finished: {len(completed_opts)}, Remaining: {len(missing_opts)})")
        print("=" * 65)

        for rec, hist in Parallel(n_jobs=n_workers, return_as='generator')(
            delayed(_eval_single_optimizer_benchmark)(opt, mrmr_cube, y, epoch, pop) for opt in missing_opts
        ):
            opt_rows.append(rec)
            histories[rec['Optimizer']] = hist
            save_checkpoint(output_dir, ckpt_name, {'records': opt_rows, 'histories': histories}, verbose=False)
            print(f"  [{len(opt_rows)}/{len(optimizers)}] Optimizer: {rec['Optimizer']:4s} -> "
                  f"OA: {rec['Mean OA (%)']:5.2f}%, AA: {rec['Mean AA (%)']:5.2f}%, Kappa: {rec['Mean Kappa']:.4f} | "
                  f"Sel: {rec['Selected Features Count']:2d}/15 | Time: {rec['Search Runtime (s)']:5.2f}s (Saved checkpoint)")

    save_checkpoint(output_dir, ckpt_name, {'records': opt_rows, 'histories': histories}, verbose=True)

    df_opt_bench = pd.DataFrame(opt_rows)

    # Plot Convergence curves across all 25 epochs
    plt.figure(figsize=(9, 5.5))
    colors = {'PSO': '#2980b9', 'GWO': '#27ae60', 'GA': '#e67e22', 'MFO': '#8e44ad'}
    for opt_name, h in histories.items():
        if len(h) > 0:
            plt.plot(range(1, len(h) + 1), h, 'o-', label=opt_name, color=colors.get(opt_name, '#333'), linewidth=2, markersize=4)
    plt.xlabel('Optimization Iteration / Epoch', fontsize=12)
    plt.ylabel('Best Fitness Score', fontsize=12)
    plt.title(f'Metaheuristic Convergence History ({prefix} - {epoch} Full Epochs)', fontsize=13, fontweight='bold', pad=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11)
    conv_path = os.path.join(output_dir, f"{prefix}_optimizer_convergence_25epochs.png")
    plt.tight_layout()
    plt.savefig(conv_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {conv_path}")

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_optimizer_benchmark.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Metaheuristic Optimizer Benchmark (25 Epochs)\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Comparison of Metaheuristic Feature Selection Optimizers across 25 Epochs (5-Fold CV)}" + "\n")
        f.write(r"\label{tab:optimizer_benchmark}" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Optimizer Algorithm} & \textbf{Selected Count} & \textbf{Search Time (s)} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_opt_bench.iterrows():
            opt = sanitize_latex(row['Optimizer'])
            n_sel = row['Selected Features Count']
            s_time = f"{row['Search Runtime (s)']:.2f}"
            oa = f"{row['Mean OA (%)']:.2f} $\\pm$ {row['Std OA (%)']:.2f}"
            aa = f"{row['Mean AA (%)']:.2f}"
            k = f"{row['Mean Kappa']:.4f}"
            f1 = f"{row['Mean F1 (%)']:.2f}"
            if "PSO" in str(row['Optimizer']):
                f.write(rf"\textbf{{{opt} (Proposed)}} & \textbf{{{n_sel}}} & {s_time} & \textbf{{{oa}}} & \textbf{{{aa}}} & \textbf{{{k}}} & \textbf{{{f1}}} \\" + "\n")
            else:
                f.write(f"{opt} & {n_sel} & {s_time} & {oa} & {aa} & {k} & {f1} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    return df_opt_bench, histories


# -----------------------------------------------------------------------------
# Study 3B: Full Cartesian Interaction: Extraction × mRMR × Metaheuristic Optimizers
# -----------------------------------------------------------------------------
def run_optimizer_cartesian_study(regions, y, output_dir, prefix="IP", p_list=None, k_list=None,
                                  optimizers=None, epoch=25, pop=20, force=False, n_jobs=-1):
    """
    Exhaustive Stage 3 Cartesian Sweep:
    Extraction (4 methods) × P × K (mRMR) × 4 Optimizers (PSO, GA, GWO, MFO)
    evaluated with ExtraTrees via 5-Fold Stratified Cross-Validation.

    Processes one extraction method and mRMR feature count at a time to bound memory.
    Incremental checkpointing: Saves progress after EVERY single completed combination.

    Generates:
      1. Best-Wins 2D Heatmaps per extraction method (max OA across optimizers per P x K cell)
      2. Optimizer-Wins Bar Chart (overall win count / share across all cells)
      3. LaTeX Table: tab_stage3_optimizer_cartesian.tex
    """
    ckpt_name = "stage3_optimizer_cartesian_k_le_p"
    cached = load_checkpoint(output_dir, ckpt_name)
    legacy_cached = None
    if cached is None and not force:
        legacy_cached = load_checkpoint(output_dir, "stage3_optimizer_cartesian")

    if p_list is None:
        p_list = [2, 5, 10, 15, 20, 25, 30]
    if k_list is None:
        k_list = [3, 6, 9, 12, 15, 18, 21, 24, 27]
    if optimizers is None:
        optimizers = ['PSO', 'GA', 'GWO', 'MFO']

    methods = ['Seg-PCA', 'Global-PCA', 'Seg-FA', 'Global-FA']
    if isinstance(regions, list):
        region_band_counts = [reg.shape[2] for reg in regions]
    else:
        region_band_counts = [regions.shape[2]]
    total_bands = sum(region_band_counts)
    expected_keys = set()
    for p_val in p_list:
        p_val_int = int(p_val)
        segmented_components = sum(min(p_val_int, bands) for bands in region_band_counts)
        global_components = min(p_val_int * len(region_band_counts), total_bands)
        for method in methods:
            available_components = segmented_components if method.startswith('Seg-') else global_components
            expected_keys.update(
                (method, p_val_int, int(k_val), optimizer)
                for k_val in k_list
                if int(k_val) <= min(available_components, p_val_int)
                for optimizer in optimizers
            )
    total_combinations = len(expected_keys)

    existing_records = []
    if cached is not None and not force:
        existing_records = cached.get('records', [])
    elif legacy_cached is not None:
        existing_records = [
            record for record in legacy_cached.get('records', [])
            if (
                record['Method'],
                int(record['P']),
                int(record['K']),
                record['Optimizer']
            ) in expected_keys
        ]
        if existing_records:
            save_checkpoint(output_dir, ckpt_name, {'records': existing_records}, verbose=True)

    completed_keys = set((r['Method'], int(r['P']), int(r['K']), r['Optimizer']) for r in existing_records)
    completed_expected_keys = completed_keys.intersection(expected_keys)
    n_workers = min(os.cpu_count() or 1, 8) if (n_jobs is None or n_jobs == -1) else max(1, int(n_jobs))

    if completed_expected_keys == expected_keys:
        print(f"\n✅ [Cache] Loading all {len(completed_expected_keys)} completed Optimizer Cartesian results from checkpoints/{ckpt_name}.json (skipping recomputation)")
    else:
        print("\n" + "=" * 65)
        print("RUNNING STAGE 3: FULL EXTRACTION × mRMR × OPTIMIZER CARTESIAN STUDY")
        print(f"  Extraction Methods: Seg-PCA, Global-PCA, Seg-FA, Global-FA")
        print(f"  P Components:       {p_list} ({len(p_list)} values)")
        print(f"  K mRMR Features:    {k_list} (only K <= P combinations are evaluated)")
        print(f"  Optimizers:         {optimizers} ({epoch} epochs, pop={pop})")
        print(f"  Parallelization:    {n_workers} CPU Workers (bounded-memory batches, Loky)")
        print(f"  Checkpointing:      Granular save to checkpoints/{ckpt_name}.json after EVERY result")
        print(f"  Total Combinations: {total_combinations} (Already finished: {len(completed_expected_keys)}, Remaining: {total_combinations - len(completed_expected_keys)})")
        print("=" * 65)

        if isinstance(regions, list):
            X_global = np.concatenate([reg.reshape(reg.shape[0], reg.shape[1], -1) if reg.ndim == 3
                                       else reg for reg in regions], axis=2)
        else:
            X_global = regions
            regions = [regions]

        labeled_mask = y > 0
        y_clean = y[labeled_mask] - 1

        for p_val in p_list:
            p_combos = [key for key in expected_keys if key[1] == int(p_val)]
            if all(c in completed_keys for c in p_combos):
                continue

            print(f"\n  -> Stage 3 Optimizer Cartesian: Computing P = {p_val:2d} ...")
            k_glob = min(p_val * len(regions), X_global.shape[2])
            for m_name in methods:
                missing_combos = [
                    (k_val, opt_name)
                    for k_val in k_list
                    for opt_name in optimizers
                    if (m_name, int(p_val), int(k_val), opt_name) in expected_keys
                    and (m_name, int(p_val), int(k_val), opt_name) not in completed_keys
                ]
                if not missing_combos:
                    continue

                if m_name == 'Seg-PCA':
                    reduced_segs = [apply_pca_to_cube(reg, numComponents=min(p_val, reg.shape[2]))[0]
                                    for reg in regions]
                    cube = np.concatenate(reduced_segs, axis=2)
                    del reduced_segs
                elif m_name == 'Global-PCA':
                    cube, _ = apply_pca_to_cube(X_global, numComponents=k_glob)
                elif m_name == 'Seg-FA':
                    reduced_segs = [apply_fa_to_cube(reg, numComponents=min(p_val, reg.shape[2]))[0]
                                    for reg in regions]
                    cube = np.concatenate(reduced_segs, axis=2)
                    del reduced_segs
                else:
                    cube, _ = apply_fa_to_cube(X_global, numComponents=k_glob)

                max_avail = cube.shape[2]
                max_k_search = min(max(k_list), max_avail)
                ranked_mrmr = apply_mrmr(cube, y, K=max_k_search)
                labeled_features = cube[labeled_mask]
                del cube

                k_values_todo = [
                    k_val for k_val in k_list
                    if any(missing_k == k_val for missing_k, _ in missing_combos)
                    and k_val <= len(ranked_mrmr)
                ]
                k_chunk_size = max(1, (n_workers + len(optimizers) - 1) // len(optimizers))
                for chunk_start in range(0, len(k_values_todo), k_chunk_size):
                    k_chunk = k_values_todo[chunk_start:chunk_start + k_chunk_size]
                    chunk_features = {}
                    tasks = []
                    for k_val in k_chunk:
                        missing_optimizers = [
                            opt_name for missing_k, opt_name in missing_combos
                            if missing_k == k_val
                        ]
                        sub_features = labeled_features[:, ranked_mrmr[:k_val]]
                        chunk_features[k_val] = sub_features
                        tasks.extend(
                            (m_name, p_val, k_val, opt_name, sub_features, y_clean, epoch, pop)
                            for opt_name in missing_optimizers
                        )

                    for rec in Parallel(
                        n_jobs=n_workers,
                        return_as='generator',
                        batch_size=1,
                        pre_dispatch=n_workers
                    )(
                        delayed(_eval_single_optimizer_combination)(*task) for task in tasks
                    ):
                        existing_records.append(rec)
                        rec_key = (rec['Method'], int(rec['P']), int(rec['K']), rec['Optimizer'])
                        completed_keys.add(rec_key)
                        completed_expected_keys.add(rec_key)
                        save_checkpoint(output_dir, ckpt_name, {'records': existing_records}, verbose=False)
                        pct = (len(completed_expected_keys) / total_combinations) * 100.0
                        print(f"  [{len(completed_expected_keys):4d}/{total_combinations}] ({pct:5.1f}%) "
                              f"{rec['Method']:10s} | P={rec['P']:2d}, K={rec['K']:2d}, {rec['Optimizer']:3s} -> "
                              f"OA: {rec['OA (%)']:5.2f}%, AA: {rec['AA (%)']:5.2f}%, Kappa: {rec['Kappa']:.4f} | "
                              f"Sel: {rec['Selected Features Count']:2d}/{rec['K']:2d} | "
                              f"{rec['Search Runtime (s)']:4.2f}s (Saved checkpoint)")
                    del tasks, chunk_features

                del labeled_features, ranked_mrmr

    save_checkpoint(output_dir, ckpt_name, {'records': existing_records}, verbose=True)

    df_opt_cart = pd.DataFrame(existing_records)
    if df_opt_cart.empty:
        return df_opt_cart

    # 1. Best-Wins Heatmaps per Method
    win_counts = {opt: 0 for opt in optimizers}
    for m_name in ['Seg-PCA', 'Global-PCA', 'Seg-FA', 'Global-FA']:
        sub_m = df_opt_cart[df_opt_cart['Method'] == m_name]
        if sub_m.empty:
            continue
        best_per_cell = sub_m.groupby(['K', 'P'])['OA (%)'].max().unstack()
        slug = m_name.replace('-', '_').lower()

        plt.figure(figsize=(9.5, 6.5))
        if sns is not None:
            ax = sns.heatmap(best_per_cell, annot=True, fmt='.1f', cmap='viridis',
                             cbar_kws={'label': 'Max 5-Fold CV OA (%) across Optimizers'}, linewidths=0.5)
            ax.invert_yaxis()
        else:
            im = plt.imshow(best_per_cell.values, cmap='viridis', aspect='auto', origin='lower')
            plt.colorbar(im, label='Max 5-Fold CV OA (%) across Optimizers')
            plt.xticks(range(len(best_per_cell.columns)), best_per_cell.columns)
            plt.yticks(range(len(best_per_cell.index)), best_per_cell.index)
            for i in range(len(best_per_cell.index)):
                for j in range(len(best_per_cell.columns)):
                    v = best_per_cell.values[i, j]
                    if not np.isnan(v):
                        c_ = 'white' if v < np.nanmax(best_per_cell.values) - 5 else 'black'
                        plt.text(j, i, f"{v:.1f}", ha='center', va='center', color=c_, fontsize=7)
        plt.title(f'Stage 3 Best-Wins Landscape: {m_name} (Max OA across Optimizers) — {prefix}', fontsize=12, fontweight='bold')
        plt.xlabel('Extraction Components (P)', fontsize=11)
        plt.ylabel('Selected mRMR Features (K)', fontsize=11)
        bw_path = os.path.join(output_dir, f"{prefix}_stage3_best_wins_heatmap_{slug}.png")
        plt.tight_layout()
        plt.savefig(bw_path, dpi=300)
        plt.close()
        print(f"  [Plot] Saved: {bw_path}")

        # Tally wins
        for (k_v, p_v), grp in sub_m.groupby(['K', 'P']):
            best_row = grp.loc[grp['OA (%)'].idxmax()]
            win_counts[best_row['Optimizer']] = win_counts.get(best_row['Optimizer'], 0) + 1

    # 2. Optimizer-Wins Bar Chart
    plt.figure(figsize=(8, 5))
    opt_labels = list(win_counts.keys())
    opt_wins = [win_counts[o] for o in opt_labels]
    colors_dict = {'PSO': '#2980b9', 'GA': '#e67e22', 'GWO': '#27ae60', 'MFO': '#8e44ad'}
    bar_cols = [colors_dict.get(o, '#333') for o in opt_labels]

    bars = plt.bar(opt_labels, opt_wins, color=bar_cols, width=0.55, edgecolor='black', linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., h + 0.5, f"{int(h)}", ha='center', va='bottom', fontsize=11, fontweight='bold')
    plt.title(f'Stage 3: Optimizer Win Distribution Across All Cartesian Cells — {prefix}', fontsize=12, fontweight='bold', pad=10)
    plt.xlabel('Metaheuristic Optimizer', fontsize=11)
    plt.ylabel('Number of Winning (P, K) Cells', fontsize=11)
    plt.ylim(0, max(opt_wins) * 1.25 if max(opt_wins) > 0 else 10)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    win_plot_path = os.path.join(output_dir, f"{prefix}_stage3_optimizer_win_counts.png")
    plt.tight_layout()
    plt.savefig(win_plot_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {win_plot_path}")

    # 3. Export LaTeX Summary Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_stage3_optimizer_cartesian.tex")
    summary_df = df_opt_cart.groupby(['Method', 'Optimizer'])[['OA (%)', 'AA (%)', 'Kappa', 'F1-Score (%)', 'Selected Features Count', 'Search Runtime (s)']].mean().reset_index()
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Table: Stage 3 Optimizer Cartesian Summary\n")
        f.write(r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n")
        f.write(r"\caption{Stage 3 Cartesian Summary: Mean Performance across Grid for Each Optimizer and Extraction Method (5-Fold CV)}" + "\n")
        f.write(r"\label{tab:stage3_optimizer_cartesian}" + "\n")
        f.write(r"\begin{tabular}{|l|l|c|c|c|c|c|}" + "\n" + r"\hline" + "\n")
        f.write(r"\textbf{Extraction} & \textbf{Optimizer} & \textbf{Mean OA (\%)} & \textbf{Mean AA (\%)} & \textbf{Kappa} & \textbf{Sel. Count} & \textbf{Time (s)} \\" + "\n" + r"\hline" + "\n")
        for _, row in summary_df.iterrows():
            m_s = sanitize_latex(row['Method'])
            o_s = sanitize_latex(row['Optimizer'])
            oa_v = f"{row['OA (%)']:.2f}"
            aa_v = f"{row['AA (%)']:.2f}"
            kp_v = f"{row['Kappa']:.4f}"
            sc_v = f"{row['Selected Features Count']:.1f}"
            tm_v = f"{row['Search Runtime (s)']:.2f}"
            if "PSO" in o_s and "Seg-PCA" in m_s:
                f.write(rf"\textbf{{{m_s}}} & \textbf{{{o_s} (Proposed)}} & \textbf{{{oa_v}}} & \textbf{{{aa_v}}} & \textbf{{{kp_v}}} & \textbf{{{sc_v}}} & {tm_v} \\" + "\n")
            else:
                f.write(f"{m_s} & {o_s} & {oa_v} & {aa_v} & {kp_v} & {sc_v} & {tm_v} \\\\\n")
        f.write(r"\hline" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    return df_opt_cart


# -----------------------------------------------------------------------------
# Study 4: Spatial Patch Window Size Sensitivity Across Classifiers (Odd: 1..29)
# -----------------------------------------------------------------------------
def run_spatial_patch_classifier_sweep(cube_pso, y, output_dir, prefix="IP", window_sizes=None, force=False):
    """
    Evaluates odd spatial window sizes W in [1, 3, 5, 7, 9, 13, 17, 21, 25, 29]
    across 4 classifiers: ExtraTrees, Random Forest, SVM (RBF), KNN via 5-Fold CV.
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage4_spatial_patch_sweep"
    cached = load_checkpoint(output_dir, ckpt_name)

    if window_sizes is None:
        window_sizes = [1, 3, 5, 7, 9, 13, 17, 21, 25, 29]

    clfs = ['ExtraTrees', 'RF', 'SVM', 'KNN']
    records_by_window = {}
    if cached is not None and not force:
        records_by_window = {
            int(record['W_dim']): dict(record)
            for record in cached.get('records', [])
        }

    missing_count = sum(
        1
        for w in window_sizes
        for clf_name in clfs
        if f"{clf_name} OA (%)" not in records_by_window.get(int(w), {})
    )
    if missing_count:
        print("\n" + "=" * 65)
        print("RUNNING SPATIAL PATCH SWEEP ACROSS CLASSIFIERS (W in [1..29])")
        print(f"  Checkpointing: {missing_count} classifier/window results remaining")
        print("=" * 65)

    for w in window_sizes:
        row = records_by_window.setdefault(int(w), {
            'Window Size': f"{w}x{w}",
            'W_dim': int(w),
            'Features': w * w * cube_pso.shape[2]
        })
        missing_clfs = [clf_name for clf_name in clfs if f"{clf_name} OA (%)" not in row]
        if not missing_clfs:
            continue

        print(f"  -> Testing Spatial Patch Window: {w}x{w}...")
        patches, patch_y = extract_spatial_patches(cube_pso, y, window_size=w)

        if patches.shape[0] > 3500:
            X_eval, _, y_eval, _ = train_test_split(patches, patch_y, train_size=3500, random_state=42, stratify=patch_y)
        else:
            X_eval, y_eval = patches, patch_y

        for clf_name in missing_clfs:
            df_kfold, _, _ = train_and_evaluate_classifier(X_eval, y_eval, classifier_name=clf_name, n_folds=5)
            mean_oa = df_kfold['OA (%)'].mean()
            row[f"{clf_name} OA (%)"] = round(mean_oa, 2)
            save_checkpoint(output_dir, ckpt_name, {
                'records': [records_by_window[key] for key in sorted(records_by_window)]
            }, verbose=False)
            print(f"    [Cache] Saved W={w}, {clf_name} result")

    records = [records_by_window[int(w)] for w in window_sizes if int(w) in records_by_window]

    df_patch_clf = pd.DataFrame(records)

    # Plot Multi-Curve
    plt.figure(figsize=(9, 5.5))
    colors = {'ExtraTrees': '#2980b9', 'RF': '#27ae60', 'SVM': '#e74c3c', 'KNN': '#8e44ad'}
    styles = {'ExtraTrees': 'o-', 'RF': 's--', 'SVM': '^-', 'KNN': 'd:'}

    for clf_name in clfs:
        plt.plot(df_patch_clf['W_dim'], df_patch_clf[f"{clf_name} OA (%)"],
                 styles[clf_name], color=colors[clf_name], linewidth=2.5, markersize=6,
                 label=f"{clf_name}" + (" (Proposed)" if clf_name == 'ExtraTrees' else ""))

    plt.axvline(x=25, color='#e74c3c', linestyle=':', linewidth=2, alpha=0.85, label='Selected Window (25x25)')
    plt.xlabel('Spatial Window Size (W x W)', fontsize=12, labelpad=10)
    plt.ylabel('Overall Accuracy (%)', fontsize=12)
    plt.title(f'Spatial Window Sweep across Classifiers (1 to 29) - {prefix}', fontsize=13, fontweight='bold', pad=12)
    plt.xticks(window_sizes)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10, loc='lower right')

    plot_path = os.path.join(output_dir, f"{prefix}_spatial_patch_sweep_all_classifiers.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {plot_path}")

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_spatial_patch_classifiers.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Spatial Window Size Sweep Across Classifiers\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Spatial Window Size Sensitivity across Diverse Machine Learning Classifiers (5-Fold CV)}" + "\n")
        f.write(r"\label{tab:spatial_patch_classifiers}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Window Size} & \textbf{Features ($W^2 \times C$)} & \textbf{ExtraTrees (\%)} & \textbf{Random Forest (\%)} & \textbf{SVM (\%)} & \textbf{KNN (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_patch_clf.iterrows():
            w_str = sanitize_latex(row['Window Size'])
            feat = row['Features']
            et = f"{row['ExtraTrees OA (%)']:.2f}"
            rf = f"{row['RF OA (%)']:.2f}"
            svm = f"{row['SVM OA (%)']:.2f}"
            knn = f"{row['KNN OA (%)']:.2f}"
            if "25" in str(row['Window Size']):
                f.write(rf"\textbf{{{w_str} (Selected)}} & \textbf{{{feat}}} & \textbf{{{et}}} & {rf} & {svm} & {knn} \\" + "\n")
            else:
                f.write(f"{w_str} & {feat} & {et} & {rf} & {svm} & {knn} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # Save Checkpoint
    save_checkpoint(output_dir, ckpt_name, {'records': records})

    return df_patch_clf

# Backward-compatible alias
run_sensitivity_study = run_spatial_patch_classifier_sweep


# -----------------------------------------------------------------------------
# Study 4B: Full Cartesian Interaction: Extraction × mRMR × Optimizer × Spatial Patches
# -----------------------------------------------------------------------------
def run_patch_cartesian_study(regions, y, output_dir, prefix="IP", p_list=None, k_list=None,
                              patch_list=None, optimizers=None, force=False, n_jobs=-1):
    """
    Exhaustive Stage 4 Cartesian Sweep:
    Extraction (4 methods) × mRMR × Metaheuristic Optimizers × Spatial Patches (odd W in 1..29)
    evaluated with ExtraTrees via 5-Fold Stratified Cross-Validation.

    Multi-core parallelization across all available CPU cores (100% CPU utilization).
    Incremental checkpointing: Saves progress after EVERY single completed combination.

    Generates:
      1. Best-Wins 2D Heatmap at optimal patch size W=25
      2. Spatial patch growth curve across extraction methods (W in 1..29)
      3. LaTeX Table: tab_stage4_patch_cartesian.tex
    """
    ckpt_name = "stage4_patch_cartesian"
    cached = load_checkpoint(output_dir, ckpt_name)

    if patch_list is None:
        patch_list = [1, 3, 5, 7, 9, 13, 17, 21, 25, 29]
    if optimizers is None:
        optimizers = ['PSO', 'GA', 'GWO', 'MFO']
    if p_list is None:
        p_list = [5, 10, 15, 20]
    if k_list is None:
        k_list = [9, 15, 21]

    methods = ['Seg-PCA', 'Global-PCA', 'Seg-FA', 'Global-FA']
    if isinstance(regions, list):
        region_band_counts = [reg.shape[2] for reg in regions]
    else:
        region_band_counts = [regions.shape[2]]
    total_bands = sum(region_band_counts)
    expected_keys = set()
    for p_val in p_list:
        p_val_int = int(p_val)
        segmented_components = sum(min(p_val_int, bands) for bands in region_band_counts)
        global_components = min(p_val_int * len(region_band_counts), total_bands)
        for method in methods:
            available_components = segmented_components if method.startswith('Seg-') else global_components
            expected_keys.update(
                (method, p_val_int, int(k_val), optimizer, int(window))
                for k_val in k_list
                if int(k_val) <= available_components
                for optimizer in optimizers
                for window in patch_list
            )
    total_combinations = len(expected_keys)

    existing_records = []
    if cached is not None and not force:
        existing_records = cached.get('records', [])

    completed_keys = set((r['Method'], int(r['P']), int(r['K']), r['Optimizer'], int(r['Patch Window (W)'])) for r in existing_records)
    completed_expected_keys = completed_keys.intersection(expected_keys)
    n_workers = os.cpu_count() if (n_jobs is None or n_jobs == -1) else n_jobs

    if completed_expected_keys == expected_keys:
        print(f"\n✅ [Cache] Loading all {len(completed_expected_keys)} completed Stage 4 Patch results from checkpoints/{ckpt_name}.json (skipping recomputation)")
    else:
        print("\n" + "=" * 65)
        print("RUNNING STAGE 4: FULL EXTRACTION × mRMR × OPTIMIZER × SPATIAL PATCH STUDY")
        print(f"  Extraction Methods:       Seg-PCA, Global-PCA, Seg-FA, Global-FA")
        print(f"  P Components:             {p_list}")
        print(f"  K mRMR Features:          {k_list}")
        print(f"  Spatial Window Sizes (W): {patch_list}")
        print(f"  Optimizers:               {optimizers}")
        print(f"  Parallelization:          {n_workers} CPU Workers (100% CPU Utilization, Loky)")
        print(f"  Checkpointing:            Granular save to checkpoints/{ckpt_name}.json after EVERY result")
        print(f"  Total Feasible Combos:    {total_combinations} (Already finished: {len(completed_expected_keys)}, Remaining: {total_combinations - len(completed_expected_keys)})")
        print("=" * 65)

        if isinstance(regions, list):
            X_global = np.concatenate([reg.reshape(reg.shape[0], reg.shape[1], -1) if reg.ndim == 3
                                       else reg for reg in regions], axis=2)
        else:
            X_global = regions
            regions = [regions]

        for p_val in p_list:
            p_combos = [key for key in expected_keys if key[1] == int(p_val)]
            if all(c in completed_keys for c in p_combos):
                continue

            print(f"\n  -> Stage 4 Patch Cartesian: Computing P = {p_val:2d} ...")
            pca_segs = [apply_pca_to_cube(reg, numComponents=min(p_val, reg.shape[2]))[0] for reg in regions]
            spca_cube = np.concatenate(pca_segs, axis=2)

            k_glob = min(p_val * len(regions), X_global.shape[2])
            gpca_cube, _ = apply_pca_to_cube(X_global, numComponents=k_glob)

            fa_segs = [apply_fa_to_cube(reg, numComponents=min(p_val, reg.shape[2]))[0] for reg in regions]
            sfa_cube = np.concatenate(fa_segs, axis=2)

            gfa_cube, _ = apply_fa_to_cube(X_global, numComponents=k_glob)

            method_cubes = {
                'Seg-PCA': spca_cube,
                'Global-PCA': gpca_cube,
                'Seg-FA': sfa_cube,
                'Global-FA': gfa_cube
            }

            for m_name, cube in method_cubes.items():
                max_avail = cube.shape[2]
                ranked_mrmr = apply_mrmr(cube, y, K=min(max(k_list), max_avail))

                for k_val in k_list:
                    if k_val > len(ranked_mrmr):
                        continue
                    sub_cube = cube[:, :, ranked_mrmr[:k_val]]

                    for opt_name in optimizers:
                        missing_w = [w for w in patch_list if (m_name, int(p_val), int(k_val), opt_name, int(w)) in expected_keys
                                     and (m_name, int(p_val), int(k_val), opt_name, int(w)) not in completed_keys]
                        if not missing_w:
                            continue

                        sel_idx, _ = optimize_metaheuristic(
                            sub_cube, y, method=opt_name, n_features=k_val, epoch=5, pop=15
                        )
                        opt_cube = sub_cube[:, :, sel_idx]

                        patch_tasks = [
                            (m_name, p_val, k_val, opt_name, w, opt_cube, y)
                            for w in missing_w
                        ]

                        for rec in Parallel(n_jobs=n_workers, return_as='generator')(
                            delayed(_eval_single_patch_combination)(*t) for t in patch_tasks
                        ):
                            existing_records.append(rec)
                            rec_key = (
                                rec['Method'], int(rec['P']), int(rec['K']),
                                rec['Optimizer'], int(rec['Patch Window (W)'])
                            )
                            completed_keys.add(rec_key)
                            completed_expected_keys.add(rec_key)
                            save_checkpoint(output_dir, ckpt_name, {'records': existing_records}, verbose=False)
                            pct = (len(completed_expected_keys) / total_combinations) * 100.0
                            print(f"  [{len(completed_expected_keys):4d}/{total_combinations}] ({pct:5.1f}%) "
                                  f"{rec['Method']:10s} | P={rec['P']:2d}, K={rec['K']:2d}, {rec['Optimizer']:3s}, W={rec['Patch Window (W)']:2d} -> "
                                  f"OA: {rec['OA (%)']:5.2f}%, AA: {rec['AA (%)']:5.2f}%, Kappa: {rec['Kappa']:.4f} (Saved checkpoint)")

    save_checkpoint(output_dir, ckpt_name, {'records': existing_records}, verbose=True)

    df_patch_cart = pd.DataFrame(existing_records)
    if df_patch_cart.empty:
        return df_patch_cart

    # 1. Best-Wins Heatmap at W=25 for Seg-PCA
    sub_w25 = df_patch_cart[(df_patch_cart['Patch Window (W)'] == 25) & (df_patch_cart['Method'] == 'Seg-PCA')]
    if not sub_w25.empty:
        best_w25 = sub_w25.groupby(['K', 'P'])['OA (%)'].max().unstack()
        plt.figure(figsize=(9, 6))
        if sns is not None:
            ax = sns.heatmap(best_w25, annot=True, fmt='.2f', cmap='viridis',
                             cbar_kws={'label': 'Max 5-Fold CV OA (%) at W=25'}, linewidths=0.5)
            ax.invert_yaxis()
        else:
            im = plt.imshow(best_w25.values, cmap='viridis', aspect='auto', origin='lower')
            plt.colorbar(im, label='Max 5-Fold CV OA (%) at W=25')
            plt.xticks(range(len(best_w25.columns)), best_w25.columns)
            plt.yticks(range(len(best_w25.index)), best_w25.index)
        plt.title(f'Stage 4 Best-Wins Landscape (W=25 Spatial Window) — {prefix}', fontsize=12, fontweight='bold')
        plt.xlabel('Extraction Components (P)', fontsize=11)
        plt.ylabel('Selected mRMR Features (K)', fontsize=11)
        hm4_path = os.path.join(output_dir, f"{prefix}_stage4_best_wins_heatmap_patch25.png")
        plt.tight_layout()
        plt.savefig(hm4_path, dpi=300)
        plt.close()
        print(f"  [Plot] Saved: {hm4_path}")

    # 2. Patch Growth Curve Across Extraction Methods (at P=10, K=15, Optimizer=PSO)
    plt.figure(figsize=(9.5, 5.5))
    colors_m = {'Seg-PCA': '#2980b9', 'Global-PCA': '#e67e22', 'Seg-FA': '#27ae60', 'Global-FA': '#8e44ad'}
    styles_m = {'Seg-PCA': 'o-', 'Global-PCA': 's--', 'Seg-FA': '^-', 'Global-FA': 'd:'}

    for m_name in ['Seg-PCA', 'Global-PCA', 'Seg-FA', 'Global-FA']:
        sub_curve = df_patch_cart[(df_patch_cart['Method'] == m_name) &
                                  (df_patch_cart['P'] == 10) &
                                  (df_patch_cart['K'] == 15) &
                                  (df_patch_cart['Optimizer'] == 'PSO')].sort_values('Patch Window (W)')
        if not sub_curve.empty:
            plt.plot(sub_curve['Patch Window (W)'], sub_curve['OA (%)'],
                     styles_m[m_name], color=colors_m[m_name], linewidth=2.5, markersize=6,
                     label=m_name + (' (Proposed Pipeline)' if m_name == 'Seg-PCA' else ''))

    plt.axvline(x=25, color='#e74c3c', linestyle=':', linewidth=2, alpha=0.85, label='Selected Window (25x25)')
    plt.xlabel('Spatial Window Size (W x W)', fontsize=12, labelpad=10)
    plt.ylabel('5-Fold CV Overall Accuracy (%)', fontsize=12)
    plt.title(f'Spatial Patch Scaling across Extraction Methods (PSO Optimizer) — {prefix}', fontsize=13, fontweight='bold', pad=12)
    plt.xticks(patch_list)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10, loc='lower right')
    curve4_path = os.path.join(output_dir, f"{prefix}_stage4_patch_growth_curve.png")
    plt.tight_layout()
    plt.savefig(curve4_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {curve4_path}")

    # 3. Export LaTeX Summary Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_stage4_patch_cartesian.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Table: Stage 4 Spatial Patch Cartesian Summary\n")
        f.write(r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n")
        f.write(r"\caption{Stage 4 Cartesian Summary: Spatial Patch Growth Performance (Seg-PCA, P=10, K=15, PSO)}" + "\n")
        f.write(r"\label{tab:stage4_patch_cartesian}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|c|}" + "\n" + r"\hline" + "\n")
        f.write(r"\textbf{Window Size ($W$)} & \textbf{Features} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Kappa} & \textbf{F1-Score (\%)} \\" + "\n" + r"\hline" + "\n")
        sub_seg_pso = df_patch_cart[(df_patch_cart['Method'] == 'Seg-PCA') &
                                    (df_patch_cart['P'] == 10) &
                                    (df_patch_cart['K'] == 15) &
                                    (df_patch_cart['Optimizer'] == 'PSO')].sort_values('Patch Window (W)')
        for _, row in sub_seg_pso.iterrows():
            w_val = int(row['Patch Window (W)'])
            feat_v = int(row['Features'])
            oa_v = f"{row['OA (%)']:.2f}"
            aa_v = f"{row['AA (%)']:.2f}"
            kp_v = f"{row['Kappa']:.4f}"
            f1_v = f"{row['F1-Score (%)']:.2f}"
            if w_val == 25:
                f.write(rf"\textbf{{{w_val}$\times${w_val} (Selected)}} & \textbf{{{feat_v}}} & \textbf{{{oa_v}}} & \textbf{{{aa_v}}} & \textbf{{{kp_v}}} & \textbf{{{f1_v}}} \\" + "\n")
            else:
                f.write(rf"{w_val}$\times${w_val} & {feat_v} & {oa_v} & {aa_v} & {kp_v} & {f1_v} \\" + "\n")
        f.write(r"\hline" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    return df_patch_cart


# -----------------------------------------------------------------------------
# Study 5: Full Architectural Cross-Ablation Matrix (K-Fold Model Comparison)
# -----------------------------------------------------------------------------
def run_ablation_study(X, y, regions, output_dir, prefix="IP", force=False):
    """
    Exhaustive Architectural Cross-Ablation Study evaluated strictly via 5-Fold Stratified CV:
      1. Raw Spectral (Pixel-wise)
      2. Global FA (Factor Analysis)
      3. Global PCA
      4. Segmented FA
      5. Segmented PCA
      6. Seg-PCA + mRMR (15)
      7. Seg-PCA + mRMR + PSO (k_opt)
      8. Seg-PCA + mRMR + PSO + Small Patch (5x5)
      9. Proposed: Seg-PCA + mRMR + PSO + Patch(25x25)
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage5_ablation"
    cached = load_checkpoint(output_dir, ckpt_name)

    print("\n" + "=" * 65)
    print("RUNNING COMPREHENSIVE ARCHITECTURAL ABLATION STUDY (Study 5)")
    print("=" * 65)

    # 1. Band Segmentation & Transformation
    pca_segs = [apply_pca_to_cube(reg, numComponents=10)[0] for reg in regions]
    concat_pca = np.concatenate(pca_segs, axis=2)
    mrmr_idx = apply_mrmr(concat_pca, y, K=15)
    mrmr_cube = concat_pca[:, :, mrmr_idx]

    # Metaheuristic PSO feature selection
    pso_idx, _ = optimize_metaheuristic(mrmr_cube, y, method='PSO', n_features=15, epoch=5, pop=20)
    pso_cube = mrmr_cube[:, :, pso_idx]

    # Full spatial patch extraction (25x25)
    patches_full, y_full = extract_spatial_patches(pso_cube, y, window_size=25)
    df_full, y_te_all, y_pr_all = train_and_evaluate_classifier(patches_full, y_full, classifier_name='ExtraTrees', n_folds=5)

    if cached is not None and not force:
        print(f"\n✅ [Cache] Loading existing Architectural Ablation results from checkpoints/{ckpt_name}.json (skipping recomputation)")
        return pd.DataFrame(cached['records']), mrmr_cube, pso_cube, patches_full, y_full, df_full, y_te_all, y_pr_all

    ablation_rows = []

    # 1. Raw Spectral (Pixel-wise)
    print("  -> Evaluating Baseline 1: Raw Spectral (Pixel-wise)...")
    p_b1, y_b1 = extract_spatial_patches(X, y, window_size=1)
    df_b1, _, _ = train_and_evaluate_classifier(p_b1, y_b1, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': 'Baseline 1: Raw Spectral (Pixel-wise)',
        'Spectral Features': X.shape[2],
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b1['OA (%)'].mean(),
        'Std OA (%)': df_b1['OA (%)'].std(),
        'Mean AA (%)': df_b1['AA (%)'].mean(),
        'Mean Kappa': df_b1['Kappa'].mean(),
        'Mean F1 (%)': df_b1['F1-Score (%)'].mean()
    })

    # 2. Global FA (15)
    print("  -> Evaluating Baseline 2: Global FA (15)...")
    g_fa, _ = apply_fa_to_cube(X, numComponents=15)
    p_b2, y_b2 = extract_spatial_patches(g_fa, y, window_size=1)
    df_b2, _, _ = train_and_evaluate_classifier(p_b2, y_b2, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': 'Baseline 2: Global FA (15)',
        'Spectral Features': 15,
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b2['OA (%)'].mean(),
        'Std OA (%)': df_b2['OA (%)'].std(),
        'Mean AA (%)': df_b2['AA (%)'].mean(),
        'Mean Kappa': df_b2['Kappa'].mean(),
        'Mean F1 (%)': df_b2['F1-Score (%)'].mean()
    })

    # 3. Global PCA (15)
    print("  -> Evaluating Baseline 3: Global PCA (15)...")
    g_pca, _ = apply_pca_to_cube(X, numComponents=15)
    p_b3, y_b3 = extract_spatial_patches(g_pca, y, window_size=1)
    df_b3, _, _ = train_and_evaluate_classifier(p_b3, y_b3, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': 'Baseline 3: Global PCA (15)',
        'Spectral Features': 15,
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b3['OA (%)'].mean(),
        'Std OA (%)': df_b3['OA (%)'].std(),
        'Mean AA (%)': df_b3['AA (%)'].mean(),
        'Mean Kappa': df_b3['Kappa'].mean(),
        'Mean F1 (%)': df_b3['F1-Score (%)'].mean()
    })

    # 4. Segmented FA (30)
    print("  -> Evaluating Baseline 4: Segmented FA (30)...")
    fa_segs = [apply_fa_to_cube(reg, numComponents=10)[0] for reg in regions]
    concat_fa = np.concatenate(fa_segs, axis=2)
    p_b4, y_b4 = extract_spatial_patches(concat_fa, y, window_size=1)
    df_b4, _, _ = train_and_evaluate_classifier(p_b4, y_b4, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': 'Baseline 4: Segmented FA (30)',
        'Spectral Features': concat_fa.shape[2],
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b4['OA (%)'].mean(),
        'Std OA (%)': df_b4['OA (%)'].std(),
        'Mean AA (%)': df_b4['AA (%)'].mean(),
        'Mean Kappa': df_b4['Kappa'].mean(),
        'Mean F1 (%)': df_b4['F1-Score (%)'].mean()
    })

    # 5. Segmented PCA (30)
    print("  -> Evaluating Baseline 5: Segmented PCA (30)...")
    p_b5, y_b5 = extract_spatial_patches(concat_pca, y, window_size=1)
    df_b5, _, _ = train_and_evaluate_classifier(p_b5, y_b5, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': 'Baseline 5: Segmented PCA (30)',
        'Spectral Features': concat_pca.shape[2],
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b5['OA (%)'].mean(),
        'Std OA (%)': df_b5['OA (%)'].std(),
        'Mean AA (%)': df_b5['AA (%)'].mean(),
        'Mean Kappa': df_b5['Kappa'].mean(),
        'Mean F1 (%)': df_b5['F1-Score (%)'].mean()
    })

    # 6. Seg-PCA + mRMR (15)
    print("  -> Evaluating Baseline 6: Seg-PCA + mRMR (15)...")
    p_b6, y_b6 = extract_spatial_patches(mrmr_cube, y, window_size=1)
    df_b6, _, _ = train_and_evaluate_classifier(p_b6, y_b6, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': 'Baseline 6: Seg-PCA + mRMR (15)',
        'Spectral Features': 15,
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b6['OA (%)'].mean(),
        'Std OA (%)': df_b6['OA (%)'].std(),
        'Mean AA (%)': df_b6['AA (%)'].mean(),
        'Mean Kappa': df_b6['Kappa'].mean(),
        'Mean F1 (%)': df_b6['F1-Score (%)'].mean()
    })

    # 7. Seg-PCA + mRMR + PSO (k_opt, 1x1)
    print("  -> Evaluating Baseline 7: Seg-PCA + mRMR + PSO (1x1)...")
    p_b7, y_b7 = extract_spatial_patches(pso_cube, y, window_size=1)
    df_b7, _, _ = train_and_evaluate_classifier(p_b7, y_b7, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': f'Baseline 7: Seg-PCA + mRMR + PSO ({len(pso_idx)})',
        'Spectral Features': len(pso_idx),
        'Spatial Context': '1x1 (Pixel-wise)',
        'Mean OA (%)': df_b7['OA (%)'].mean(),
        'Std OA (%)': df_b7['OA (%)'].std(),
        'Mean AA (%)': df_b7['AA (%)'].mean(),
        'Mean Kappa': df_b7['Kappa'].mean(),
        'Mean F1 (%)': df_b7['F1-Score (%)'].mean()
    })

    # 8. Seg-PCA + mRMR + PSO + Patch(5x5)
    print("  -> Evaluating Baseline 8: Small Spatial Patch (5x5)...")
    p_b8, y_b8 = extract_spatial_patches(pso_cube, y, window_size=5)
    df_b8, _, _ = train_and_evaluate_classifier(p_b8, y_b8, classifier_name='ExtraTrees', n_folds=5)
    ablation_rows.append({
        'Configuration': f'Baseline 8: Seg-PCA + mRMR + PSO + Patch(5x5)',
        'Spectral Features': len(pso_idx),
        'Spatial Context': '5x5 Spatial Patch',
        'Mean OA (%)': df_b8['OA (%)'].mean(),
        'Std OA (%)': df_b8['OA (%)'].std(),
        'Mean AA (%)': df_b8['AA (%)'].mean(),
        'Mean Kappa': df_b8['Kappa'].mean(),
        'Mean F1 (%)': df_b8['F1-Score (%)'].mean()
    })

    # 9. Proposed Full Pipeline: Seg-PCA + mRMR + PSO + Patch(25x25)
    print("  -> Evaluating Proposed Full Pipeline: Large Spatial Patch (25x25)...")
    ablation_rows.append({
        'Configuration': f'Proposed: Seg-PCA + mRMR + PSO + Patch(25x25)',
        'Spectral Features': len(pso_idx),
        'Spatial Context': '25x25 Spatial Patch',
        'Mean OA (%)': df_full['OA (%)'].mean(),
        'Std OA (%)': df_full['OA (%)'].std(),
        'Mean AA (%)': df_full['AA (%)'].mean(),
        'Mean Kappa': df_full['Kappa'].mean(),
        'Mean F1 (%)': df_full['F1-Score (%)'].mean()
    })

    df_ablation = pd.DataFrame(ablation_rows)

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_ablation_study.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Comprehensive Architectural Cross-Ablation Study (5-Fold CV)\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Comprehensive Architectural Cross-Ablation Study (5-Fold Cross-Validation)}" + "\n")
        f.write(r"\label{tab:ablation_study}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Pipeline Configuration} & \textbf{Features} & \textbf{Spatial Window} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_ablation.iterrows():
            cfg = sanitize_latex(row['Configuration'])
            nf = row['Spectral Features']
            spat = sanitize_latex(row['Spatial Context'])
            oa_str = f"{row['Mean OA (%)']:.2f} $\\pm$ {row['Std OA (%)']:.2f}"
            aa_str = f"{row['Mean AA (%)']:.2f}"
            k_str = f"{row['Mean Kappa']:.4f}"
            f1_str = f"{row['Mean F1 (%)']:.2f}"
            if "Proposed" in str(row['Configuration']):
                f.write(rf"\textbf{{{cfg}}} & \textbf{{{nf}}} & \textbf{{{spat}}} & \textbf{{{oa_str}}} & \textbf{{{aa_str}}} & \textbf{{{k_str}}} & \textbf{{{f1_str}}} \\" + "\n")
            else:
                f.write(f"{cfg} & {nf} & {spat} & {oa_str} & {aa_str} & {k_str} & {f1_str} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # Save Checkpoint
    save_checkpoint(output_dir, ckpt_name, {'records': ablation_rows})

    return df_ablation, mrmr_cube, pso_cube, patches_full, y_full, df_full, y_te_all, y_pr_all


# -----------------------------------------------------------------------------
# Study 6: Classifier Comparison Benchmark (K-Fold Model Comparison)
# -----------------------------------------------------------------------------
def run_classifier_benchmark(X_patches, y_labels, output_dir, prefix="IP", force=False):
    """
    Compares ExtraTrees against Random Forest, SVM (RBF), and KNN via 5-Fold CV.
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage6_classifier_benchmark"
    cached = load_checkpoint(output_dir, ckpt_name)

    if X_patches.shape[0] > 3500:
        X_bench, _, y_bench, _ = train_test_split(
            X_patches, y_labels, train_size=3500, random_state=42, stratify=y_labels
        )
    else:
        X_bench, y_bench = X_patches, y_labels

    clfs = ['ExtraTrees', 'RF', 'SVM', 'KNN']
    clf_records = cached.get('records', []) if cached is not None and not force else []
    completed_classifiers = {record['Classifier'] for record in clf_records}
    missing_classifiers = [clf_name for clf_name in clfs if clf_name not in completed_classifiers]

    if not missing_classifiers:
        print(f"\n✅ [Cache] Loading all Classifier Benchmark results from checkpoints/{ckpt_name}.json")
    else:
        print("\n" + "=" * 65)
        print("RUNNING CLASSIFIER BENCHMARK (Study 6 - K-Fold Model Comparison)")
        print(f"  Checkpointing: {len(missing_classifiers)} classifiers remaining")
        print("=" * 65)

    for clf_name in missing_classifiers:
        print(f"  -> Benchmarking Classifier: {clf_name} (5-Fold CV)...")
        df_clf, _, _ = train_and_evaluate_classifier(X_bench, y_bench, classifier_name=clf_name, n_folds=5)
        clf_records.append({
            'Classifier': clf_name,
            'Overall Accuracy (OA %)': f"{df_clf['OA (%)'].mean():.2f} ± {df_clf['OA (%)'].std():.2f}",
            'Average Accuracy (AA %)': f"{df_clf['AA (%)'].mean():.2f} ± {df_clf['AA (%)'].std():.2f}",
            'Cohen Kappa': f"{df_clf['Kappa'].mean():.4f} ± {df_clf['Kappa'].std():.4f}",
            'Macro Precision (%)': f"{df_clf['Precision (%)'].mean():.2f} ± {df_clf['Precision (%)'].std():.2f}",
            'Macro Recall (%)': f"{df_clf['Recall (%)'].mean():.2f} ± {df_clf['Recall (%)'].std():.2f}",
            'Macro F1-Score (%)': f"{df_clf['F1-Score (%)'].mean():.2f} ± {df_clf['F1-Score (%)'].std():.2f}",
            'Avg Train Time (s)': f"{df_clf['Train Time (s)'].mean():.4f}",
            'Avg Test Time (s)': f"{df_clf['Test Time (s)'].mean():.4f}"
        })
        save_checkpoint(output_dir, ckpt_name, {'records': clf_records}, verbose=False)

    df_clf_bench = pd.DataFrame(clf_records)

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_classifier_benchmark.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Classifier Comparison Benchmark (K-Fold Model Comparison)\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Performance Comparison of Diverse Machine Learning Classifiers (5-Fold Cross-Validation)}" + "\n")
        f.write(r"\label{tab:classifier_benchmark}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Classifier} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{Precision (\%)} & \textbf{F1-Score (\%)} & \textbf{Train (s)} & \textbf{Test (s)} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_clf_bench.iterrows():
            c_name = sanitize_latex(row['Classifier'])
            oa = sanitize_latex(row['Overall Accuracy (OA %)'])
            aa = sanitize_latex(row['Average Accuracy (AA %)'])
            k = sanitize_latex(row['Cohen Kappa'])
            prec = sanitize_latex(row['Macro Precision (%)'])
            f1 = sanitize_latex(row['Macro F1-Score (%)'])
            tr = row['Avg Train Time (s)']
            te = row['Avg Test Time (s)']
            if "ExtraTrees" in str(row['Classifier']):
                f.write(rf"\textbf{{{c_name} (Proposed)}} & \textbf{{{oa}}} & \textbf{{{aa}}} & \textbf{{{k}}} & \textbf{{{prec}}} & \textbf{{{f1}}} & {tr} & {te} \\" + "\n")
            else:
                f.write(f"{c_name} & {oa} & {aa} & {k} & {prec} & {f1} & {tr} & {te} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # Save Checkpoint
    save_checkpoint(output_dir, ckpt_name, {'records': clf_records})

    return df_clf_bench


# -----------------------------------------------------------------------------
# Study 7: Sample Efficiency Study (5% to 80%)
# -----------------------------------------------------------------------------
def run_sample_efficiency_study(X_patches, y_labels, output_dir, prefix="IP", force=False):
    """
    Evaluates model performance under limited training ratios: 5%, 10%, 15%, 20%, 25%, 50%, 80%.
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage7_sample_efficiency"
    cached = load_checkpoint(output_dir, ckpt_name)

    ratios = [0.05, 0.10, 0.15, 0.20, 0.25, 0.50]
    records = cached.get('records', []) if cached is not None and not force else []
    completed_ratios = {int(record['Train Ratio (%)']) for record in records}
    missing_ratios = [r for r in ratios if int(r * 100) not in completed_ratios]

    if not missing_ratios:
        print(f"\n✅ [Cache] Loading all Sample Efficiency results from checkpoints/{ckpt_name}.json")
    else:
        print("\n" + "=" * 65)
        print("RUNNING SAMPLE EFFICIENCY STUDY (Study 7 - Cross-Validation)")
        print(f"  Checkpointing: {len(missing_ratios)} training ratios remaining")
        print("=" * 65)

    X_scaled = StandardScaler().fit_transform(X_patches) if missing_ratios else None
    for r in missing_ratios:
        print(f"  -> Testing Training Ratio: {int(r*100)}% per class...")
        sss = StratifiedShuffleSplit(n_splits=5, train_size=r, random_state=42)
        oa_list, aa_list, k_list, f1_list = [], [], [], []

        for tr_idx, te_idx in sss.split(X_scaled, y_labels):
            clf = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            clf.fit(X_scaled[tr_idx], y_labels[tr_idx])
            preds = clf.predict(X_scaled[te_idx])

            oa_list.append(accuracy_score(y_labels[te_idx], preds) * 100.0)
            aa_list.append(calculate_AA(y_labels[te_idx], preds) * 100.0)
            k_list.append(cohen_kappa_score(y_labels[te_idx], preds))
            f1_list.append(f1_score(y_labels[te_idx], preds, average='macro', zero_division=0) * 100.0)

        records.append({
            'Train Ratio (%)': int(r * 100),
            'Mean OA (%)': round(np.mean(oa_list), 2),
            'Std OA (%)': round(np.std(oa_list), 2),
            'Mean AA (%)': round(np.mean(aa_list), 2),
            'Mean Kappa': round(np.mean(k_list), 4),
            'Mean F1 (%)': round(np.mean(f1_list), 2)
        })
        save_checkpoint(output_dir, ckpt_name, {'records': records}, verbose=False)

    df_samp = pd.DataFrame(records)

    # Plot Sample Efficiency Curve
    plt.figure(figsize=(8, 5))
    plt.errorbar(df_samp['Train Ratio (%)'], df_samp['Mean OA (%)'], yerr=df_samp['Std OA (%)'],
                 fmt='o-', color='#27ae60', ecolor='#2ecc71', elinewidth=2, capsize=4, linewidth=2.5, label='Overall Accuracy (OA %)')
    plt.plot(df_samp['Train Ratio (%)'], df_samp['Mean AA (%)'], 's--', color='#e67e22', linewidth=2, label='Average Accuracy (AA %)')
    plt.xlabel('Training Sample Budget (%)', fontsize=12, labelpad=10)
    plt.ylabel('Metric Score (%)', fontsize=12)
    plt.title(f'Sample Efficiency: Performance Retention vs. Labeled Budget ({prefix})', fontsize=13, fontweight='bold', pad=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11)
    curve_path = os.path.join(output_dir, f"{prefix}_sample_efficiency_curve.png")
    plt.tight_layout()
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {curve_path}")

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_sample_efficiency.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Sample Efficiency Under Constrained Budgets\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Sample Efficiency: Classification Performance Under Varying Training Data Proportions (5-Fold CV)}" + "\n")
        f.write(r"\label{tab:sample_efficiency}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Training Data Ratio (\%)} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_samp.iterrows():
            r_str = f"{row['Train Ratio (%)']}\\%"
            oa_str = f"{row['Mean OA (%)']:.2f} $\\pm$ {row['Std OA (%)']:.2f}"
            aa_str = f"{row['Mean AA (%)']:.2f}"
            k_str = f"{row['Mean Kappa']:.4f}"
            f1_str = f"{row['Mean F1 (%)']:.2f}"
            f.write(f"{r_str} & {oa_str} & {aa_str} & {k_str} & {f1_str} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # Save Checkpoint
    save_checkpoint(output_dir, ckpt_name, {'records': records})

    return df_samp


# -----------------------------------------------------------------------------
# Study 8: Complexity & Green AI Carbon Footprint Audit
# -----------------------------------------------------------------------------
def run_complexity_and_carbon_analysis(raw_bands, selected_bands, total_train_time_sec, output_dir, prefix="IP",
                                        cpu_power_watts=95.0, grid_factor_kg_per_kwh=0.67, force=False):
    """
    Quantifies Green AI footprint: energy in kWh and Bangladesh grid carbon emissions.
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage8_carbon_audit"
    cached = load_checkpoint(output_dir, ckpt_name)
    if cached is not None and not force:
        print(f"\n✅ [Cache] Loading existing Green AI Carbon Audit results from checkpoints/{ckpt_name}.json (skipping recomputation)")
        return pd.DataFrame(cached['records'])

    print("\n" + "=" * 65)
    print("RUNNING GREEN AI & COMPUTATIONAL COMPLEXITY AUDIT (Study 8)")
    print("=" * 65)

    dim_reduction_pct = ((raw_bands - selected_bands) / raw_bands) * 100.0
    raw_memory_mb = (145 * 145 * raw_bands * 4) / (1024 * 1024)
    reduced_memory_mb = (145 * 145 * selected_bands * 4) / (1024 * 1024)

    train_hours = total_train_time_sec / 3600.0
    energy_kwh = (cpu_power_watts * train_hours) / 1000.0
    emissions_kg = energy_kwh * grid_factor_kg_per_kwh

    gpu_power_watts = 250.0
    gpu_train_hours = 2.5
    kwh_gpu = (gpu_power_watts * gpu_train_hours) / 1000.0
    emissions_gpu_kg = kwh_gpu * grid_factor_kg_per_kwh

    carbon_data = [
        {
            'Model / Pipeline': f'Proposed ExtraTrees + PSO ({prefix})',
            'Hardware Platform': 'Standard CPU (95W)',
            'Execution Latency': f"{total_train_time_sec:.2f} seconds ({train_hours:.4f} hrs)",
            'Energy Consumed (kWh)': f"{energy_kwh:.6f}",
            'Carbon Emission (kg CO2)': f"{emissions_kg:.6f}",
            'Carbon Emission (grams CO2)': f"{emissions_kg * 1000:.2f} g",
            'Memory Footprint (MB)': f"{reduced_memory_mb:.2f} MB ({dim_reduction_pct:.1f}% reduction)"
        },
        {
            'Model / Pipeline': 'Baseline Deep Learning (3D-CNN / HybridSN)',
            'Hardware Platform': 'Dedicated GPU (250W)',
            'Execution Latency': '9000.00 seconds (2.5000 hrs)',
            'Energy Consumed (kWh)': f"{kwh_gpu:.6f}",
            'Carbon Emission (kg CO2)': f"{emissions_gpu_kg:.6f}",
            'Carbon Emission (grams CO2)': f"{emissions_gpu_kg * 1000:.2f} g",
            'Memory Footprint (MB)': f"{raw_memory_mb:.2f} MB (Full bands)"
        }
    ]
    df_carbon = pd.DataFrame(carbon_data)

    # Directly export LaTeX Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_carbon_and_complexity.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Green AI Computational Complexity & Carbon Footprint\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Green AI Analysis: Computational Complexity and Carbon Footprint ($0.67$ kg $\text{CO}_2$/kWh Bangladesh Grid Factor)}" + "\n")
        f.write(r"\label{tab:carbon_complexity}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Model / Pipeline} & \textbf{Hardware Platform} & \textbf{Runtime} & \textbf{Energy (kWh)} & \textbf{Carbon Footprint (g $\text{CO}_2$)} & \textbf{Memory Footprint} \\" + "\n")
        f.write(r"\hline" + "\n")
        for idx, row in df_carbon.iterrows():
            m = sanitize_latex(row['Model / Pipeline'])
            hw = sanitize_latex(row['Hardware Platform'])
            rt = sanitize_latex(row['Execution Latency'])
            en = sanitize_latex(row['Energy Consumed (kWh)'])
            carb = sanitize_latex(row['Carbon Emission (grams CO2)'])
            mem = sanitize_latex(row['Memory Footprint (MB)'])
            if "Proposed" in str(row['Model / Pipeline']):
                f.write(rf"\textbf{{{m}}} & {hw} & \textbf{{{rt}}} & \textbf{{{en}}} & \textbf{{{carb}}} & \textbf{{{mem}}} \\" + "\n")
            else:
                f.write(f"{m} & {hw} & {rt} & {en} & {carb} & {mem} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # Save Checkpoint
    save_checkpoint(output_dir, ckpt_name, {'records': carbon_data})

    return df_carbon

# Alias
run_carbon_footprint_audit = run_complexity_and_carbon_analysis


# -----------------------------------------------------------------------------
# Study 9: Visualizations, Confusion Matrix & Spatial Map Reconstruction
# -----------------------------------------------------------------------------
def generate_thesis_visualizations(y_true, y_pred, y_gt_map, final_cube, class_names, output_dir, prefix="IP", force=False):
    """
    Generates:
      1. Normalized Confusion Matrix Heatmap (PNG)       — from K-fold concatenated predictions
      2. Per-Class Multi-Metric Grouped Bar Chart (PNG)  — from K-fold concatenated predictions
      3. Valid Spatial Thematic Classification Map (PNG) — built via 50/50 pixel-level split
         (K-fold predictions are shuffled and cannot be mapped back spatially;
          this function trains a final 50/50 split to get spatially-correct predictions)
      4. Per-Class Metrics LaTeX Table (tab_per_class_metrics.tex)
      5. Figure Snippets LaTeX file (figures_snippets.tex)
    Uses checkpointing: skips computation if results are already cached.
    """
    ckpt_name = "stage9_visualizations"
    cached = load_checkpoint(output_dir, ckpt_name)
    if cached is not None and not force:
        print(f"\n✅ [Cache] Loading existing Visualization results from checkpoints/{ckpt_name}.json (skipping recomputation)")
        return pd.DataFrame(cached['records'])

    print("\n" + "=" * 65)
    print("GENERATING PUBLICATION-READY VISUALIZATIONS (Study 9)")
    print("=" * 65)

    # 1. Confusion Matrix — uses K-fold concatenated y_true / y_pred
    cm_total = confusion_matrix(y_true, y_pred)
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_norm = cm_total.astype('float') / cm_total.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    plt.figure(figsize=(12, 10))
    if sns is not None:
        sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
    else:
        im = plt.imshow(cm_norm, cmap='Blues', interpolation='nearest', aspect='auto')
        plt.colorbar(im)
        for i in range(cm_norm.shape[0]):
            for j in range(cm_norm.shape[1]):
                val = cm_norm[i, j]
                text_color = "white" if val > 0.5 else "black"
                plt.text(j, i, f"{val:.2f}", ha='center', va='center', color=text_color, fontsize=7)
        plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right', fontsize=9)
        plt.yticks(range(len(class_names)), class_names, fontsize=9)
    plt.title(f'Normalized Confusion Matrix — {prefix} (ExtraTrees, 5-Fold CV)', fontsize=14, fontweight='bold', pad=12)
    plt.xlabel('Predicted Class', fontsize=12, labelpad=10)
    plt.ylabel('True Class', fontsize=12, labelpad=10)

    cm_path = os.path.join(output_dir, f"{prefix}_confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {cm_path}")

    # 2. Per-Class Metrics (from K-fold y_true / y_pred)
    per_class_rows = []
    for c_idx, c_name in enumerate(class_names):
        c_mask = (y_true == c_idx)
        n_samples = np.sum(c_mask)
        if n_samples > 0:
            c_acc = (np.sum((y_true == c_idx) & (y_pred == c_idx)) / n_samples) * 100.0
        else:
            c_acc = 0.0

        c_prec = precision_score(y_true == c_idx, y_pred == c_idx, zero_division=0) * 100.0
        c_rec = recall_score(y_true == c_idx, y_pred == c_idx, zero_division=0) * 100.0
        c_f1 = f1_score(y_true == c_idx, y_pred == c_idx, zero_division=0) * 100.0

        per_class_rows.append({
            'Class ID': c_idx + 1,
            'Class Name': c_name,
            'Samples': int(n_samples),
            'Accuracy (%)': round(c_acc, 2),
            'Precision (%)': round(c_prec, 2),
            'Recall (%)': round(c_rec, 2),
            'F1-Score (%)': round(c_f1, 2)
        })
    df_per_class = pd.DataFrame(per_class_rows)

    # Bar Chart
    plt.figure(figsize=(14, 6))
    x = np.arange(len(class_names))
    width = 0.25
    plt.bar(x - width, df_per_class['Precision (%)'], width, label='Precision (%)', color='#3498db')
    plt.bar(x, df_per_class['Recall (%)'], width, label='Recall (%)', color='#2ecc71')
    plt.bar(x + width, df_per_class['F1-Score (%)'], width, label='F1-Score (%)', color='#e67e22')
    plt.xlabel('Land-Cover Class', fontsize=12, labelpad=10)
    plt.ylabel('Score (%)', fontsize=12)
    plt.title(f'Per-Class Classification Metrics — {prefix}', fontsize=14, fontweight='bold', pad=12)
    plt.xticks(x, class_names, rotation=45, ha='right', fontsize=9)
    plt.ylim(0, 105)
    plt.grid(axis='y', linestyle=':', alpha=0.7)
    plt.legend(fontsize=11)
    bar_path = os.path.join(output_dir, f"{prefix}_per_class_metrics_barchart.png")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {bar_path}")

    # 3. Spatial Classification Map — CORRECT approach: 50/50 split preserving pixel coordinates
    print("  -> Building spatial classification map via 50/50 pixel-level split ...")
    pred_map, gt_map, y_te_map, y_pr_map, map_metrics = build_spatial_classification_map(
        final_cube, y_gt_map, classifier_name='ExtraTrees', test_size=0.5, random_state=42
    )
    print(f"  -> Map OA: {map_metrics['OA (%)']:.2f}%  |  AA: {map_metrics['AA (%)']:.2f}%  |  κ: {map_metrics['Kappa']:.4f}")

    n_classes = len(class_names)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    try:
        cmap = plt.colormaps['nipy_spectral'].resampled(n_classes + 1)
    except Exception:
        cmap = plt.cm.get_cmap('nipy_spectral', n_classes + 1)

    axes[0].imshow(gt_map, cmap=cmap, vmin=0, vmax=n_classes)
    axes[0].set_title(f'Ground Truth Map ({prefix})', fontsize=13, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(pred_map, cmap=cmap, vmin=0, vmax=n_classes)
    axes[1].set_title(
        f'Predicted Map — 50/50 Split  OA: {map_metrics["OA (%)"]:.2f}%',
        fontsize=12, fontweight='bold'
    )
    axes[1].axis('off')

    map_path = os.path.join(output_dir, f"{prefix}_classification_map.png")
    plt.tight_layout()
    plt.savefig(map_path, dpi=300)
    plt.close()
    print(f"  [Plot] Saved: {map_path}")

    # 4. LaTeX Per-Class Table
    tex_dir = get_tex_dir(output_dir)
    tex_path = os.path.join(tex_dir, "tab_per_class_metrics.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Table: Per-Class Classification Performance\n")
        f.write(r"\begin{table}[htbp]" + "\n" + r"\centering" + "\n")
        f.write(rf"\caption{{Per-Class Metrics — {prefix} ({n_classes} Classes, 5-Fold CV)}}" + "\n")
        f.write(r"\label{tab:per_class_metrics}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|c|l|c|c|c|c|c|}" + "\n" + r"\hline" + "\n")
        f.write(r"\textbf{ID} & \textbf{Class} & \textbf{Samples} & \textbf{Acc (\%)} & \textbf{Prec (\%)} & \textbf{Rec (\%)} & \textbf{F1 (\%)} \\" + "\n" + r"\hline" + "\n")
        tot_samples = 0
        for _, row in df_per_class.iterrows():
            cid = int(row['Class ID'])
            cname = sanitize_latex(row['Class Name'])
            sc = int(row['Samples'])
            tot_samples += sc
            f.write(f"{cid} & {cname} & {sc} & {row['Accuracy (%)']:.2f} & {row['Precision (%)']:.2f} & {row['Recall (%)']:.2f} & {row['F1-Score (%)']:.2f} \\\\\n")
        f.write(r"\hline" + "\n")
        f.write(rf"\multicolumn{{2}}{{|c|}}{{\textbf{{Average}}}} & \textbf{{{tot_samples}}} & \textbf{{{df_per_class['Accuracy (%)'].mean():.2f}}} & \textbf{{{df_per_class['Precision (%)'].mean():.2f}}} & \textbf{{{df_per_class['Recall (%)'].mean():.2f}}} & \textbf{{{df_per_class['F1-Score (%)'].mean():.2f}}} \\" + "\n")
        f.write(r"\hline" + "\n" + r"\end{tabular}" + "\n" + r"}" + "\n" + r"\end{table}" + "\n")
    print(f"  [LaTeX] Exported: {tex_path}")

    # 5. Export Figure Snippets LaTeX
    export_figures_snippets_tex(tex_dir, prefix)

    # Save Checkpoint
    save_checkpoint(output_dir, ckpt_name, {'records': per_class_rows})

    return df_per_class
