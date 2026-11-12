"""
run_all_analysis.py
Main driver script to execute all analytical studies from needed_analysis.md.
Results are automatically routed to: result/[dataset_name]/*
"""

import os
import sys
import tempfile
os.environ['MPLCONFIGDIR'] = tempfile.gettempdir()
import argparse
import time
import pandas as pd
import numpy as np

# Add parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


from src.data_loader import load_dataset
from src.pipeline import (
    segment_bands,
    apply_pca_to_cube,
    apply_mrmr,
    optimize_metaheuristic,
    extract_spatial_patches,
    train_and_evaluate_classifier,
    build_spatial_classification_map
)
from src.experiments import (
    run_feature_extraction_comparison_study,
    run_mrmr_sensitivity_study,
    run_optimizer_benchmark,
    run_optimizer_cartesian_study,
    run_spatial_patch_classifier_sweep,
    run_patch_cartesian_study,
    run_ablation_study,
    run_classifier_benchmark,
    run_sample_efficiency_study,
    run_complexity_and_carbon_analysis,
    generate_thesis_visualizations
)

def main():
    parser = argparse.ArgumentParser(description="Execute complete thesis analysis and generate publication artifacts.")
    parser.add_argument('--dataset', type=str, default='indian_pines', help="Dataset name: 'indian_pines', 'pavia_uni', or 'salinas'")
    parser.add_argument('--output_root', type=str, default='result', help="Root output directory (default: result)")
    parser.add_argument('--force', action='store_true', help="Force recomputation of existing study checkpoints")
    args = parser.parse_args()

    # 1. Load Dataset
    X, y, class_names, norm_dataset_name = load_dataset(args.dataset)
    prefix = 'IP' if 'indian' in norm_dataset_name else ('PU' if 'pavia' in norm_dataset_name else 'SA')
    
    # Target results directory: result/[dataset_name]/
    output_dir = os.path.join(args.output_root, norm_dataset_name)
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n📂 Results will be saved to: {os.path.abspath(output_dir)}\n")

    start_total_time = time.time()

    # 2. Band Segmentation
    regions = segment_bands(X, dataset_name=norm_dataset_name)
    print("=" * 65)
    print(f"STEP 1: Band Segmentation for {norm_dataset_name}")
    print("=" * 65)
    for i, reg in enumerate(regions):
        print(f"  Region {i+1}: {reg.shape} ({reg.shape[2]} spectral bands)")

    # 3. Study 1: Feature Extraction Method & Dimensionality Sweep (1 to 30 Components)
    df_extract = run_feature_extraction_comparison_study(
        X, regions, y, output_dir, prefix=prefix, force=args.force
    )

    # 4. Study 2: Full 4-Method × mRMR Cartesian Sweep + 2D Interaction Heatmaps
    # Passes the raw segmented regions so each extraction method (Seg-PCA, Global-PCA,
    # Seg-FA, Global-FA) is applied and crossed with mRMR(1..29) inside the function
    df_mrmr_sens = run_mrmr_sensitivity_study(
        regions, y, output_dir, prefix=prefix, force=args.force
    )

    # Prepare standard segmented PCA + mRMR representation (P=10, K=15)
    pca_segs = [apply_pca_to_cube(reg, numComponents=10)[0] for reg in regions]
    concat_pca = np.concatenate(pca_segs, axis=2)
    mrmr_idx = apply_mrmr(concat_pca, y, K=15)
    mrmr_cube = concat_pca[:, :, mrmr_idx]

    # 5. Study 3: Metaheuristic Optimizer Benchmark (25 Full Epochs)
    df_opt, opt_histories = run_optimizer_benchmark(
        mrmr_cube, y, output_dir, prefix=prefix, epoch=25, force=args.force
    )

    # 5B. Stage 3 Full Cartesian: Extraction × mRMR × Optimizer (ExtraTrees, 5-Fold CV)
    df_opt_cart = run_optimizer_cartesian_study(
        regions, y, output_dir, prefix=prefix, force=args.force
    )

    # Prepare PSO-selected feature subset cube
    pso_idx, _ = optimize_metaheuristic(mrmr_cube, y, method='PSO', n_features=15, epoch=5, pop=20)
    pso_cube = mrmr_cube[:, :, pso_idx]

    # 6. Study 4: Spatial Patch Window Size Sensitivity Across Classifiers (Odd: 1..29)
    df_patch_clf = run_spatial_patch_classifier_sweep(
        pso_cube, y, output_dir, prefix=prefix, force=args.force
    )

    # 6B. Stage 4 Full Cartesian: Extraction × mRMR × Optimizer × Spatial Patches (ExtraTrees, 5-Fold CV)
    df_patch_cart = run_patch_cartesian_study(
        regions, y, output_dir, prefix=prefix, force=args.force
    )

    # 7. Study 5: Full Architectural Cross-Ablation Study (5-Fold CV)
    df_ablation, _, _, patches_full, y_full, df_full, y_te_all, y_pr_all = run_ablation_study(
        X, y, regions, output_dir, prefix=prefix, force=args.force
    )

    mean_oa, std_oa = df_full['OA (%)'].mean(), df_full['OA (%)'].std()
    mean_aa, std_aa = df_full['AA (%)'].mean(), df_full['AA (%)'].std()
    mean_kappa, std_kappa = df_full['Kappa'].mean(), df_full['Kappa'].std()

    # 8. Study 6: Classifier Comparison Benchmark (5-Fold CV)
    df_clf = run_classifier_benchmark(
        patches_full, y_full, output_dir, prefix=prefix, force=args.force
    )

    # Sample efficiency max = 50%
    df_samp = run_sample_efficiency_study(
        patches_full, y_full, output_dir, prefix=prefix, force=args.force
    )

    # 10. Study 8: Complexity & Carbon Footprint Audit (Green AI)
    total_elapsed = time.time() - start_total_time
    df_carbon = run_complexity_and_carbon_analysis(
        raw_bands=X.shape[2],
        selected_bands=pso_cube.shape[2],
        total_train_time_sec=df_full['Train Time (s)'].sum(),
        output_dir=output_dir,
        prefix=prefix,
        force=args.force
    )

    # 11. Study 9: Visualizations (Confusion Matrix, Per-class Bar Chart, Spatial Classification Map)
    df_per_class = generate_thesis_visualizations(
        y_te_all, y_pr_all, y, pso_cube, class_names, output_dir, prefix=prefix, force=args.force
    )

    # Print Final Status Report
    print("\n" + "=" * 65)
    print("🏆 ALL THESIS EXPERIMENTAL ANALYSES COMPLETED SUCCESSFULLY!")
    print("=" * 65)
    print(f"Dataset Processed: {norm_dataset_name.upper()}")
    print(f"Final Model OA:    {mean_oa:.2f} ± {std_oa:.2f}%")
    print(f"Final Model AA:    {mean_aa:.2f} ± {std_aa:.2f}%")
    print(f"Final Model Kappa: {mean_kappa:.4f} ± {std_kappa:.4f}")
    print(f"Total Execution Time: {total_elapsed:.2f} seconds")
    print(f"Output Artifacts Saved In: {os.path.abspath(output_dir)}")
    print("=" * 65)

if __name__ == '__main__':
    main()
