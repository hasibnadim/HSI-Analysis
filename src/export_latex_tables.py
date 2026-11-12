"""
thesisSrc/export_latex_tables.py
================================
Automatic LaTeX Exporter for Hyperspectral Classification Thesis Results.
Reads Excel (.xlsx) result files from result/<dataset_name>/ and exports
publication-ready, syntactically clean LaTeX tables (.tex) and figure inclusion
snippets directly to:
  1. result/<dataset_name>/tex/
  2. book-template/tables/ and book-template/figures/
"""

import os
import re
import shutil
import openpyxl
import pandas as pd


def sanitize_latex(val):
    """
    Sanitize strings and numbers for clean LaTeX output.
    Replaces %, _, ±, and formats floats appropriately.
    """
    if val is None:
        return ""
    
    s = str(val).strip()
    
    # Handle ± -> $\pm$
    s = s.replace("±", r"$\pm$")
    s = s.replace("+/-", r"$\pm$")
    
    # Handle % -> \% (if not preceded by \)
    s = re.sub(r"(?<!\\)%", r"\%", s)
    
    # Handle x -> $\times$ for dimensions like 25x25 or 1x1
    s = re.sub(r"(\d+)[x×](\d+)", r"\1$\\times$\2", s)
    
    # Handle underscores (if not already escaped and not in math mode)
    if "_" in s and not s.startswith("$"):
        s = s.replace("_", r"\_")
        
    return s


def format_cell_value(val, col_name=""):
    """Format raw cell values into clean LaTeX representations."""
    if val is None:
        return ""
    
    # Check if numeric float
    if isinstance(val, (float, int)):
        if isinstance(val, int):
            return str(val)
        # Check col_name to determine precision
        col_lower = col_name.lower()
        if "kappa" in col_lower:
            return f"{val:.4f}"
        elif "time" in col_lower or "latency" in col_lower:
            return f"{val:.2f}"
        elif any(k in col_lower for k in ["oa", "aa", "f1", "precision", "recall", "accuracy", "ratio", "std"]):
            return f"{val:.2f}"
        else:
            return f"{val:.4f}" if abs(val) < 1 else f"{val:.2f}"
            
    # If string with "val ± std"
    s = str(val).strip()
    s = s.replace("±", r"$\pm$")
    s = re.sub(r"(?<!\\)%", r"\%", s)
    s = re.sub(r"(\d+)[x×](\d+)", r"\1$\\times$\2", s)
    return s


def export_summary_and_folds_tex(xlsx_path, out_dir):
    """Export 5-Fold Cross Validation Summary and individual folds."""
    wb = openpyxl.load_workbook(xlsx_path)
    
    tex_file = os.path.join(out_dir, "tab_summary_and_folds.tex")
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: 5-Fold Cross-Validation & Overall Performance\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{5-Fold Cross-Validation Performance of Proposed Framework on Indian Pines}" + "\n")
        f.write(r"\label{tab:ip_5fold_results}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Fold} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{F1-Score (\%)} & \textbf{Train (s)} & \textbf{Test (s)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        # Read Fold_Metrics
        if "Fold_Metrics" in wb.sheetnames:
            ws_fold = wb["Fold_Metrics"]
            rows = list(ws_fold.iter_rows(values_only=True))
            headers = rows[0]
            for row in rows[1:]:
                fold_num = row[0]
                oa = f"{float(row[1]):.2f}"
                aa = f"{float(row[2]):.2f}"
                kappa = f"{float(row[3]):.4f}"
                prec = f"{float(row[4]):.2f}"
                rec = f"{float(row[5]):.2f}"
                f1 = f"{float(row[6]):.2f}"
                tr_t = f"{float(row[7]):.2f}"
                te_t = f"{float(row[8]):.2f}"
                f.write(f"Fold {fold_num} & {oa} & {aa} & {kappa} & {prec} & {rec} & {f1} & {tr_t} & {te_t} \\\\\n")
        
        f.write(r"\hline" + "\n")
        
        # Read Summary
        if "Summary" in wb.sheetnames:
            ws_sum = wb["Summary"]
            s_rows = list(ws_sum.iter_rows(values_only=True))
            s_headers = s_rows[0]
            s_row = s_rows[1]
            oa = sanitize_latex(s_row[1])
            aa = sanitize_latex(s_row[2])
            kappa = sanitize_latex(s_row[3])
            prec = sanitize_latex(s_row[4])
            rec = sanitize_latex(s_row[5])
            f1 = sanitize_latex(s_row[6])
            tr_t = sanitize_latex(s_row[7])
            te_t = sanitize_latex(s_row[8])
            f.write(rf"\textbf{{Mean $\pm$ Std}} & \textbf{{{oa}}} & \textbf{{{aa}}} & \textbf{{{kappa}}} & \textbf{{{prec}}} & \textbf{{{rec}}} & \textbf{{{f1}}} & {tr_t} & {te_t} \\" + "\n")
            
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_ablation_tex(xlsx_path, out_dir):
    """Export Ablation Study Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_ablation_study.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Ablation Study - Component Contribution Analysis\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Ablation Study Demonstrating the Contribution of Each Pipeline Stage on Indian Pines}" + "\n")
        f.write(r"\label{tab:ablation_study}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Pipeline Configuration} & \textbf{Features} & \textbf{Spatial Window} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        for idx, row in df.iterrows():
            config = sanitize_latex(str(row['Configuration']))
            n_feat = sanitize_latex(str(row['Spectral Features']))
            spat = sanitize_latex(str(row['Spatial Context']))
            
            mean_oa = f"{float(row['Mean OA (%)']):.2f}"
            std_oa = f"{float(row['Std OA (%)']):.2f}"
            oa_str = f"{mean_oa} $\\pm$ {std_oa}"
            aa_str = f"{float(row['Mean AA (%)']):.2f}"
            kappa_str = f"{float(row['Mean Kappa']):.4f}"
            f1_str = f"{float(row['Mean F1 (%)']):.2f}"
            
            # Bold proposed row
            if "Proposed" in config:
                f.write(rf"\textbf{{{config}}} & \textbf{{{n_feat}}} & \textbf{{{spat}}} & \textbf{{{oa_str}}} & \textbf{{{aa_str}}} & \textbf{{{kappa_str}}} & \textbf{{{f1_str}}} \\" + "\n")
            else:
                f.write(f"{config} & {n_feat} & {spat} & {oa_str} & {aa_str} & {kappa_str} & {f1_str} \\\\\n")
                
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_sensitivity_tex(xlsx_path, out_dir):
    """Export Spatial Window Size Sensitivity Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_sensitivity_analysis.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Spatial Window Size Sensitivity Analysis\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Sensitivity Analysis Across Different Spatial Window Sizes on Indian Pines}" + "\n")
        f.write(r"\label{tab:sensitivity_analysis}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Window Size} & \textbf{Feature Dim ($W^2 \times 10$)} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} & \textbf{Train Time (s)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        for idx, row in df.iterrows():
            w_size = sanitize_latex(str(row['Window Size']))
            w_dim = int(row['W_dim'])
            feat_dim = w_dim * w_dim * 10
            oa = f"{float(row['Mean OA (%)']):.2f}"
            aa = f"{float(row['Mean AA (%)']):.2f}"
            kappa = f"{float(row['Mean Kappa']):.4f}"
            f1 = f"{float(row['Mean F1 (%)']):.2f}"
            tr_t = f"{float(row['Avg Train Time (s)']):.2f}"
            
            if "25" in str(row['Window Size']):
                f.write(rf"\textbf{{{w_size} (Selected)}} & \textbf{{{feat_dim}}} & \textbf{{{oa}}} & \textbf{{{aa}}} & \textbf{{{kappa}}} & \textbf{{{f1}}} & {tr_t} \\" + "\n")
            else:
                f.write(f"{w_size} & {feat_dim} & {oa} & {aa} & {kappa} & {f1} & {tr_t} \\\\\n")
                
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_optimizer_benchmark_tex(xlsx_path, out_dir):
    """Export Metaheuristic Optimizer Benchmark Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_optimizer_benchmark.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Metaheuristic Optimizer Benchmark\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Comparison of Metaheuristic Feature Selection Optimizers on Indian Pines}" + "\n")
        f.write(r"\label{tab:optimizer_benchmark}" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Optimizer Algorithm} & \textbf{Selected Count} & \textbf{Search Time (s)} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        for idx, row in df.iterrows():
            opt = sanitize_latex(str(row['Optimizer']))
            n_sel = sanitize_latex(str(row['Selected Features Count']))
            s_time = f"{float(row['Search Runtime (s)']):.2f}"
            oa = f"{float(row['Mean OA (%)']):.2f}"
            aa = f"{float(row['Mean AA (%)']):.2f}"
            kappa = f"{float(row['Mean Kappa']):.4f}"
            f1 = f"{float(row['Mean F1 (%)']):.2f}"
            
            if "PSO" in opt:
                f.write(rf"\textbf{{{opt} (Proposed)}} & \textbf{{{n_sel}}} & {s_time} & \textbf{{{oa}}} & \textbf{{{aa}}} & \textbf{{{kappa}}} & \textbf{{{f1}}} \\" + "\n")
            else:
                f.write(f"{opt} & {n_sel} & {s_time} & {oa} & {aa} & {kappa} & {f1} \\\\\n")
                
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_classifier_benchmark_tex(xlsx_path, out_dir):
    """Export Classifier Benchmark Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_classifier_benchmark.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Classifier Comparison Benchmark\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Performance Comparison of Diverse Machine Learning Classifiers with Proposed Selected Features}" + "\n")
        f.write(r"\label{tab:classifier_benchmark}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|l|c|c|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Classifier} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{Precision (\%)} & \textbf{F1-Score (\%)} & \textbf{Train (s)} & \textbf{Test (s)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        for idx, row in df.iterrows():
            clf = sanitize_latex(str(row['Classifier']))
            oa = sanitize_latex(str(row['Overall Accuracy (OA %)']))
            aa = sanitize_latex(str(row['Average Accuracy (AA %)']))
            kappa = sanitize_latex(str(row['Cohen Kappa']))
            prec = sanitize_latex(str(row['Macro Precision (%)']))
            f1 = sanitize_latex(str(row['Macro F1-Score (%)']))
            tr_t = sanitize_latex(str(row['Avg Train Time (s)']))
            te_t = sanitize_latex(str(row['Avg Test Time (s)']))
            
            if "ExtraTrees" in clf:
                f.write(rf"\textbf{{{clf} (Proposed)}} & \textbf{{{oa}}} & \textbf{{{aa}}} & \textbf{{{kappa}}} & \textbf{{{prec}}} & \textbf{{{f1}}} & {tr_t} & {te_t} \\" + "\n")
            else:
                f.write(f"{clf} & {oa} & {aa} & {kappa} & {prec} & {f1} & {tr_t} & {te_t} \\\\\n")
                
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_sample_efficiency_tex(xlsx_path, out_dir):
    """Export Sample Efficiency Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_sample_efficiency.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Training Sample Efficiency Analysis\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Sample Efficiency: Classification Performance Under Varying Training Data Proportions}" + "\n")
        f.write(r"\label{tab:sample_efficiency}" + "\n")
        f.write(r"\begin{tabular}{|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Training Data Ratio (\%)} & \textbf{OA (\%)} & \textbf{AA (\%)} & \textbf{Cohen $\kappa$} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        for idx, row in df.iterrows():
            ratio = int(row['Train Ratio (%)'])
            mean_oa = f"{float(row['Mean OA (%)']):.2f}"
            std_oa = f"{float(row['Std OA (%)']):.2f}"
            oa_str = f"{mean_oa} $\\pm$ {std_oa}"
            aa = f"{float(row['Mean AA (%)']):.2f}"
            kappa = f"{float(row['Mean Kappa']):.4f}"
            f1 = f"{float(row['Mean F1 (%)']):.2f}"
            
            f.write(f"{ratio}\\% & {oa_str} & {aa} & {kappa} & {f1} \\\\\n")
                
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_carbon_and_complexity_tex(xlsx_path, out_dir):
    """Export Green AI Carbon and Computational Complexity Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_carbon_and_complexity.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Green AI Computational Complexity & Carbon Footprint Analysis\n")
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
        
        for idx, row in df.iterrows():
            model = sanitize_latex(str(row['Model / Pipeline']))
            hw = sanitize_latex(str(row['Hardware Platform']))
            rt = sanitize_latex(str(row['Execution Latency']))
            energy = sanitize_latex(str(row['Energy Consumed (kWh)']))
            carbon_g = sanitize_latex(str(row['Carbon Emission (grams CO2)']))
            mem = sanitize_latex(str(row['Memory Footprint (MB)']))
            
            if "Proposed" in model:
                f.write(rf"\textbf{{{model}}} & {hw} & \textbf{{{rt}}} & \textbf{{{energy}}} & \textbf{{{carbon_g}}} & \textbf{{{mem}}} \\" + "\n")
            else:
                f.write(f"{model} & {hw} & {rt} & {energy} & {carbon_g} & {mem} \\\\\n")
                
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_per_class_metrics_tex(xlsx_path, out_dir):
    """Export Per-Class Performance Table."""
    df = pd.read_excel(xlsx_path)
    tex_file = os.path.join(out_dir, "tab_per_class_metrics.tex")
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% -------------------------------------------------------------\n")
        f.write("% Table: Per-Class Classification Performance on Indian Pines\n")
        f.write("% -------------------------------------------------------------\n")
        f.write(r"\begin{table}[htbp]" + "\n")
        f.write(r"\centering" + "\n")
        f.write(r"\caption{Per-Class Classification Metrics on Indian Pines Dataset (16 Land-Cover Classes)}" + "\n")
        f.write(r"\label{tab:per_class_metrics}" + "\n")
        f.write(r"\resizebox{\textwidth}{!}{%" + "\n")
        f.write(r"\begin{tabular}{|c|l|c|c|c|c|c|}" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\textbf{Class ID} & \textbf{Class Name} & \textbf{Samples} & \textbf{Accuracy (\%)} & \textbf{Precision (\%)} & \textbf{Recall (\%)} & \textbf{F1-Score (\%)} \\" + "\n")
        f.write(r"\hline" + "\n")
        
        tot_samples = 0
        for idx, row in df.iterrows():
            cid = int(row['Class ID'])
            cname = sanitize_latex(str(row['Class Name']))
            samples = int(row['Samples'])
            tot_samples += samples
            acc = f"{float(row['Accuracy (%)']):.2f}"
            prec = f"{float(row['Precision (%)']):.2f}"
            rec = f"{float(row['Recall (%)']):.2f}"
            f1 = f"{float(row['F1-Score (%)']):.2f}"
            
            f.write(f"{cid} & {cname} & {samples} & {acc} & {prec} & {rec} & {f1} \\\\\n")
                
        f.write(r"\hline" + "\n")
        # Summary row
        mean_acc = f"{df['Accuracy (%)'].mean():.2f}"
        mean_prec = f"{df['Precision (%)'].mean():.2f}"
        mean_rec = f"{df['Recall (%)'].mean():.2f}"
        mean_f1 = f"{df['F1-Score (%)'].mean():.2f}"
        f.write(rf"\multicolumn{{2}}{{|c|}}{{\textbf{{Overall Average}}}} & \textbf{{{tot_samples}}} & \textbf{{{mean_acc}}} & \textbf{{{mean_prec}}} & \textbf{{{mean_rec}}} & \textbf{{{mean_f1}}} \\" + "\n")
        f.write(r"\hline" + "\n")
        f.write(r"\end{tabular}" + "\n")
        f.write(r"}" + "\n")
        f.write(r"\end{table}" + "\n")
    print(f"  [LaTeX] Created: {tex_file}")


def export_figure_snippets_tex(fig_dir, out_dir):
    """Export ready-to-use LaTeX figure inclusion snippets."""
    tex_file = os.path.join(out_dir, "figures_snippets.tex")
    
    figures = [
        ("IP_sensitivity_curves.png", "fig:sensitivity_curve", "Impact of spatial patch window size on classification metrics (OA, AA, Cohen's Kappa, and F1-Score). Notice the peak at $25\\times 25$."),
        ("IP_optimizer_convergence.png", "fig:optimizer_convergence", "Convergence fitness trajectory comparing PSO with GA, GWO, ACO, and WOA over 20 iterations."),
        ("IP_sample_efficiency_curve.png", "fig:sample_efficiency", "Classification performance retention under restricted training sample proportions (5\\% to 80\\%)."),
        ("IP_per_class_metrics_barchart.png", "fig:per_class_barchart", "Per-class precision, recall, and F1-score across all 16 Indian Pines land-cover classes."),
        ("IP_confusion_matrix.png", "fig:confusion_matrix", "Normalized confusion matrix for the proposed pipeline on the Indian Pines test set."),
        ("IP_classification_map.png", "fig:classification_map", "Visual classification maps: (Left) Ground truth land-cover labels; (Right) Full predicted classification thematic map.")
    ]
    
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write("% =============================================================\n")
        f.write("% LaTeX Snippets for All Experimental Figures\n")
        f.write("% You can either copy-paste these into your chapter or \\input them!\n")
        f.write("% =============================================================\n\n")
        
        for fname, label, caption in figures:
            f.write(r"\begin{figure}[htbp]" + "\n")
            f.write(r"\centering" + "\n")
            f.write(rf"\includegraphics[width=0.88\textwidth]{{figures/{fname}}}" + "\n")
            f.write(rf"\caption{{{caption}}}" + "\n")
            f.write(rf"\label{{{label}}}" + "\n")
            f.write(r"\end{figure}" + "\n\n")
            
    print(f"  [LaTeX] Created: {tex_file}")


def run_latex_export(dataset_name="indian_pines", base_result_dir="result"):
    """
    Main export controller: reads result/<dataset_name>/*.xlsx,
    generates publication-ready .tex tables and figure snippets strictly inside
    result/<dataset_name>/tex/.
    Does NOT touch or create anything inside book-template.
    """
    res_dir = os.path.join(base_result_dir, dataset_name)
    tex_out_res = os.path.join(res_dir, "tex")
    os.makedirs(tex_out_res, exist_ok=True)
    
    print(f"=== Exporting LaTeX Tables & Snippets strictly to [{tex_out_res}] ===")
    
    # Mapping of generators
    export_map = {
        "IP_summary_and_fold_metrics.xlsx": export_summary_and_folds_tex,
        "IP_ablation_study.xlsx": export_ablation_tex,
        "IP_sensitivity_analysis.xlsx": export_sensitivity_tex,
        "IP_optimizer_benchmark.xlsx": export_optimizer_benchmark_tex,
        "IP_classifier_benchmark.xlsx": export_classifier_benchmark_tex,
        "IP_sample_efficiency.xlsx": export_sample_efficiency_tex,
        "IP_carbon_and_complexity.xlsx": export_carbon_and_complexity_tex,
        "IP_per_class_metrics.xlsx": export_per_class_metrics_tex,
    }
    
    for xlsx_file, func in export_map.items():
        path = os.path.join(res_dir, xlsx_file)
        if os.path.exists(path):
            func(path, tex_out_res)
        else:
            print(f"  [Warning] Missing {xlsx_file}, skipping.")
            
    # Figure snippets
    export_figure_snippets_tex(res_dir, tex_out_res)
            
    print(f"=== Successfully Generated All LaTeX Tables in: {tex_out_res} ===")


if __name__ == "__main__":
    run_latex_export()
