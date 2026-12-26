#!/usr/bin/env python3
"""
neurips_dataset_analysis.py
────────────────────────────────────────────────────────────────────────────────
Performs empirical analysis and generates publication-ready figures comparing
the metadata distributions (e.g., difficulty, severity, question type) across
multiple medical QA datasets.

Features:
- Command-line interface via argparse
- Academic plot styling (NeurIPS compliant formatting)
- Statistical significance testing (Chi-Square Test of Independence)
- Reproducible metric aggregation
"""

import argparse
import json
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# 1. Argument Parsing
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Analyze metadata distributions across datasets and generate NeurIPS-style plots.")
    p.add_argument("--inputs", nargs="+", required=True, help="One or more input JSONL file paths")
    p.add_argument("--names", nargs="+", required=True, help="Display names for the datasets (must match the number of inputs)")
    p.add_argument("--out-dir", type=str, default=".", help="Directory to save the generated PDF figures")
    return p.parse_args()

# ──────────────────────────────────────────────────────────────────────────────
# 2. Publication-Ready Plot Configuration
# ──────────────────────────────────────────────────────────────────────────────
def set_academic_style():
    """Configures matplotlib for NeurIPS-compliant PDF generation."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.format": "pdf"
    })

# ──────────────────────────────────────────────────────────────────────────────
# 3. Data Loading & Processing
# ──────────────────────────────────────────────────────────────────────────────
def load_analysis_data(file_paths: list[str], dataset_names: list[str]) -> pd.DataFrame:
    """Loads metadata from JSONL files into a single Pandas DataFrame."""
    all_records = []
    
    for path, name in zip(file_paths, dataset_names):
        filepath = Path(path)
        if not filepath.exists():
            print(f"Warning: File not found {path}. Skipping.")
            continue
            
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                
                # Extract the metadata dictionary
                metadata = row.get("analysis_metadata", {})
                
                # Filter out rows where the model failed to extract
                if metadata.get("context") == "Error":
                    continue
                    
                # Flatten the record (Note: difficulty is nested in question_characteristics)
                characteristics = metadata.get("question_characteristics", {})
                
                record = {
                    "Dataset": name,
                    "Difficulty": str(characteristics.get("difficulty", "Unknown")).capitalize(),
                    "Severity": str(metadata.get("severity", "Unknown")).capitalize(),
                    "Question Type": str(metadata.get("question_type", "Unknown")).capitalize(),
                }
                all_records.append(record)
                
    return pd.DataFrame(all_records)

# ──────────────────────────────────────────────────────────────────────────────
# 4. Statistical Analysis
# ──────────────────────────────────────────────────────────────────────────────
def compute_distribution_shift(df: pd.DataFrame, feature: str):
    """
    Performs a Chi-Square test to determine if the distribution of a feature 
    is significantly different across datasets.
    """
    contingency_table = pd.crosstab(df['Dataset'], df[feature])
    chi2, p, dof, expected = chi2_contingency(contingency_table)
    
    print(f"\n--- Statistical Test: Shift in {feature} ---")
    print(f"Chi-Square Statistic: {chi2:.4f}")
    print(f"P-value: {p:.4e}")
    if p < 0.05:
        print("Result: Significant distribution shift across datasets (p < 0.05).")
    else:
        print("Result: No significant difference across datasets.")
    
    # Return normalized proportions for plotting
    return contingency_table.div(contingency_table.sum(axis=1), axis=0) * 100

# ──────────────────────────────────────────────────────────────────────────────
# 5. Visualization
# ──────────────────────────────────────────────────────────────────────────────
def plot_comparative_distributions(proportions: pd.DataFrame, feature: str, output_path: Path):
    """Generates a grouped bar chart for academic publication."""
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # Transpose for grouped bar plotting (Features on X, Datasets as hues)
    proportions.T.plot(kind='bar', ax=ax, colormap='viridis', edgecolor='black', alpha=0.85)
    
    ax.set_title(f'Distribution of {feature} Across Datasets')
    ax.set_ylabel('Percentage of Questions (%)')
    ax.set_xlabel(feature)
    
    # Formatting
    plt.xticks(rotation=45, ha='right')
    ax.legend(title='Dataset', frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Save as PDF for LaTeX integration
    plt.savefig(output_path)
    print(f"Saved figure to: {output_path}")
    plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# Main Execution
# ──────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    
    if len(args.inputs) != len(args.names):
        sys.exit("Error: The number of --inputs must match the number of --names provided.")
        
    set_academic_style()
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading datasets: {', '.join(args.names)}...")
    df = load_analysis_data(args.inputs, args.names)
    
    if df.empty:
        sys.exit("Error: No valid records loaded. Check input files and JSON schema.")
        
    print(f"Loaded {len(df)} total valid questions.")
    
    # 2. Analyze and Plot 'Difficulty'
    diff_props = compute_distribution_shift(df, "Difficulty")
    plot_comparative_distributions(diff_props, "Difficulty", out_dir / "fig_difficulty_shift.pdf")
    
    # 3. Analyze and Plot 'Severity'
    sev_props = compute_distribution_shift(df, "Severity")
    plot_comparative_distributions(sev_props, "Severity", out_dir / "fig_severity_shift.pdf")
    
    # 4. Analyze and Plot 'Question Type'
    qt_props = compute_distribution_shift(df, "Question Type")
    plot_comparative_distributions(qt_props, "Question Type", out_dir / "fig_question_type_shift.pdf")

if __name__ == "__main__":
    main()
