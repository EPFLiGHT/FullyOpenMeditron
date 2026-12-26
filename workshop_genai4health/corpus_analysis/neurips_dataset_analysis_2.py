#!/usr/bin/env python3
"""
neurips_dataset_analysis_2.py
────────────────────────────────────────────────────────────────────────────────
Performs empirical analysis and generates publication-ready figures comparing
all extracted metadata distributions across multiple medical QA datasets.

Features:
- Command-line interface via argparse
- Dynamic JSON flattening (automatically processes nested dicts and lists)
- Academic plot styling (NeurIPS compliant formatting)
- Statistical significance testing (Chi-Square Test of Independence)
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
    p.add_argument("--names", nargs="+", required=True, help="Display names for the datasets (must match inputs)")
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
def flatten_dict(d: dict, parent_key: str = '', sep: str = '_') -> dict:
    """Recursively flattens a nested dictionary."""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def load_analysis_data(file_paths: list[str], dataset_names: list[str]) -> pd.DataFrame:
    """Loads metadata from JSONL files, dynamically flattens it, and returns a DataFrame."""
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
                    
                # Dynamically flatten nested JSON elements
                flat_record = flatten_dict(metadata)
                flat_record["Dataset"] = name
                
                all_records.append(flat_record)
                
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
    
    # We only run Chi-Square if we have a valid matrix (more than 1 dataset and category)
    if contingency_table.shape[0] > 1 and contingency_table.shape[1] > 1:
        chi2, p, dof, expected = chi2_contingency(contingency_table)
        print(f"  ↳ Chi-Square p-value: {p:.4e}")
    else:
        print("  ↳ Chi-Square test skipped (insufficient variation or 1 dataset).")
    
    # Return normalized proportions for plotting
    return contingency_table.div(contingency_table.sum(axis=1), axis=0) * 100

# ──────────────────────────────────────────────────────────────────────────────
# 5. Visualization
# ──────────────────────────────────────────────────────────────────────────────
def plot_comparative_distributions(proportions: pd.DataFrame, feature_name: str, output_path: Path):
    """Generates a grouped bar chart for academic publication."""
    # Dynamically scale width based on the number of categories (prevent squished text)
    num_categories = proportions.shape[1]
    fig_width = max(6, num_categories * 0.6)
    
    fig, ax = plt.subplots(figsize=(fig_width, 4))
    
    # Transpose for grouped bar plotting (Features on X, Datasets as hues)
    proportions.T.plot(kind='bar', ax=ax, colormap='viridis', edgecolor='black', alpha=0.85)
    
    title_text = feature_name.replace('_', ' ').title()
    ax.set_title(f'Distribution of {title_text} Across Datasets')
    ax.set_ylabel('Percentage of Questions (%)')
    ax.set_xlabel(title_text)
    
    # Formatting
    plt.xticks(rotation=45, ha='right')
    ax.legend(title='Dataset', frameon=True)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Save as PDF for LaTeX integration
    plt.savefig(output_path)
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
        
    print(f"Loaded {len(df)} total valid questions.\n")
    
    # Identify all extracted metadata features (ignore 'Dataset')
    features = [col for col in df.columns if col != 'Dataset']
    
    for feature in features:
        print(f"Processing: {feature}")
        
        # If the column contains lists (like "specialties"), explode it so each item gets a row
        if df[feature].apply(lambda x: isinstance(x, list)).any():
            plot_df = df[['Dataset', feature]].explode(feature).dropna().reset_index(drop=True)
        else:
            plot_df = df[['Dataset', feature]].copy().dropna().reset_index(drop=True)
            
        # 2. Clean and format the data strings
        plot_df[feature] = plot_df[feature].astype(str).str.replace('_', ' ').str.title()
        
        # 3. Check for variance (skip if the whole dataset is just one category)
        unique_vals = plot_df[feature].nunique()
        if unique_vals < 2:
            print(f"  ↳ Skipping (Only {unique_vals} unique category found across data).\n")
            continue
            
        # 4. Analyze & Plot
        props = compute_distribution_shift(plot_df, feature)
        safe_filename = feature.replace(' ', '_').lower()
        plot_path = out_dir / f"fig_{safe_filename}_shift.pdf"
        
        plot_comparative_distributions(props, feature, plot_path)
        print(f"  ↳ Saved plot to: {plot_path.name}\n")
        
    print("🎉 All plots generated successfully!")

if __name__ == "__main__":
    main()
