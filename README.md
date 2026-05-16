# Data Mining Coursework 2025

This repository contains the Python analysis files and generated outputs for a two-part data mining coursework:

- Part 1: Market basket analysis on the Online Retail dataset using FP-Growth association rule mining.
- Part 2: Wine clustering analysis using k-means and hierarchical clustering.

## Repository Structure

```text
.
├── Online Retail.xlsx
├── Wine data.xlsx
├── part1_market_basket_analysis.py
├── part1_outputs/
│   ├── final_rules.csv
│   ├── frequent_itemsets.csv
│   ├── selected_rules.csv
│   ├── threshold_summary.csv
│   └── top_items.csv
├── part2_clustering_analysis.py
└── part2_outputs/
    ├── combined_kmeans_assignments.csv
    ├── combined_kmeans_cluster_centers.csv
    ├── combined_kmeans_cluster_results.csv
    ├── combined_kmeans_confusion_matrix.csv
    ├── combined_kmeans_confusion_matrix.png
    ├── white_kmeans_model_selection.csv
    ├── white_kmeans_candidate_comparison.csv
    ├── white_kmeans_assignments_k2.csv
    ├── white_kmeans_assignments_k6.csv
    ├── white_kmeans_cluster_means_k2.csv
    ├── white_kmeans_cluster_means_k6.csv
    ├── white_kmeans_quality_crosstab_k2.csv
    ├── white_kmeans_quality_crosstab_k2.png
    ├── white_kmeans_quality_crosstab_k6.csv
    ├── white_kmeans_standardized_cluster_profile_k2.png
    ├── white_kmeans_validation.png
    ├── white_hierarchical_cophenetic_summary.csv
    ├── white_hierarchical_cophenetic_correlation_matrix.csv
    ├── white_hierarchical_cophenetic_correlation_matrix.png
    ├── white_hierarchical_dendrograms.png
    ├── white_hierarchical_linkage_average.csv
    ├── white_hierarchical_linkage_complete.csv
    ├── white_hierarchical_linkage_single.csv
    ├── wine_feature_range_summary.csv
    └── wine_quality_distribution.csv
```

Python bytecode files under `__pycache__/` are generated cache files and are not part of the analysis workflow.

## Environment Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy openpyxl mlxtend scikit-learn scipy matplotlib
```

`openpyxl` is required because both input datasets are Excel workbooks.

## Running the Analysis

Run Part 1:

```bash
python part1_market_basket_analysis.py
```

This reads `Online Retail.xlsx`, cleans the transaction data, mines frequent itemsets and association rules, and writes CSV outputs to `part1_outputs/`.

Run Part 2:

```bash
python part2_clustering_analysis.py
```

This reads `Wine data.xlsx`, scales the physicochemical wine attributes, runs combined red/white k-means, white-wine k-means model selection, and hierarchical clustering, then writes CSV and PNG outputs to `part2_outputs/`.

## Part 1 Summary

The market basket analysis:

- Removes cancelled invoices, invalid quantities or prices, missing product descriptions, and non-product service lines.
- Converts invoices into binary baskets of product descriptions.
- Uses FP-Growth with a final minimum support of 1.00%, minimum confidence of 30.00%, minimum lift of 1.20, and maximum itemset length of 3.
- Produces 1,856 frequent itemsets and 1,375 interesting rules at the final threshold.

Important outputs:

- `part1_outputs/threshold_summary.csv`: comparison of support thresholds.
- `part1_outputs/frequent_itemsets.csv`: frequent product itemsets.
- `part1_outputs/final_rules.csv`: full filtered association rule output.
- `part1_outputs/selected_rules.csv`: client-facing rules selected for interpretation.
- `part1_outputs/top_items.csv`: most common products by invoice incidence.

Example high-lift relationships include coordinated tea plates, playhouse products, party cups and plates, teacups, kneeling pads, clocks, bags, and cake cases.

## Part 2 Summary

The clustering analysis:

- Uses 11 physicochemical attributes from the wine workbook.
- Standardizes all clustering features before distance-based modelling.
- Keeps wine quality out of the clustering features and uses it only for interpretation.
- Evaluates k-means on red/white separation, white-wine cluster selection, and hierarchical clustering method quality.

Key results:

- Combined red/white k-means achieved 98.60% accuracy using `k=2`.
- White-wine k-means selected `k=2` as the best overall internal validation result.
- Average linkage had the best hierarchical cophenetic correlation at 0.737.

Important outputs:

- `part2_outputs/combined_kmeans_confusion_matrix.csv` and `.png`: red/white clustering performance.
- `part2_outputs/white_kmeans_model_selection.csv`: internal metrics for candidate `k` values from 2 to 10.
- `part2_outputs/white_kmeans_candidate_comparison.csv`: candidate cluster validation with quality consistency checks.
- `part2_outputs/white_kmeans_validation.png`: validation plots for white-wine k-means.
- `part2_outputs/white_hierarchical_cophenetic_summary.csv`: hierarchical linkage comparison.
- `part2_outputs/white_hierarchical_dendrograms.png`: truncated dendrograms for single, complete, and average linkage.

## Notes

- The scripts use fixed random seeds where clustering randomness is involved, so k-means outputs are reproducible for the same package versions.
- Running Part 2 may take longer than Part 1 because hierarchical clustering computes pairwise distances across all white-wine records.
- Output files are overwritten when the scripts are rerun.
