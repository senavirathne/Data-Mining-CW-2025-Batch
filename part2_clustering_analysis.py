from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage
from scipy.spatial.distance import pdist
from scipy.stats import chi2_contingency, f_oneway
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


DATA_FILE = Path("Wine data.xlsx")
OUTPUT_DIR = Path("part2_outputs")
WHITE_SHEET = "White Wine"
RED_SHEET = "Red Wine"
RANDOM_STATE = 42
KMEANS_N_INIT = 50
K_RANGE = range(2, 11)
HIERARCHICAL_METHODS = ["single", "complete", "average"]

FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]
QUALITY_COLUMN = "quality"


@dataclass
class ClusteringAnalysisResult:
    white: pd.DataFrame
    red: pd.DataFrame
    range_summary: pd.DataFrame
    qdist: pd.DataFrame
    combined_results: dict[str, object]
    white_results: dict[str, object]
    hierarchical_results: dict[str, object]


def read_wine_data(data_file: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.DataFrame]:
    white = pd.read_excel(data_file, sheet_name=WHITE_SHEET)
    red = pd.read_excel(data_file, sheet_name=RED_SHEET)
    expected_columns = FEATURE_COLUMNS + [QUALITY_COLUMN]

    for sheet_name, frame in [(WHITE_SHEET, white), (RED_SHEET, red)]:
        missing = [column for column in expected_columns if column not in frame.columns]
        if missing:
            raise ValueError(f"{sheet_name} is missing columns: {missing}")

    return white[expected_columns].copy(), red[expected_columns].copy()


def feature_range_summary(white: pd.DataFrame, red: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat(
        [white.assign(wine_type="white"), red.assign(wine_type="red")],
        ignore_index=True,
    )
    summary = combined[FEATURE_COLUMNS].agg(["min", "max", "mean", "std"]).T.reset_index()
    summary = summary.rename(columns={"index": "feature"})
    summary["range"] = summary["max"] - summary["min"]
    return summary[["feature", "min", "max", "range", "mean", "std"]]


def quality_distribution(white: pd.DataFrame, red: pd.DataFrame) -> pd.DataFrame:
    white_counts = white[QUALITY_COLUMN].value_counts().sort_index()
    red_counts = red[QUALITY_COLUMN].value_counts().sort_index()
    qualities = sorted(set(white_counts.index).union(set(red_counts.index)))
    return pd.DataFrame(
        {
            "quality": qualities,
            "white": [int(white_counts.get(value, 0)) for value in qualities],
            "red": [int(red_counts.get(value, 0)) for value in qualities],
        }
    )


def scale_features(frame: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame[FEATURE_COLUMNS])
    return scaled, scaler


def majority_label_mapping(frame: pd.DataFrame, cluster_col: str, label_col: str) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for cluster in sorted(frame[cluster_col].unique()):
        counts = frame.loc[frame[cluster_col] == cluster, label_col].value_counts()
        mapping[int(cluster)] = str(counts.idxmax())
    return mapping


def plot_heatmap(
    values: pd.DataFrame,
    path: Path,
    title: str,
    cmap: str = "Blues",
    value_format: str = ".0f",
    x_label: str = "",
    y_label: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(max(5, values.shape[1] * 0.9), max(4, values.shape[0] * 0.55)))
    image = ax.imshow(values.to_numpy(dtype=float), cmap=cmap, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_xticks(np.arange(values.shape[1]), labels=[str(column) for column in values.columns])
    ax.set_yticks(np.arange(values.shape[0]), labels=[str(index) for index in values.index])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    for row_idx in range(values.shape[0]):
        for col_idx in range(values.shape[1]):
            value = float(values.iloc[row_idx, col_idx])
            ax.text(
                col_idx,
                row_idx,
                format(value, value_format),
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_combined_kmeans(
    white: pd.DataFrame,
    red: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, object]:
    combined = pd.concat(
        [white.assign(wine_type="white"), red.assign(wine_type="red")],
        ignore_index=True,
    )
    scaled, scaler = scale_features(combined)

    start = time.perf_counter()
    model = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
    clusters = model.fit_predict(scaled)
    elapsed = time.perf_counter() - start

    combined["cluster"] = clusters
    mapping = majority_label_mapping(combined, "cluster", "wine_type")
    combined["predicted_type"] = combined["cluster"].map(mapping)

    confusion = pd.crosstab(
        combined["wine_type"],
        combined["predicted_type"],
        rownames=["actual"],
        colnames=["predicted"],
    ).reindex(index=["red", "white"], columns=["red", "white"], fill_value=0)

    accuracy = np.trace(confusion.to_numpy()) / confusion.to_numpy().sum()
    sensitivity_red = confusion.loc["red", "red"] / confusion.loc["red"].sum()
    sensitivity_white = confusion.loc["white", "white"] / confusion.loc["white"].sum()

    centers = pd.DataFrame(
        scaler.inverse_transform(model.cluster_centers_),
        columns=FEATURE_COLUMNS,
    )
    centers.insert(0, "cluster", centers.index)
    centers.insert(1, "assigned_type", centers["cluster"].map(mapping))
    centers["count"] = centers["cluster"].map(combined["cluster"].value_counts())

    cluster_results = pd.crosstab(combined["cluster"], combined["wine_type"]).reset_index()
    cluster_results["assigned_type"] = cluster_results["cluster"].map(mapping)
    cluster_results["total"] = cluster_results[["red", "white"]].sum(axis=1)

    assignments = combined[["wine_type", "predicted_type", "cluster", QUALITY_COLUMN, *FEATURE_COLUMNS]]
    assignments.to_csv(output_dir / "combined_kmeans_assignments.csv", index=False)
    confusion.to_csv(output_dir / "combined_kmeans_confusion_matrix.csv")
    centers.to_csv(output_dir / "combined_kmeans_cluster_centers.csv", index=False)
    cluster_results.to_csv(output_dir / "combined_kmeans_cluster_results.csv", index=False)

    plot_heatmap(
        confusion,
        output_dir / "combined_kmeans_confusion_matrix.png",
        "Combined red/white k-means confusion matrix",
        cmap="YlGnBu",
        x_label="Predicted wine type",
        y_label="Actual wine type",
    )

    return {
        "combined": combined,
        "model": model,
        "confusion": confusion,
        "centers": centers,
        "cluster_results": cluster_results,
        "accuracy": float(accuracy),
        "sensitivity_red": float(sensitivity_red),
        "sensitivity_white": float(sensitivity_white),
        "elapsed_seconds": elapsed,
        "mapping": mapping,
    }


def cramers_v(table: pd.DataFrame) -> tuple[float, float]:
    if table.shape[0] < 2 or table.shape[1] < 2:
        return math.nan, math.nan
    chi2, p_value, _, _ = chi2_contingency(table)
    n = table.to_numpy().sum()
    denominator = n * (min(table.shape) - 1)
    if denominator == 0:
        return math.nan, p_value
    return math.sqrt(chi2 / denominator), p_value


def quality_consistency_metrics(labels: np.ndarray, quality: pd.Series) -> dict[str, float]:
    table = pd.crosstab(labels, quality)
    v_value, chi_p_value = cramers_v(table)
    quality_groups = [quality[np.asarray(labels) == cluster].to_numpy() for cluster in sorted(set(labels))]
    if len(quality_groups) > 1 and all(len(group) > 1 for group in quality_groups):
        anova_p = float(f_oneway(*quality_groups).pvalue)
    else:
        anova_p = math.nan

    return {
        "adjusted_rand_index": float(adjusted_rand_score(quality, labels)),
        "normalized_mutual_information": float(normalized_mutual_info_score(quality, labels)),
        "cramers_v": float(v_value),
        "chi_square_p_value": float(chi_p_value),
        "quality_anova_p_value": anova_p,
    }


def fit_white_kmeans_models(
    white: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, object]:
    scaled, scaler = scale_features(white)

    records: list[dict[str, float]] = []
    fitted: dict[int, dict[str, object]] = {}
    for k in K_RANGE:
        start = time.perf_counter()
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
        labels = model.fit_predict(scaled)
        elapsed = time.perf_counter() - start

        records.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(silhouette_score(scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
                "elapsed_seconds": elapsed,
            }
        )
        fitted[k] = {"model": model, "labels": labels}

    metrics = pd.DataFrame(records)
    metrics["silhouette_rank"] = metrics["silhouette"].rank(ascending=False, method="min")
    metrics["calinski_harabasz_rank"] = metrics["calinski_harabasz"].rank(
        ascending=False, method="min"
    )
    metrics["davies_bouldin_rank"] = metrics["davies_bouldin"].rank(ascending=True, method="min")
    metrics["mean_validation_rank"] = metrics[
        ["silhouette_rank", "calinski_harabasz_rank", "davies_bouldin_rank"]
    ].mean(axis=1)

    winner_k = int(metrics.sort_values(["mean_validation_rank", "k"]).iloc[0]["k"])
    best_silhouette_k = int(
        metrics.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]["k"]
    )
    best_db_k = int(
        metrics.sort_values(["davies_bouldin", "k"], ascending=[True, True]).iloc[0]["k"]
    )

    candidate_ks = [winner_k]
    for candidate in [best_silhouette_k, best_db_k]:
        if candidate not in candidate_ks:
            candidate_ks.append(candidate)
    if len(candidate_ks) < 2:
        for candidate in metrics.sort_values("silhouette", ascending=False)["k"].astype(int):
            if candidate not in candidate_ks:
                candidate_ks.append(candidate)
            if len(candidate_ks) == 2:
                break
    candidate_ks = candidate_ks[:2]

    metrics.to_csv(output_dir / "white_kmeans_model_selection.csv", index=False)
    plot_white_kmeans_validation(metrics, candidate_ks, output_dir / "white_kmeans_validation.png")

    candidate_records: list[dict[str, float]] = []
    candidate_tables: dict[int, pd.DataFrame] = {}
    candidate_means: dict[int, pd.DataFrame] = {}

    for k in candidate_ks:
        labels = fitted[k]["labels"]
        quality_table = pd.crosstab(labels, white[QUALITY_COLUMN])
        quality_table.index.name = "cluster"
        quality_table.to_csv(output_dir / f"white_kmeans_quality_crosstab_k{k}.csv")
        candidate_tables[k] = quality_table

        consistency = quality_consistency_metrics(labels, white[QUALITY_COLUMN])
        row = metrics.loc[metrics["k"] == k].iloc[0].to_dict()
        row.update(consistency)
        candidate_records.append(row)

        means = (
            white.assign(cluster=labels)
            .groupby("cluster")[FEATURE_COLUMNS + [QUALITY_COLUMN]]
            .mean()
            .reset_index()
        )
        means.insert(1, "count", white.assign(cluster=labels).groupby("cluster").size().to_numpy())
        means.to_csv(output_dir / f"white_kmeans_cluster_means_k{k}.csv", index=False)
        candidate_means[k] = means

        pd.DataFrame(
            {
                "cluster": labels,
                QUALITY_COLUMN: white[QUALITY_COLUMN],
                **{column: white[column] for column in FEATURE_COLUMNS},
            }
        ).to_csv(output_dir / f"white_kmeans_assignments_k{k}.csv", index=False)

    candidate_comparison = pd.DataFrame(candidate_records)
    candidate_comparison.to_csv(output_dir / "white_kmeans_candidate_comparison.csv", index=False)

    winner_labels = fitted[winner_k]["labels"]
    plot_heatmap(
        candidate_tables[winner_k],
        output_dir / f"white_kmeans_quality_crosstab_k{winner_k}.png",
        f"White wine quality distribution by k={winner_k} cluster",
        cmap="BuGn",
        x_label="Quality score",
        y_label="Cluster",
    )
    plot_white_cluster_profile(
        white,
        winner_labels,
        scaler,
        output_dir / f"white_kmeans_standardized_cluster_profile_k{winner_k}.png",
    )

    return {
        "scaled": scaled,
        "scaler": scaler,
        "metrics": metrics,
        "fitted": fitted,
        "candidate_ks": candidate_ks,
        "candidate_comparison": candidate_comparison,
        "candidate_tables": candidate_tables,
        "candidate_means": candidate_means,
        "winner_k": winner_k,
    }


def plot_white_kmeans_validation(metrics: pd.DataFrame, candidate_ks: list[int], path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    plots = [
        ("inertia", "Inertia", axes[0, 0]),
        ("silhouette", "Silhouette score", axes[0, 1]),
        ("calinski_harabasz", "Calinski-Harabasz score", axes[1, 0]),
        ("davies_bouldin", "Davies-Bouldin score", axes[1, 1]),
    ]
    for metric, title, ax in plots:
        ax.plot(metrics["k"], metrics[metric], marker="o", linewidth=1.8)
        for candidate in candidate_ks:
            value = metrics.loc[metrics["k"] == candidate, metric].iloc[0]
            ax.scatter(
                [candidate],
                [value],
                s=90,
                color="#f28e2b",
                edgecolors="black",
                linewidths=0.7,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xlabel("Number of clusters (k)")
        ax.grid(alpha=0.25)
    fig.suptitle("White wine k-means validation")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_white_cluster_profile(
    white: pd.DataFrame,
    labels: np.ndarray,
    scaler: StandardScaler,
    path: Path,
) -> None:
    original_means = white.assign(cluster=labels).groupby("cluster")[FEATURE_COLUMNS].mean()
    standardized_means = pd.DataFrame(
        scaler.transform(original_means),
        index=original_means.index,
        columns=FEATURE_COLUMNS,
    )
    plot_heatmap(
        standardized_means,
        path,
        "White wine winning k-means cluster profile (z-score means)",
        cmap="coolwarm",
        value_format=".2f",
        x_label="Chemical attribute",
        y_label="Cluster",
    )


def run_hierarchical_clustering(
    white: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, object]:
    scaled, _ = scale_features(white)
    distances = pdist(scaled, metric="euclidean")

    linkages: dict[str, np.ndarray] = {}
    cophenetic_vectors: dict[str, np.ndarray] = {}
    summary_rows: list[dict[str, float]] = []

    for method in HIERARCHICAL_METHODS:
        start = time.perf_counter()
        linkage_matrix = linkage(distances, method=method)
        linkage_elapsed = time.perf_counter() - start

        start = time.perf_counter()
        cophenetic_corr, cophenetic_distances = cophenet(linkage_matrix, distances)
        cophenetic_elapsed = time.perf_counter() - start

        linkages[method] = linkage_matrix
        cophenetic_vectors[method] = cophenetic_distances
        summary_rows.append(
            {
                "method": method,
                "cophenetic_correlation": float(cophenetic_corr),
                "linkage_elapsed_seconds": linkage_elapsed,
                "cophenetic_elapsed_seconds": cophenetic_elapsed,
            }
        )

        pd.DataFrame(
            linkage_matrix,
            columns=["cluster_a", "cluster_b", "distance", "sample_count"],
        ).to_csv(output_dir / f"white_hierarchical_linkage_{method}.csv", index=False)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "white_hierarchical_cophenetic_summary.csv", index=False)

    cophenetic_correlation_matrix = pd.DataFrame(
        index=HIERARCHICAL_METHODS,
        columns=HIERARCHICAL_METHODS,
        dtype=float,
    )
    for method_a in HIERARCHICAL_METHODS:
        for method_b in HIERARCHICAL_METHODS:
            cophenetic_correlation_matrix.loc[method_a, method_b] = np.corrcoef(
                cophenetic_vectors[method_a],
                cophenetic_vectors[method_b],
            )[0, 1]
    cophenetic_correlation_matrix.to_csv(
        output_dir / "white_hierarchical_cophenetic_correlation_matrix.csv"
    )

    plot_hierarchical_dendrograms(linkages, output_dir / "white_hierarchical_dendrograms.png")
    plot_heatmap(
        cophenetic_correlation_matrix,
        output_dir / "white_hierarchical_cophenetic_correlation_matrix.png",
        "Correlation between hierarchical cophenetic distance vectors",
        cmap="YlOrRd",
        value_format=".3f",
        x_label="Method",
        y_label="Method",
    )

    return {
        "summary": summary,
        "cophenetic_correlation_matrix": cophenetic_correlation_matrix,
        "linkages": linkages,
    }


def plot_hierarchical_dendrograms(linkages: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))
    for ax, method in zip(axes, HIERARCHICAL_METHODS):
        dendrogram(
            linkages[method],
            truncate_mode="lastp",
            p=30,
            show_leaf_counts=True,
            leaf_rotation=90,
            ax=ax,
        )
        ax.set_title(f"{method.title()} linkage")
        ax.set_xlabel("Merged clusters (truncated)")
        ax.set_ylabel("Distance")
    fig.suptitle("White wine agglomerative clustering dendrograms")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def analyze_data_file(
    data_file: Path = DATA_FILE,
    output_dir: Path = OUTPUT_DIR,
) -> ClusteringAnalysisResult:
    output_dir.mkdir(exist_ok=True)

    white, red = read_wine_data(data_file)
    range_summary = feature_range_summary(white, red)
    qdist = quality_distribution(white, red)

    range_summary.to_csv(output_dir / "wine_feature_range_summary.csv", index=False)
    qdist.to_csv(output_dir / "wine_quality_distribution.csv", index=False)

    combined_results = run_combined_kmeans(white, red, output_dir)
    white_results = fit_white_kmeans_models(white, output_dir)
    hierarchical_results = run_hierarchical_clustering(white, output_dir)

    return ClusteringAnalysisResult(
        white=white,
        red=red,
        range_summary=range_summary,
        qdist=qdist,
        combined_results=combined_results,
        white_results=white_results,
        hierarchical_results=hierarchical_results,
    )
def pct(value: float) -> str:
    return f"{value * 100:.2f}%"

def main() -> None:
    result = analyze_data_file(DATA_FILE, OUTPUT_DIR)
    print("Part 2 Clustering Analysis complete.")
    print(f"Combined k-means accuracy: {pct(result.combined_results['accuracy'])}")
    print(f"White wine winning k: {result.white_results['winner_k']}")
    print(
        "Best hierarchical method by cophenetic correlation: "
        f"{result.hierarchical_results['summary'].sort_values('cophenetic_correlation', ascending=False).iloc[0]['method']}"
    )
    print(f"Outputs written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
