"""
clustering_analysis.py

Unsupervised learning (K-Means clustering) applied to the SCMS Delivery
History Dataset (Supply Chain Shipment Pricing Data) -- a real, publicly
available logistics dataset covering shipment, cost, and delivery records
for a health-commodity supply chain.

Dataset source (public):
https://github.com/jrcinco/supply-chain-shipment-price-data

This script:
  1. Loads the raw CSV and applies light cleaning (numeric parsing)
  2. Selects and preprocesses features for clustering (log-transform + scale)
  3. Chooses k via the elbow method and silhouette score
  4. Fits a final K-Means model and profiles each resulting cluster
  5. Visualizes clusters via PCA, boxplots, and cluster-size charts
  6. Runs Agglomerative (hierarchical) clustering on a sample as a
     comparison / sanity check, with a dendrogram
  7. Exports the clustered dataset and a JSON summary of the results

Run with:
    python clustering_analysis.py
"""

import json
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

RAW_DATA_PATH = "SCMS_Delivery_History_Dataset.csv"
OUTPUT_DIR = "output"
PALETTE = ["#2E75B6", "#E07B39", "#4CAF7D", "#B85C9E", "#C9A227"]
FEATURES = ["Unit Price", "Line Item Quantity", "Line Item Value", "weight_kg", "freight_cost_usd"]
FINAL_K = 4
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
np.random.seed(RANDOM_STATE)


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["weight_kg"] = pd.to_numeric(df["Weight (Kilograms)"], errors="coerce")
    df["freight_cost_usd"] = pd.to_numeric(df["Freight Cost (USD)"], errors="coerce")
    return df


def prepare_clustering_features(df: pd.DataFrame) -> tuple:
    """Keep only rows where every clustering feature is genuinely present
    and positive, then log-transform (right-skewed fields) and standardize.
    Weight and Freight Cost are missing for ~38-40% of rows for a documented
    operational reason (see the companion data-cleaning script) -- those
    rows are excluded here rather than imputed, so clustering is not built
    on fabricated numbers."""
    cols_needed = FEATURES + ["Shipment Mode", "Country", "Product Group", "ID"]
    cluster_df = df[cols_needed].copy()
    cluster_df = cluster_df[(cluster_df[FEATURES] > 0).all(axis=1)].dropna()

    log_cols = []
    for col in FEATURES:
        log_col = col + "_log"
        cluster_df[log_col] = np.log1p(cluster_df[col])
        log_cols.append(log_col)

    X = cluster_df[log_cols].values
    X_scaled = StandardScaler().fit_transform(X)

    print(f"Rows used for clustering: {len(cluster_df)} (excluded: {len(df) - len(cluster_df)})")
    return cluster_df, X_scaled


def choose_k(X_scaled: np.ndarray, k_range=range(2, 9)) -> dict:
    """Elbow method + silhouette score across a range of k, saved as a
    two-panel chart. Returns the metrics so the caller can decide on k."""
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(list(k_range), inertias, marker="o", color=PALETTE[0])
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)")
    axes[0].set_title("Elbow Method")

    axes[1].plot(list(k_range), silhouettes, marker="o", color=PALETTE[1])
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Score by k")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig1_elbow_silhouette.png"))
    plt.close(fig)

    result = {"k_range": list(k_range), "inertias": inertias, "silhouettes": silhouettes}
    print("Silhouette scores:", dict(zip(k_range, [round(s, 3) for s in silhouettes])))
    return result


def fit_kmeans(cluster_df: pd.DataFrame, X_scaled: np.ndarray, k: int) -> tuple:
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    cluster_df["cluster"] = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, cluster_df["cluster"])
    print(f"Final K={k}, silhouette={score:.3f}")
    return cluster_df, score


def plot_pca_scatter(cluster_df: pd.DataFrame, X_scaled: np.ndarray, k: int) -> list:
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    cluster_df["pca1"], cluster_df["pca2"] = coords[:, 0], coords[:, 1]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.scatterplot(data=cluster_df, x="pca1", y="pca2", hue="cluster",
                     palette=PALETTE[:k], alpha=0.5, s=18, ax=ax)
    ax.set_title(f"Shipment Clusters (K-Means, k={k}) Projected onto Two Principal Components")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.legend(title="Cluster")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig2_pca_scatter.png"))
    plt.close(fig)

    return pca.explained_variance_ratio_.tolist()


def plot_cluster_boxplots(cluster_df: pd.DataFrame, k: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    cols = ["freight_cost_usd", "weight_kg", "Line Item Value"]
    titles = ["Freight Cost (USD)", "Weight (kg)", "Line Item Value (USD)"]
    for ax, col, title in zip(axes, cols, titles):
        sns.boxplot(data=cluster_df, x="cluster", y=col, hue="cluster",
                    palette=PALETTE[:k], legend=False, ax=ax)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Cluster")
    fig.suptitle("Distribution of Key Variables by Cluster (log scale)", y=0.99, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUTPUT_DIR, "fig3_boxplots_by_cluster.png"), bbox_inches="tight")
    plt.close(fig)


def plot_cluster_sizes(cluster_df: pd.DataFrame, k: int) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    cluster_df["cluster"].value_counts().sort_index().plot(kind="bar", color=PALETTE[:k], ax=ax)
    ax.set_title("Number of Shipments per Cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Number of Shipments")
    plt.xticks(rotation=0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig4_cluster_sizes.png"))
    plt.close(fig)


def profile_clusters(cluster_df: pd.DataFrame) -> pd.DataFrame:
    """Report cluster centers back in ORIGINAL (non-log, non-scaled) units,
    since that's what's interpretable to a business reader."""
    profile = cluster_df.groupby("cluster")[FEATURES].mean().round(2)
    profile["count"] = cluster_df["cluster"].value_counts().sort_index()
    profile["pct"] = (profile["count"] / len(cluster_df) * 100).round(1)
    print(profile)

    for dim in ["Shipment Mode", "Country", "Product Group"]:
        dominant = cluster_df.groupby("cluster")[dim].agg(lambda x: x.value_counts().idxmax())
        print(f"\nDominant {dim} by cluster:\n{dominant}")

    return profile


def hierarchical_comparison(X_scaled: np.ndarray, k: int, sample_size: int = 300) -> float:
    """Full-dataset hierarchical clustering is impractical at this size
    (pairwise distance matrix), so this comparison runs on a random sample
    purely as a sanity check against the K-Means structure."""
    sample_idx = np.random.choice(len(X_scaled), size=sample_size, replace=False)
    X_sample = X_scaled[sample_idx]

    linked = linkage(X_sample, method="ward")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    dendrogram(linked, truncate_mode="lastp", p=20, ax=ax, color_threshold=0.7 * max(linked[:, 2]))
    ax.set_title(f"Hierarchical Clustering Dendrogram (Ward Linkage, {sample_size}-shipment sample)")
    ax.set_xlabel("Cluster size (leaf = number of merged shipments)")
    ax.set_ylabel("Distance (Ward)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig5_dendrogram.png"))
    plt.close(fig)

    agg = AgglomerativeClustering(n_clusters=k)
    agg_labels = agg.fit_predict(X_sample)
    score = silhouette_score(X_sample, agg_labels)
    print(f"Agglomerative clustering silhouette (sample, k={k}): {score:.3f}")
    return score


def main():
    df = load_and_clean(RAW_DATA_PATH)
    print(f"Raw dataset shape: {df.shape}")

    cluster_df, X_scaled = prepare_clustering_features(df)

    report = {"raw_shape": df.shape, "rows_used_for_clustering": len(cluster_df)}
    report.update(choose_k(X_scaled))

    cluster_df, silhouette = fit_kmeans(cluster_df, X_scaled, FINAL_K)
    report["final_k"] = FINAL_K
    report["final_silhouette"] = silhouette

    explained_var = plot_pca_scatter(cluster_df, X_scaled, FINAL_K)
    report["pca_explained_variance"] = explained_var

    plot_cluster_boxplots(cluster_df, FINAL_K)
    plot_cluster_sizes(cluster_df, FINAL_K)

    profile = profile_clusters(cluster_df)
    report["cluster_profiles"] = json.loads(profile.reset_index().to_json(orient="records"))

    agg_score = hierarchical_comparison(X_scaled, FINAL_K)
    report["agglomerative_silhouette_sample"] = agg_score

    cluster_df.drop(columns=["pca1", "pca2"]).to_csv(
        os.path.join(OUTPUT_DIR, "clustered_shipments.csv"), index=False
    )
    with open(os.path.join(OUTPUT_DIR, "clustering_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    print("\nDone. See the 'output/' folder for charts, the clustered CSV, and the summary JSON.")


if __name__ == "__main__":
    main()
