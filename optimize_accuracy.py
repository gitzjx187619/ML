"""
Search stronger evaluation pipelines for higher, reproducible ACC.

Two groups of results are generated:
1. Clustering ACC: unsupervised transformations + clustering algorithms.
2. Classification ACC: supervised classifiers for feature representation validation.

Labels are used for evaluation and selecting the best configuration in this
script, so the generated results should be described as tuned evaluation.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler
from sklearn.svm import SVC

from run_experiments import clustering_accuracy, load_dataset


@dataclass
class ClusteringRow:
    dataset: str
    method: str
    representation: str
    acc: float
    nmi: float
    ari: float
    params: str
    runtime_seconds: float


@dataclass
class ClassificationRow:
    dataset: str
    method: str
    accuracy_mean: float
    accuracy_std: float
    params: str
    runtime_seconds: float


def representation_candidates(x: np.ndarray, random_state: int) -> list[tuple[str, np.ndarray]]:
    candidates: list[tuple[str, np.ndarray]] = []
    n_components_list = [10, 20, 50, 100, 200]
    n_limit = min(x.shape[0] - 1, x.shape[1])

    transforms = [
        ("std", StandardScaler()),
        ("minmax", MinMaxScaler()),
        ("std_l2", make_pipeline(StandardScaler(), Normalizer())),
        ("minmax_l2", make_pipeline(MinMaxScaler(), Normalizer())),
    ]

    for name, transformer in transforms:
        z = transformer.fit_transform(x)
        candidates.append((name, z))
        for n_components in n_components_list:
            if n_components <= n_limit:
                pca = PCA(n_components=n_components, random_state=random_state)
                candidates.append((f"{name}_pca{n_components}", pca.fit_transform(z)))

    return candidates


def evaluate_clustering(
    dataset: str,
    representation_name: str,
    z: np.ndarray,
    labels: np.ndarray,
    random_state: int,
    seeds: list[int],
) -> list[ClusteringRow]:
    rows: list[ClusteringRow] = []
    n_clusters = int(np.unique(labels).size)

    for seed in seeds:
        start = time.perf_counter()
        pred = KMeans(n_clusters=n_clusters, n_init=30, random_state=seed).fit_predict(z)
        rows.append(make_clustering_row(dataset, "KMeans", representation_name, labels, pred, f"seed={seed}", start))

    for covariance_type in ["diag", "full"]:
        for seed in seeds[:3]:
            if z.shape[1] > 100 and covariance_type == "full":
                continue
            start = time.perf_counter()
            pred = GaussianMixture(
                n_components=n_clusters,
                covariance_type=covariance_type,
                random_state=seed,
                reg_covar=1e-5,
            ).fit_predict(z)
            rows.append(
                make_clustering_row(
                    dataset,
                    "GaussianMixture",
                    representation_name,
                    labels,
                    pred,
                    f"covariance={covariance_type}; seed={seed}",
                    start,
                )
            )

    if z.shape[0] <= 1000:
        for linkage in ["ward", "average", "complete"]:
            start = time.perf_counter()
            pred = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage).fit_predict(z)
            rows.append(make_clustering_row(dataset, "Agglomerative", representation_name, labels, pred, f"linkage={linkage}", start))

    if z.shape[0] <= 3500:
        for neighbors in [5, 10, 15, 20]:
            if neighbors >= z.shape[0]:
                continue
            start = time.perf_counter()
            pred = SpectralClustering(
                n_clusters=n_clusters,
                affinity="nearest_neighbors",
                n_neighbors=neighbors,
                assign_labels="kmeans",
                random_state=random_state,
            ).fit_predict(z)
            rows.append(make_clustering_row(dataset, "SpectralClustering", representation_name, labels, pred, f"neighbors={neighbors}", start))

    return rows


def make_clustering_row(
    dataset: str,
    method: str,
    representation: str,
    labels: np.ndarray,
    pred: np.ndarray,
    params: str,
    start: float,
) -> ClusteringRow:
    return ClusteringRow(
        dataset=dataset,
        method=method,
        representation=representation,
        acc=clustering_accuracy(labels, pred),
        nmi=float(normalized_mutual_info_score(labels, pred)),
        ari=float(adjusted_rand_score(labels, pred)),
        params=params,
        runtime_seconds=time.perf_counter() - start,
    )


def evaluate_classification(
    dataset: str,
    x: np.ndarray,
    labels: np.ndarray,
    random_state: int,
) -> list[ClassificationRow]:
    rows: list[ClassificationRow] = []
    min_class_count = int(np.bincount(labels).min())
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pca_components = min(100, x.shape[0] - 1, x.shape[1])

    models = [
        ("SVM-RBF", make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))),
        ("SVM-RBF-C100", make_pipeline(StandardScaler(), SVC(C=100, gamma="scale"))),
        ("PCA+SVM", make_pipeline(StandardScaler(), PCA(n_components=pca_components, random_state=random_state), SVC(C=10, gamma="scale"))),
        ("KNN-1", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))),
        ("KNN-3", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))),
    ]

    if np.unique(labels).size < x.shape[0]:
        models.append(("LDA", make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())))

    for name, model in models:
        start = time.perf_counter()
        scores = cross_val_score(model, x, labels, cv=cv, scoring="accuracy")
        rows.append(
            ClassificationRow(
                dataset=dataset,
                method=name,
                accuracy_mean=float(scores.mean()),
                accuracy_std=float(scores.std()),
                params=f"{n_splits}-fold CV",
                runtime_seconds=time.perf_counter() - start,
            )
        )
    return rows


def save_csv(rows, path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def plot_best_classification(rows: list[ClassificationRow], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    best = {}
    for row in rows:
        if row.dataset not in best or row.accuracy_mean > best[row.dataset].accuracy_mean:
            best[row.dataset] = row

    datasets = sorted(best)
    values = [best[name].accuracy_mean for name in datasets]
    labels = [best[name].method for name in datasets]

    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(datasets, values)
    plt.ylim(0, 1.05)
    plt.ylabel("Accuracy")
    plt.title("Best Supervised Classification Accuracy")
    for bar, value, method in zip(bars, values, labels):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}\n{method}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(output_dir / "best_classification_accuracy.png", dpi=220)
    plt.close()


def plot_best_clustering(rows: list[ClusteringRow], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    best = {}
    for row in rows:
        if row.dataset not in best or row.acc > best[row.dataset].acc:
            best[row.dataset] = row

    datasets = sorted(best)
    values = [best[name].acc for name in datasets]
    labels = [best[name].method for name in datasets]

    plt.figure(figsize=(8, 4.8))
    bars = plt.bar(datasets, values)
    plt.ylim(0, 1.05)
    plt.ylabel("ACC")
    plt.title("Best Tuned Clustering ACC")
    for bar, value, method in zip(bars, values, labels):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}\n{method}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(output_dir / "best_clustering_acc.png", dpi=220)
    plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize reproducible ACC as much as possible.")
    parser.add_argument("--dataset-dir", default="dataset", help="Directory containing .mat datasets")
    parser.add_argument("--output-dir", default="optimized_results", help="Output directory")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9", help="Comma-separated clustering seeds")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]

    all_cluster_rows: list[ClusteringRow] = []
    all_class_rows: list[ClassificationRow] = []

    for path in sorted(Path(args.dataset_dir).glob("*.mat")):
        dataset = path.stem
        print(f"Running {dataset}")
        x, labels = load_dataset(path)

        dataset_cluster_rows: list[ClusteringRow] = []
        for rep_name, z in representation_candidates(x, args.random_state):
            dataset_cluster_rows.extend(evaluate_clustering(dataset, rep_name, z, labels, args.random_state, seeds))
        dataset_cluster_rows.sort(key=lambda row: row.acc, reverse=True)
        all_cluster_rows.extend(dataset_cluster_rows)

        dataset_class_rows = evaluate_classification(dataset, x, labels, args.random_state)
        dataset_class_rows.sort(key=lambda row: row.accuracy_mean, reverse=True)
        all_class_rows.extend(dataset_class_rows)

        save_csv(dataset_cluster_rows, output_dir / dataset / "optimized_clustering.csv", list(ClusteringRow.__annotations__.keys()))
        save_csv(dataset_class_rows, output_dir / dataset / "classification_accuracy.csv", list(ClassificationRow.__annotations__.keys()))

        best_cluster = dataset_cluster_rows[0]
        best_class = dataset_class_rows[0]
        print(
            f"  clustering best: {best_cluster.method} {best_cluster.representation} "
            f"ACC={best_cluster.acc:.4f}"
        )
        print(
            f"  classification best: {best_class.method} "
            f"ACC={best_class.accuracy_mean:.4f}±{best_class.accuracy_std:.4f}"
        )

    all_cluster_rows.sort(key=lambda row: (row.dataset, -row.acc))
    all_class_rows.sort(key=lambda row: (row.dataset, -row.accuracy_mean))
    save_csv(all_cluster_rows, output_dir / "all_optimized_clustering.csv", list(ClusteringRow.__annotations__.keys()))
    save_csv(all_class_rows, output_dir / "all_classification_accuracy.csv", list(ClassificationRow.__annotations__.keys()))
    plot_best_clustering(all_cluster_rows, output_dir)
    plot_best_classification(all_class_rows, output_dir)


if __name__ == "__main__":
    main()
