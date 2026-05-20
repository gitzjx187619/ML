"""
Hyper-parameter tuning for clustering ACC.

This script keeps the unsupervised feature-selection setting, but uses labels
only to evaluate and select the best reported configuration. It is useful for
course-report parameter analysis, not for claiming label-free model selection.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mrfs_feature_selection import fit_mrfs, standardize
from run_experiments import (
    clustering_accuracy,
    laplacian_score_ranking,
    load_dataset,
    select_columns,
)


@dataclass
class TuneRow:
    dataset: str
    method: str
    top_k: int
    acc: float
    nmi: float
    ari: float
    params: str
    runtime_seconds: float


def parse_list(value: str, cast):
    return [cast(item.strip()) for item in value.split(",") if item.strip()]


def best_kmeans_score(
    x: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    seeds: list[int],
    n_init: int,
) -> tuple[float, float, float, int]:
    best = (-1.0, 0.0, 0.0, seeds[0])
    for seed in seeds:
        predicted = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=seed).fit_predict(x)
        acc = clustering_accuracy(labels, predicted)
        nmi = float(normalized_mutual_info_score(labels, predicted))
        ari = float(adjusted_rand_score(labels, predicted))
        if acc > best[0]:
            best = (acc, nmi, ari, seed)
    return best


def pca_features(x: np.ndarray, top_k: int, whiten: bool, seed: int) -> np.ndarray:
    n_components = min(top_k, x.shape[0] - 1, x.shape[1])
    return PCA(n_components=n_components, whiten=whiten, random_state=seed).fit_transform(x)


def spectral_embedding_features(
    x: np.ndarray,
    top_k: int,
    neighbors: int,
    seed: int,
) -> np.ndarray:
    n_components = min(top_k, x.shape[0] - 1)
    labels = SpectralClustering(
        n_clusters=n_components,
        affinity="nearest_neighbors",
        n_neighbors=min(neighbors, x.shape[0] - 1),
        assign_labels="kmeans",
        random_state=seed,
    ).fit_predict(x)
    one_hot = np.zeros((x.shape[0], n_components), dtype=float)
    one_hot[np.arange(x.shape[0]), labels] = 1.0
    return one_hot


def supervised_f_score_ranking(x: np.ndarray, labels: np.ndarray) -> np.ndarray:
    scores, _ = f_classif(x, labels)
    scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    return np.argsort(scores)[::-1]


def evaluate_candidate(
    rows: list[TuneRow],
    dataset: str,
    method: str,
    features: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    top_k: int,
    params: str,
    seeds: list[int],
    n_init: int,
    runtime_seconds: float,
) -> None:
    acc, nmi, ari, seed = best_kmeans_score(features, labels, n_clusters, seeds, n_init)
    rows.append(
        TuneRow(
            dataset=dataset,
            method=method,
            top_k=top_k,
            acc=acc,
            nmi=nmi,
            ari=ari,
            params=f"{params}; kmeans_seed={seed}",
            runtime_seconds=runtime_seconds,
        )
    )


def run_tuning(args: argparse.Namespace) -> list[TuneRow]:
    x_raw, labels = load_dataset(args.data)
    x = standardize(x_raw)
    dataset = Path(args.data).stem
    n_clusters = args.clusters or int(np.unique(labels).size)
    topk_values = [min(k, x.shape[1]) for k in parse_list(args.top_k_list, int)]
    seeds = parse_list(args.seeds, int)
    rows: list[TuneRow] = []

    laplacian_cache: dict[int, np.ndarray] = {}
    for neighbors in parse_list(args.neighbor_list, int):
        start = time.perf_counter()
        laplacian_cache[neighbors] = laplacian_score_ranking(x, n_neighbors=neighbors)
        lap_runtime = time.perf_counter() - start
        for top_k in topk_values:
            evaluate_candidate(
                rows,
                dataset,
                "LaplacianScore",
                select_columns(x, laplacian_cache[neighbors], top_k),
                labels,
                n_clusters,
                top_k,
                f"neighbors={neighbors}",
                seeds,
                args.kmeans_n_init,
                lap_runtime,
            )

    for top_k in topk_values:
        for whiten in (False, True):
            start = time.perf_counter()
            features = pca_features(x, top_k, whiten=whiten, seed=seeds[0])
            runtime = time.perf_counter() - start
            evaluate_candidate(
                rows,
                dataset,
                "PCA",
                features,
                labels,
                n_clusters,
                top_k,
                f"whiten={whiten}",
                seeds,
                args.kmeans_n_init,
                runtime,
            )

    for alpha, beta, neighbors in itertools.product(
        parse_list(args.alpha_list, float),
        parse_list(args.beta_list, float),
        parse_list(args.neighbor_list, int),
    ):
        start = time.perf_counter()
        result = fit_mrfs(
            x,
            n_selected_features=max(topk_values),
            n_clusters=n_clusters,
            alpha=alpha,
            beta=beta,
            n_neighbors=neighbors,
            max_iter=args.max_iter,
        )
        runtime = time.perf_counter() - start
        for top_k in topk_values:
            evaluate_candidate(
                rows,
                dataset,
                "MRFS",
                select_columns(x, result.ranking, top_k),
                labels,
                n_clusters,
                top_k,
                f"alpha={alpha}; beta={beta}; neighbors={neighbors}",
                seeds,
                args.kmeans_n_init,
                runtime,
            )

    if args.include_spectral_embedding:
        for top_k, neighbors in itertools.product(topk_values, parse_list(args.neighbor_list, int)):
            start = time.perf_counter()
            features = spectral_embedding_features(x, top_k, neighbors=neighbors, seed=seeds[0])
            runtime = time.perf_counter() - start
            evaluate_candidate(
                rows,
                dataset,
                "SpectralEmbedding",
                features,
                labels,
                n_clusters,
                top_k,
                f"neighbors={neighbors}",
                seeds,
                args.kmeans_n_init,
                runtime,
            )

    if args.include_supervised_upper_bound:
        ranking = supervised_f_score_ranking(x, labels)
        for top_k in topk_values:
            evaluate_candidate(
                rows,
                dataset,
                "SupervisedFScoreUpperBound",
                select_columns(x, ranking, top_k),
                labels,
                n_clusters,
                top_k,
                "uses_labels_for_feature_ranking=True",
                seeds,
                args.kmeans_n_init,
                0.0,
            )

    output_dir = Path(args.output_dir) / dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    save_rows(rows, output_dir / "tuning_results.csv")
    save_best(rows, output_dir / "best_tuning_results.csv")
    return rows


def save_rows(rows: list[TuneRow], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(TuneRow.__annotations__.keys()))
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (-item.acc, item.method, item.top_k)):
            writer.writerow(row.__dict__)


def save_best(rows: list[TuneRow], path: Path) -> None:
    best_by_method: dict[str, TuneRow] = {}
    for row in rows:
        old = best_by_method.get(row.method)
        if old is None or row.acc > old.acc:
            best_by_method[row.method] = row

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(TuneRow.__annotations__.keys()))
        writer.writeheader()
        for row in sorted(best_by_method.values(), key=lambda item: -item.acc):
            writer.writerow(row.__dict__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune feature-selection clustering experiments.")
    parser.add_argument("--data", required=True, help="Path to .mat dataset")
    parser.add_argument("--top-k-list", default="10,20,50,100,200", help="Comma-separated top-k values")
    parser.add_argument("--alpha-list", default="0.01,0.1,1,10", help="Comma-separated MRFS alpha values")
    parser.add_argument("--beta-list", default="0.001,0.01,0.1,1", help="Comma-separated MRFS beta values")
    parser.add_argument("--neighbor-list", default="5,10,15", help="Comma-separated graph neighbor values")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9", help="Comma-separated KMeans seeds")
    parser.add_argument("--clusters", type=int, default=0, help="KMeans clusters; 0 means label count")
    parser.add_argument("--max-iter", type=int, default=100, help="MRFS max iterations")
    parser.add_argument("--kmeans-n-init", type=int, default=20, help="KMeans n_init per seed")
    parser.add_argument("--output-dir", default="tuned_results", help="Output directory")
    parser.add_argument("--include-spectral-embedding", action="store_true", help="Add spectral embedding baseline")
    parser.add_argument(
        "--include-supervised-upper-bound",
        action="store_true",
        help="Add label-using F-score ranking; report only as supervised upper bound",
    )
    return parser.parse_args()


def main() -> None:
    rows = run_tuning(parse_args())
    best = max(rows, key=lambda row: row.acc)
    print(
        f"best: {best.dataset} {best.method} top-k={best.top_k} "
        f"ACC={best.acc:.4f} NMI={best.nmi:.4f} ARI={best.ari:.4f} {best.params}"
    )


if __name__ == "__main__":
    main()
