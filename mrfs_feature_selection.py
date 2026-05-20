"""
MRRFS / MRFS: Manifold-Regularized Regression-based Feature Selection.

Objective:
    min_W ||XW - F||_F^2
          + alpha * Tr(W^T X^T L X W)
          + beta  * ||W||_{2,1}

This implementation is unsupervised. It builds a kNN graph from X, obtains
latent cluster structure F from the graph spectral embedding, then solves W by
iterative reweighted least squares for the L2,1 sparsity term.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass
class MRFSResult:
    weights: np.ndarray
    scores: np.ndarray
    ranking: np.ndarray
    selected: np.ndarray
    objectives: list[float]
    regression_terms: list[float]
    manifold_terms: list[float]
    sparsity_terms: list[float]
    relative_changes: list[float]


def standardize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Standardize each feature column."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < eps] = 1.0
    return (x - mean) / std


def squared_distances(x: np.ndarray) -> np.ndarray:
    norms = np.sum(x * x, axis=1, keepdims=True)
    distances = norms + norms.T - 2.0 * x @ x.T
    return np.maximum(distances, 0.0)


def build_knn_graph(
    x: np.ndarray,
    n_neighbors: int = 5,
    heat_kernel: bool = True,
    eps: float = 1e-12,
) -> np.ndarray:
    """Build a symmetric kNN affinity matrix."""
    n_samples = x.shape[0]
    k = min(max(1, n_neighbors), n_samples - 1)
    distances = squared_distances(x)
    np.fill_diagonal(distances, np.inf)

    neighbors = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
    affinity = np.zeros((n_samples, n_samples), dtype=float)

    finite_distances = distances[np.isfinite(distances)]
    sigma = np.median(finite_distances) if finite_distances.size else 1.0
    sigma = max(float(sigma), eps)

    for i in range(n_samples):
        cols = neighbors[i]
        if heat_kernel:
            affinity[i, cols] = np.exp(-distances[i, cols] / sigma)
        else:
            affinity[i, cols] = 1.0

    return np.maximum(affinity, affinity.T)


def graph_laplacian(affinity: np.ndarray, normalized: bool = True) -> np.ndarray:
    degree = affinity.sum(axis=1)
    laplacian = np.diag(degree) - affinity
    if not normalized:
        return laplacian

    inv_sqrt_degree = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt_degree[positive] = 1.0 / np.sqrt(degree[positive])
    d_inv_sqrt = np.diag(inv_sqrt_degree)
    return d_inv_sqrt @ laplacian @ d_inv_sqrt


def spectral_embedding(laplacian: np.ndarray, n_components: int) -> np.ndarray:
    """Use the smallest non-trivial Laplacian eigenvectors as latent F."""
    n_samples = laplacian.shape[0]
    c = min(max(1, n_components), n_samples - 1)

    if n_samples > 1000 and c + 1 < n_samples:
        try:
            from scipy.sparse import csr_matrix
            from scipy.sparse.linalg import eigsh

            eigenvalues, eigenvectors = eigsh(csr_matrix(laplacian), k=c + 1, which="SM")
        except Exception:
            eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)

    order = np.argsort(eigenvalues)
    embedding = eigenvectors[:, order[1 : c + 1]]

    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return embedding / norms


def l21_norm(weights: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(weights, axis=1)))


def objective_terms(
    x: np.ndarray,
    weights: np.ndarray,
    latent_f: np.ndarray,
    laplacian: np.ndarray,
    alpha: float,
    beta: float,
) -> tuple[float, float, float, float]:
    residual = x @ weights - latent_f
    regression = float(np.sum(residual * residual))
    manifold = float(np.trace(weights.T @ x.T @ laplacian @ x @ weights))
    sparsity = l21_norm(weights)
    objective = regression + alpha * manifold + beta * sparsity
    return float(objective), regression, manifold, sparsity


def solve_mrfs_system(
    x: np.ndarray,
    manifold_matrix: np.ndarray,
    diagonal_regularizer: np.ndarray,
    rhs: np.ndarray,
    direct_threshold: int = 1500,
) -> np.ndarray:
    """Solve (X^T M X + diag(s)) W = rhs with a direct or dual system."""
    n_samples, n_features = x.shape
    if n_features <= direct_threshold or n_features <= n_samples:
        system = x.T @ manifold_matrix @ x + np.diag(diagonal_regularizer)
        return np.linalg.solve(system, rhs)

    inv_diag = 1.0 / diagonal_regularizer
    scaled_x_t = inv_diag[:, None] * x.T
    first = inv_diag[:, None] * rhs
    manifold_inverse = np.linalg.inv(manifold_matrix)
    dual_system = manifold_inverse + x @ scaled_x_t
    correction = scaled_x_t @ np.linalg.solve(dual_system, x @ first)
    return first - correction


def fit_mrfs(
    x: np.ndarray,
    n_selected_features: int,
    n_clusters: int = 10,
    alpha: float = 1.0,
    beta: float = 0.1,
    n_neighbors: int = 5,
    max_iter: int = 100,
    tol: float = 1e-5,
    eps: float = 1e-8,
    ridge: float = 1e-6,
    random_state: int | None = None,
) -> MRFSResult:
    """
    Fit MRFS and return feature scores/ranking.

    Feature importance is measured by ||W_i||_2, the row norm of W.
    """
    del random_state  # Kept for CLI/API stability; the solver is deterministic.

    x = standardize(x)
    n_samples, n_features = x.shape
    n_selected_features = min(max(1, n_selected_features), n_features)

    affinity = build_knn_graph(x, n_neighbors=n_neighbors)
    laplacian = graph_laplacian(affinity, normalized=True)
    latent_f = spectral_embedding(laplacian, n_components=n_clusters)

    manifold_matrix = np.eye(n_samples) + alpha * laplacian
    xtf = x.T @ latent_f

    weights = solve_mrfs_system(
        x,
        manifold_matrix,
        np.full(n_features, beta + ridge),
        xtf,
    )

    objectives: list[float] = []
    regression_terms: list[float] = []
    manifold_terms: list[float] = []
    sparsity_terms: list[float] = []
    relative_changes: list[float] = []
    for _ in range(max_iter):
        previous = weights.copy()
        row_norms = np.linalg.norm(weights, axis=1)
        reweight_diag = 1.0 / (2.0 * np.maximum(row_norms, eps))

        diagonal_regularizer = beta * reweight_diag + ridge
        weights = solve_mrfs_system(x, manifold_matrix, diagonal_regularizer, xtf)

        diff = np.linalg.norm(weights - previous, ord="fro")
        base = max(1.0, np.linalg.norm(previous, ord="fro"))
        relative_change = float(diff / base)

        obj, regression, manifold, sparsity = objective_terms(
            x, weights, latent_f, laplacian, alpha, beta
        )
        objectives.append(obj)
        regression_terms.append(regression)
        manifold_terms.append(manifold)
        sparsity_terms.append(sparsity)
        relative_changes.append(relative_change)

        if relative_change < tol:
            break

    scores = np.linalg.norm(weights, axis=1)
    ranking = np.argsort(scores)[::-1]
    selected = ranking[:n_selected_features]
    return MRFSResult(
        weights,
        scores,
        ranking,
        selected,
        objectives,
        regression_terms,
        manifold_terms,
        sparsity_terms,
        relative_changes,
    )


def save_metrics(result: MRFSResult, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8") as file:
        file.write("iteration,objective,regression,manifold,l21_sparsity,relative_change\n")
        for i, values in enumerate(
            zip(
                result.objectives,
                result.regression_terms,
                result.manifold_terms,
                result.sparsity_terms,
                result.relative_changes,
            ),
            start=1,
        ):
            file.write(
                f"{i},{values[0]:.12g},{values[1]:.12g},{values[2]:.12g},"
                f"{values[3]:.12g},{values[4]:.12g}\n"
            )
    return metrics_path


def save_selected_features(result: MRFSResult, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = output_dir / "selected_features.txt"
    with selected_path.open("w", encoding="utf-8") as file:
        file.write("rank,feature_index,score\n")
        for rank, feature_index in enumerate(result.selected, start=1):
            file.write(f"{rank},{int(feature_index)},{result.scores[feature_index]:.12g}\n")
    return selected_path


def plot_metrics(result: MRFSResult, output_dir: str | Path, top_n: int = 30) -> list[Path]:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for visualization: pip install matplotlib") from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    iterations = np.arange(1, len(result.objectives) + 1)
    paths: list[Path] = []

    plt.figure(figsize=(7, 4.5))
    plt.plot(iterations, result.objectives, marker="o", linewidth=1.8)
    plt.xlabel("Iteration")
    plt.ylabel("Objective value")
    plt.title("MRFS Objective Convergence")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = output_dir / "objective_convergence.png"
    plt.savefig(path, dpi=200)
    plt.close()
    paths.append(path)

    plt.figure(figsize=(7, 4.5))
    plt.plot(iterations, result.regression_terms, label="Regression")
    plt.plot(iterations, result.manifold_terms, label="Manifold")
    plt.plot(iterations, result.sparsity_terms, label="L2,1 sparsity")
    plt.xlabel("Iteration")
    plt.ylabel("Term value")
    plt.title("Objective Term Decomposition")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = output_dir / "objective_terms.png"
    plt.savefig(path, dpi=200)
    plt.close()
    paths.append(path)

    n = min(top_n, len(result.ranking))
    top_features = result.ranking[:n]
    plt.figure(figsize=(9, 4.8))
    plt.bar(np.arange(n), result.scores[top_features])
    plt.xlabel("Feature rank")
    plt.ylabel("Row norm score")
    plt.title(f"Top-{n} Selected Feature Scores")
    plt.xticks(np.arange(n), top_features, rotation=70)
    plt.tight_layout()
    path = output_dir / "feature_scores.png"
    plt.savefig(path, dpi=200)
    plt.close()
    paths.append(path)

    plt.figure(figsize=(7, 4.5))
    plt.semilogy(iterations, result.relative_changes, marker="o", linewidth=1.8)
    plt.xlabel("Iteration")
    plt.ylabel("Relative change of W")
    plt.title("Solver Relative Change")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = output_dir / "relative_change.png"
    plt.savefig(path, dpi=200)
    plt.close()
    paths.append(path)

    return paths


def find_feature_matrix(mat_dict: dict) -> np.ndarray:
    preferred_keys = ("X", "x", "data", "Data", "fea", "features")
    for key in preferred_keys:
        value = mat_dict.get(key)
        if isinstance(value, np.ndarray) and value.ndim == 2 and value.size > 0:
            return value

    candidates: Iterable[np.ndarray] = (
        value
        for key, value in mat_dict.items()
        if not key.startswith("__")
        and isinstance(value, np.ndarray)
        and value.ndim == 2
        and value.size > 0
    )
    try:
        return max(candidates, key=lambda arr: arr.shape[0] * arr.shape[1])
    except ValueError as exc:
        raise ValueError("No 2D feature matrix found in .mat file.") from exc


def load_mat_features(path: str | Path) -> np.ndarray:
    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError("scipy is required to read .mat files: pip install scipy") from exc

    data = loadmat(path)
    x = find_feature_matrix(data)
    return np.asarray(x, dtype=float)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MRFS unsupervised feature selection")
    parser.add_argument("--data", default="dataset/Yale.mat", help="Path to a .mat dataset")
    parser.add_argument("--top-k", type=int, default=50, help="Number of selected features")
    parser.add_argument("--clusters", type=int, default=10, help="Latent cluster dimension")
    parser.add_argument("--neighbors", type=int, default=5, help="k for kNN graph")
    parser.add_argument("--alpha", type=float, default=1.0, help="Manifold regularization strength")
    parser.add_argument("--beta", type=float, default=0.1, help="L2,1 sparsity strength")
    parser.add_argument("--max-iter", type=int, default=100, help="Maximum IRLS iterations")
    parser.add_argument("--output-dir", default="results", help="Directory for metrics and figures")
    parser.add_argument("--plot-top-n", type=int, default=30, help="Number of feature bars in score plot")
    parser.add_argument("--no-plots", action="store_true", help="Skip matplotlib figure generation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x = load_mat_features(args.data)
    result = fit_mrfs(
        x,
        n_selected_features=args.top_k,
        n_clusters=args.clusters,
        alpha=args.alpha,
        beta=args.beta,
        n_neighbors=args.neighbors,
        max_iter=args.max_iter,
    )

    print(f"dataset: {args.data}")
    print(f"data shape: {x.shape[0]} samples x {x.shape[1]} features")
    print(f"iterations: {len(result.objectives)}")
    if result.objectives:
        print(f"final objective: {result.objectives[-1]:.6f}")
        print(f"final regression term: {result.regression_terms[-1]:.6f}")
        print(f"final manifold term: {result.manifold_terms[-1]:.6f}")
        print(f"final L2,1 sparsity term: {result.sparsity_terms[-1]:.6f}")
        print(f"final relative change: {result.relative_changes[-1]:.6e}")
    print("selected feature indices:")
    print(result.selected.tolist())

    metrics_path = save_metrics(result, args.output_dir)
    selected_path = save_selected_features(result, args.output_dir)
    print(f"metrics saved to: {metrics_path}")
    print(f"selected features saved to: {selected_path}")

    if not args.no_plots:
        figure_paths = plot_metrics(result, args.output_dir, top_n=args.plot_top_n)
        print("figures saved to:")
        for path in figure_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()
