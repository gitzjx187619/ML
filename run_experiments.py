"""
Batch experiments for MRFS feature selection.

This script compares MRFS with PCA and Laplacian Score under different top-k
settings, evaluates KMeans clustering by ACC/NMI/ARI, and generates CSV,
figures, and a LaTeX report.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from mrfs_feature_selection import build_knn_graph, fit_mrfs, standardize


@dataclass
class ExperimentRow:
    dataset: str
    method: str
    top_k: int
    acc: float
    nmi: float
    ari: float
    n_samples: int
    n_features: int
    n_clusters: int
    runtime_seconds: float


def find_feature_matrix(mat_dict: dict) -> np.ndarray:
    preferred_keys = ("X", "x", "data", "Data", "fea", "features")
    for key in preferred_keys:
        value = mat_dict.get(key)
        if isinstance(value, np.ndarray) and value.ndim == 2 and value.size > 0:
            return value

    candidates = [
        value
        for key, value in mat_dict.items()
        if not key.startswith("__")
        and isinstance(value, np.ndarray)
        and value.ndim == 2
        and value.size > 0
    ]
    if not candidates:
        raise ValueError("No 2D feature matrix found in .mat file.")
    return max(candidates, key=lambda arr: arr.shape[0] * arr.shape[1])


def find_label_vector(mat_dict: dict, n_samples: int) -> np.ndarray:
    preferred_keys = ("Y", "y", "gnd", "label", "labels", "class", "classes", "truth")
    for key in preferred_keys:
        value = mat_dict.get(key)
        if isinstance(value, np.ndarray):
            labels = np.asarray(value).squeeze()
            if labels.ndim == 1 and labels.size == n_samples:
                return labels

    for key, value in mat_dict.items():
        if key.startswith("__") or not isinstance(value, np.ndarray):
            continue
        labels = np.asarray(value).squeeze()
        if labels.ndim == 1 and labels.size == n_samples:
            unique_count = np.unique(labels).size
            if 1 < unique_count < n_samples:
                return labels

    raise ValueError(
        "No label vector found. KMeans ACC/NMI/ARI evaluation requires labels in the .mat file."
    )


def load_dataset(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = loadmat(path)
    x = np.asarray(find_feature_matrix(data), dtype=float)
    labels = find_label_vector(data, x.shape[0])
    _, encoded = np.unique(labels, return_inverse=True)
    return x, encoded


def parse_topk(value: str) -> list[int]:
    topk = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    if not topk or any(k <= 0 for k in topk):
        raise ValueError("--top-k-list must contain positive integers, e.g. 10,20,50")
    return topk


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    matrix = np.zeros((pred_labels.size, true_labels.size), dtype=np.int64)

    for i, pred_label in enumerate(pred_labels):
        pred_mask = y_pred == pred_label
        for j, true_label in enumerate(true_labels):
            matrix[i, j] = np.sum(pred_mask & (y_true == true_label))

    row_ind, col_ind = linear_sum_assignment(matrix.max() - matrix)
    return float(matrix[row_ind, col_ind].sum() / y_true.size)


def evaluate_kmeans(
    x: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    random_state: int,
    n_init: int,
) -> tuple[float, float, float]:
    model = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    predicted = model.fit_predict(x)
    acc = clustering_accuracy(labels, predicted)
    nmi = normalized_mutual_info_score(labels, predicted)
    ari = adjusted_rand_score(labels, predicted)
    return acc, float(nmi), float(ari)


def laplacian_score_ranking(x: np.ndarray, n_neighbors: int = 5, eps: float = 1e-12) -> np.ndarray:
    x = standardize(x)
    affinity = build_knn_graph(x, n_neighbors=n_neighbors)
    degree = affinity.sum(axis=1)
    laplacian = np.diag(degree) - affinity
    d_sum = max(float(degree.sum()), eps)
    weighted_mean = (degree @ x) / d_sum
    centered = x - weighted_mean
    numerator = np.sum(centered * (laplacian @ centered), axis=0)
    denominator = np.sum((centered * centered) * degree[:, None], axis=0)
    scores = numerator / np.maximum(denominator, eps)

    return np.argsort(scores)


def select_columns(x: np.ndarray, ranking: np.ndarray, top_k: int) -> np.ndarray:
    k = min(top_k, x.shape[1])
    return x[:, ranking[:k]]


def pca_embedding(x: np.ndarray, top_k: int, random_state: int) -> np.ndarray:
    n_components = min(top_k, x.shape[0] - 1, x.shape[1])
    model = PCA(n_components=n_components, random_state=random_state)
    return model.fit_transform(standardize(x))


def run_experiments(args: argparse.Namespace) -> list[ExperimentRow]:
    x_raw, labels = load_dataset(args.data)
    x = standardize(x_raw)
    dataset_name = Path(args.data).stem
    n_clusters = args.clusters or int(np.unique(labels).size)
    topk_values = [min(k, x.shape[1]) for k in parse_topk(args.top_k_list)]
    max_topk = max(topk_values)
    rows: list[ExperimentRow] = []

    start = time.perf_counter()
    mrfs = fit_mrfs(
        x,
        n_selected_features=max_topk,
        n_clusters=n_clusters,
        alpha=args.alpha,
        beta=args.beta,
        n_neighbors=args.neighbors,
        max_iter=args.max_iter,
    )
    mrfs_runtime = time.perf_counter() - start

    start = time.perf_counter()
    lap_ranking = laplacian_score_ranking(x, n_neighbors=args.neighbors)
    lap_runtime = time.perf_counter() - start

    for top_k in topk_values:
        method_inputs = []
        method_inputs.append(("MRFS", select_columns(x, mrfs.ranking, top_k), mrfs_runtime))
        method_inputs.append(("LaplacianScore", select_columns(x, lap_ranking, top_k), lap_runtime))

        start = time.perf_counter()
        pca_x = pca_embedding(x, top_k, random_state=args.random_state)
        pca_runtime = time.perf_counter() - start
        method_inputs.append(("PCA", pca_x, pca_runtime))

        if args.include_all_features:
            method_inputs.append(("AllFeatures", x, 0.0))

        for method, features, runtime in method_inputs:
            acc, nmi, ari = evaluate_kmeans(
                features,
                labels,
                n_clusters=n_clusters,
                random_state=args.random_state,
                n_init=args.kmeans_n_init,
            )
            rows.append(
                ExperimentRow(
                    dataset=dataset_name,
                    method=method,
                    top_k=top_k,
                    acc=acc,
                    nmi=nmi,
                    ari=ari,
                    n_samples=x.shape[0],
                    n_features=x.shape[1],
                    n_clusters=n_clusters,
                    runtime_seconds=runtime,
                )
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_summary_csv(rows, output_dir / "summary_results.csv")
    save_latex_table(rows, output_dir / "experiment_table.tex")
    if not args.no_plots:
        plot_summary(rows, output_dir)
    if args.tex:
        generate_latex_report(rows, output_dir, args)
    return rows


def save_summary_csv(rows: Sequence[ExperimentRow], path: str | Path) -> Path:
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(ExperimentRow.__annotations__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)
    return path


def best_rows_by_method(rows: Sequence[ExperimentRow]) -> dict[str, ExperimentRow]:
    best: dict[str, ExperimentRow] = {}
    for row in rows:
        current = best.get(row.method)
        if current is None or row.acc > current.acc:
            best[row.method] = row
    return best


def latex_escape(value: object) -> str:
    text = str(value)
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
    )


def format_metric(value: float) -> str:
    return f"{value:.4f}"


def save_latex_table(rows: Sequence[ExperimentRow], path: str | Path) -> Path:
    path = Path(path)
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{不同特征选择方法在不同特征数下的聚类性能对比}",
        "\\label{tab:clustering_results}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Method & Top-$k$ & ACC & NMI & ARI & Time(s) \\\\",
        "\\midrule",
    ]
    for row in sorted(rows, key=lambda item: (item.method, item.top_k)):
        lines.append(
            f"{latex_escape(row.method)} & {row.top_k} & {format_metric(row.acc)} & "
            f"{format_metric(row.nmi)} & {format_metric(row.ari)} & "
            f"{row.runtime_seconds:.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def plot_summary(rows: Sequence[ExperimentRow], output_dir: str | Path) -> list[Path]:
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    metrics = [("acc", "ACC"), ("nmi", "NMI"), ("ari", "ARI")]
    methods = sorted({row.method for row in rows})
    paths: list[Path] = []

    for attr, label in metrics:
        plt.figure(figsize=(7, 4.5))
        for method in methods:
            method_rows = sorted(
                [row for row in rows if row.method == method],
                key=lambda item: item.top_k,
            )
            xs = [row.top_k for row in method_rows]
            ys = [getattr(row, attr) for row in method_rows]
            plt.plot(xs, ys, marker="o", linewidth=1.8, label=method)
        plt.xlabel("Number of selected features / components")
        plt.ylabel(label)
        plt.title(f"KMeans {label} under Different Top-k Settings")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        path = output_dir / f"topk_{attr}.png"
        plt.savefig(path, dpi=200)
        plt.close()
        paths.append(path)

    return paths


def generate_latex_report(
    rows: Sequence[ExperimentRow],
    output_dir: str | Path,
    args: argparse.Namespace,
) -> Path:
    output_dir = Path(output_dir)
    dataset_name = Path(args.data).stem
    best = best_rows_by_method(rows)
    best_overall = max(rows, key=lambda row: row.acc)
    figure_lines = []
    if not args.no_plots:
        figure_lines = [
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\includegraphics[width=0.8\\linewidth]{topk_acc.png}",
            "\\caption{不同 top-$k$ 下的 ACC 对比}",
            "\\label{fig:topk_acc}",
            "\\end{figure}",
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\includegraphics[width=0.8\\linewidth]{topk_nmi.png}",
            "\\caption{不同 top-$k$ 下的 NMI 对比}",
            "\\label{fig:topk_nmi}",
            "\\end{figure}",
            "\\begin{figure}[htbp]",
            "\\centering",
            "\\includegraphics[width=0.8\\linewidth]{topk_ari.png}",
            "\\caption{不同 top-$k$ 下的 ARI 对比}",
            "\\label{fig:topk_ari}",
            "\\end{figure}",
        ]
    else:
        figure_lines = ["本次运行使用了 \\texttt{--no-plots}，因此报告仅包含数值表格。"]

    lines = [
        "\\documentclass[UTF8]{ctexart}",
        "\\usepackage{amsmath}",
        "\\usepackage{booktabs}",
        "\\usepackage{graphicx}",
        "\\usepackage{geometry}",
        "\\geometry{a4paper, margin=2.5cm}",
        "\\title{基于流形正则化回归的无监督特征选择实验报告}",
        "\\author{ }",
        "\\date{ }",
        "\\begin{document}",
        "\\maketitle",
        "\\begin{abstract}",
        "本文针对无监督高维数据特征选择问题，实现并评估了基于流形正则化回归的特征选择方法。"
        "方法通过图拉普拉斯正则项保持样本局部结构，并利用 $\\ell_{2,1}$ 正则化实现特征级稀疏。"
        "实验使用 KMeans 聚类的 ACC、NMI 和 ARI 作为评价指标，并与 PCA 和 Laplacian Score 基线方法进行对比。",
        "\\end{abstract}",
        "\\section{引言}",
        "高维数据中常包含冗余特征和噪声特征，直接使用全部特征会增加计算成本并影响聚类效果。"
        "在无监督场景下，由于缺少类别标签，特征选择需要依赖数据自身的几何结构。"
        "本文采用流形正则化回归模型，在保持局部邻域结构的同时学习稀疏特征权重。",
        "\\section{方法}",
        "给定数据矩阵 $X \\in \\mathbb{R}^{n \\times d}$，MRFS 的优化目标为",
        "\\begin{equation}",
        "\\min_W \\|XW-F\\|_F^2 + \\alpha \\operatorname{Tr}(W^T X^T L X W) + \\beta \\|W\\|_{2,1}.",
        "\\end{equation}",
        "其中 $F$ 为由图谱嵌入得到的潜在结构表示，$L$ 为图拉普拉斯矩阵。"
        "通过迭代重加权最小二乘法求解 $W$，并根据 $W$ 的行范数对特征进行排序。",
        "\\section{实验设置}",
        f"实验数据集为 {latex_escape(dataset_name)}。"
        f"样本数为 {rows[0].n_samples}，原始特征维度为 {rows[0].n_features}，"
        f"KMeans 聚类簇数为 {rows[0].n_clusters}。"
        f"本文比较的 top-$k$ 设置为 {latex_escape(args.top_k_list)}。",
        "对比方法包括 MRFS、PCA 和 Laplacian Score。评价指标包括聚类准确率 ACC、标准化互信息 NMI 和调整兰德指数 ARI。",
        "\\section{实验结果}",
        "\\input{experiment_table.tex}",
        *figure_lines,
        "\\section{结果分析}",
        f"从 ACC 指标看，最佳结果由 {latex_escape(best_overall.method)} 在 top-$k$={best_overall.top_k} 时取得，"
        f"ACC 为 {format_metric(best_overall.acc)}，NMI 为 {format_metric(best_overall.nmi)}，ARI 为 {format_metric(best_overall.ari)}。"
        "不同 top-$k$ 的结果反映了特征数量对聚类性能的影响：特征过少可能导致信息不足，特征过多则可能引入冗余和噪声。",
        "\\section{结论}",
        "实验表明，基于流形结构和稀疏正则化的特征选择方法可以为无监督聚类任务提供有效的低维特征子集。"
        "后续工作可加入更多数据集、更多基线方法，并进一步分析参数 $\\alpha$ 和 $\\beta$ 对结果的影响。",
        "\\end{document}",
        "",
    ]

    # Keep this short summary in the generated .tex for quick inspection.
    lines.insert(
        lines.index("\\section{结论}"),
        "各方法最佳 ACC 分别为："
        + "；".join(
            f"{latex_escape(method)} top-$k$={row.top_k}, ACC={format_metric(row.acc)}"
            for method, row in sorted(best.items())
        )
        + "。",
    )

    path = output_dir / "report.tex"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run top-k clustering experiments for MRFS.")
    parser.add_argument("--data", default="dataset/Yale.mat", help="Path to a .mat dataset")
    parser.add_argument("--top-k-list", default="10,20,50,100", help="Comma-separated top-k values")
    parser.add_argument("--clusters", type=int, default=0, help="KMeans clusters; 0 means label count")
    parser.add_argument("--neighbors", type=int, default=5, help="k for kNN graph")
    parser.add_argument("--alpha", type=float, default=1.0, help="MRFS manifold regularization")
    parser.add_argument("--beta", type=float, default=0.1, help="MRFS L2,1 sparsity regularization")
    parser.add_argument("--max-iter", type=int, default=100, help="MRFS maximum iterations")
    parser.add_argument("--kmeans-n-init", type=int, default=20, help="KMeans n_init")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--output-dir", default="paper_results", help="Output directory")
    parser.add_argument("--include-all-features", action="store_true", help="Add all-feature baseline")
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG figure generation")
    parser.add_argument("--tex", action="store_true", help="Generate report.tex")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = run_experiments(args)
    output_dir = Path(args.output_dir)
    print(f"summary saved to: {output_dir / 'summary_results.csv'}")
    print(f"latex table saved to: {output_dir / 'experiment_table.tex'}")
    if not args.no_plots:
        print("figures saved to:")
        print(f"  {output_dir / 'topk_acc.png'}")
        print(f"  {output_dir / 'topk_nmi.png'}")
        print(f"  {output_dir / 'topk_ari.png'}")
    if args.tex:
        print(f"latex report saved to: {output_dir / 'report.tex'}")
    best = max(rows, key=lambda row: row.acc)
    print(
        "best ACC: "
        f"{best.method}, top-k={best.top_k}, ACC={best.acc:.4f}, "
        f"NMI={best.nmi:.4f}, ARI={best.ari:.4f}"
    )


if __name__ == "__main__":
    main()
