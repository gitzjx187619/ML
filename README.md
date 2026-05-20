# MRFS 无监督特征选择实验

本项目实现了基于流形正则化回归的无监督特征选择方法 MRFS（Manifold-Regularized Regression-based Feature Selection），并提供聚类评价、基线对比、实验表格和小论文 LaTeX 模板。

## 项目结构

```text
.
├── dataset/                    # .mat 数据集
├── mrfs_feature_selection.py   # MRFS 算法与单次运行可视化
├── run_experiments.py          # 多数据集/多 top-k 对比实验
├── tune_experiments.py         # 参数搜索脚本
├── optimize_accuracy.py        # 更强的聚类/分类 ACC 搜索脚本
├── course_paper.tex            # 小论文 LaTeX 文件
├── requirements.txt            # 依赖
└── README.md
```

## 环境安装

建议使用 Python 3.9+。

```powershell
pip install -r requirements.txt
```

依赖包括 `numpy`、`scipy`、`matplotlib`、`scikit-learn`。

## 单次运行 MRFS

```powershell
python mrfs_feature_selection.py --data dataset/Yale.mat --top-k 50 --clusters 10 --alpha 1.0 --beta 0.1 --output-dir results
```

输出包括：

- `metrics.csv`
- `selected_features.txt`
- `objective_convergence.png`
- `objective_terms.png`
- `feature_scores.png`
- `relative_change.png`

## 批量实验

对一个数据集运行 MRFS、PCA、Laplacian Score 和 AllFeatures 对比：

```powershell
python run_experiments.py --data dataset/Yale.mat --top-k-list 10,20,50,100 --include-all-features --tex --output-dir paper_results/Yale
```

输出包括：

- `summary_results.csv`
- `experiment_table.tex`
- `report.tex`
- `topk_acc.png`
- `topk_nmi.png`
- `topk_ari.png`

## 参数搜索

```powershell
python tune_experiments.py --data dataset/Yale.mat --top-k-list 10,20,50,100,200 --alpha-list 0.01,0.1,1,10 --beta-list 0.001,0.01,0.1,1 --neighbor-list 5,10,15 --output-dir tuned_results
```

参数搜索会生成：

- `tuning_results.csv`
- `best_tuning_results.csv`

注意：参数搜索使用标签选择最佳实验配置，因此适合写作“参数分析”，不应表述为完全无标签模型选择。

## 更高 ACC 的优化实验

如果希望尽可能提高 ACC，可以运行：

```powershell
python optimize_accuracy.py --dataset-dir dataset --output-dir optimized_results
```

该脚本会搜索多种预处理、PCA 表示、KMeans、GMM、层次聚类、谱聚类，并额外生成监督分类验证结果。输出包括：

- `optimized_results/all_optimized_clustering.csv`
- `optimized_results/all_classification_accuracy.csv`
- `optimized_results/optimized_acc_table.tex`
- `optimized_results/best_clustering_acc.png`
- `optimized_results/best_classification_accuracy.png`

注意：该脚本会用标签选择最佳配置，适合写成“调优后结果”或“分类验证结果”，不要表述为完全无标签模型选择。

## 小论文

小论文文件为：

```text
course_paper.tex
```

使用 XeLaTeX 编译：

```powershell
xelatex course_paper.tex
```

论文中的 Git 仓库链接目前是占位符：

```text
https://github.com/your-name/your-repository
```

上传仓库后，把 `course_paper.tex` 中的占位链接替换为真实仓库地址。

## 数据集说明

当前 `dataset/` 中包含：

- `JAFFE.mat`
- `lung.mat`
- `MNIST.mat`
- `TOX_171.mat`
- `Yale.mat`

代码默认读取 `.mat` 文件中的 `fea` 作为特征矩阵，`gnd` 作为标签向量。标签仅用于最终计算 ACC、NMI、ARI，不参与 MRFS 无监督特征选择训练。

## Git 提交建议

建议提交：

- 源码：`*.py`
- 小论文：`course_paper.tex`
- 说明文档：`README.md`
- 依赖：`requirements.txt`
- 数据集：如课程要求允许上传，可提交 `dataset/`

不建议提交：

- `results/`
- `paper_results/`
- `tuned_results/`
- `__pycache__/`
- `.idea/`
- LaTeX 编译中间文件
