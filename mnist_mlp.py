"""
基于多层感知机（MLP）的手写数字图像分类
深度学习课程设计 2026 秋季

数据集：scikit-learn 内置 digits（1797 张 8x8 手写数字图像，10 类）
运行方式：
    pip install scikit-learn numpy matplotlib
    python src/mnist_mlp.py

输出：results/ 目录下的指标文件 metrics.json 与结果图表。
"""

import json
import time
import platform

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 固定随机种子，保证结果可复现
RANDOM_STATE = 42
RESULTS_DIR = "results"


def load_data():
    """加载 digits 数据集并归一化到 [0,1]，按 8:2 分层划分训练/测试集。"""
    digits = load_digits()
    X = digits.data.astype(np.float64) / 16.0  # 像素原值 0~16，归一化到 0~1
    y = digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    return digits, X_train, X_test, y_train, y_test


def train_model(hidden_layer_sizes, alpha=1e-4, solver="adam", max_iter=500):
    """训练一个指定结构的 MLP，返回模型、测试准确率与训练耗时（秒）。"""
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver=solver,
        alpha=alpha,
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
        early_stopping=False,
        verbose=False,
    )
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    return model, acc, train_time, y_pred


def plot_sample_grid(digits, path):
    """绘制前 25 张样本及其真实标签。"""
    fig, axes = plt.subplots(5, 5, figsize=(6, 6))
    for ax, img, label in zip(axes.ravel(), digits.images, digits.target):
        ax.imshow(img, cmap="gray")
        ax.set_title(str(label), fontsize=9)
        ax.axis("off")
    fig.suptitle("Sample handwritten digits (8x8)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y_test, y_pred, path):
    """绘制混淆矩阵热力图。"""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_compare(results, path):
    """对比不同网络结构的测试准确率与训练耗时。"""
    names = [r["name"] for r in results]
    accs = [r["test_accuracy"] * 100 for r in results]
    times = [r["train_time_s"] for r in results]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    bars = ax1.bar(names, accs, color="#4C78A8", alpha=0.85, label="Accuracy (%)")
    ax1.set_ylim(min(accs) - 2, 101)
    ax1.set_ylabel("Test accuracy (%)")
    ax1.set_title("Accuracy and training time by network structure")
    for bar, acc in zip(bars, accs):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                 f"{acc:.2f}", ha="center", fontsize=9)

    ax2 = ax1.twinx()
    ax2.plot(names, times, color="#E45756", marker="o", label="Training time (s)")
    ax2.set_ylabel("Training time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_loss_curve(model, path):
    """绘制主模型迭代过程中的损失下降曲线。"""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(model.loss_curve_, color="#4C78A8")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training loss")
    ax.set_title("Training loss curve")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_misclassified(X_test, y_test, y_pred, path, limit=8):
    """展示被误分类的样本：真实标签 / 预测标签。"""
    wrong = np.where(y_test != y_pred)[0][:limit]
    if len(wrong) == 0:
        return
    cols = 4
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7, 2.2 * rows))
    axes = np.array(axes).ravel()
    for ax, idx in zip(axes, wrong):
        ax.imshow(X_test[idx].reshape(8, 8), cmap="gray")
        ax.set_title(f"true {y_test[idx]} / pred {y_pred[idx]}", fontsize=8)
        ax.axis("off")
    for ax in axes[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Misclassified samples", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    digits, X_train, X_test, y_train, y_test = load_data()
    print(f"训练集样本: {X_train.shape[0]}  测试集样本: {X_test.shape[0]}  特征维度: {X_train.shape[1]}")

    # 主模型：双层全连接 MLP
    main_model, main_acc, main_time, main_pred = train_model((128, 64))
    report = classification_report(y_test, main_pred, output_dict=True)
    cm = confusion_matrix(y_test, main_pred)
    print(f"\n主模型测试准确率: {main_acc * 100:.2f}%  训练耗时: {main_time:.2f}s")
    print(classification_report(y_test, main_pred))

    # 对比实验：不同隐藏层结构
    configs = [
        ("64", (64,)),
        ("128-64", (128, 64)),
        ("256-128", (256, 128)),
    ]
    compare = []
    for name, sizes in configs:
        _, acc, t, _ = train_model(sizes)
        compare.append({
            "name": name,
            "hidden_layer_sizes": list(sizes),
            "test_accuracy": round(float(acc), 4),
            "train_time_s": round(float(t), 3),
        })
        print(f"{name:18s} 准确率 {acc * 100:.2f}%  耗时 {t:.2f}s")

    # 正则化对比：主模型不同 alpha
    _, acc_reg_strong, t_reg, _ = train_model((128, 64), alpha=1e-2)
    compare.append({
        "name": "128-64 (alpha=1e-2)",
        "hidden_layer_sizes": [128, 64],
        "test_accuracy": round(float(acc_reg_strong), 4),
        "train_time_s": round(float(t_reg), 3),
        "note": "更强 L2 正则",
    })

    # 生成图表
    plot_sample_grid(digits, f"{RESULTS_DIR}/fig1_samples.png")
    plot_confusion(y_test, main_pred, f"{RESULTS_DIR}/fig2_confusion_matrix.png")
    plot_compare(compare, f"{RESULTS_DIR}/fig3_structure_compare.png")
    plot_loss_curve(main_model, f"{RESULTS_DIR}/fig4_loss_curve.png")
    plot_misclassified(X_test, y_test, main_pred, f"{RESULTS_DIR}/fig5_misclassified.png")

    # 保存指标
    metrics = {
        "dataset": {
            "name": "scikit-learn digits",
            "total_samples": int(digits.target.shape[0]),
            "feature_dim": int(digits.data.shape[1]),
            "classes": 10,
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
            "split": "8:2, stratified, random_state=42",
            "normalization": "pixel values divided by 16, scaled to [0,1]",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
        },
        "main_model": {
            "hidden_layer_sizes": [128, 64],
            "activation": "relu",
            "solver": "adam",
            "alpha": 1e-4,
            "test_accuracy": round(float(main_acc), 4),
            "train_time_s": round(float(main_time), 3),
            "n_iter": int(main_model.n_iter_),
            "per_class": {
                str(k): {
                    "precision": round(v["precision"], 4),
                    "recall": round(v["recall"], 4),
                    "f1": round(v["f1-score"], 4),
                    "support": int(v["support"]),
                }
                for k, v in report.items() if k.isdigit()
            },
        },
        "comparison": compare,
        "confusion_matrix": cm.tolist(),
    }
    with open(f"{RESULTS_DIR}/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存到 {RESULTS_DIR}/")
