# 基于多层感知机（MLP）的手写数字图像分类

深度学习课程设计（2026 秋季）
学号：2026439159　姓名：庞雪歌

## 一、项目简介

本项目围绕手写数字识别这一经典图像分类问题，使用多层感知机（MLP，全连接神经网络）
在 scikit-learn 内置 digits 数据集上完成训练与评估，并通过改变隐藏层结构、正则化强度
开展对比实验，分析网络容量与训练成本、分类精度之间的关系。

## 二、环境依赖

* Python 3.12
* scikit-learn 1.4.0
* numpy 1.26.4
* matplotlib 3.11.0

安装依赖：

```bash
pip install scikit-learn numpy matplotlib
```

## 三、数据来源

数据集为 scikit-learn 内置的 `load\_digits` 手写数字数据集：
共 1797 张 8×8 灰度图像，对应数字 0–9 共 10 类，每张图像展平为 64 维特征。
像素取值范围 0–16，实验中归一化到 \[0, 1]；按 8:2 分层划分训练集（1437 张）与
测试集（360 张），随机种子固定为 42，结果可复现。

数据引用：scikit-learn, "Optical recognition of handwritten digits dataset",
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load\_digits.html

## 四、运行方式

在项目根目录下执行：

```bash
python src/mnist\_mlp.py
```

运行后在 `results/` 目录生成：

* `metrics.json`：数据集信息、环境版本、主模型与对比实验指标、混淆矩阵；
* `fig1\_samples.png`：样本图像网格；
* `fig2\_confusion\_matrix.png`：混淆矩阵；
* `fig3\_structure\_compare.png`：不同结构准确率与训练耗时对比；
* `fig4\_loss\_curve.png`：训练损失下降曲线；
* `fig5\_misclassified.png`：误分类样例。

## 五、目录结构

```
dl\_coursework/
├── README.md
├── src/
│   └── mnist\_mlp.py        # 数据加载、模型训练、对比实验与可视化
└── results/
    ├── metrics.json
    ├── fig1\_samples.png
    ├── fig2\_confusion\_matrix.png
    ├── fig3\_structure\_compare.png
    ├── fig4\_loss\_curve.png
    └── fig5\_misclassified.png
```

## 六、主要结果（本机 CPU 实测）

主模型结构：隐藏层 (128, 64)，ReLU 激活，Adam 优化器，L2 正则系数 α=1e-4。

* 测试集准确率：98.06%（360 张测试样本中 7 张误分类）；
* 对比实验中不同结构测试准确率介于 98.06%–98.33%，加宽网络未带来明显精度提升，
训练耗时则随参数量增加而上升。

> 代码与结果可复现；

