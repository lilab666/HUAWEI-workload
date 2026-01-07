# Huawei Workload Power/FPS Demo

生成/匹配/推测华为设备负载的功耗与帧率的工程化示例。包含数据模拟、特征编码（VRNN / LSTM）、向量匹配（KNN/质心/KMeans）、训练与离线推理脚本，以及可配置的 SupCon/CE 损失和可选 KMeans 交替伪标签。

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 训练（默认 VRNN + KMeans + SupCon）
python -m workload.scripts.train --data-dir data --ckpt-dir checkpoints

# 推理评测（读取已有 ckpt 和 matcher/kmeans）
python -m workload.scripts.test --data-dir data --ckpt-dir checkpoints
```

常用参数：
- `--encoder-type vrnn|lstm` 选择编码器
- `--matcher-type brute_force|centroid|kmeans` 选择向量匹配器
- `--loss-type ce|supcon|hybrid` 任务损失
- `--kmeans-alt` 开启/关闭 DeepCluster 式交替 KMeans（仅 matcher=kmeans 时有效）
- 其它超参如 `--window-size`、`--batch-size`、`--epochs`、`--z-dim`、`--h-dim` 等

训练结束会在 `result/` 下生成一份带时间戳的评测 JSON，并在 `checkpoints/` 下保存 `vrnn_last.pt`、`vrnn_best.pt`、`kmeans.pt`。

## 项目结构

- `workload/common/config.py`：全局配置、场景特征范围、默认开关（编码器/匹配器/损失/KMeans 交替等）。
- `workload/data/`
  - `generator.py`：合成 5 个场景的数据，CSV 结构为 7 个特征 + power/fps，路径 `data/{scene}/{id}.csv`。
  - `loader.py`：读全量 CSV，按窗口左填充切片，返回 `WorkloadDataset`（窗口、场景标签、原始末步特征、power/fps）。
- `workload/formulas/`：功耗/帧率白盒公式抽象（`PowerFpsFormula`）和每个场景系数。
- `workload/encoders/`
  - `vrnn_encoder.py`：变分 RNN 序列编码器，输出 embedding + recon/KL。
  - `lstm_encoder.py`：多层双向 LSTM 编码器，池化 + 投影输出 embedding。
  - `base.py`：编码器接口。
- `workload/matchers/`：向量匹配策略
  - `brute_force.py`：1-NN
  - `centroid.py`：场景质心
  - `kmeans.py`：KMeans 聚类 + 簇多数投票
- `workload/train/`
  - `trainer.py`：训练循环，支持 CE/SupCon/Hybrid、可选 KMeans 交替伪标签，训练中保存 last/best ckpt，结束自动加载 best。
  - `checkpoint.py`：模型/匹配器保存与加载。
- `workload/scripts/`
  - `train.py`：端到端训练脚本（含评测、结果 JSON 落盘）。
  - `test.py`：纯评测脚本，加载已有 ckpt/matcher 后跑全量数据。
  - `single.py`：单样本推理脚本，可自动生成数据、加载 ckpt/kmeans 后对一组窗口输出预测场景/功耗/帧率及相对误差。
  - `__init__.py` 占位。

## 数据与评估

- 数据生成：`generator.py` 依据场景特征范围采样序列，并用白盒公式生成对应 power/fps。
- 评估指标：场景匹配准确率、power/fps 的 MSE（原始物理量，不归一化）。
- 训练/测试：默认使用全量数据各自评估；可调整窗口长度、批大小等。

## 配置与切换

- 通过 CLI 或 `common/config.py` 默认值切换编码器/匹配器/损失。
- KMeans 交替（DeepCluster 风格）仅在 matcher=kmeans 且 `--kmeans-alt` 时启用；否则 KMeans 在训练完的 embedding 上离线拟合一次并可保存 `kmeans.pt`。
- 结果与模型：
  - 模型：`checkpoints/vrnn_last.pt`、`vrnn_best.pt`（best 按训练 loss），`kmeans.pt`（当使用 KMeans）。
  - 结果：`result/{timestamp}_enc-..._match-..._loss-....json` 包含 train/test 指标与运行参数。

## 依赖

- `torch`
- `numpy`

## 运行示例

```bash
# VRNN + KMeans + Hybrid
python -m workload.scripts.train --encoder-type vrnn --matcher-type kmeans --loss-type hybrid

# LSTM + 质心 + CE，窗口 5，批 128
python -m workload.scripts.train --encoder-type lstm --matcher-type centroid --loss-type ce --batch-size 128

# 评测已有模型（使用保存的 kmeans）
python -m workload.scripts.test --encoder-type vrnn --matcher-type kmeans --ckpt-dir checkpoints
```
