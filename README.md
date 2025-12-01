HUAWEI-workload: 真实终端负载向量 + 原型相似度匹配（实验版）
====================================================

这份小工程对应的就是我们在华为项目里讲的那条完整思路：

- 面向「真实终端 workload」的负载建模；
- 输入是**真实系统里会采的那 8 个特征**（频率 / 利用率 / 温度等）的时间序列（滑窗）；
- 用 VRNN 把这段滑窗编码成一个 d 维向量 h_t，作为「负载向量 / meta-state」；
- 离线建原型库：每个原型是 (h_j, power_j, fps_j)；
- 在线通过「向量距离 = 相似度」做 1-NN 匹配，输出当前窗口的功耗和帧率。

当前代码里唯一“不是从真机采上来的”部分只有：**数值样本是 SyntheticWorkloadDataset 生成的**。  
但：
- 特征维度、字段含义和后续要采的真实 workload 一致；
- 功耗 / FPS 的依赖关系是按真实 SoC 的直觉去设计的函数形式；
- 模型结构、训练流程、原型库接口和在线匹配逻辑，都是按「真实项目」来搭的。

也就是说：**这是一个针对真实终端 workload 的完整原型系统，目前只是在合成数据上跑实验。**

------------------------------------------------
1. 项目目标和当前实现
------------------------------------------------

1.1 目标（和对华为汇报一致）

- 把终端一段时间内的负载行为压缩成一个「负载向量」 h_t；
- 用少量典型原型 + 相似度匹配来估计当前功耗 / 帧率；
- 后续基于这一层，再去做 DVFS / 带宽调度策略。

公式上可以理解为：

1. 输入窗口：
    - x_t = [f_cpu, f_gpu, f_ddr, util_cpu, util_gpu, util_bw, temp_cpu, temp_gpu] ∈ R^8
    - 滑窗长度为 T，窗口样本记为 X = (x_1, ..., x_T)

2. VRNN 编码：
    - X → VRNN → h_T ∈ R^{h_dim}
    - h_T 视为这个窗口的「meta-state / 负载向量」

3. 原型库：
    - 离线收集大量 (h_j, power_j, fps_j)
    - 形成 H_proto ∈ R^{N×h_dim}，Y_proto ∈ R^{N×2}

4. 在线相似度匹配（当前代码已经实现）：
    - 对当前窗口算出 h_query
    - 计算所有原型的欧氏距离平方：
      d_j^2 = || h_query - h_j ||_2^2
    - 找到最近的原型：
      j* = argmin_j d_j^2
    - 输出：
      (power_pred, fps_pred) = Y_proto[j*]

这就是我们 PPT 里说的「用负载向量在原型库里查表」，本工程已经把这套流程代码化了。

1.2 现在的数据情况

- 数据类叫 `SyntheticWorkloadDataset`，作用是：
    - 生成与真实场景**同形态**的数据：每个样本是一段 T×8 的滑窗特征；
    - 用一个可控的函数生成 (power, fps) 标签，模拟真实设备的响应关系；
- 这让我们在没有实机 trace 的时候，就能先验证：
    - VRNN 是否能稳定收敛；
    - 负载向量 h 的维度 / 分布是否合理；
    - 原型库 + 1-NN 匹配的 MAE / RMSE 大致在什么量级。

后续接入真实 workload 时，只需要把 SyntheticWorkloadDataset 换成「真实采样的 Dataset」，接口不变。

------------------------------------------------
2. 代码结构
------------------------------------------------

当前工程的主要文件：

- `main.py`
- `context.py`
- `learners_pro.py`
- `data_generator.py`（或等价文件名，里面实现 SyntheticWorkloadDataset）

2.1 main.py

主要职责：

1. 配置超参数

    - `x_dim = 8`：特征维度，对应真实终端采的 8 个指标；
    - `z_dim`：VRNN 里每个时间步的 latent 维度；
    - `h_dim`：负载向量维度（比如 64 / 256 / 1024）；
    - `seq_len`：滑窗长度 T（例如 10 个采样点）；
    - `num_samples`：当前实验中使用的样本数（例如 2000）。

2. 构建数据集和划分 train/test

    - 实例化 `SyntheticWorkloadDataset(num_samples, seq_len)`；
    - 按 8:2 划分训练集和测试集：
        - `train_dataset`, `test_dataset`

3. 构建模型和回归头

    - `model = VRNNCell_V0(x_dim, z_dim, h_dim)`
    - 额外构建一个回归头 `reg_head(h_T) -> (power, fps)`（训练辅助用）

4. 调用 `train_context` 进行训练

    - 在训练集中反复迭代，最小化：
        - 重建误差（把 x_t 重建成 \hat{x}_t）
        - KL 正则（q(z_t|·) 靠近 p(z_t|·)）
        - 加权的监督误差（h_T 预测的功耗 / 帧率尽量贴近标签）

5. 训练后构建原型库

    - 用训练好的 VRNN 对训练集所有样本编码：
        - 得到 H_proto: 所有 h_j 堆成的矩阵；
        - 对应的 Y_proto: 所有 (power_j, fps_j)；
    - 这些一起组成「原型库」。

6. 评估阶段

    - 在测试集上：
        - 用 1-NN（欧氏距离最小）做预测，打印 MAE / RMSE：
            - `[Eval/Test-KNN] Power MAE=..., RMSE=...`
            - `[Eval/Test-KNN] FPS   MAE=..., RMSE=...`
    - 在训练集上：
        - 可以做 self-retrieval 检查，看 embedding 空间里 1-NN 能不能“认出自己”（更多是分析用）。
    - 同时也评估回归头：
        - `[Eval/Head] Power/FPS MAE/RMSE`，作为另一种预测路径的对比。

2.2 context.py — VRNNCell_V0

`VRNNCell_V0` 负责把 `[T, B, x_dim]` 的序列映射成：

- 训练模式：返回 (recon_loss, kld_loss)；
- eval 模式：返回最后时刻的 h_T，形状 `[B, h_dim]`。

内部结构包括：

- `phi_x`：x_t → h_dim
- `phi_z`：z_t → h_dim
- `encoder` + `enc_mean` + `enc_std`：q(z_t | x_t, h_{t-1})
- `prior` + `prior_mean` + `prior_std`：p(z_t | h_{t-1})
- `decoder` + `dec_mean`：p(x_t | z_t, h_{t-1})
- `rnn = nn.GRUCell(2 * h_dim, h_dim)`：更新 hidden state h_t

forward 逻辑简述：

- 初始化 h_0 = 0；
- 对 t = 1...T：
    - 通过 encoder 得到 q(z_t | x_t, h_{t-1})；
    - 采样 z_t（重参数 trick）并映射到 phi_z；
    - 把 [phi_x_t, phi_z_t] 喂给 GRUCell 得到新的 h_t；
    - 再通过 prior, decoder 算 KL 和重建误差；
- 如果在训练模式：累加所有 t 的 recon/kld，返回总和；
- 如果在 eval 模式：不算 loss，只返回最后一个 h_T 作为该窗口的负载向量。

2.3 learners_pro.py — train_context

`train_context` 负责：

- 把 `dataset` 包装成 DataLoader（batch 输出 [B, T, x_dim]）；
- 把 batch permute 成 `[T, B, x_dim]` 喂给 VRNN；
- 调用 VRNN 得到 recon_loss, kld_loss；
- 如果外部传入了 reg_head 和 lambda_sup：
    - 再用 h_T 通过 reg_head 预测 (power, fps)，算 supervised loss；
    - 总 loss = recon + kld + lambda_sup * sup_loss；
- 反向传播 + optimizer.step，打印每个 epoch 的 loss。

------------------------------------------------
3. 环境依赖与运行方式
------------------------------------------------

3.1 环境建议

- Python：3.9 / 3.10 更稳；
- PyTorch：>= 1.12 或 2.x；
    - 无 GPU 也可以跑，有 CUDA 会自动用 GPU；
- 可选：TensorBoard 用来看训练曲线。

3.2 安装（示例）

- 按官方文档选择合适的命令，此处给一个 CPU 版示例：

  pip install torch torchvision torchaudio

- TensorBoard（可选）：

  pip install tensorboard

3.3 运行

在项目根目录执行：

python main.py

你会看到类似输出：

Using device: cuda
[Epoch 1/20] recon=..., kld=..., sup=..., total=...
...
Prototype library built: H=torch.Size([...]), Y=torch.Size([...])
[Eval/Test-KNN] Power MAE=..., RMSE=...
[Eval/Test-KNN] FPS   MAE=..., RMSE=...
[Eval/Head] Power MAE=..., RMSE=...
[Eval/Head] FPS   MAE=..., RMSE=...
Example encoded meta-state h shape: torch.Size([1, h_dim])
Example label (power, fps): tensor([...])
Example pred  (power, fps): tensor([...])

