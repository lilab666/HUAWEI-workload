# main.py
import math
import torch

from context import VRNNCell_V0
from learners_pro import train_context
from data_generator import SyntheticWorkloadDataset


def build_prototype_library(model, dataloader, device):
    """
    遍历训练集，构建原型库：
        H: [N, h_dim]
        Y: [N, 2]  (power, fps)
    """
    model.eval()
    H_list = []
    Y_list = []
    with torch.no_grad():
        for x_seq, y in dataloader:
            x_seq = x_seq.to(device)      # [B, T, x_dim]
            y = y.to(device)              # [B, 2]
            seq = x_seq.permute(1, 0, 2)  # [T, B, x_dim]
            h = model(seq)                # [B, h_dim]  (eval 模式下返回 h)
            H_list.append(h.cpu())
            Y_list.append(y.cpu())
    H = torch.cat(H_list, dim=0)
    Y = torch.cat(Y_list, dim=0)
    return H, Y


def knn_predict_single(h_query, H_proto, Y_proto, return_index: bool = False):
    """
    用 1-NN 在原型库中查找最近邻。
    """
    dists = torch.sum((H_proto - h_query.unsqueeze(0)) ** 2, dim=1)  # [N]
    idx = torch.argmin(dists)
    if return_index:
        return Y_proto[idx], idx.item()
    else:
        return Y_proto[idx]


def evaluate_knn(model, dataset, H_proto, Y_proto, device, desc="[Eval]"):
    """
    在给定数据集上评估 1-NN 的预测效果：
        - 计算 power 和 fps 的 MAE / RMSE
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    model.eval()

    power_errors, fps_errors = [], []
    power_sq_errors, fps_sq_errors = [], []

    with torch.no_grad():
        for x_seq, y_true in loader:
            x_seq = x_seq.to(device)      # [B, T, x_dim]
            y_true = y_true.to(device)    # [B, 2]

            seq = x_seq.permute(1, 0, 2)  # [T, B, x_dim]
            h_batch = model(seq)          # [B, h_dim]

            for i in range(h_batch.size(0)):
                h_query = h_batch[i]      # [h_dim]
                y_gt = y_true[i]          # [2]

                y_pred = knn_predict_single(
                    h_query.cpu(), H_proto, Y_proto, return_index=False
                ).to(device)

                power_errors.append(torch.abs(y_pred[0] - y_gt[0]).item())
                fps_errors.append(torch.abs(y_pred[1] - y_gt[1]).item())

                power_sq_errors.append(((y_pred[0] - y_gt[0]) ** 2).item())
                fps_sq_errors.append(((y_pred[1] - y_gt[1]) ** 2).item())

    power_mae = sum(power_errors) / len(power_errors)
    fps_mae = sum(fps_errors) / len(fps_errors)

    power_rmse = math.sqrt(sum(power_sq_errors) / len(power_sq_errors))
    fps_rmse = math.sqrt(sum(fps_sq_errors) / len(fps_sq_errors))

    print(f"{desc} Power MAE={power_mae:.3f}, RMSE={power_rmse:.3f}")
    print(f"{desc} FPS   MAE={fps_mae:.3f}, RMSE={fps_rmse:.3f}")


def evaluate_train_retrieval_accuracy(model, train_dataset, H_proto, Y_proto, device):
    """
    在训练集上检查 1-NN 是否能“认出自己”：self-neighbor accuracy
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(train_dataset, batch_size=1, shuffle=False)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for i, (x_seq, _) in enumerate(loader):
            x_seq = x_seq.to(device)      # [1, T, x_dim]
            seq = x_seq.permute(1, 0, 2)  # [T, 1, x_dim]
            h = model(seq)[0]             # [h_dim]

            _, idx_pred = knn_predict_single(
                h.cpu(), H_proto, Y_proto, return_index=True
            )

            if idx_pred == i:
                correct += 1
            total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"[Train] 1-NN self-retrieval accuracy = {acc*100:.2f}% "
          f"({correct}/{total})")


def evaluate_regression_head(model, reg_head, dataset, device, desc="[Eval/Head]"):
    """
    评估 supervised 回归头：直接用 reg_head(h_T) 预测 power/fps。
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    model.eval()
    reg_head.eval()

    power_errors, fps_errors = [], []
    power_sq_errors, fps_sq_errors = [], []

    with torch.no_grad():
        for x_seq, y_true in loader:
            x_seq = x_seq.to(device)
            y_true = y_true.to(device)

            seq = x_seq.permute(1, 0, 2)
            h_batch = model(seq)            # [B, h_dim]
            y_pred_batch = reg_head(h_batch)  # [B, 2]

            diff = y_pred_batch - y_true     # [B, 2]
            power_errors.extend(torch.abs(diff[:, 0]).tolist())
            fps_errors.extend(torch.abs(diff[:, 1]).tolist())
            power_sq_errors.extend((diff[:, 0] ** 2).tolist())
            fps_sq_errors.extend((diff[:, 1] ** 2).tolist())

    power_mae = sum(power_errors) / len(power_errors)
    fps_mae = sum(fps_errors) / len(fps_errors)
    power_rmse = math.sqrt(sum(power_sq_errors) / len(power_sq_errors))
    fps_rmse = math.sqrt(sum(fps_sq_errors) / len(fps_sq_errors))

    print(f"{desc} Power MAE={power_mae:.3f}, RMSE={power_rmse:.3f}")
    print(f"{desc} FPS   MAE={fps_mae:.3f}, RMSE={fps_rmse:.3f}")

def brute_force_self_accuracy(model, train_dataset, H_proto, device):
    """
    不用你原本的函数，自己暴力算：
    对每个 i：
        - 重新跑一次 h_i
        - 在 H_proto 中计算每个 j 的距离 d[i,j]
        - 看 argmin 是否等于 i
    """
    model.eval()
    correct = 0
    total = len(train_dataset)

    H_tensor = H_proto.to(device)  # [N, h_dim]

    with torch.no_grad():
        for i in range(total):
            x_seq, _ = train_dataset[i]
            x_seq = x_seq.unsqueeze(1).to(device)       # [T, 1, x_dim]
            h_i = model(x_seq)[0]                       # [h_dim]

            # 计算所有 j 的距离
            dists = torch.sum((H_tensor - h_i.unsqueeze(0))**2, dim=1)  # [N]
            j_star = torch.argmin(dists).item()

            if j_star == i:
                correct += 1

    acc = correct / total
    print(f"[BruteForce] self-retrieval accuracy = {acc*100:.2f}% ({correct}/{total})")

def main():
    # === 超参数设定 ===
    x_dim = 8      # 负载特征维度
    z_dim = 2048     # 隐变量维度
    h_dim = 1024     # belief state / 负载向量维度（适当小一点，避免 collapse）
    seq_len = 10   # 每个样本的时间长度（可以理解为过去 10 个采样）
    num_samples = 2000  # 总样本数

    # 训练/测试划分
    num_train = int(num_samples * 0.8)
    num_test = num_samples - num_train

    full_dataset = SyntheticWorkloadDataset(num_samples=num_samples, seq_len=seq_len)
    train_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [num_train, num_test],
        generator=torch.Generator().manual_seed(0)
    )

    # === 构建模型（VRNN encoder） ===
    model = VRNNCell_V0(x_dim=x_dim, z_dim=z_dim, h_dim=h_dim)

    # === 构建监督回归头：h_T -> (power, fps) ===
    reg_head = torch.nn.Sequential(
        torch.nn.Linear(h_dim, h_dim // 2),
        torch.nn.ReLU(),
        torch.nn.Linear(h_dim // 2, 2),
    )

    # === 训练 VRNN + 回归头 ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    logger = None  # 想用 TensorBoard 的话可以改成 SummaryWriter(...)
    model = train_context(
        model,
        train_dataset,
        num_epochs=20,
        batch_size=64,
        lr=1e-3,
        device=device,
        logger=logger,
        reg_head=reg_head,
        lambda_sup=0.5,
    )

    # === 构建训练集原型库（仍然基于 h_T + 真实标签） ===
    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    H_proto, Y_proto = build_prototype_library(model.to(device), train_loader, device)
    print(f"Prototype library built: H={H_proto.shape}, Y={Y_proto.shape}")

    # === 在测试集上评估 1-NN 回归性能 ===
    evaluate_knn(model.to(device), test_dataset, H_proto, Y_proto, device, desc="[Eval/Test-KNN]")

    # === 在训练集上检查 1-NN 能不能“认出自己” ===
    # evaluate_train_retrieval_accuracy(model.to(device), train_dataset, H_proto, Y_proto, device)
    # brute_force_self_accuracy(model.to(device), train_dataset, H_proto, device)


    # === 在测试集上评估监督回归头的性能 ===
    evaluate_regression_head(model.to(device), reg_head.to(device), test_dataset, device)

    # === 额外：拿一条样本看看编码向量 ===
    model.eval()
    x_example, y_example = full_dataset[0]
    with torch.no_grad():
        x_example = x_example.unsqueeze(1).to(device)  # [T, 1, x_dim]
        h_example = model(x_example)                  # [1, h_dim]
    print("Example encoded meta-state h shape:", h_example.shape)
    print("Example label (power, fps):", y_example)


if __name__ == "__main__":
    main()
