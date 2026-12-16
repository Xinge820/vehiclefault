import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sksurv.metrics import concordance_index_censored, integrated_brier_score, brier_score

# 1. 导入你的模型类 (假设在 models 文件夹下)
from src.model import ScaniaFaultModel

# 2. 导入你的 Dataset (假设在 data_loader 文件夹下)
from src.data.preprocess_scania4class import (
    ScaniaTransformerPreprocessor,
    rul_to_class_scalar,
)

# 3. 超参数设置 (需与训练时一致)
INPUT_DIM = 25  # 你的特征数量
HIDDEN_DIM = 64
LAYERS_RNN = 2
MAX_LEN = 30  # 你的时间序列长度


# ==========================================
# 核心评估函数
# ==========================================
def evaluate_model(model, test_loader, device, train_outcomes=None):
    model.eval()

    # 存储所有结果
    all_risks = []  # 预测的风险分数 (用于 C-index)
    all_surv_probs = []  # 预测的生存概率曲线 (用于 Brier Score)
    all_times = []  # 真实时间
    all_events = []  # 真实事件 (0=删失, 1=故障)

    print("正在进行推理...")
    with torch.no_grad():
        for batch in test_loader:
            # 假设你的 Dataset 返回: (数据, 时间, 事件)
            # 根据你的实际情况调整
            x, t, e = batch
            x = x.to(device)

            # 模型前向传播
            # DeepHit 返回: (longitudinal, [pmf_outcomes])
            _, predictions = model(x)

            # predictions 是一个列表，通常取第一个 (风险竞争时会有多个)
            pmf = predictions[0]  # Shape: [Batch, Time_Bins]

            # ====================================================
            # 关键转换: PMF (概率质量) -> Survival (生存函数)
            # S(t) = 1 - sum(P(0)...P(t))
            # ====================================================
            cdf = torch.cumsum(pmf, dim=1)  # 累积故障概率
            surv = 1.0 - cdf  # 生存概率 S(t)

            # 计算风险分数 (用于 C-index)
            # 风险越高，寿命越短。通常取最后时刻的累积故障率，或者 1 - sum(surv)
            risk = cdf[:, -1]

            # 收集数据
            all_risks.append(risk.cpu().numpy())
            all_surv_probs.append(surv.cpu().numpy())
            all_times.append(t.cpu().numpy())
            all_events.append(e.cpu().numpy())

    # 拼接数据
    all_risks = np.concatenate(all_risks)
    all_surv_probs = np.concatenate(all_surv_probs)
    all_times = np.concatenate(all_times)
    all_events = np.concatenate(all_events).astype(bool)  # sksurv 需要 boolean 事件

    print(f"推理完成。样本数: {len(all_risks)}")

    # ====================================================
    # 指标 1: C-index (区分度)
    # ====================================================
    c_index = concordance_index_censored(all_events, all_times, all_risks)[0]
    print(f"\n✅ [C-index]: {c_index:.4f}")

    # ====================================================
    # 指标 2: Brier Score (校准度)
    # ====================================================
    # sksurv 需要结构化数组
    y_test = np.array([(e, t) for e, t in zip(all_events, all_times)], dtype=[('e', bool), ('t', float)])

    # 只要当提供了训练集标签 (用于计算删失分布 IPCW) 时才算 IBS
    if train_outcomes is not None:
        # 获取模型预测的时间网格 (假设是 0 到 max_time)
        times_grid = np.arange(all_surv_probs.shape[1])

        # 限制评估时间点 (必须在测试集的时间范围内)
        min_t, max_t = all_times.min(), all_times.max()
        eval_times = times_grid[(times_grid >= min_t) & (times_grid < max_t)]

        # 截取对应的预测概率列
        surv_preds_at_eval = all_surv_probs[:, eval_times.astype(int)]

        try:
            ibs = integrated_brier_score(train_outcomes, y_test, surv_preds_at_eval, eval_times)
            print(f"✅ [IBS (Integrated Brier Score)]: {ibs:.4f} (越低越好)")
        except Exception as e:
            print(f"⚠️ 无法计算 IBS: {e}")
            print("提示: 确保评估时间点在训练集的时间范围内")

    # ====================================================
    # 指标 3: 简易 Scania 业务成本 (Cost Analysis)
    # ====================================================
    # 假设:
    # FP (没坏说坏了): 检查费 50
    # FN (坏了没预测到): 拖车费 500
    COST_CHECK = 50
    COST_BREAKDOWN = 500

    # 简单策略: 如果风险 > 0.5 就报警
    predictions_binary = all_risks > 0.5

    fp = np.sum((predictions_binary == 1) & (all_events == 0))
    fn = np.sum((predictions_binary == 0) & (all_events == 1))

    total_cost = fp * COST_CHECK + fn * COST_BREAKDOWN
    print(f"\n💰 [Business Cost]: {total_cost} (FP={fp}, FN={fn})")

    return c_index, all_risks, all_events


# ==========================================
# 主程序
# ==========================================
if __name__ == "__main__":
    # 1. 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. 加载数据
    # 注意: 为了计算 IBS，我们需要训练集的统计信息 (train_dataset)
    # 如果你不想算 IBS，train_dataset 可以设为 None
    print("Loading Data...")

    # ⚠️ 请替换为你真实的数据路径
    test_dataset = ScaniaSurvivalDataset('data/test_set.csv', mode='test')
    # train_dataset = ScaniaSurvivalDataset('data/train_set.csv', mode='train')

    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    # 构造 IBS 需要的训练集结构化标签 (如果不需要 IBS 可注释掉)
    # train_y = np.array([(e, t) for e, t in zip(train_dataset.events, train_dataset.times)], dtype=[('e', bool), ('t', float)])
    train_y = None  # 暂时设为 None 方便你先跑通

    # 3. 加载模型
    print("Loading Model...")
    model = DynamicDeepHitTorch(INPUT_DIM, 30, [HIDDEN_DIM] * LAYERS_RNN, HIDDEN_DIM).to(device)

    # ⚠️ 加载你的权重文件
    checkpoint_path = "checkpoints/scania_best_model.pt"
    try:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print("权重加载成功！")
    except FileNotFoundError:
        print("❌ 找不到权重文件，请检查路径！")
        exit()

    # 4. 运行评估
    evaluate_model(model, test_loader, device, train_outcomes=train_y)