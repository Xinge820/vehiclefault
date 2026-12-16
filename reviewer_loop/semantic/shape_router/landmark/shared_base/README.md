# B24 · 任务头的共享 Base 和专家修正

后续 [B25 共享层更新和初始化](../base_rate/README.md)验证了降低学习率和冻结 MLP，并说明共同修正的比例取决于参数如何分配到 Base 与专家。

**建议继续共享，沿用原损失。** 当前模型已有可学习的共用预测路径。普通续训后，关掉专家的全体 C 下降，打开专家的 C 略升。两项变化的车辆配对区间均跨零，无法据此认定共享 MLP 学偏。直接监督 Base 后，完整模型没有改善。

## 同一车辆上的三种预测

- Base 保留共享 MLP、原池化和生存头，关闭 LoRA。
- Mean 在同一辆车上依次强制三位专家，将十个风险 logit 按箱平均后计算生存曲线。仅作拆解，不改变训练或实际派发。
- Full 使用原 Top-1。先于续训的 Anchor、普通联合续训 Plain 和新增候选 BaseAux 分别回放。以下 C 均以负 RMST120 排序。

|模型|全体 Base|全体 Mean|全体 Full|E1 中组 Base|E1 中组 Full|E1 长组 Full|
|---|---:|---:|---:|---:|---:|---:|
|Anchor|0.750628|0.752497|0.752586|0.719519|0.721282|0.786898|
|Plain|0.749767|0.752863|0.752897|0.717340|0.721500|0.785776|
|BaseAux|0.750110|0.752853|0.752877|0.717161|0.721241|0.785603|

**共享路径退步了吗？** Plain 相对 Anchor 的全体 Base C 变化 −0.000861，逐项车辆配对 95% 区间 [−0.002631, +0.000696]。Full C 变化 +0.000310 [−0.001659, +0.002030]。所有可训练层都在更新，Base 含上游和末端头，不能将差异定位到 MLP 本身。

**选专家有多少额外作用？** Plain 的全体 Full 比 Base 高 0.003130，比 Mean 高 0.000034 [−0.000128, +0.000186]。E1 中组 Full 比 Mean 高 0.000253 [−0.000531, +0.001163]。全体已知箱 NLL 六次均优于 Mean，均差 −0.000100，区间 [−0.000226, +0.000022]。没有证明三名专家等效。

**专家共同修正有多大？** 每辆车每个风险箱取三位专家相对 Base 的 logit 改变量。三者均值是共同部分，各自与均值之差为差异部分。按车、箱和专家取均方，两部分正交。逐日程、逐种子求共同部分均方除以总均方，再等权平均。Plain 全体为 95.88%，E1 中组为 94.78%，长组为 97.03%。该比例依赖选定的 Base，衡量的是修正幅度，不能解读成准确率贡献或共享参数比例。

**单独监督能否解决？** BaseAux 相对 Plain 的全体 Base C 六次提高，均差 +0.000343 [−0.000057, +0.000744]。完整预测差 −0.000020 [−0.000280, +0.000267]，E1 中组差 −0.000259 [−0.001236, +0.000675]。BaseAux 全体 IBS 为 0.032167，窗内维修 RMSE 为 58.215，Plain 分别为 0.032153、58.280。对原 TimesNet 的主 C 差 +0.009855，三项同时区间 [−0.001581, +0.021291]，校正 p = 0.111。以上只涉及开发车，不用于证明语言预训练价值或物理分期。没有重训独立专家、冻结 Base 或直接规则对照。

[逐组预测](reports/paths.csv) · [配对区间](reports/paths_paired.csv) · [共同修正](reports/common.csv) · [主比较](reports/paired.csv) · [原始分数](reports/scores.csv)

## 结构和对照

[共享任务层](../../../../../src/models/model_pooling.py)由 256 → 512 → 256 的两层 MLP 构成，含 GELU 和 dropout。三个专家共用这 262,912 个参数和末端 256 → 10 的生存头。对片段 x，记 h = MLP(x)，[实际派发](../../../../../src/models/modules/routerretriver.py)输出 h + 8(hBₑ)Aₑ。每位专家只拥有 8,192 个独立的 rank-16 参数。[车辆级池化](../../../../../scania_revision/scania.py)后用同一个线性头和原偏置得到十个 logit。

**Base 已经存在。** 关掉 LoRA 修正，保留共享 MLP、池化和生存头，就是本文的 Base。原训练通过最终生存损失更新 Base，没有单独要求关闭 LoRA 后也预测准确。这允许两条路径互相补偿。冻结共享 MLP 只能约束该层权重，仍允许上游表示和末端预测头变化。不共享会改变任务头参数与训练样本分配，本轮未拆分或冻结 MLP。

**BaseAux** 在一次前向中复用同一份共享输出、dropout 和池化权重，再过一次原线性头。原路由损失保持不变，原生存损失按完整预测 80%、Base 预测 20% 加权。0.2 是探索设定，没有扫描。直接监督同时会降低 LoRA 所在路径的相对权重，不能把所有变化单独归因于 Base。推理仍只调用一次原 Top-1 网络，无新增参数。

[训练计划](plan.md) · [联合续训](train24.py) · [逐批损失](reports/terms.csv) · [更新量](reports/updates.csv) · [路由混淆](reports/routes.csv) · [强制派发](reports/dispatch.csv)

## 复现

沿用 [B20 协议](../joint/protocol.md) 和 B16 Anchor 起点，种子 42、1、2、3、4、5。固定四套训练日程、批次顺序和 64 步终点，批量 128，AdamW 学习率 10⁻⁵。双流、融合、语义投影、共享 MLP、LoRA、输出头联合更新。冻结 BGE-M3 骨干，保留 Teacher、Top-1 和生存目标。重播 Anchor 与 Plain，核对实际派发及三位专家的逐箱输出。Base 路径另与 LoRA 缩放设零的输出核对。只核对网络输入以后的过程。

三套平移开发日程等权再平均种子。主 C 按负 RMST120 排序。IBS 和窗内维修 RMSE 越低越好。评价时固定 B16 的专家分组，E1 中等历史 13–24 条、长历史 25–32 条。实际预测仍使用各模型各自的路由。车辆配对重抽 1,000 次，无可比对的重复仅对相应指标排除。BaseAux 完整预测对原 TimesNet、Anchor、Plain 的全体主 C 三项同时校正。其他区间均为逐项探索结果，不包含多轮开发选择。未使用独立留出。

公开表格可用 NumPy 和 pandas 运行 `python verify24.py`。完整运行依赖 B20 环境、训练数据和 B16、B20 检查点。仅提交代码与聚合数据。

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
sha256sum -c plan.sha256
python -m unittest test24
python train24.py
python score24.py
python bypass24.py
python common24.py
python verify24.py
```

[预测入口](predict24.py)复用 B13 的历史前缀接口，示例为 `python predict24.py --arm BaseAux --seed 42 --input history.npz --readouts prefix.csv --output result.npz`。
