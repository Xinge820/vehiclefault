# 五个数据集的对比实验脚本

## Scania 随机检查时点实验

[投稿表 3 同划分补跑](reviewer_loop/landmarks/r2_07/README.md)另列末次记录场景。按公式 B 排序，三种子 Dynamic-DeepHit 的 C-index 为 0.96074，SGS-MoE 投稿权重回放为 0.95357，差异未达显著。维修车恒零预测的时间误差低于五个训练模型。与下方随机检查时点开发验证分开报告。

[R2-07 神经生存基线](reviewer_loop/landmarks/r2_07/README.md)按 B10 配置重训六个种子。DeepSurv、DeepHit、Dynamic-DeepHit 的主 C 分别为 0.74825、0.73803、0.74316，SGS-MoE B10 为 0.74996。三项配对比较校正后均未达显著。固定年龄 100 的 S1 结果另表列出。

[R5.4c 时域上界核验](reviewer_loop/horizon_boundary/README.md)核对 12 份历史预处理器。总时长在 510 以内，补上行政性右删失规则后，23,550 辆车的时间、事件和分箱均不变。按检查后 120 步预测的实验另列。

[B26 共同风险监督与 TimesNet 同批次续训](reviewer_loop/semantic/shape_router/landmark/base_target/README.md)六种子主候选 C 为 0.75269，原 TimesNet 为 0.74302，七项校正 p = 0.134。两种模型增加辅助监督后中组先维修方向均下降。保留原实现。

[B25 共享任务层的学习率与专家分工](reviewer_loop/semantic/shape_router/landmark/base_rate/README.md)以六个种子检验降低学习率、冻结 MLP，并单列将专家共同修正移入 Base 的初始化。前两种设置全体 C 为 0.75281、0.75280，普通续训为 0.75290。两种设置的 IBS 均改善，窗内维修时间 RMSE 均增加。

[B24 共享任务头和专家修正](reviewer_loop/semantic/shape_router/landmark/shared_base/README.md)六种子对照。直接监督 Base 后全体 Base C 比普通续训高 0.000343，完整预测 C 低 0.000020。保留共享层和原损失。

[B23 同组内维修排序和语义调制](reviewer_loop/semantic/shape_router/landmark/risk_alignment/README.md)在原拼接、FiLM 上分别验证一条训练期排序约束。六种子 RankFiLM 全体 C 为 0.75332，TimesNet 为 0.74302，九项校正 p = 0.184。相对 FiLM，E1 中组 99.3% 的窗口预测时间提前，组内 C 未提高。保留默认实现。

[B22 语义调制与片段门控](reviewer_loop/semantic/shape_router/landmark/modulation/README.md)六种子 FiLM 主 C 为 0.75328，原 TimesNet 为 0.74302，七项校正 p = 0.147。相对同预算普通续训高 0.00038。片段门控未进一步提高主 C，E1 中等历史组内排序仍未改善。保留原融合。

[B21 语义与时序融合](reviewer_loop/semantic/shape_router/landmark/fusion/README.md)固定专家后，组内交换车辆语义向量只改变约 0.08% 可比车对的排序得分。放大车间语义差异后，六种子全体 C 为 0.75289，普通联合续训为 0.75290。保留原融合。

[B20 端到端联合续训和专家梯度协调](reviewer_loop/semantic/shape_router/landmark/joint/README.md)从六套 B16 权重出发，更新双流、共享层、语义投影、LoRA 和生存头。主方案全体 C 为 0.75284，原 TimesNet 为 0.74302，三项校正 p = 0.124。共享梯度冲突减少，E1 中等历史组内排序未稳定改善。保留 B16。

[B19 共享层保留 E1 中等历史风险](reviewer_loop/semantic/shape_router/landmark/encoding/README.md)六种子主 C 为 0.75281，原 TimesNet 为 0.74302，校正 p = 0.096。共享末层仍能读出维修信息。接回隐层方向未能同时改善中等历史与长历史先维修的排序。保留 B16。

[B18 中等历史先维修的排序诊断](reviewer_loop/semantic/shape_router/landmark/medium/README.md)显示，61,400 次车对比较中只有 38 辆不同的较早维修车。六种子主方案 C 为 0.75289，原 TimesNet 为 0.74302，校正 p = 0.087。12 种 E1 更新均未同时改善两个方向。保留 B16。

[B17 中长历史的风险可比性](reviewer_loop/semantic/shape_router/landmark/length/README.md)只更新 E1。六种子直接跨长度训练在中等历史先维修的方向提高 0.56 个百分点，反方向降低 0.30 个百分点，未稳定提高双向交叉 C。保留 B16。

[B16 共享表示与 E1 预测信息](reviewer_loop/semantic/shape_router/landmark/retention/README.md)保留双流与语义 Top-1。六种子主 C 为 0.75259，原 TimesNet 为 0.74302，三项校正 p = 0.096。分组选择时间修正后，互换 E1、E2 的平均 NLL 增加 0.000408。共享层单独改动的排序增益未确认，E1 组内排序仍落后。[复核](reviewer_loop/semantic/shape_router/landmark/retention/protocol.md)

[B15 定向和曲折组的预测专长](reviewer_loop/semantic/shape_router/landmark/e12/README.md)沿用 B13 分组，仅追加拟合原 LoRA。六种子主方案 C 为 0.75240，原 TimesNet 为 0.74302，三项校正 p = 0.112。同车差分后 E2 相对共享拟合有改善，E1 未确认。保留 B14 候选与默认实现。[复核](reviewer_loop/semantic/shape_router/landmark/e12/protocol.md)

[B14 形态分组与 E0 专家](reviewer_loop/semantic/shape_router/landmark/e0/README.md)在 B13 上只重估原有 LoRA 参数。六种子全体 C 为 0.75226，原 TimesNet 为 0.74302，均值领先但六项校正后 p = 0.236。E0 在本组的相对损失改善，其他两组也能从它受益，三组分别具备专长的证据仍不足。作为可选开发候选保留。[实现与复现](reviewer_loop/semantic/shape_router/landmark/e0/protocol.md)

**返修统一使用 [120 单位限制平均剩余时间](reviewer_loop/landmarks/rul.md)。** 从计划检查时点起对生存曲线积分，保留窗外概率。主排序用该时间的负值。时间误差只在窗内已观测到维修的车辆上计算。下方 `scripts/test.sh scania` 只复现历史表 8，不生成返修版结果。

[B13 形态 Teacher 与文本原型](reviewer_loop/semantic/shape_router/landmark/README.md)将十项历史量投影到车辆查询，保留 B10 双流和 Top-1。六种子全体 C 为 0.74949，B10 与 TimesNet 分别为 0.74996、0.74302。中组六次均低于 B10。等时间格取样下，E1 的后续轨迹比 E2 更直，直接规则也有相近结果。新实现可选，保留 B10 开发候选。[训练与复核](reviewer_loop/semantic/shape_router/landmark/protocol.md)

[B12 中等历史下的双流分工](reviewer_loop/landmarks/b12/README.md)仅平滑 Global 的片内读数，Local 保留原有末端加权。六种子中组 C 为 0.72914，B10 与 TimesNet 分别为 0.72757、0.72586。全体 C 为 0.75024 对 TimesNet 的 0.74302。排序优势未达到显著，短组出现回落，保留 B10 候选。[交叉回放与复核](reviewer_loop/landmarks/b12/protocol.md)

[B11 第一套平移日程诊断与六种子重训](reviewer_loop/landmarks/b11/README.md)发现第一套的排序损失集中在部分中等历史车辆。给双流和 TimesNet 同时调整输入幅度后，三套平均 C 为 0.74981 对 0.74171，六个种子均领先，四项校正后 p = 0.427。第一套仍落后 0.00516，保留 B10 候选。[车对追踪](reviewer_loop/landmarks/b11/diagnosis.md) · [复核命令](reviewer_loop/landmarks/b11/protocol.md)

[B10 短历史双流协调与六种子验证](reviewer_loop/landmarks/b10/README.md)在 Global 的注意力和两路融合前使用有效记录数修正不完整片段。短组主 C 从 B9 的 0.71595 提高到 0.72209，六个种子均提高，四项校正后 p = 0.035。全体 C 为 0.74996，TimesNet 为 0.74302。与 TimesNet 的短组和全体差值在四项校正后均未达到显著。保留 B10 开发候选及历史默认配置。[实现与复现](reviewer_loop/landmarks/b10/protocol.md)

[B9 四轮参数平均](reviewer_loop/landmarks/b9/README.md)同时优化双流和 TimesNet。三个平移日程平均主 C 为 0.74791 对 0.74415，三个种子均领先，车辆配对 95% 区间仍跨零。相对 B8，双流 IBS 降低 0.00040，窗内维修时间 RMSE 增加 0.35。保留为开发候选，未更改默认配置。可用 `python reviewer_loop/landmarks/b9/verify_tables.py` 核对公开汇总，完整复算见[训练和复核](reviewer_loop/landmarks/b9/protocol.md)。

[B8 双流时间加权与初始化](reviewer_loop/landmarks/b8/README.md)保留语义模块、输入和评价协议。三个额外日程上，Start 的主 C-index 为 0.74528，原 TimesNet7 为 0.74092，配对差异未达显著。窗内维修时间 RMSE 从 60.80 降到 58.80，三个种子均改善。Start 的总体风险偏高，IBS 略高。另列同样调整预测头初值的 TimesNet 对照。原日程用于选轮，独立留出未参与。

[B7 同输入重训与配对检验](reviewer_loop/landmarks/b7/README.md)保留双流结构和语义模块。三个额外检查日程上，SGS-MoE 与 TimesNet 的平均主 C-index 分别为 0.73989 和 0.74092，差异未达显著。窗内维修时间 RMSE 分别为 60.33 和 60.80，车辆配对差值的同时 95% 区间为 [−0.84, −0.09]。结果仅限开发集，未替换默认配置。

[B6 新增 DeepSurv、DeepHit、Dynamic-DeepHit 与生存预测头对照](reviewer_loop/landmarks/b6/README.md)。三个额外检查日程上，DeepSurv、DeepHit、Dynamic-DeepHit 的平均主 C-index 分别为 0.73742、0.73569、0.73422。双流模型和 TimesNet 同时更新时序汇总后分别为 0.73585、0.73686，排序差异未得到配对区间支持。保留原默认实现。

公开仓库包含实验代码和开发集汇总。数据、逐车预测、审稿材料和模型权重保留在本地。请在 Linux 或 WSL 中克隆，以保留相对符号链接。将 Scania 的训练数据置于 `datasets/scania`，冻结的 BGE-M3 置于 `checkpoints/shared/bge-m3`。下面的命令使用已安装 PyTorch、Transformers、scikit-survival、SciPy、pandas 和项目依赖的 CUDA 环境。

在支持区间内为每辆车预分配检查年龄，按当时可见的最后 32 条记录预测后续 120 个运行单位的维修风险。训练、验证和独立留出按车辆分开。B2 每车安排一次，B3 仅在训练期间轮换检查日程。双流候选保持 Global 跨片段、Local 片段内汇总的结构。原日程用于选轮，以下结果仅限开发集。

|训练方式|负截尾均值 C ↑|C120 ↑|IBS ↓|
|---|---:|---:|---:|
|单次日程 B2|0.76697|0.76661|0.03749|
|轮换日程 B3|0.77475|0.77502|0.03563|
|同日程 TimesNet|0.77193|0.77179|0.03468|
|B3 加 Local 初始化及偏置调整|0.77558|0.77565|0.03515|

上表为原选轮日程的三种子均值。[TimesNet 同条件重训与配对对照](reviewer_loop/landmarks/b5/README.md)另列三套平移日程。平移后双流调整版与 TimesNet 的主 C-index 分别为 0.73023、0.72933，差值区间跨零。双流调整版窗内维修时间误差更小，TimesNet 的 IBS 更低。

[按训练方案汇总](reviewer_loop/landmarks/b3/summary.csv) · [双流改动配对比较](reviewer_loop/semantic/dual_scope/confirmation/runs/paired.csv)

在全新目录中依次生成开发集和训练权重，保留已运行目录中的结果。

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd reviewer_loop/landmarks
(cd b2 && python prepare_b2.py data && python checks.py && python train_b2.py)
(cd b3 && python augment.py && python fit_rotate.py)
(cd b4 && python cuts.py && python replay_cuts.py)
```

## 多数据集训练与复测

`train.sh` 训练并保存本次权重，`test.sh` 读取已有权重计算指标。范围为论文表 8、10、12、14、16 的 29 个基线行及其对应的 5 个主方法行。

```text
vehicle-reproduction/
├── README.md
├── scripts/       # train.sh、test.sh、train/、test/、lib/
├── src/           # models/、baselines/、preprocessing/、evaluation/
├── datasets/
├── checkpoints/   # 按论文表、数据集和模型存放权重
└── results/       # 日志、指标、运行记录
```

从项目根目录调用，运行环境为 `vehicle-baselines`。训练调用已有模型实现，每次训练独立保存权重、配置、日志和加载所需的预处理信息，电池沿用合并工程中逐折处理好的输入。测试只加载指定权重计算指标，权重缺失时列出模型与原因。数据位于 `datasets/`，模型权重和共享 BGE 位于 `checkpoints/`。日志和指标写入 `results/<运行编号>/`。Conda 环境单独激活。

首次运行可用以下命令核对本机输入路径、数据和归档权重。两条检查命令不进行模型拟合或整集推理。

```bash
conda activate vehicle-baselines
bash scripts/train.sh all --check
bash scripts/test.sh all --check
```

每次正式调用在终端打印运行目录。训练成功后会打印可以直接复制的测试命令。指定 `--run` 时只读取该训练编号中已完成的数据集，测试结果另存到新的 `test-*` 目录。可用 `RESULTS_ROOT` 将训练和测试输出放到另一块磁盘，两次命令使用同一设置。完整训练会保存多个种子及电池折的模型，可通过 `CHECKPOINTS_ROOT` 指定新训练权重的存放目录。

## 基线模型源码

`src/baselines/` 存放各基线的模型和训练代码。`src/evaluation/baseline/` 存放归档权重的复测脚本和来源记录。

```text
src/baselines/
├── scania/   ：表 8，时序网络和传统生存模型
├── ncmapss/  ：表 10，时序网络、BiLSTM 和 XGBoost
├── chassis/  ：表 12，run_baselines.py
├── battery/  ：表 14，train_battery_models.py
└── aps/      ：表 16，run_baselines.py
```

在 Linux 或 WSL 上复制整个项目目录时保留相对符号链接（例如使用 tar）。激活运行环境后，在项目根目录调用 `scripts/train.sh` 或 `scripts/test.sh`。

## 论文表与权重目录

```text
checkpoints/
├── 08_scania/    ：TimesNet、PatchTST、iTransformer、RSF、SSVM、GBSA、CPH、LSTM、GRU、proposed
├── 10_ncmapss/   ：TimesNet、PatchTST、iTransformer、BiLSTM、RSF、XGBoost、proposed
├── 12_chassis/   ：LSTM、CNN、Transformer、PatchTST、proposed
├── 14_battery/   ：LINEAR、RF、XGBoost、LightGBM、LSTM、Transformer、PatchTST、proposed
├── 16_aps/       ：LSTM、Transformer、PatchTST、proposed
└── shared/bge-m3/    ：五个数据集共用的编码器
```

每个模型目录对应原表一行，`proposed/` 是提出方法。表 8 的主模型保留 seed42，基线按现有种子存放，共用的时序预处理文件在 `preprocessing/`。表 10 的 `RSF/MISSING.txt` 标明原件缺失。表 14 各模型均包含四个 RUL 留出电池折。

## 表 1　统一运行脚本

| 目的 | 命令 | 权重和输出 |
|---|---|---|
| 五个数据集跑指标 | `bash scripts/test.sh`（等同于 `bash scripts/test.sh all`） | 加载归档权重，结束时在终端按数据集打印结果表并保存实测指标 |
| 五个数据集训练 | `bash scripts/train.sh all` | 建立新运行目录，逐数据集训练并保存产物 |
| 对一次新训练跑指标 | `bash scripts/test.sh all --run <运行编号>` | 读取该次训练的权重及其配套预处理，按相同规则评估 |

## 表 2　各数据集跑指标

| 子系统 | 实验数据 | 故障模式 | 对应实验任务 | 评价指标 | 对应运行指令 |
|---|---|---|---|---|---|
| 发动机/动力系统 | SCANIA Component X | 发动机核心部件退化、右删失条件下的故障风险演化 | 生存风险预测、车队级风险排序、RUL 预测 | C-index、IBS、TD-AUC、RMSE、MAE | `bash scripts/test.sh scania` |
| 发动机/动力系统 | NASA N-CMAPSS DS02 | 复杂工况下发动机退化、剩余寿命衰减 | RUL 预测 | RMSE、NASA-Score | `bash scripts/test.sh ncmapss` |
| 底盘系统 | 底盘动力学模拟数据 | 正常基准、转向故障、悬架故障、轴承故障、制动故障 | 多故障模式分类识别 | Accuracy、Macro-F1 | `bash scripts/test.sh chassis` |
| 制动系统 | Scania APS 重构数据 | 正常基准、泄漏、压缩机效率下降、阀门响应延迟、压力波动异常、回路不平衡故障 | 多故障模式分类识别 | Accuracy、Macro-F1 | `bash scripts/test.sh aps` |
| 电气系统 | NASA Battery | 电池容量衰减、长期非线性退化 | SOH/RUL 退化预测 | Mean MAE、Mean RMSE，分任务报告 | `bash scripts/test.sh battery` |

## 表 3　各数据集训练

| 子系统 | 实验数据 | 故障模式 | 对应实验任务 | 评价指标 | 对应训练指令 |
|---|---|---|---|---|---|
| 发动机/动力系统 | SCANIA Component X | 发动机核心部件退化、右删失条件下的故障风险演化 | 生存风险预测、车队级风险排序、RUL 预测 | C-index、IBS、TD-AUC、RMSE、MAE | `bash scripts/train.sh scania` |
| 发动机/动力系统 | NASA N-CMAPSS DS02 | 复杂工况下发动机退化、剩余寿命衰减 | RUL 预测 | RMSE、NASA-Score | `bash scripts/train.sh ncmapss` |
| 底盘系统 | 底盘动力学模拟数据 | 正常基准、转向故障、悬架故障、轴承故障、制动故障 | 多故障模式分类识别 | Accuracy、Macro-F1 | `bash scripts/train.sh chassis` |
| 制动系统 | Scania APS 重构数据 | 正常基准、泄漏、压缩机效率下降、阀门响应延迟、压力波动异常、回路不平衡故障 | 多故障模式分类识别 | Accuracy、Macro-F1 | `bash scripts/train.sh aps` |
| 电气系统 | NASA Battery | 电池容量衰减、长期非线性退化 | SOH/RUL 退化预测 | Mean MAE、Mean RMSE，分任务报告 | `bash scripts/train.sh battery` |

## 结果文件

| 文件（相对于本次运行目录） | 内容 |
|---|---|
| `实测指标.csv` | 当次各数据集的模型、指标、口径和种子；缺项见各组记录 |
| `scania/表8.csv` | 模型、C-index、IBS、TD-AUC、RMSE、MAE |
| `<数据集>/metrics.csv`、`<数据集>/console.log` | 各模型实测和运行日志 |
| `weights/<数据集>/`（指向 `checkpoints/runs/`） | 该次训练的权重与配套文件 |

## 已核对的接入范围

| 论文表 | 每行都与提出方法对照的基线 | 原实验的要求 |
|---|---|---|
| 8 · Scania | TimesNet、PatchTST、iTransformer、RSF、SSVM、GBSA、CPH、LSTM、GRU | 各模型依次优先取 seed42、seed1、seed2，沿用原实验车辆划分和评估程序。RMSE、MAE 的口径分别为主模型末次观测 RUL（公式 A）、时序基线末次观测 TTE、经典基线随机快照 RUL。经典基线的 IBS 按原表留空 |
| 10 · DS02 | TimesNet、PatchTST、iTransformer、BiLSTM、RSF、XGBoost | 主方法使用完整语义 MoE。新入口显式选用与归档匹配的完整三专家实现。原训练程序和提示词的精确版本未完整保存。现存树模型入口含 XGBoost 和普通 RF，论文的 RSF 实现和原权重仍缺 |
| 12 · 底盘 | LSTM、CNN、Transformer、PatchTST | 使用原五分类数据、400 条验证序列 |
| 16 · 制动 | LSTM、Transformer、PatchTST | 使用重构的六分类 APS、600 条验证序列 |
| 14 · 电气 | LINEAR（Ridge）、RF、XGBoost、LightGBM、LSTM、Transformer、PatchTST | 原表 14 为 RUL，按四块留出电池的指标等权平均。对逐循环回归器与 30 循环时序窗口分别标记评估口径。SOH 另表记录可用模型；当前主方法训练入口和归档权重仅支持 RUL |

现有推理和训练来源分别见[逐项论文复现](./src/evaluation/论文对照/README.md)、[已跑通的分类基线](./src/evaluation/baseline/classification/README.md)、[电池基线](./src/evaluation/baseline/battery/README.md)、[Scania 基线](./src/evaluation/baseline/scania/README.md)、[DS02 基线](./src/evaluation/baseline/ncmapss/README.md)。
