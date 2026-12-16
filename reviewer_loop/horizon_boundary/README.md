# R5.4c · 时间上界与事件标记

**训练和评价已接入同一套行政性右删失规则。** 按投稿表 3 完整模型及表 4 三项消融的归档数据，改变了 0 条标签。仅限这四行的绝对时间口径。这个核查不能证明末次记录时点可提前确定。未重训或重算论文分数。

## 2026-12-17 入口复验

[共同预处理](../../src/preprocessing/scania_survival.py)供[主训练](../../src/models/run_scania_sur.py)、[旧式训练](../../src/models/train_scania_survival.py)、[时序基线](../../src/baselines/scania/exp/run_scania_update.py)和[内部生存评价](../../src/evaluation/eval4downstream.py)调用。保留原始车辆记录。分箱、损失中的回归目标、事件掩码、采样标记和评价标签均使用派生值。加载预处理器时优先使用保存的 T_max 或 global_T_max，二者缺失才沿用末端分箱边界。数值积分网格和预测解码未改。

[逐组复验结果](pipeline.csv)覆盖 23,550 辆车的 1,122,452 条时间戳。用真实时间戳作为唯一的输入通道，在两个训练数据集和评价数据集中逐车核查截取位置、补齐、掩码、时间标签、事件、分箱及末条时间。全部一致。用同一组固定的合成危险率 logits 比较原归档标签和新入口返回的标签，离散似然、两项辅助损失、总损失及其对 logits 的梯度最大绝对差为零。经评价函数计算，C-index、IBS、TD-AUC、RUL RMSE 和 MAE 的最大绝对差均为零。这是标签变更的回归检查，不是 12 个模型的权重回放。原始传感器和模型预测未重新计算。时序基线仅做合成边界测试。

## 机制与原始数据

[历史汇总](historic.csv)核对了四版本各三个种子共 12 份预处理器。它们具有相同的三组车辆、分箱和上界。原始 `train_tte.csv` 与仓库数据逐字节相同。49 个内部边界与训练组维修总时长分位点一致。标签上界为 510，最后一个分箱的数值边界为 385.616、510.001。末端的 0.001 为实现偏移，不能由此把最后一箱称为开放尾部。

|车辆划分|辆数|维修|最大总时长|最晚维修|总时长超过 510|时间、事件或箱号改变|
|---|---:|---:|---:|---:|---:|---:|
|训练|16,485|1,590|510|482|0|0|
|选轮|3,532|341|504.8|454|0|0|
|历史生存测试|3,533|341|497.8|455|0|0|

唯一恰好在 510 的是训练删失车。全部车辆的末条读数均严格早于各自的研究终点。这里仅核对归档标签和读数时间，没有用测试结果做开发。旧训练和评估运行缺少绑定源码哈希，按保存的日志、状态和当时编译缓存复原，不把现存可选分支认作投稿时源码。

令原始随访时间为 Y，原始维修指示为 δ，标签上界为 H。先由原始时间计算 δ_H = δ·1{Y ≤ H}，再取 Y_H = min(Y,H)。恰在 H 的维修保留事件；超过 H 的维修只贡献存活到 H 的信息。以最后一箱为例，事件似然是进入该箱的存活概率乘末箱危险率，删失似然是整个末箱结束仍存活的概率。式（22）的剩余生存质量在上界计入受限均值。不能用它恢复 550 与 600 的先后。

- 旧训练只在查箱前截断 Y，回归仍使用原始 Y。旧训练和评价都保留 δ。现在超界维修按末箱删失进入[离散似然](../../src/models/utils/lossfunction.py#L198)，不再参与窗内维修误差。绝对时间下的历史在分块前限制到选定读数和研究上界的较早者。剩余时间下只使用选定检查时点及以前的读数，再对检查后的时长施加上界。
- 版本区别很重要。修改前仓库的 last 训练路径在删失车缺少 T_observed 时使用序列长度。[序列生成器](../../src/preprocessing/preprocess_scania4class.py#L330)给出的是 tte。按原车组统计，21,278 辆删失车的记录数均不等于随访时间，其中训练 14,895 辆、选轮 3,191 辆、历史测试 3,192 辆。现在按归档训练逻辑优先使用 tte。若另有实验按错误的条数路径训练，不能沿用这里的零变化结论。
- [现行 120 步开发方案](development.csv)按检查后时长计算。[损失](../../scania_revision/horizon_loss.py#L32)已经先判断窗内事件，右端点包含在内。train0 的 1,246 辆维修车中 515 辆在窗外，731 辆在窗内。其他日程也有越界，不同日程重复观察同一车辆。保留原始随访供风险集与删失权重计算，不能直接把全表改写成 120。八个训练和开发日程均未发现输入晚于检查时点。

## 自检

在本目录运行 `python -m unittest -v test_boundary`。CPU 测试覆盖四个数据集入口、绝对与剩余时间、边界及边界后一浮点数、末箱事件与删失的不同似然、120 步损失值及梯度等价。运行 `python verify_pipeline.py` 需本机归档，运行 `python audit.py` 另需开发数据。只读取预处理器的标量、分组与分箱数据，不反序列化训练对象。

## 建议回复 R5.4c

We agree that clipping the bin index alone would misclassify an event beyond the prediction horizon. Training and evaluation now apply the same administrative censoring rule. Repairs at the horizon are observed events, and later repairs contribute survival through the horizon. For the archived full model and three ablations, we checked all twelve preprocessing states and the corresponding follow-up records. The training horizon was 510 time units. The latest observed repair occurred at 482, and the only vehicle at 510 was censored. Applying the rule changed no duration, event indicator or bin assignment among 23,550 vehicles. In the separate 120-unit landmark analysis, we retain raw follow-up and treat repairs after the prediction window as censored at its end. The final interval is finite. The residual survival probability contributes at the horizon to the restricted mean.
