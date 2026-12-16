# R5.4c · 时间上界与事件标记

**按投稿表 3 完整模型及表 4 三项消融的归档数据，补上行政性右删失规则会改变 0 条标签。** 仅限这四行的绝对时间口径。这个核查不证明末次记录时点可提前确定，也没有重新训练、重算论文指标或核查其余基线。

## 机制与原始数据

[历史汇总](historic.csv)核对了四版本各三个种子共 12 份预处理器。它们具有相同的三组车辆、分箱和上界。原始 `train_tte.csv` 与仓库数据逐字节相同。49 个内部边界与训练组维修总时长分位点一致。标签上界为 510，最后一个分箱的数值边界为 385.616、510.001。末端的 0.001 为实现偏移，不能由此把最后一箱称为开放尾部。

|车辆划分|辆数|维修|最大总时长|最晚维修|总时长超过 510|时间、事件或箱号改变|
|---|---:|---:|---:|---:|---:|---:|
|训练|16,485|1,590|510|482|0|0|
|选轮|3,532|341|504.8|454|0|0|
|历史生存测试|3,533|341|497.8|455|0|0|

唯一恰好在 510 的是训练删失车。全部车辆的末条读数均严格早于各自的研究终点。这里仅核对归档标签和读数时间，没有用测试结果做开发。旧训练和评估运行缺少绑定源码哈希，按保存的日志、状态和当时编译缓存复原，不把现存可选分支认作投稿时源码。

令原始随访时间为 Y，原始维修指示为 δ，标签上界为 H。先由原始时间计算 δ_H = δ·1{Y ≤ H}，再取 Y_H = min(Y,H)。恰在 H 的维修保留事件；超过 H 的维修只贡献存活到 H 的信息。以最后一箱为例，事件似然是进入该箱的存活概率乘末箱危险率，删失似然是整个末箱结束仍存活的概率。式（22）的剩余生存质量在上界计入受限均值。不能用它恢复 550 与 600 的先后。

- 旧训练在查箱前截断 Y，仍把原始 Y 和 δ 交给回归和似然。旧评估在截断 Y 后保留 δ。见[旧式训练数据集](../../src/models/train_scania_survival.py#L68)、[评估](../../src/evaluation/eval4downstream.py#L155)和[离散似然](../../src/models/utils/lossfunction.py#L198)。若真有越界事件，两个位置都需统一，评估应读取保存的标签上界。不要仅改箱号。旧公式和解码器的数值边界未改。
- [可单独调用的预处理候选](boundary.py)接收原始 tte、repair_flag、分箱和标签上界，返回受限时间、更新后的事件和零起始箱号。保留原字段。两端需消费同一份派生标签。当前只在核验中调用，未改历史默认入口。该函数不负责选择历史。绝对时域数据需在构造特征前排除超出观察截止点的读数。以检查时点为原点时，历史仅使用检查时点及以前的数据，不能把预测窗右端当成输入截止点。
- [当前 last 分支](../../src/models/run_scania_sur.py#L97)对删失车取 T_observed，缺失时回退到序列长度。[序列生成器](../../src/preprocessing/preprocess_scania4class.py#L330)保存 tte 而未写 T_observed。按原车组统计，21,278 辆删失车的原始记录数均不等于随访时间，其中训练 14,895 辆、选轮 3,191 辆、历史测试 3,192 辆。这个代码分支与旧训练缓存不同。不能将差异归到投稿结果，也不能用该分支验证历史标签等价。
- [现行 120 步开发方案](development.csv)按检查后时长计算。[损失](../../scania_revision/horizon_loss.py#L32)已经先判断窗内事件，右端点包含在内。train0 的 1,246 辆维修车中 515 辆在窗外，731 辆在窗内。其他日程也有越界，不同日程重复观察同一车辆。保留原始随访供风险集与删失权重计算，不能直接把全表改写成 120。八个训练和开发日程均未发现输入晚于检查时点。

## 自检

在本目录运行 `python -m unittest -v test_boundary`。CPU 测试覆盖边界及边界后一浮点数、末箱事件与删失的不同似然、120 步损失值及梯度等价。运行 `python audit.py` 另需本机归档和开发数据。只读取预处理器的标量、分组与分箱数据，不反序列化训练对象。

## 建议回复 R5.4c

We agree that clipping the bin index alone would misclassify an event beyond the prediction horizon. For the archived full model and three ablations, we checked all twelve preprocessing states and the corresponding follow-up records. The training horizon was 510 time units. The latest observed repair occurred at 482, and the only vehicle at 510 was censored. Applying administrative censoring at 510 changed no duration, event indicator or bin assignment among 23,550 vehicles. In the separate 120-unit landmark analysis, we retain raw follow-up and treat repairs after the prediction window as censored at its end. The final interval is finite. The residual survival probability contributes at the horizon to the restricted mean.
