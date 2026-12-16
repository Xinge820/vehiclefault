# Scania 随机检查时点的 TimesNet 对照

首要比较是原双流 SGS-MoE（B3）与独立的 TimesNet。两个模型按同一日程重训。Combined 检验之前的 Local 初始化调整。所有结果均为开发集，未使用独立留出车辆进行选择或复验。

## 三个种子的结果

|验证日程|方法|主 C-index ↑|C120 ↑|IBS ↓|窗内维修 RMSE ↓|
|---|---|---:|---:|---:|---:|
|原日程|TimesNet|0.77193|0.77179|0.03468|59.09|
|原日程|B3|0.77475|0.77502|0.03563|56.92|
|原日程|Combined|0.77558|0.77565|0.03515|56.94|
|三个平移日程均值|TimesNet|0.72933|0.73026|0.03660|55.25|
|三个平移日程均值|B3|0.72997|0.73140|0.03774|53.91|
|三个平移日程均值|Combined|0.73023|0.73217|0.03742|53.97|

![双流模型相对 TimesNet 的配对差值，右侧代表双流模型更优](reports/comparison.png)

**外部模型对照**　换检查时点后，B3 和 Combined 的主 C-index 相对 TimesNet 分别高 0.00064 和 0.00090，两个差值的区间都跨零。Combined 的窗内维修 RMSE 低 1.28，差值区间为 [−1.86, −0.73]。TimesNet 的 IBS 更低，Combined 减 TimesNet 为 +0.000823，区间为 [0.000272, 0.001334]。这两项差异分别在三个种子中的两个方向一致。原日程上 Combined 的 IBS 差区间跨零。现有证据不足以主张排序稳定领先。

**风险水平**　原日程的 120 单位平均维修概率预测为 TimesNet 12.74%、B3 15.54%、Combined 15.59%。同期 Kaplan–Meier 累计维修概率估计为 6.49%。三个种子均高估该总体参考值。这个诊断依赖独立删失假设，不能单独解释 IBS 差异。较高的风险水平也可能缩短预测时间，因而仅在已维修车辆上得到较低的时间误差。

**双流实现选择**　Combined 相对 B3 在原日程和平移日程上的 IBS 各下降 0.000483、0.000319，两个场景下三个种子均改善。平移日程的主 C-index 仅提高 0.000263，区间为 [−0.002549, 0.002760]，RMSE 高 0.058。另一个错开日程的 Phase 相对 Combined 在平移日程上主 C-index 低 0.005445，IBS 高 0.000881。保留原双流默认配置，Combined 可选。

[均值](reports/means.csv) · [逐种子结果](reports/scores.csv) · [配对差及区间](reports/paired.csv) · [补充 AUC、时间误差和总体风险](reports/secondary.csv) · [TimesNet 回放](replay_timesnet.csv)

配对 CSV 中差值按 arm 减 control 计算。图中对 IBS 和 RMSE 翻转符号，使正值统一代表双流表现更好。TimesNet 三个种子各自选中第 5、9、4 轮，重新加载后原日程生存概率的最大绝对差均为零。首车单独推理与批量推理的最大绝对差低于 0.000003。

## 对照如何保证可比

- **先定日期**。按车辆分训练、选轮和独立留出，比例 70% / 15% / 15%。每辆车根据车辆编号和固定种子在训练集支持的 60–210 区间抽一个检查年龄。该时点仍在随访、尚未维修且已有至少四条读数的车入组。只取检查时点及以前最近 32 条记录。以检查年龄为零点计算随访时长，十个区间覆盖其后 120 个运行单位。
- **共同训练条件**。B3 和 TimesNet 每轮换一套训练日程，四轮分别有 13,708、13,771、13,786、13,800 条历史，共涉及 16,431 辆不同训练车。重叠轮次逐一核对采样顺序和车辆数。相同的初始危险率偏置、批量 128、AdamW 学习率 0.0001、权重衰减 0.01 和梯度范数上限 1。都使用[同一生存目标](../../../scania_revision/horizon_loss.py)，SGS-MoE 另有自己的路由损失。随机种子为 42、1、2。
- **架构差异**。TimesNet 沿用[项目生存模型](../../../src/baselines/scania/exp/run_scania_update.py)，宽度 64，前馈宽度 128，两层，五个频率和六种卷积核，dropout 0.3。输入按时间顺序右补零。SGS-MoE 把相同的读数左补齐后分片，使用冻结 BGE-M3 和专家路由。两者遵循项目已有数值精度配置。TimesNet 在训练批次内估计频率，验证时只用首套训练日程的前 512 辆确定各层频率，保留单车振幅权重。
- **共同选轮条件**。最多十二轮，至少六轮，连续三轮 C120 未提高则停止。原日程有 2,941 辆验证车，其中 146 辆在窗内维修。选轮后固定模型，在另外三个事先定义的平移日程上复测，依次有 2,947、2,967、2,963 辆车，窗内维修 152、169、170 辆。车辆可跨日程重复，三个日程属于同一开发车群的敏感性检查。
- **指标**。主 C-index 用 120 内限制平均生存时间的负值排序，C120 用末端累计维修概率排序。两者都只比较较早随访结束者在窗内维修且双方时长严格不同的车对。IBS 由首套训练日程估计删失分布，在 12 至 120 的十个网格点积分。时间 RMSE 用限制平均生存时间计算，只覆盖窗内观察到维修的车，不能推广到所有车辆的真实剩余寿命。
- **不确定性**。每个种子独立计分，再按种子和日程等权平均。对所有日程的车辆编号并集同步做 1,000 次有放回重抽，使用同一辆车在不同模型、日程和种子下相同的重复次数。95% 区间为差值的百分位区间，条件于已训练的模型，不包含重训不确定性或多重比较校正。

## 各组含义

|标记|相对 B3 的变化|
|---|---|
|TimesNet|独立的时序网络，使用 B3 整轮轮换训练|
|B2|相同双流架构，训练固定一个日程|
|B3|SGS-MoE 原双流，按轮切换日程|
|Local|仍有 Global 和 Local 两路。初始化时按训练集统计放大 Local 最后一层的波动，保持输出均值，将其标准差与 Global 对齐|
|Combined|在 Local 选轮后给各时间箱加同一偏置，使首套训练车辆的平均限制生存时间与同种子 B3 一致。需要对应的 B3 参照权重|
|PhaseLocal / Phase|分别在 Local / Combined 的基础上按车辆编号错开四套日程的轮换起点。一个完整四轮周期仍覆盖同一批有效历史，早停后的实际用量可不同|

[原计划](plan.md) · [错开轮换起点](phase_plan.md) · [TimesNet 追加对照](timesnet_plan.md)

## 复现

在 Linux 或 WSL 中使用 Python 3.10 和 CUDA，见[依赖版本](requirements.txt)。先按[根目录说明](../../../README.md)生成 B2、B3、B4 的数据和权重。在本目录运行以下命令。权重与逐车文件只保存在本地。

```bash
python -m unittest test_protocol test_timesnet
python rotate_center.py
python replay_grid.py
python timesnet_b3.py
python phase.py
python replay_grid.py --arms PhaseLocal Phase
python check_forecast.py
python score_grid.py --arms TimesNet B2 B3 Local Combined PhaseLocal Phase --save reports
python supplement.py
python plot_differences.py
```

仅比较 B3 和 TimesNet 时，可在 B2、B3、B4 准备完成后直接运行以下三条命令。

```bash
python replay_grid.py --arms B2 B3
python timesnet_b3.py
python score_grid.py --arms TimesNet B3 --save baseline
```

`predict_grid.py --arm Combined --seed 42 input.npz output.npz` 可加载双流候选。输入使用 B2 训练预处理后的 `x`（N × 32 × 202）和布尔型 `valid`（N × 32），有效行按时间升序。输出包含十个时点的生存概率、末端风险、限制平均生存时间和专家编号。该入口不执行原始 CSV 预处理。
