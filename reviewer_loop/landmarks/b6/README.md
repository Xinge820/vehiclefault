# B6 · Scania 神经生存基线与预测头

**在三个额外检查日程上，未确认 SGS-MoE 的 C-index 显著超过 TimesNet。** B5 的双流调整版在窗内已维修车辆上的时间 RMSE 有优势。更新预测头后，SGS-MoE 的 IBS 降低，时间 RMSE 却升高。保留原配置与各候选。所有分析限于开发车，独立留出未参与训练选择或计分。

## 结果

种子 42、1、2 各自计分后平均。原日程用于按 C120 选轮，额外三套日程对相同开发名册改变检查年龄，按日程等权平均。C 表示用负限制平均生存时间排序的 C-index。RMSE 仅对检查后 120 单位内观察到维修的车计算。

|模型|原日程 C ↑|原日程 IBS ↓|额外日程 C ↑|额外日程 C120 ↑|额外日程 IBS ↓|额外日程 RMSE ↓|
|---|---:|---:|---:|---:|---:|---:|
|DeepSurv|0.77841|0.03117|0.73742|0.73742|0.03310|61.14|
|DeepHit|0.78654|0.03136|0.73569|0.73691|0.03291|61.72|
|Dynamic-DeepHit|0.77663|0.03177|0.73422|0.73531|0.03301|61.80|
|TimesNet|0.77193|0.03468|0.72933|0.73026|0.03660|55.25|
|SGS-MoE B3|0.77475|0.03563|0.72997|0.73140|0.03774|53.91|
|SGS-MoE Combined|0.77558|0.03515|0.73023|0.73217|0.03742|53.97|
|TimesNet Cal|0.77200|0.03182|0.72960|0.73045|0.03309|61.83|
|Combined Cal|0.77583|0.03144|0.73069|0.73285|0.03286|61.58|
|TimesNet Head|0.77024|0.03173|0.73698|0.73821|0.03289|61.63|
|Combined Head|0.77569|0.03138|0.73487|0.73738|0.03276|61.30|
|TimesNet Pool|0.77162|0.03172|0.73686|0.73788|0.03293|61.62|
|Combined Pool|0.77914|0.03124|0.73585|0.73801|0.03273|61.23|

[全部 14 组均值](reports/means.csv) · [逐种子](reports/scores.csv) · [种子标准差](reports/sd.csv) · [AUC、MAE 与风险水平](reports/secondary.csv) · [回放与选轮](reports/verified.csv)

![SGS-MoE 相对 TimesNet 的配对差及同时置信区间](reports/matched.png)

图中 Original 为 B5 的 Combined 对 TimesNet。右侧代表 SGS-MoE 表现更好。CSV 保留原始指标方向。

- [初始计划](plan.md)中的主要比较为额外日程 Combined Head 减 TimesNet Head。C 差 −0.00211，逐项车辆配对 95% 区间 [−0.00773, 0.00348]。原日程上 C 差为 +0.00545。排序优势未确认。
- **原双流调整版**相对原 TimesNet 的额外日程窗内 RMSE 低 1.28，同时区间为 [−2.09, −0.47]。这一结果只涉及已观察到的窗内维修，无法代表所有车辆的真实剩余寿命。
- **Cal** 的额外日程 IBS 差为 −0.000230，逐项区间 [−0.000436, −0.000031]，三个种子方向一致。多重比较校正后区间为 [−0.000525, 0.000065]。不能据此声称稳定的概率优势。
- [追加的 Pool](pool_plan.md) 相对自身 Combined 的额外日程 C 提高 0.00562，IBS 下降 0.00470，但窗内 RMSE 增加 7.26。平均末端维修概率从 16.20% 降至 8.86%，同期 Kaplan–Meier 估计约 7.53%。将预测时间向后移可同时降低总体概率误差、增加早维修车辆的时间误差。与同样处理的 TimesNet Pool 相比，原日程 RMSE 低 0.75，同时区间 [−1.33, −0.16]。额外日程上 C 差 −0.00101，IBS 差 −0.000207，RMSE 差 −0.39，三个同时区间均包含零。
- DeepHit 在原选轮日程的 C 最高，DeepSurv 在三个额外日程的平均 C 最高。Combined Pool 与三个新增基线的额外日程 C 及 IBS 差的逐项区间均跨零。

## 数据和模型

沿用 [B5](../b5/README.md) 的四套训练日程、四套开发检查日程和 202 维历史输入。各车最多 32 条读数。原日程 2,941 辆车、146 次窗内维修。另三套日程依次有 2,947、2,967、2,963 辆车，窗内维修 152、169、170 辆。提前删失的车辆参与训练和生存评估。三个新增模型均为本项目在单维修事件、检查时点重新计时的条件下实现的 PyTorch 版本，保留各方法原生生存目标。没有直接复用历史固定年龄结果，未复刻其他数据集上的最优参数。

|实现|输入和训练差异|
|---|---|
|[DeepSurv](https://pmc.ncbi.nlm.nih.gov/articles/PMC5828433/)|有效读数末值、均值、标准差、末值减首值及有效条数的对数，共 809 维。128、64 两层 ReLU，dropout 0.2。每轮对该日程完整风险集做 8 次 Cox 部分似然更新，120 行政删失，Breslow 并列。每轮评估前仅以首套训练日程估计基线累积风险。学习率 0.001。|
|[DeepHit](https://github.com/chl8856/DeepHit)|同一静态摘要。共享 128、64 层与输入跳连，单事件分支 64 隐元。输出 10 个维修时间箱和一项尾部概率。事件计入所在箱，删失只计完整观察的区间。排序项用较早维修所在箱末端的累计概率差，另一辆车须随访超过该箱右端点。指数尺度 0.1，在整批车对上平均。|
|[Dynamic-DeepHit](https://github.com/chl8856/Dynamic-DeepHit)|含原时间与读数间隔的有效序列，64 维 GRU。用最后一次读数对其前的隐藏状态计算注意力。末次读数和加权历史一起输入事件分支。沿用 DeepHit 的似然和排序，另加 0.1 倍下一条有效读数的均方误差。只预测输入历史内部相邻读数，补齐行不参加。|

静态摘要或动态有效行的标准化仅拟合首套训练日程，截在 ±5。两个 DeepHit 模型用首套训练前缀的平滑经验概率质量初始化输出偏置，学习率 0.0005，批量 128，和 TimesNet 共同轮次逐批校验顺序。三个模型均使用 AdamW，权重衰减 0.001，梯度裁剪 1。每轮更换训练日程，最多 12 轮，至少 6 轮，原日程 C120 连续三轮未提高即停，取首次最高。完整风险集更新与小批更新的优化步数不同。

## 冻结模型后的三种尝试

只读取既有模型输出和预测头输入。保留双流、文本、Teacher、选专家和所有权重。新拟合只用四套训练前缀，共 55,065 行，每行权重 1/4，允许不同车有不同的入组次数。训练前缀参与过原网络拟合，不能当成独立校准样本。两边都固定原始选轮结果。

- **Cal** 对原十箱危险率 logit 拟合十个截距和一个非负共同斜率。优化删失离散负对数似然，共同斜率向 1 做二次收缩。
- **Head** 在 Cal 上加入原末层输入的共享线性项，SGS-MoE 使用汇总后的专家输出，TimesNet 使用展平后的末层时序向量。将中心化矩阵按训练行的均方范数统一缩放，加入半倍系数平方和惩罚。实现见 [fit_heads.py](fit_heads.py)。
- **Pool** 用末值、均值、标准差和末值减均值替换上述线性项的输入。SGS-MoE 使用专家处理后的有效片段，TimesNet 使用有效读数对应的末层向量。各维先按训练统计标准化，截在 ±5。实现见 [temporal.py](temporal.py)。计算只读取原有专家输出，未改变专家分配。

## 区间和比较范围

[全部逐项差值](reports/paired.csv)基于 1,000 次有放回车辆重抽。同一车辆的权重在模型、种子和日程间同步，按日程先算指标再等权平均。IPCW 的删失分布仍由首套训练数据估计。逐项区间使用配对百分位数。[配套 TimesNet 对照](reports/matched.csv)另作探索性校正，范围为原版、Cal、Head、Pool 四套配对，原日程和额外日程均值两个场景，以及 C、C120、IBS、窗内 RMSE 四项指标，共 32 项。对各次自助差值减去原差值，再除以该项自助标准差。以每次 32 项绝对值的最大值构造同时区间和双侧调整后的 p 值。该校正不涵盖更早的探索或所有基线之间的比较。结果条件于已选权重、开发车辆和固定的三个种子，不代表独立测试或重训的不确定性。

## 复现与调用

在 Linux 或 WSL 的 [B5 环境](../b5/requirements.txt)中先完成 B5 的 TimesNet 和 Combined。进入本目录后运行下列命令。原始车辆记录、逐车缓存和权重只保存在本地。

```bash
python -m unittest test_b6
python train_survival.py
python cache_heads.py
python fit_heads.py
python temporal.py
python verify_inference.py
python predict_pool.py --check
python report.py
python plot_b6.py
```

单独复现三组新基线与 B5 原版时，依次执行前三个实验脚本至 `fit_heads.py`，再运行 `python report.py --arms TimesNet B3 Combined DeepSurv DeepHit Dynamic-DeepHit --out baseline`。完整结果保留在 `reports`。

```bash
python inference.py DeepSurv 42 input.npz cox.npz
python inference.py DeepHit 42 input.npz hit.npz
python inference.py Dynamic-DeepHit 42 input.npz dynamic.npz
python inference.py CombinedCal 42 combined_curves.npz calibrated.npz
python predict_pool.py --seed 42 --input input.npz --output pooled.npz
```

`input.npz` 只需 B2 预处理后的 `x` 和 `valid`，按时间升序，右侧补齐。Cal 的输入为对应模型、种子的原始未舍入生存曲线 `S`。九个新增模型重载后原日程生存概率最大绝对差均为零。使用无标签入口复算三组基线、三组 Cal 和 Combined Pool，原日程各三个种子的最大绝对差也均为零。
