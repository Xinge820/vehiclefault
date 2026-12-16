# B9 · 训练和复核

## 数据与比较约定

沿用 [B7 检查日程](../b7/protocol.md)、[B8 双流实现](../b8/protocol.md)和[统一时间解码](../rul.md)。每辆车每个日程最多一个样本。计划检查年龄为 60 至 210，最近 32 条可见记录中至少有四条。既往已维修或已结束随访者不能入组。每次预测从检查时点开始。按车辆分训练和开发验证，独立留出未用。原验证日程和三套平移验证日程中分别有 2,941、2,947、2,967、2,963 辆车，分别观察到 146、152、169、170 次窗内维修。同一辆车可在多套日程出现。

- [主比较计划](plan.md)中两种模型均从头训练种子 42、1、2。四套训练日程按轮切换，可训练参数最近四轮等权平均，前期使用全部已有轮次。只在评估与保存时临时替换权重，随后恢复即时参数，继续原 AdamW 轨迹。轮次上限 12，从第六轮起连续三轮未提高则停止。按原验证日程 C120 首次最高值保存。每次推理只用一个检查点。两种模型共享数值输入、训练车辆、批次顺序、损失中的生存项和相同的预算上限。SGS-MoE 原有路由监督保留。TimesNet 的频率从训练车估计并冻结供推理使用。
- 对照 Start 与 TimesStart 从 B8 的逐车预测复算。Dual9Raw 和 Times9Raw 分别取各自 B9 平均权重选中轮次的即时参数。B9 与 Raw 的差异反映相同训练轮次下平均权重的作用，包含 TimesNet 由参数变化引起的频率变化。Raw 与 B8 的比较还包含选轮、停止时间及数值差异。没有用平移日程为 Raw 重选轮次。
- 主指标 C 按负 RMST120 排序。较早的车须在 120 以内发生维修，另一车的观测时长严格更长。C120 以 120 末风险排序。IBS 按训练车删失分布加权，在 12 至 120 的十个端点积分并除以 108。RMSE 只评价窗内观察到维修的子集。每个模型逐种子逐日程打分，三套平移日程和三种子等权，不平均预测。
- 用跨日程车辆编号的并集抽样 1,000 次。同车在各日程、模型和种子共用一次抽样权重。[主表](reports/matched.csv)同时报告逐项百分位区间和八项最大标准化绝对偏差校正结果，八项为两种日程汇总乘四项指标。区间以已训练模型为条件。另以相同抽样耦合三枚种子并逐一剔除种子，作[稳定性检查](reports/stability.csv)。三种子不足以可靠估计重训分布。校正范围不含历轮开发、选轮或追加诊断。

## 追加检查

[截距重估](calibration.md)在训练车内拟合，只用截距替换检验风险偏移。对每个箱，使用该箱已知发生维修或无维修者。通过求根使这些车的危险率和等于维修数。保持其他参数不动。核对直接加到模型 offset 与从已有生存曲线重算的结果。两臂用相同流程，单独计分。

[输入诊断计划](levels.md)针对 B8 独立开展。先对四套训练日程按车辆分四折，Cox 使用统一正则，复用训练车预处理，再按折内训练部分标准化，考察末次和平均信息的增量。简化模型分数只用于筛选候选。新增通道的模型使用 B8 的普通选轮，另列同宽度的 TimesNet。开发筛选采用预先写入文件的条件，不计作独立重复。

[分组诊断](diagnose9.py)在看到主结果后追加。每对可比车按先维修车辆的属性分组，另一辆车不作组内限制。组贡献为该组 C 差乘以这组在当前日程全部可比车对中的占比。表中组号从 0 到 2，第一组含下界到第一切点，第二组至第二切点，第三组超过第二切点。检查年龄切点为 110、160，可见记录数为 12、24，最近读数距检查时点为 3、12，维修距检查时点为 40、80。各维度单独分组，不能跨维度相加。最后一项仅事后分解，绝不作为模型输入。

## 复现

只核对公开表格需 NumPy 和 pandas。执行 `python verify_tables.py`。重绘图需 Matplotlib，执行 `python plot9.py`。逐车区间和预测需要本地车辆数据。训练需先完成 [B8 复现](../b8/protocol.md)，然后在本目录依次执行。GPU 作业串行。

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
sha256sum -c locked.sha256 levels.sha256 calibration.sha256
python -m unittest test9
python fit9.py
python report9.py
python predict9.py --check
python diagnose9.py
python probe9.py
python window9.py
python levels9.py --prepare
python levels9.py --seeds 42
python levels_report.py
python levels_check.py
python levels9.py --seeds 1 2
python levels_report.py --expanded
python levels_check.py --expanded
python calibrate9.py --fit
python verify_tables.py
python plot9.py
```

单批推理用 `python predict9.py --model Dual9 --seed 42 --input input.npz --output output.npz`。输入与 B8 相同，x 为 32 × 202，extra 为 32 × 72，valid 为 32 位布尔掩码。按时间正序右补齐，均有批次维。输出包括十个生存概率、窗末风险、RMST120，双流另有路由编号。TimesNet 用 `--model Times9`。本入口输出未另调截距的主比较结果。

只发布程序、说明和汇总。原始数据、训练权重和逐车预测保留在本地。文件散列用于检查方案与代码内容，不能独立证明记录时间。
