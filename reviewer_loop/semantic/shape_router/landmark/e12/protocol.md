# B15 · 训练、比较和复核

[预定问题](plan.md) · [主比较选择](selection.md) · [同车差分](switch.md) · [分工组合](roles.md) · [B14 协议](../e0/protocol.md) · [B13 协议](../protocol.md)

## 固定条件

本目录 e12 指 E1 与 E2 的比较。B15 是在 B13 Parts 六个独立检查点上分别追加拟合。B14 Balanced 是同一组检查点上另一种拟合。沿用 B13 训练、四轮权重平均、原验证日程 C120 首次最高选轮和各车实际派发。种子 42、1、2 开发，固定 Phase 后追加 3、4、5。后两项同车差分与分工组合已看过六种子，均为事后探索。平移日程和开发车辆反复使用。独立留出未访问。

B13 双流、BGE-M3、九条概念、三个路由原型、形态 Teacher、共享 MLP、池化、原十箱生存头保持不变。每个窗口的有效表示 h 为 256 维。训练时沿用 [B14 的代数分解](../e0/fit14.py)，用 h 拟合附加的 256×10 系数，再写回三个原有 rank-16 适配器。推理按原片段顺序计算，只走一个专家。强制三专家只用于诊断。所有树、拟合中的分组和同车配对都只在训练期使用。

## 训练与对照

- 四套训练日程共有 16,431 辆车、55,065 个窗口。[三种视角](views15.py)都使用 274 通道历史均值、末值、长度、间隔均值与标准差、时间跨度。趋势增加相对时间斜率、末三分之一减首三分之一的均值差。波动增加去趋势残差的均方根和相邻绝对差均值。另保留 B14 原有折外分数。[分段分数](horizon15.py)在 B14 的特征上加 B13 十项形态分量，按 (0,36]、(36,84]、(84,120] 分开拟合。每折每个视角或时段用一棵树模型生成折外预测，90 轮、7 叶、叶内最少 650 个窗口。按车五折，同车所有窗口一起排除。仅已完成无事件箱和已知维修箱进入损失。折外只针对辅助预测，B13 编码器见过训练车。
- [初筛](reports/pilot.csv)包括原 B14 的 Balanced、Tied 和 17 种试验。先比较[按形态绑定、对调与共享](fit15.py)，再比较[组内均值及离散程度校准](calibrate15.py)、[车辆内去均值](within15.py)、[时间分布](temporal15.py)。校准中的折分数用来衡量训练集内拟合能力，不能当作独立泛化结果。保留[种子 42](reports/mimic42.csv)、[种子 1](reports/mimic1.csv)和[种子 2](reports/mimic2.csv)。
- [主方案 Phase](final15.py)按窗口对四视角十箱 logit 求均值，沿用 B14 的半量共享修正，对恢复原均值与尺度的版本和仅校准风险水平的版本各取一半。再用三段折外 logit 减去当前十箱 logit，减去各窗口的时间平均值，拟合公共修正。将剩余偏差按实际派发分别拟合。公共和局部时间修正各取半量，时间方向之和为零，保留平均 logit，并不保证末端概率不变。岭惩罚为设计矩阵交叉积的迹除以固定分母，共享 4096，局部 512，常量近似 1024。Same 去除局部项，Mix 在每套日程内重排 E1 与 E2 的分组后重拟合，Flip 互换两专家。TimeGroup、TimeShared、TimeFlip 对应完全恢复原尺度的三项比较。
- [同车差分](switch15.py)固定 TimeShared。每种子用 5,607–5,644 辆在训练期都进过 E1、E2 的车。按车按组分别平均 h 和目标残差 r。以 (h₁+h₂)/2 拟合 (r₁−r₂)/2，岭分母 512。两名专家加减半量修正。Switch 的目标是平均风险 logit，Clock 的目标是去均值的时间分布。前者可以改变水平，后者主要调整各时间箱的相对高低。
- [组合](roles15.py)让 E1 使用 Clock 的 E1，E2 使用 Switch 的 E2，E0 保持 TimeShared。ReverseRoles 反转训练任务，Both 让两专家均使用两项修正。Shuffle 在每车内部随机重排 E1、E2 标签再拟合，保留每车每组次数，E0 不动。所有配置的推理路由均相同。ReverseRoles 与强制改派检验不同。
- 原 Times9 作为主对手。TimesAux 只获得了 B14 的辅助监督，未获得本轮多视角和分时段目标。故本轮只能比较整个训练流程，不能将差异单独归因于架构、BGE 或专家。

## 统计

[计分](score15.py)使用 B14 同一评价代码。原验证日程 2,941 辆只选轮。三套平移分别 2,947、2,967、2,963 个检查窗口，120 内观察到 152、169、170 次维修，合计涉及 3,492 辆不同开发车。先各日程计分，再等权平均日程、种子。主 C 按负 RMST120 排序，C120 按末端风险，IBS 沿用训练删失估计，RMSE 仅限窗内观察到维修的车。中组两车均有 13–24 条历史。

同一车辆跨种子、日程、模型共用重抽权重。按原与平移日程编号并集成对重抽 1,000 次，随机种子 420。joint 列再叠加配对训练种子重抽，种子 8134。main3 同时校正 Phase 对原 Times9、Balanced、Same 三项全体 C 差，main6 加上中组，prev6 对应 B14 的全体和中组乘 Times9、Coord、Parts。使用最大绝对标准化偏差和双侧区间。[精度复核](precision15.py)先对可比车对的六种子得分差求平均，再按车重抽 20,000 次，核对前 1,000 次。extra7 仅覆盖七项追加方案对原 Times9，all10 将这七项与 main3 合并。两者均在开发后追加，均未校正前几轮探索。各训练种子共用同一批车，六次方向一致不能代替车辆不确定性。

[固定派发](assess15.py)取每车的已知生存箱 NLL，按真实选中专家分行，强制使用的专家分列。Gjk 表示组 j 使用专家 k 后的平均 NLL。互换收益为 ((G12−G11)+(G21−G22))/2，正值表示匹配有利。matching 比较同人数随机置换的期望损失与实际损失。force 和 rule_minus_actual 也用改派减实际。E1_vs2 等列反过来用本组专家减对手，负值有利。直接规则只改推理派发。[同车切换](cross15.py)先对原路由既出现 E1 又出现 E2 的车辆按车按组求平均，再对该车的两个组等权，再对车和种子依次平均。该子集按三套平移的车辆并集重抽。分组、切换、次指标和[追加比较](extra15.py)均为逐项区间。

## 复现

在 Linux 或 WSL 的本目录工作。公开汇总复核只需 NumPy 和 pandas，绘图另需 Matplotlib。原始车辆、逐车分数、缓存和权重仅在本地。完整训练先按 B14 协议生成原始检查点、强派结果、缓存、辅助风险与 TimesAux，另需原训练环境、LightGBM 和 CUDA。若系统检出 CRLF，散列校验使用 verify15.py 的换行规范化。

```bash
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
sha256sum -c *.sha256
python diagnose15.py
python views15.py
python fit15.py
python calibrate15.py
python within15.py
python horizon15.py
python temporal15.py
python assess15.py
python final15.py
python predict15.py --check
python score15.py
python switch15.py
python roles15.py
python extra15.py
python precision15.py
python predict15.py --check --arm Roles
python predict15.py --check --arm Both
python -m unittest test15
python verify15.py
python plot15.py
```

[单模型推理](predict15.py)使用 B13 输入约定。例如 `python predict15.py --seed 42 --arm Roles --input history.npz --readouts prefix.csv --output result.npz`。指定原检查时点前的历史和读数，无需后续事件。检查时逐车比较编号、检查年龄、Teacher、路由、三专家十箱 logit、生存曲线及 RMST120。[Phase](reports/replay.csv)、[Roles](reports/Roles/replay.csv)、[Both](reports/Both/replay.csv) 均覆盖六种子与四日程。主表其他试验使用同一上游缓存和实际精度下的逐片段适配器前向。
