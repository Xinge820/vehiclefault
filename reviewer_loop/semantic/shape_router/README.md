# E12 · Scania Top-1 轨迹形态路由

**[B13 已在 B10 上完成六种子训练](landmark/README.md)**。采用 `parts` 给路由器分项历史量，另保留 `score` 接口供对照。后者直接给出构造规则所需的连续分数。新路由在后续等时间格读数上分出了两类形态，中等历史的排序低于 B10。保留 B10 开发候选和默认模型。[训练与单车推理](landmark/protocol.md)

## 早期固定年龄实验与边界

早期开发实验复用了年龄 100 的 S1 中性骨干，冻结 BGE-M3，重训查询投影、跨模态重编程器和三个 rank-16 LoRA。随后冻结模型，在三个平移日程复核。下表仅对应早期实验，和 B13 分开报告。

每次检查后 60 单位分为五格，各取最靠近中心的读数，严格排除维修或随访截止及之后的记录。全部差分都在未来窗内。三套日程共 3,492 辆车，5,532 个窗口满足两类指标要求，涉及 2,586 辆车，含 E0。表内为 E1 减 E2 的调整差，正值表示 E1 的轨迹更直达。每个模型在两个采样方案和两项指标内计算四项同时 95% 区间，按车聚类。

|输入方式|直方图直达比 R|计数器速率直达比 C|
|---|---:|---:|
|分项历史量 parts|+0.0125 [0.0010, 0.0239]|+0.0302 [0.0080, 0.0524]|
|综合分数 score|+0.0149 [0.0034, 0.0264]|+0.0361 [0.0138, 0.0583]|

- score 版同时匹配两种变化强度，每个日程和种子平均 432 对，两项差值均为正的组合为 9/9。改用最早五条时计数器差异不明确。各组合共享车辆。
- 无关文本同预算重训和直接规则分组得到相近差异。暂不能把形态区分归功于预训练语言知识。直达比不区分上升和下降，单次阶跃也可能有高直达比，不能据此诊断磨损或失稳。
- 年龄 100 的 score 版相对同骨干原路由，C120 差 −0.00045 [−0.00287, 0.00208]，IBS 差 −0.000023 [−0.000110, 0.000059]。互换 E1/E2 未确认预测收益。独立留出未用于开发。

## 输入与方法

[history.py](history.py) 需要原始累计直方图、计数器、vehicle_id 和 time_step。每套日程每辆车一个检查时点。先按各车年龄截断，再从最近 17 条读数按步长 2 取最多七个五读数窗口。每个窗口在六组直方图中至少三组有效，八个计数器中至少四个有效。直方图按段增量归一化后计算 Hellinger 距离，计数器按段计算单位时间速率。两类直达比都是首尾距离除以路径总长。故障时间和未来传感器均不参与规则。

1. 强度取两种对数变化量的标准化均值。训练车第 40 百分位以下归 E0。四条历史可运行原模型，但不足以求形态，回退 E0 并提供缺失标志。
2. 对更活跃的历史，以两项直达比和反转比例构造形态分数，去除变化量、观察长度和采样节奏的拟合影响。按训练中位数分成 E1 相对定向漂移和 E2 相对曲折波动。
3. [adapter.py](adapter.py) 把十维分项统计或三维综合输入线性投影后加到车辆查询。原统计 token 和数值支路保留。重编程后仍按三个原型相似度做硬 Top-1。训练标签只用于辅助监督，不强制分配专家。

## 接入 B9

从项目根目录运行，保留 Linux 相对符号链接。使用 [B9 原协议](../../landmarks/b9/protocol.md) 的数据和 [fit9.py](../../landmarks/b9/fit9.py) 生成的 rows。大文件建议分块，仅保留开发名册内且不晚于每车最大检查年龄的原始读数。每套日程内部还会按本次年龄再次截断。不得只传标准化后的 274 维输入。

以下片段对应新增实验入口里的四个位置，默认 B9 命令不会自动启用。将项目根目录加入 PYTHONPATH。

```python
from reviewer_loop.semantic.shape_router import adapter, batches

# 1. rows 来自 b.prepare()。仅用 train0 拟合统计参数。
mode = "parts"
teacher, cache = batches.prepare(readouts, rows, mode=mode)

# 2. 在 start8.make 返回后、建立 Window 和优化器之前调用。
adapter.install(net, mode=mode, text="shape")

# 3. 每轮使用相同的日程名和批下标，替换双流臂的 forward 调用。
key = b.TRAIN[(epoch - 1) % 4]
row = rows[key]
x, mask = row["patch"]
ctx, target = batches.aligned(row, cache[key])
out, z = adapter.forward(net, x[idx], mask[idx], offset, ctx[idx], target[idx])
# 继续使用 B9 的 horizon_loss 和 out["loss_route"]。

# 4. 在各验证日程上按同样顺序传入历史特征。
S, details = batches.evaluate(net, rows["plan"], cache["plan"], offset)
```

- [batches.py](batches.py) 在拼批前核对 ID 和年龄。实际推理只需 `teacher.transform(history(readouts, ids, age), mode)` 返回的第一项。验证接口返回的 teacher 是供核对的历史参考标签。旧的 D/F token 及其内部计数器沿用原实现，分析新 Teacher 应读取新接口返回值。
- 新分支用独立实验名和输出目录。B9 原版断言参数数量及训练轨迹与旧臂相同，新增投影后应为新臂单独记录参数量、初始化与输入摘要。parts 多 2,560 个参数，score 多 768 个。保留相同训练日程、批次、损失、四轮平均、选轮和 RMST120 评价。
- 存储训练校准的 teacher、mode、text、B9 数值标准化参数及模型状态。重载先创建同结构网络并调用 install，再载入含 shape_query.weight 的状态。恢复时不要重新拟合 Teacher。仅加载可信来源的本地序列化对象。
- 用 text="original" 和 text="other" 同预算重训作对照。任何形态提升和生存预测提升应分开报告。分支只带纯历史方法，无未来形态辅助训练。

## 检查

```bash
python -m unittest reviewer_loop.semantic.shape_router.test_history
python reviewer_loop/landmarks/b9/test9.py
# 可选，需本地 BGE-M3 和 Dual9/run42/model.pt
python -m reviewer_loop.semantic.shape_router.smoke_b9
```

最后一项在 CPU 上加载 274 维 Dual9，使用模拟批次检查默认行为、监督标签与派发隔离、状态重载、路由梯度和冻结 BGE。原始数据与模型权重由使用者本地管理。
