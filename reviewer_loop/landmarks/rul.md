# Scania 返修版统一 RUL 评价标准

**每辆车只输出一个时间预测，字段为 rmst120，含义为从检查时点起，接下来 120 个运行单位内预计能维持多久而不发生登记维修。** 这是有上限的剩余时间，不代表完整寿命。所有当前模型均按同一公式解码，禁止按模型名称、检查日程、观测结局或验证分数切换算法。

## 一辆车的时间轴

预先给定检查年龄 \(A\)。只看截至 \(A\) 的历史且要求仍在随访、此前未维修。令 \(T\) 为维修年龄，\(C\) 为删失年龄，\(U=\min(T,C)-A\)，\(\delta=1[T\le C]\)。令 \(R=T-A\) 为剩余时间。\(S(u)\) 是在 \(A\) 仍处风险集、给定可见历史时，未来 \(u\) 个单位内不维修的预测概率。实际最后一次读数可以早于 \(A\)。

\[
\widehat R_{120}=\widehat{\mathrm E}[\min(R,120)]
=\int_0^{120}\widehat S(u)\,du
\approx\sum_{k=1}^{10}\frac{S_{k-1}+S_k}{2}(b_k-b_{k-1}),\qquad
b_k=12k,\quad S_0=1.
\]

这采用[限制平均生存时间的定义](https://pmc.ncbi.nlm.nih.gov/articles/PMC5114026/)。箱内线性插值是实现假设。用箱内事件概率乘箱中点，再加 \(120\,S(120)\)，与梯形面积代数等价。两者仅用于交叉核验。保留尾部概率表示一辆车可能整个窗口都不维修，没有把它登记成第 120 个单位发生维修。

原 A 口径将窗内维修概率重新归一化，回答的是已知会在窗口内维修时平均何时维修。若两车分别有 10% 和 90% 的概率在首箱维修，之后直到 120 都没有新增维修概率，A 对两车均给出 6。统一口径分别给出 108.6 与 17.4，保留两车的风险差异。

## 模型和计分

- **当前双流、TimesNet、DeepSurv、DeepHit、Dynamic-DeepHit** 都输出检查时点之后的生存概率。直接积分，绝不再减一次检查年龄或末次读数。训练使用同一梯形面积除以 120 计算归一化辅助损失，模型原生监督不变。
- **旧的绝对时间曲线** 在共同比较工具中先按 \(S_{\rm abs}(A+u)/S_{\rm abs}(A)\) 转成剩余时间曲线。此处以已存活至检查时点为条件，与假定未来一定发生维修有本质差异。要求分母大于零、网格覆盖整个未来 120。缺少支持时共同评价报错，独立的旧 DeepHit 诊断标明缺失并统计人数。旧任务和当前计划检查任务不可合并。
- **主排序 C-index** 使用 \(-\widehat R_{120}\)。维修较早者须在 120 内发生事件，另一辆随访严格更长，同分计半。C120 使用 \(1-S(120)\) 选轮和辅助排名，它是概率，不是第二个时间预测。IBS 评价生存曲线。
- **窗内维修 RMSE、MAE** 只在 \(0<U\le120,\ \delta=1\) 的车辆上计算，真值是 \(U\)。恰好 120 的维修计入，删失和更晚维修不计入这两项误差。该子集存在结果选择，时间误差不支持对全部车辆真实 RUL 的精度主张。全体风险与校准仍要看生存指标。

## 代码和证据

[共享实现](../../scania_revision/rul.py) · [损失](../../scania_revision/horizon_loss.py) · [统一计分](b5/score_grid.py) · [边界测试](../../scania_revision/test_rul.py) · [B8 结果](b8/README.md) · [逐组合核验记录](b8/reports/rul_audit.csv)

B5–B8 共 456 个模型、种子、日程组合，累计 1,347,252 行预测，包含跨版本复用的基线和同车重复检查。旧返修版的快捷求和与新函数最大差小于 0.000000000001，主 C 一致，RMSE 仅有浮点舍入差。公式选择没有改变这些已训练模型的数值结论。

在仓库根目录运行以下命令。前两项不需要车辆数据。后两项需要本地开发预测及对应的开发集输入。

~~~bash
python scania_revision/test_rul.py
python reviewer_loop/landmarks/b8/verify_tables.py
python reviewer_loop/landmarks/b8/audit_rul.py
python reviewer_loop/landmarks/b8/report8.py --extra
~~~

历史表 8 的复现命令和固定年龄 V2 的旧训练入口保留其原始定义，只用于复核历史记录。它们没有被重新包装成本协议的结果。请使用上面的入口生成返修比较。

## 英文正文候选

At each prespecified inspection age, all models predict survival from that inspection onward. We summarize each curve by the restricted mean time to the recorded repair over the next 120 operating units, computed by trapezoidal integration with survival fixed at one at time zero. The remaining survival probability contributes the full horizon. We use the negative restricted mean for concordance and report time errors only for repairs observed within the horizon. These errors describe a selected subset and do not measure unrestricted remaining lifetime across the fleet.
