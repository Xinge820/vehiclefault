# B26 开发检验计划

固定 B25 Center 初始化、六种子、四训练日程各 16 批、每批 128、AdamW 1e−5 和最终一步权重。沿用原目标，新增 0.05 × (1 − 批内 Pearson 相关系数)，对齐十箱平均危险率 logit 与 B14/B15 训练车五折外四视角均分。主候选 Shared 仅约束 LoRA 前输出，对照 Routed 约束最终输出。Center 无新增损失。不开新参数，不调系数。仅开发车。

Times9 为原 TimesNet。另从相同 Times9 权重分别续训 TimesPlain、TimesAux，匹配本轮批次、步数和优化器，后者加同一辅助信号。保留原生生存任务。既往起点和训练总成本不等同。

主指标为三平移日程等权、六种子等权的全体 C120（负 RMST）。两臂各与 Center、Times9、TimesAux 比，再比较两臂，共七项双侧 max-|t| 同时校正，沿用车辆配对 1000 次抽样，再报告车辆与种子联合重抽。优先检验 Shared，不按结果挑种子、日程或指标。仅当 Shared 相对 Center 和两种 TimesNet 的同时区间下界均为正且 E1 中、长历史 C 和整体 IBS 点估计相对 Center 不变差，才考虑升级。其余结果仅诊断。E1 固定 Anchor 划分。TimesPlain 与 Anchor 描述性报告。开发集已重复探索，不视作独立验证。
