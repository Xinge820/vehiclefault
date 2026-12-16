# B16 · 固定六种子预测比较

未在种子 3、4、5 上用新参数计分。六种子的训练车线性读出均已查看。前三种子里，保留风险水平 Level 在四个第一轮配置中平均 C 最高，E1 损失最低。共同微调共享 MLP 的两层未改善，单独保留遗漏风险的 Residual 对 E1 不利。B15 Both 相对 B14 的 NLL 增量分解显示，改变时间分布在 E0、E1 增加损失，在 E2 降低损失。

主方案 Anchor。在共享 MLP 末层保留水平信号，重拟合 B15 Both，再使 E1 与 E0 保持 B14 的十箱相对 logit 形状，E2 保留 Both 的时间修正。只改变已有权重。Level 不保护原时间分布。E1Only 只保护 E1。NoWrite 去除共享层改动，使用相同时间保护。Tied 全体用 Level 的共享水平加 B14 时间分布。Reverse 改为 E0、E2 保持原时间形状。保留 B15 原始 Both 与 TimeShared，B14 Balanced 和原 Times9。E1、E2 组比较固定原模型实际派发，原 Times9 用相同车辆子集。

先看主 C 对 Times9、B14、B15 三个差异及同时区间，E1 重点看相对 Both、Level、NoWrite、共享与强制 E2 的 NLL。E1 分析和先前探索均未作确认性多重校正。推理及所有对比不利用独立留出。
