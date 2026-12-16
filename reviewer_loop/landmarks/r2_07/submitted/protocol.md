# ASOC 表 3 · Setting I 补跑约定

用投稿记录的三个种子 1、2、42，固定 split_seed 42。只用原 16,485 辆训练车训练，3,532 辆选轮车按旧训练入口固定抽取 3,000 辆算负 B 的 C，比已有最佳值提升超过 0.0001 才保存，连续五轮未提升停止。九个权重全部选定并重载后，在原 3,533 辆 Survival-Test 上统一评价一次。未用修订方案的独立留出做开发。

沿用旧预处理器、50 箱边界、末次记录前至多 256 条有效读数及研究总时长标签。AdamW，学习率 0.0001，权重衰减 0.01，梯度范数上限 1，100 轮余弦调度。按类别人数平方根的倒数加权，维修车再乘三，每轮有放回抽 16,485 次。两个 DeepHit 每批 32。DeepSurv 沿用完整风险集，每步用当轮整份重抽队列，步数为每轮 516 次，Breslow 基线风险只用未重抽训练车。保留 B6 的单事件原生目标，DeepHit 改为 50 箱加尾部，Dynamic-DeepHit 仅在有效读数之间计算辅助损失。

统一评价时，选轮与测试 C-index 均按负 B 排序，RUL 按 B 减末次读数并截零，只有维修车参与时间误差。原表负 A 排序另列以供复核。IBS 和 TD-AUC 沿用原评估脚本。表中报告三种子均值和总体标准差，配对主 C 以测试车为单位重抽 10,000 次，三项双侧检验作 Holm 校正。模型权重只通过选轮集确定。

## 如何复核

在父目录用 `python verify.py` 可仅凭 CSV 核对汇总、九份选轮记录、配对方向和 Holm 校正。序列、模型权重和逐车预测不进入公开仓库。重训需要本地旧工程，默认 `SGS_ARCH=/mnt/e/FailreDetect-V2`。旧工程的 `result/unified_architecture_ablation_formal` 中需有运行清单、三个种子的预处理器和清单指向的三份训练 CSV。只读旧工程，不覆盖原存档。另需附录 G 本地回放目录 `reviewer_loop/semantic/appendix_g/private` 下三个种子的 SGS 和 TimesNet 预测，以便核对 ID、时间、事件、分箱、五项原始得分和同车差值。

在本目录用 WSL 的 vehicle-baselines 环境运行。原始数组默认写到 `/tmp/vehicle-r207-setting1`，可通过 `R207_DATA` 修改。训练只读 train 与 selection 两份输入，读取已核验权重时重新回放。要从头重复需使用新工作目录。

```bash
python data.py
python -m unittest test_setting
flock /tmp/vehicle-reproduction-revision.gpu.lock python fit_setting.py
flock /tmp/vehicle-reproduction-revision.gpu.lock python evaluate.py --predict
python evaluate.py --score
python timing.py
cd ..
python verify.py --update
python verify.py
```

静态方法的 817 维摘要取末值、均值、标准差、末首差和有效条数对数。动态方法将原始四读数片段按时间展开，移走左补齐后对有效行使用 GRU，批内只保留最长有效长度。所有网络参数从头训练。每个模型按种子创建独立采样随机流，核对共有轮次的抽样顺序。对齐的是分车、研究终点、输入信息、采样分布、优化器、选轮和计分规则，不能从旧日志确认旧模型每一步的抽样顺序。

DeepHit 的 51 项概率质量换算为 50 个条件危险率，DeepSurv 将 Breslow 累积危险的区间增量转换为危险率。按旧入口对危险率限幅后解码。使用同一训练集拟合的分箱，最后端点为 510.001。从各模型保存的生存曲线统一重建 B，并校验截零后的 RUL 与保存值一致，允许浮点舍入误差。未重新选轮或训练。汇总 scores.csv 的 C-index 与 C_B 相同，C_A 保留原始负 A 排序。paired.csv 计算 B 的差值及检验，paired_A.csv 保留 A 的检验。复算现有预测时只需运行计分、时间核验和汇总更新步骤。
