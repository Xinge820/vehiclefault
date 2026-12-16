# B13 · 论文表述与审稿回复候选

仅用于补充开发实验。不能把这版历史形态监督写成原稿或 B10 已使用的方法。原稿表格不变。下面分别回答窗口对齐、物理解释、语言贡献和专家适配。

## 建议如何改

把“识别稳定、磨损和失稳三个物理阶段”收窄为“用历史轨迹的相对方向性区分信号模式”。画图时一辆车的所有历史片段汇成一个查询，标出额外十维输入，再分别引向九条概念和三个原型。训练图用虚线单独画 Teacher 到辅助损失，推理图只保留模型选出的一个专家。检查结束后的读数另画在验证区。缺失回退与低变化分开标记。

### Methods · R1.4–5, R5.1a–c

In a supplementary Scania experiment, we represented each vehicle at its scheduled inspection by one query. We added a linear projection of ten history features to the pooled temporal representation. These features describe the magnitude and directionality of changes, sampling intervals, and data availability. The query attends to nine concept descriptions. The resulting representation selects one of three prototype vectors by cosine similarity. All patches from that vehicle share the selected LoRA adapter. The statistical teacher supplies auxiliary training targets. Its class label is unnecessary at inference.

We defined directness as the distance between the first and last observations divided by the total path length. We computed this ratio on sequences of interval histograms and counter rates. Among active histories, the teacher distinguishes relatively direct paths from paths with more reversals after adjustment for activity and sampling. The remaining category includes both low activity and histories with inadequate evidence. We flag the latter separately.

### Subsequent observations · R1.10, R4.1, R5.1b

The router and teacher share historical inputs, so agreement measures reproduction of a rule. To check whether the distinction persists, we calculated directness again using only observations after the inspection and before repair or the end of follow-up. We selected one observation in each of five consecutive 12-unit intervals. Across three shifted schedules and six training seeds, the adjusted E1 minus E2 difference was 0.0143 for histogram directness and 0.0312 for counter-rate directness. Simultaneous 95% intervals were [0.0027, 0.0259] and [0.0086, 0.0537], respectively. The analysis clustered observations by vehicle.

The counter-rate difference was uncertain when we selected the earliest five readings. Direct assignment by the statistical teacher gave similar estimates. Follow-up availability may select a more frequently observed subset of vehicles. The measurements support an association with subsequent signal geometry under the stated sampling scheme. They do not establish component wear, a physical progression through three stages, or a causal explanation for the predicted risk.

### Text specificity · R1.5, R2.02, R2.13

We retrained a control using unrelated descriptions for all nine concepts and three prototypes. We matched the three seeds, numerical inputs, teacher, initial trainable weights, batch order and selection rule. Both models retained the pretrained backbone and the original prompt. The difference in concordance for domain versus unrelated text was −0.00042 (paired 95% interval [−0.00100, 0.00012]). The two contrasts in subsequent directness also had intervals spanning zero. We found no clear incremental benefit of domain wording in this setting. This comparison leaves the effect of pretraining unresolved.

### Prognosis · R4.2–3, R5.4

We retained the dual encoder, the frozen BGE-M3 backbone, hard Top-1 assignment and the survival objective. Across the three shifted development schedules, concordance based on negative restricted mean time to 120 was 0.74949 for the shape variant, 0.74996 for the previous dual encoder and 0.74302 for TimesNet. The simultaneous 95% interval for the contrast with TimesNet was [−0.00831, 0.02125]. The shape variant received additional historical summaries. The comparison therefore covers the complete pipelines. In the subgroup with 13–24 records, concordance was lower than that of the previous dual encoder in all six seeds. We retained the previous encoder configuration for the main development comparison.

### Expert allocation · R2.03, R4.2–3, R5.1b

We held the upstream features and pooling weights fixed and evaluated each vehicle with each adapter. Relative to selecting the teacher's adapter, the learned assignment reduced mean negative log-likelihood by 0.000060 (paired 95% interval [0.000011, 0.000121]). However, random assignment preserving each adapter's group size had an expected loss 0.000303 below the learned assignment (paired 95% interval [0.000024, 0.000567]). For vehicles assigned to E0, the selected adapter had higher average loss than the mean of the two alternatives in every seed. These exploratory interventions do not establish a general advantage of learned routing or distinct physical specializations. They evaluate fixed adapters and leave the performance of separately retrained rule-based experts open.

[结果与限制](README.md) · [复现方法](protocol.md)
