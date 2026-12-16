# B14 · 补充分析的英文候选

供回复 R1.6、R2.03、R4.1–3、R5.1b 时选用。这里只描述新增的 Scania 开发实验。原稿及原表均未使用这个训练过程。请勿将不同版本的训练结果合并。

## Did the adapter assigned to a group work best for that group?

We held the feature extractor and pooling weights fixed and evaluated all three adapters on every vehicle. In the low-change group, which also includes a flagged fallback for inadequate history, the initially assigned adapter had a lower negative log-likelihood than the mean of the alternatives on training data (difference −0.000955). The difference reversed on the shifted development schedules (+0.001321). The contribution from bins containing an observed repair (+0.002743) outweighed that from completed event-free bins (−0.001422). The excess loss persisted after excluding fallback cases.

We therefore tested an additional training step. We generated auxiliary hazard estimates by five-fold prediction on training vehicles, keeping every inspection of a vehicle in the same fold. We fitted a shared correction and shrank the residual corrections for each assigned group. The fitted updates were written into the three existing rank-16 LoRA adapters. The dual encoder, frozen language model, prototypes, Top-1 assignments and survival head remained fixed. The auxiliary trees were used only during fitting.

The within-group comparison for E0 improved to −0.000337 (pointwise vehicle-paired 95% interval [−0.000650, −0.000028]). However, E0 also had the lowest mean loss in both other groups. To isolate group-specific effects, we averaged the loss increase from exchanging each pair of adapters, weighting the two affected groups equally. The average exchange effect across the three pairs was 0.000005 [−0.000125, 0.000139]. We therefore restrict the interpretation of the prototypes to the observed signal patterns. These data do not establish three distinct physical specializations or a consistent benefit from matching each group to its own adapter.

## How did predictive performance change?

Across six paired seeds and three shifted development schedules, the C-index based on negative 120-unit restricted mean survival time was 0.75226 for the updated model and 0.74302 for the original TimesNet comparator. The simultaneous 95% interval for the difference was [−0.00293, 0.02140] across six planned comparisons. We found no clear overall advantage after multiplicity adjustment. A secondary comparison provided TimesNet with the same out-of-fold scores and refitted its output layer. Its C-index was 0.74124. We retained both comparisons. The dual model had additional historical shape features and rule supervision. A version with tied adapter weights reached 0.75222, so this experiment does not attribute the ranking difference to specialization.

[统计与口径](protocol.md) · [逐项结果](README.md)
