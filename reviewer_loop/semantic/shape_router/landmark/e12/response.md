# B15 · 追加开发实验的英文候选

用于 R1.6、R2.03、R4.1–3 和 R5.1b。以下结果属于新的开发实验，不能替换原稿的表格或训练定义。

## What do the assignments represent?

The prototypes refer to the observed shape of a vehicle history. E1 denotes relatively directional change and E2 denotes a more winding trajectory. A single abrupt change can also appear directional. Agreement with the rule-based teacher was 97.60% across the shifted development schedules and training seeds. This measures consistency with a labeling rule. It does not establish a physical degradation state or a predictive advantage for the assigned adapter.

## Can either adapter outperform the alternative on the same histories?

We fixed the dual encoder, frozen BGE-M3, reprogramming, cosine Top-1 assignments, pooling and survival head. We refitted the existing LoRA weights using auxiliary hazard estimates obtained by five-fold prediction on training vehicles. All inspections of a vehicle stayed together. Auxiliary trees were discarded after fitting. The primary time-profile adjustment improved mean ranking by only 0.000006 over an otherwise matched fit with tied adapters.

We then explored a contrast between inspections of the same training vehicle assigned to different experts. In the Roles variant, E1 adjusts the relative hazard profile across time bins and E2 adjusts the overall logit level. We chose these roles after inspecting development results. Relative to the corresponding shared fit, mean negative log-likelihood decreased by 0.000023 in E1 and 0.000078 in E2. Compared with the previous B14 fit, E1 incurred 0.000300 more loss and E2 incurred 0.000817 less. Swapping the adapters increased loss by 0.000039 on average, giving the two groups equal weight (vehicle-paired 95% interval −0.000021 to 0.000096). Assigning every history to E2 gave similar overall loss. Direct teacher dispatch also gave similar loss with the fitted adapters. We cannot establish separate predictive specializations, a learned routing advantage over the rule, or a unique contribution of the frozen language model from these experiments.

## Comparison with TimesNet

The primary candidate ranked ahead of the original TimesNet in all six seeds on average over three shifted development schedules. The mean difference in concordance based on negative restricted mean survival time was 0.00938. The simultaneous 95% interval for the three planned comparisons was −0.00153 to 0.02029. Additional fits reused the same vehicles. The Roles fit reduced observed in-window repair-time RMSE by 0.916 relative to TimesNet, with essentially the same error as a shared fit. We therefore report these as development results. The independent holdout was not used.
