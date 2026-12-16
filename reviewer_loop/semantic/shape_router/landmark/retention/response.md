# B16 · 共享表示与专长的英文候选

供 R1.6、R2.03、R4.1–3、R5.1b 使用。仅描述新的开发实验。原投稿表和独立留出没有采用这些步骤。

## Does the shared representation preserve predictive signals?

We probed the output of each branch, their fusion, and the shared network preceding the adapters. We predicted training-only auxiliary logit levels and temporal contrasts using linear readouts, holding all inspections of a vehicle in the same fold. The original encoder had already seen these training vehicles. These probes measure recoverability of auxiliary scores. Predictive performance was evaluated separately on actual outcomes.

For histories routed to E1, mean readout R² for the auxiliary risk level decreased from 0.8761 in the 512-dimensional hidden layer to 0.8562 at the 256-dimensional adapter input. We refitted the last shared layer to retain this signal in a direction orthogonal to the original hazard and adapter readouts. The fold-held estimate increased to 0.8649. Adding this update to the matched time-profile control changed overall concordance by only 0.000014. We cannot attribute the ranking gain to this representation update.

## Does the selected adapter have an advantage in its own group?

We retained the original relative logit profile for E0 and E1 while allowing the temporal adjustment for E2. We preserved each refitted adapter’s mean logit across time bins. The inference graph and actual assignments remained unchanged. Swapping E1 and E2 raised negative log-likelihood by 0.000408 on average, giving the two groups equal weight (pointwise vehicle-paired 95% interval 0.000085 to 0.000730). Omitting the shared-layer update yielded a similar exchange effect of 0.000416. The choice of temporal adjustment accounted for most of the change.

E2 outperformed E1 on the E2 group. The reciprocal E1 advantage was less certain, and E1 did not improve on the tied control in its own group. The interval also included zero among vehicles observed under both assignments. The evidence supports a difference in average suitability for observed trajectory patterns. It does not establish distinct physical degradation stages, a unique language-model effect, or superiority over direct rule dispatch.

## How does the model compare with TimesNet?

Mean concordance based on negative RMST120 was 0.75259 versus 0.74302 for the original TimesNet. The simultaneous interval for the difference across the three planned contrasts was −0.00122 to 0.02035. Within E1, concordance was 0.77733 versus 0.77974 on the same vehicles. Our additional E1-only ranking experiments reused the development data. We report these findings as exploratory and leave the original tables unchanged.
