# Amendment 43: does the buying decision add anything to the best known check?

Committed before any run of this amendment.

**Why.** Amendment 41 gave DISCERN and ease.ml/ci the miss price. Then they matched or beat the rule on
factory images (M2AD lighting: rule 19,878 per stream, price-aware DISCERN 17,868). The likely cause is
the rule's check, not its decisions. For priced misses it bounds four counts separately, each at a quarter of the
level, and never uses that two pairs of them add up to numbers it already knows. DISCERN and
ease.ml/ci only check a candidate; what is ours is deciding whether to buy labels, when to stop and when a
deployment pays over the periods left. This amendment asks whether that decision layer adds anything on
top of the best known check.

**Three variants, no more (all reported).**
1. `strat`: a tighter exact check. On a disagreement the candidate says either defect or good, and which
   is known without labels. So there are two groups of known size, one unknown count of right answers in
   each (hypergeometric, at half the level each), and the saving is linear in the two counts.
2. `strat_k16`: the same check with Amendment 39's priced stopping (no cap; continue only while the best
   case pays sixteen times the next labels).
3. `dcheck`: DISCERN's own check (predictable plug-in empirical-Bernstein confidence sequence on the
   price-weighted loss difference, drawn with replacement, at most 200 distinct labels; credited to
   Balachandran, arXiv 2609.17560) inside Amendment 34's decisions: buy, deploy when the lower bound on the
   saving over the periods left covers one harmful update, stop when the upper bound cannot.

**Choice, on practice data only.** CLEAR-10 (DINOv2) and WCS practice labels and seeds 100-102, with a miss
priced at ten false alarms, as on factory images. Candidates: the three variants and Amendment 34's rule.
Highest recovered share averaged over the two streams wins; ties go to fewer labels. The practice
numbers of price-aware DISCERN and ease.ml/ci are reported beside them.

**Test (family ZO, Holm over twelve, Wilcoxon over seeds), misses priced at ten false alarms.** The chosen
variant costs less per stream than price-aware DISCERN, price-aware ease.ml/ci and Amendment 34's rule
on: M2AD lighting (seeds 6100-6109), M2AD views (6200-6209), Real-IAD's ten earlier categories
(6300-6309), and ten Real-IAD categories that no variant or earlier buy-rule run has touched (6400-6409;
mounts, porcelain_doll, regulator, switch, terminalblock, toy, transistor1, usb, usb_adaptor, woodstick).
If `dcheck` is chosen, its comparison with price-aware DISCERN differs only in the decision layer.
Failure: any prediction not holding. If the decision layer adds nothing over price-aware DISCERN, that is
the result.
