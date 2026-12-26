# Amendment 39: the buy rule with priced stopping

Committed before any practice run of this amendment.

**Why.** On many-class streams (Amendment 36) the rule spent 760 to 790 labels per stream on probes that
reached the fixed cap of 160 labels without a decision, and recovered almost none of the oracle's
saving, while ease.ml/ci, which labelled every disagreement, recovered 67% on Snapshot Serengeti. When
the possible saving is large, labelling every disagreement (which makes the gain exact) can pay for
itself; when it is small, even 160 labels cannot.

**Change.** No fixed cap. The schedule of looks runs 8, 16, 32, ... up to the number of disagreements N
(known without labels, so fixed before any label is seen; the level per look is delta over periods x
looks, so Theorem 1 holds unchanged). Before each next look the rule goes on only if the best case still
pays: D x upper(gain) x items x periods left - price of a harmful update >= kappa x (labels to the next
look) x price of a label. Otherwise as Amendment 34 (s = 50, delta = 0.10, deploy when the lower bound
pays one harmful update).

**Practice and choice.** kappa in {1, 4, 16}. Practice seeds 100-102 and practice labels only, on four
practice streams: CLEAR-10 and the camera traps, two-way (Amendment 34's practice design) and many-class
(Amendment 36's streams; their labels are all labels, so these streams use the practice seeds only). The
variant with the highest recovered share of the oracle's saving averaged over the four practice streams
is chosen (ties: the smaller kappa). The declared test is added in part 2 before any test seed is run.
