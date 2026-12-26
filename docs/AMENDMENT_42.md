# Amendment 42: stop paying for checks that keep failing

Committed before any run of this amendment.

**Why.** Where there is little to gain (CLEAR-10 with DINOv2 in Amendment 34, CLEAR-10 with CLIP in
Amendment 38, every-label streams in Amendments 36 and 40), Amendment 34's rule loses to never updating
by about the price of its labels: it buys 50 training labels every period, and its own skip (stop when
the last upper bound cannot pay) almost never fires, because an upper bound on a few dozen labels stays
wide. The guarantee is about deployments only, so when to buy can change without touching it.

**Change (clearstream.backoff).** After j checks in a row that end without a deployment, skip the next
2^(j-1) - 1 periods (`double`) or j - 1 periods (`linear`) before buying again; a deployment resets j.
A third variant halves the purchase (`s25`, 25 labels a period, no waiting). Every check that does run is
Amendment 34's check, unchanged.

**Choice, on practice data only.** Practice seeds 100-102 and practice labels of CLEAR-10 (DINOv2) and
the WCS camera traps, as in Amendment 34. Candidates: the three variants above and Amendment 34's chosen
rule. The candidate with the highest recovered share averaged over the two streams wins; ties go to the
one that buys fewer labels. If Amendment 34's rule wins, nothing is tested and that is reported.

**Test (family ZN, Holm over eleven, Wilcoxon over seeds), fresh seeds, declared prices.**
Where there is little to gain, the chosen rule costs at most 1% more than never updating (non-inferiority)
and less than Amendment 34's rule: CLEAR-10 DINOv2 one class at a time (seeds 5500-5509), CLEAR-10 CLIP
one class at a time and every class (5600-5609), arXiv every label (5900-5909). Where there is something
to gain, the chosen rule still costs less than never updating: WCS (5700-5709), Snapshot Serengeti
(5800-5809), Real-IAD with misses priced at ten false alarms (6000-6009). Amendment 34's rule, DISCERN
and ease.ml/ci run beside it. Failure: any prediction not holding, reported as it falls.
