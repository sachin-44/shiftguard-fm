# Amendment 38: the frozen buy rule with a second backbone

Committed before any run of this amendment. Amendment 34's chosen rule, unchanged, on CLEAR-10 with CLIP
ViT-B/16 features (Amendment 28's) in place of DINOv2: the binary one-against-the-rest streams of
Amendment 34 (seven test labels, base `amendment28`) and the many-class streams of Amendment 36. Fresh
seeds 4700-4709, four conditions, the declared prices. Run on the project's own machine.

Declared (family ZK, Holm over eight, Wilcoxon over seeds): on both kinds of stream the rule costs at
most 1% more than never updating (non-inferiority, CLEAR-10's margin since Amendment 32), and less than
DISCERN and ease.ml/ci; on the binary streams less than RAR; on the many-class streams less than
updating every period. Failure: any prediction not holding, reported as it falls.
