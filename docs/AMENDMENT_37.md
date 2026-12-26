# Amendment 37: the frozen buy rule over other prices, horizons, label budgets and update kinds

Committed before any run of this amendment. Exploratory, with one declared prediction per cell.

Amendment 34's chosen rule, unchanged, on the camera traps and Snapshot Serengeti (the two streams where
updating can pay), with one setting changed at a time from the declared defaults (`params.yaml`
amendment37 cells): the price of a harmful update 10 or 100 (default 25); the price of a label 0.02 or
0.5 (0.1); items per period 400 or 6,400 (1,600); the rule's label budget s = 25 and k = 80 or s = 100
and k = 320 (50 and 160); refitting on the newest labels only instead of every label held (the rule,
DISCERN and ease.ml/ci; the other policies unchanged); and a miss priced at ten false alarms with the
rule's cost-weighted form (Amendment 35). Fresh seeds 4500-4502 (camera traps) and 4600-4602 (Snapshot
Serengeti), the seven test labels each, four conditions: 84 streams per stream and cell.

**Declared prediction, in every cell on both streams:** the rule's mean cost per stream is below never
updating's (20 predictions, judged on the sign of the mean difference over the 84 streams, with its 95%
bootstrap interval over seeds and labels reported). Recovered share, harmful updates and labels are
reported without a prediction. A cell where the prediction fails is reported as a limit of the rule.
