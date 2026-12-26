# Results of Amendment 38: the frozen buy rule with a second backbone (CLIP)

Declared in docs/AMENDMENT_38.md before any run. Fresh seeds 4700-4709, CLEAR-10 with CLIP ViT-B/16
features; prices as declared (no miss weight, so every gate judges plain error and the comparison with
DISCERN and ease.ml/ci is like for like). Analysis: `python -m shiftguard.buy_check` (results/amendment38/analysis_runs.json).

**Verdict: not supported, 6 of 8 predictions held.** Both failures are the non-inferiority tests against
never updating.

| Streams | never update | rule | best possible | DISCERN | ease.ml/ci | RAR | update always |
|---|---|---|---|---|---|---|---|
| one class at a time (280) | 140.4 | 142.4 | 123.7 | 191.1 | 194.9 | 188.1 | 802.6 |
| every class (40) | 283.8 | 301.8 | 272.4 | 346.5 | 393.3 | n/a | 1388.9 |

Mean cost per stream. With CLIP the frozen model is already close to the best possible (the most any
policy could save is 12% of the cost one class at a time and 4% with every class), and the rule pays
more in labels than it wins back: 1.4% more than never updating one class at a time (Holm p 1.0 for
non-inferiority), 6.3% more with every class. Recovered share -0.12 [-0.74, 0.23] and -1.59 [-3.16, -0.74].

What held: the rule costs less than DISCERN, ease.ml/ci and RAR on the binary streams and less than
DISCERN, ease.ml/ci and updating every period on the many-class streams, 10 of 10 seeds each (Holm
p 0.016). It used a quarter of DISCERN's labels (134 against 545 per stream), made 0.025 harmful updates
per stream against DISCERN's 0.37, and none of its 76 deployments had a negative gain on the judged pool.

Reading: when there is little to gain, the rule's fixed purchase of 50 labels a period is a loss the
check cannot win back; the rule's own skip (stop buying when the last check's upper bound cannot pay
for the next) does not fire early enough. This is the same failure as CLEAR-10 in Amendment 34.
