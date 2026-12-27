# Results of Amendment 47: fewer harmful updates at the same cost

Declared in docs/AMENDMENT_47.md before any run. Practice data only (seeds 100-102); choice by
`buy_check.design47()`, results/amendment47/design.json.

**Verdict: neither variant qualified; the base rule stays, and no fresh test ran (as declared).**

| practice world | streams | cost: base / BA guard / doubled bar | harmful per stream: base / BA guard / doubled bar |
|---|---|---|---|
| CLEAR-10 | 36 | 1,173 / 1,216 / 1,068 | 0.00 / 0.06 / 0.00 |
| Camera traps | 36 | 3,004 / 3,000 / 2,974 | 0.28 / 0.22 / 0.31 |
| M2AD lighting | 120 | 19,692 / 20,465 / 20,320 | 0.18 / 0.18 / 0.20 |
| Mean cost ratio to base | | 1.000 / 1.025 / 0.977 | mean 0.151 / 0.151 / 0.169 |

The balanced-accuracy guard cost 2.5% more (over the 1% allowed) and removed no harmful updates on
average; the doubled bar was cheaper but made more harmful updates, not fewer.

## Where the harmful updates come from

On Amendment 45's fresh seeds (runs already seen, not a new test), the share of the rule's deployments
that turned out harmful is about the same as the old tuned gate's when both check the period just past
(M2AD lighting 25% and 25%; views 24% and 17%; Real-IAD 28% and 14%). The rule makes more harmful
updates per stream because it deploys four to six times as often, which is where its saving comes from
(157 deployments against 28 on M2AD lighting). Checking on the period about to be served cut the rule's
harmful share to 13%, 8% and 10% and its harmful updates per stream by 40% to 71%, while lowering its
cost by 5% to 9% (Amendment 45, a fresh test). So the lever is what the check is run on, not a tighter
bar: `docs/UPDATE_CHECK.md` now says to pass the new condition's items when they can be labelled in
time.
