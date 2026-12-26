# What the priced buy rule guarantees (Amendment 34)

Notation for one stream. Periods with labels on offer are j = 1..J; at period j the rule may buy s
training labels, refit a candidate g_j and compare it with the deployed model f_j on the newest
period's unlabelled pool U_j (the images not bought as training labels). N_j disagreements, share
D_j = N_j / |U_j|. Among the disagreements, W_j have only g_j right and L_j only f_j right (any number
of classes; both wrong counts in neither). The **pool gain** per item is

    G_j = err_{U_j}(f_j) - err_{U_j}(g_j) = (W_j - L_j) / |U_j| = D_j * gamma_j,   gamma_j = (W_j - L_j) / N_j,

an identity: on agreements the two errors are equal (Kääriäinen 2005; the same support identity as
DISCERN's Lemma 2). With H = items per period x price of an error, R_j = periods left and C = price of a
harmful update, the rule deploys g_j only when its lower bound on G_j x H x R_j is at least C.

Probe: the disagreements are labelled in a uniformly random order without replacement; the rule looks
after n in Lambda = {8, 16, 32, ..., k} (|Lambda| looks) and at each look bounds W_j and L_j by exact
hypergeometric bounds, each one-sided at level d = delta / (2 J |Lambda|).

**Theorem 1 (no harmful deployment on the pool, over the whole stream).** Whatever the stream, the
candidates and the stopping times, with probability at least 1 - delta every deployment in the stream
satisfies G_j x H x R_j >= C > 0: the deployed candidate makes fewer errors than the model it replaces
on the pool it was judged on.

*Proof.* For a fixed period and look n, the first n labelled disagreements are a uniform sample without
replacement of size n from the N_j disagreements, so the number of "only g right" among them is
hypergeometric(N_j, W_j, n), whatever came before (the order is drawn independently of the labels).
The exact lower bound W_lo satisfies P(W_lo > W_j) <= d, and the exact upper bound L_hi satisfies
P(L_hi < L_j) <= d. A deployment uses lower(gamma_j) = (W_lo - L_hi) / N_j, which exceeds gamma_j only
if one of these two events happens. A union bound over the 2 J |Lambda| one-sided events gives
probability at most 2 J |Lambda| d = delta that any lower bound in the stream exceeds its target. On the
complement every deployment has G_j >= D_j lower(gamma_j) >= C / (H R_j). When every disagreement is
labelled (n = N_j) the bound is exact and no error is possible. []

**Proposition 2 (labels per decision).** Let gamma* = C / (D_j H R_j) be the per-disagreement gain at
which a deployment just pays and Delta_j = |gamma_j - gamma*|. The rule
reaches its decision (deploy if gamma_j > gamma*, stop if gamma_j < gamma*), with probability at least
1 - 2 delta (both sides of every bound hold), at the first look
n >= min(N_j, 8 log(1/d) / Delta_j^2), so it labels at most
min(N_j, k, 16 log(2 J |Lambda| / delta) / Delta_j^2) disagreements.

*Proof.* The exact hypergeometric bounds are no wider than the Hoeffding-Serfling bounds, so each count
proportion is within e_n = sqrt(log(1/d) / (2 n)) of its sample value; gamma's interval therefore has
half-width at most 2 e_n around the sample value and lies within 4 e_n of gamma_j. It falls wholly on
one side of gamma* once 4 e_n <= Delta_j, i.e. n >= 8 log(1/d) / Delta_j^2; looks double, so the first
look past that is below twice it. []

The bound matches DISCERN's rho^2 / epsilon^2 rate (its Theorem 5) with epsilon the distance to the
price threshold instead of a fixed tolerance, which is the one change: **the threshold is set by the
prices and the periods left, so the rule spends few labels when the decision is clear and none when no
deployment could pay** (step 3 of the rule: if D_j H R_j < C, no gain can reach the threshold).

**Corollary 3 (against a clairvoyant per-period decision).** Compare with a rule that knows every G_j
and deploys exactly when G_j H R_j >= C. On the event of Theorem 1 the two decisions differ only at
periods with Delta_j below the width at the rule's last look (zero when it labels every disagreement),
and the label spend differs by at most (s + k) x price per period.

**Proposition 4 (no rule can do much better).** Consider any rule that, from labels on disagreements
drawn at random, must decide whether gamma_j is above or below the threshold gamma* and be wrong with
probability at most delta when |gamma_j - gamma*| >= Delta. Then on some instance with outcomes in
{only candidate right, only deployed right} at shares near (1 + gamma*)/2 it needs, in expectation, at
least

    kl(delta, 1 - delta) / KL(Bern((1 + gamma* + Delta)/2) || Bern((1 + gamma* - Delta)/2))
      >= (1 - (gamma* - Delta)^2) / (4 Delta^2) * log(1 / (2.4 delta))

labelled disagreements (sampling with replacement; without replacement only changes this when n is a
large share of N).

*Proof.* The change-of-measure lemma of Kaufmann, Cappé and Garivier (JMLR 2016, Lemma 1) gives
E[n] x KL(P || Q) >= kl(delta, 1 - delta) for any two instances P (above the threshold) and Q (below)
on which a delta-correct rule must answer differently. With P and Q the two Bernoulli laws above,
KL(Bern(a) || Bern(b)) <= (a - b)^2 / (b(1 - b)) (the chi-square bound) with a - b = Delta and
b(1 - b) = (1 - (gamma* - Delta)^2) / 4, which gives the second line; kl(delta, 1 - delta) >= log(1 / (2.4 delta)). []

So Proposition 2's 16 log(2 J |Lambda| / delta) / Delta^2 is within a constant and a logarithmic factor
in J |Lambda| (the price of validity over the whole stream) of the best possible; DISCERN's matching
bounds (its Theorems 5 and 6) are the same calculation for a fixed tolerance.

**Proposition 5 (the premium when no update pays; Amendment 39's priced stopping).** Theorem 1 holds for
any stopping rule that only looks at the declared schedule, so it holds for priced stopping. Suppose no
candidate in the stream would pay (every true G_j x H x R_j < C). On the event of Theorem 1 the rule
deploys nothing, so its cost exceeds never updating's by exactly its label spend. In a period where it
buys, it spends s labels and then, at each look, continues only while D_j x upper x H x R_j - C is at
least kappa times the price of the next labels; since that best-case value is at most
D_j x H x R_j - C, the probe costs at most (D_j H R_j - C) / kappa plus one look, and stops at once when
D_j H R_j < C. After a period whose upper bound times H x R cannot pay for s labels and the first look,
it buys nothing more. So the premium is a few purchases, each bounded by the possible saving itself
divided by kappa: the price of finding out.

**Remark 6 (when to buy is free; Amendment 42).** Theorem 1 conditions only on the probe's random order,
which is drawn afresh at each check, independently of the labels. So it holds for any rule that decides
from the past alone whether and how much to buy in a period: a smaller purchase (s = 25), waiting after
checks that did not deploy, or skipping. Skipped periods remove events from the union bound and never add
any, so the level delta / (2 J |Lambda|) stays valid. When no update would pay, the premium over never
updating is the label spend: at most J (s + 8) labels for a rule that buys every period, and at most
(1 + log2 J)(s + 8) for the doubling wait of Amendment 42 (after j failed checks it waits 2^(j-1) - 1
periods, so it checks at most 1 + log2 J times in J periods). The wait buys a smaller premium at the
price of noticing a later drift up to 2^(j-1) periods late; which side wins is an empirical question,
settled for Amendment 42 on practice data.

**What is not guaranteed.** Theorems 1 and 2 are about the pool the candidate was judged on. If the next
periods drift, a candidate that was better on the newest pool can be worse later, and the deployment
can be counted harmful by the evaluation's balanced-accuracy criterion; Corollary 3's oracle also
ignores label prices of training and later drift. The gap between the rule and the hindsight oracle,
which sees the future, is measured, not bounded.
