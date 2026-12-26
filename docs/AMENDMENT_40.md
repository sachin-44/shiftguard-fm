# Amendment 40: open, non-image streams (and Amendment 39, part 2)

Committed before any of these streams was run, and before the features were built from the data
(the build reads no prediction). Sachin approved the downloads on 26 Dec 2026.

## Amendment 39, part 2: the chosen rule

Practice (`results/amendment34/design39.json`, recovered share of the oracle's saving on CLEAR-10
two-way / camera traps two-way / CLEAR-10 many-class / camera traps many-class): kappa 1: -0.88 / 0.72 /
0.10 / -1.28; kappa 4: -0.63 / 0.46 / -0.10 / -0.98; **kappa 16: -0.61 / 0.76 / -0.23 / -0.14 (mean
-0.05, chosen)**; Amendment 34's rule on the same practice streams: -0.68 / 0.41 / 0.19 / -0.20 (mean
-0.07). The improvement on practice is small. The chosen rule is **b2_k16**: priced stopping, kappa 16,
s = 50, delta = 0.10. It is tested only on data neither rule has seen: the inspection worlds of
Amendment 35 (run in the same jobs as Amendment 34's rule) and the two open streams below.

## The open streams (`src/shiftguard/opendata.py`)

- **US census survey (ACS), California, 2014-2023**: one-year person files (2020 has no standard
  one-year file), 12,000 adults per year sampled with a seed; three yes-or-no questions on the same
  people: income above $50,000 (nominal), employed, has health insurance. Tabular features with scales
  and categories fixed from 2014. Terms: a US federal work; the Census Bureau asks to be cited and that
  the data never be used to identify anyone (it is not).
- **arXiv metadata, 2015-2024** (CC0 1.0, via the librarian-bots snapshot on Hugging Face): a paper's
  primary category, the ten most frequent; at most 600 papers per category and year (seeded); title and
  abstract embedded by a TF-IDF vocabulary and 256-dimension SVD fitted on 2015's training papers and
  then frozen. Both one-against-the-rest (ten streams) and every label at once.

Same stream design, prices and conditions as Amendment 34; misses and false alarms priced equally.
Seeds: census 4800-4809; arXiv two-way 4900-4909; arXiv every label 4950-4959. Policies: both rules
(Amendments 34 and 39), DISCERN, ease.ml/ci, never updating, RAR, UPF, CARA-CT, the plain gate,
ShiftGuard's earlier policies and the hindsight oracle (the every-label streams: Amendment 36's set).

## Declared (family ZL, Holm over twelve, Wilcoxon over ten seeds each)

On each of M2AD lighting, M2AD views, Real-IAD cameras (misses priced at ten false alarms, as declared in
Amendment 35), the census survey, arXiv two-way and arXiv every label: the chosen rule (b2_k16) costs
less per stream than never updating, and less than DISCERN. Failure: any prediction not holding,
reported as it falls. Amendment 34's rule is reported beside it without a prediction here (its own
predictions on the inspection worlds stand in Amendment 35).
