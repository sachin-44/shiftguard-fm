# Fresh strict review of the benchmark route (28 Dec 2026)

A separate session with no access to earlier ratings reviewed the summary in docs/IDEA_SEARCH.md
(candidate B) for the NeurIPS Datasets and Benchmarks track. Its scores: 4/10 on that track, 2-3/10 as a
main-track paper. Reasons, most serious first: conclusions set by declared prices; oracle bounded by
our candidate generator; unstable ratio metric without intervals; adaptive 47-stage sequence with
pre-registration in our own repository only; frozen heads only; lag 0 borders on leakage; core data
not redistributable; single-change shifts; anomaly-detection data framed as supervised classification;
baselines possibly under-tuned and a method paper reframed; small scale. Prior work it named that we had
not weighed: Drift2Act (arXiv 2603.08578), DARE (arXiv 2611.10313), Katz (arXiv 2604.06438), Sima et al.
(2026), Beytur et al. (arXiv 2512.12816), Provably Safe Model Updates (arXiv 2512.01899), label delay in
online continual learning (Csaba et al., NeurIPS 2024), backward-compatible prediction updates (Träuble
et al., NeurIPS 2021), and label-efficient model selection (Okanovic et al., AISTATS 2025). Its three
changes and estimates: price-free frontiers with grounded prices and a sealed test set (about 5); real
backbone updates and gradual-drift streams (5 to 6); a maintained package with hidden test streams (6,
or 6 to 7 with all three).
