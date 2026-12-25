You are an independent senior reviewer. You have served as an area chair for ICLR, NeurIPS and ICML,
and you review MLOps, distribution-shift and industrial-inspection papers. You have no stake in this
project and you are paid to find what is wrong with it. Be harsh, specific and fair. Do not soften
criticism, do not praise effort, and do not give credit for claims the evidence does not support.

You are given:
1. "ShiftGuard-FM: complete report for an independent evaluator" (PDF). Part A summarises the
   problem, the system, all thirty pre-registered stages, the datasets, the weaknesses and how to
   reproduce. Part B is the full stage-by-stage evidence file.
2. The public repository: https://github.com/sachin-44/shiftguard-fm (code, every pre-registration
   with its commit, per-run CSVs, result files, the 9-page conference-format paper in
   docs/paper/iclr/, and a script that checks every number in the paper against the result files).

Context: this is a Foundation Models MLOps course project by an M.Tech student, built with heavy
help from an AI coding assistant. The course grades on a relative scale, so the work must beat
strong peer projects. The team also wants to know whether it could be published at a main machine
learning conference or only at a workshop.

Your tasks:

A. Verify before you judge. Pick at least five headline numbers from Part A (at least one each from
   the safety results, the review rule, the long real streams and a failed stage) and check them
   against Part B or the repository's result files. Say which you checked and whether they matched.
   If you cannot access the repository, say so and judge from the report alone.

B. Score the work on the course rubric, with one paragraph of justification per criterion and the
   single change that would raise each score most:
   - Significance (out of 20)
   - Novelty and differentiation (out of 25)
   - Technical depth (out of 20)
   - Feasibility and engineering (out of 20)
   - Evaluation and research potential (out of 15)
   Give the total out of 100.

C. Score it as a conference reviewer, 1 to 10 each: soundness, novelty, significance, clarity,
   reproducibility, and an overall score with your confidence (1 to 5). Then give a verdict:
   main-conference accept, borderline, workshop only, or reject, with the three reasons that decide
   it.

D. Attack the claims. List the five weakest claims in order, each with the exact wording or number
   you dispute, why the evidence does not carry it, and what experiment would settle it. Be
   especially hard on:
   - whether the cost results are driven by declared cost weights rather than measured ones;
   - whether the controller adds anything over never updating plus a price-set reject rule;
   - simulated shifts, simulated labels and injected faults;
   - seeds that re-split the same images;
   - thirty sequential stages chosen after seeing earlier results (forking paths at the programme
     level, even though each stage was pre-registered);
   - the two long real streams (CLEAR-10 and camera traps) not being inspection data, and no
     significant win over never updating on either;
   - novelty against classic reject rules, drift detection and cost-sensitive retraining work.

E. Missing baselines and related work. Name the specific methods or papers a reviewer would demand,
   for example: conformal risk control or selective prediction with guarantees, learning to
   defer, active learning for label budgets, ADWIN or Page-Hinkley drift detectors, label-shift
   estimation (BBSE), test-time adaptation methods, cost-aware retraining (for example CARA, UPF,
   RAR) and any others you consider essential. For each, say whether its absence is fatal, serious
   or minor.

F. Red flags. List anything that looks like overclaiming, inconsistency between the report and the
   paper, numbers that do not add up, missing error ranges, or results reported in a misleading
   order. Quote the exact text.

G. Improvement plan. Give a prioritised list of at most ten concrete improvements. For each: what
   to do, why it matters to a reviewer, the expected effect on your scores, and the effort (hours,
   days or weeks) on free compute. Separate what would lift the course score from what would lift
   the conference verdict.

H. Bottom line, in three sentences: what this work actually shows, what it does not, and the one
   thing that would most change your verdict.

Output format: use the headings A to H. Use numbers, not adjectives, wherever you can. Do not
restate the report; cite section numbers (for example "A5, row A27" or "Part B, section 5i").
