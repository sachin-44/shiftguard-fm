# Anonymous conference draft (superseded)

**Superseded by [`../iclr/`](../iclr/)**, which adds Amendments 3 and 4 (the review-based fix,
SigLIP, DDM, KSDD2). This IEEE draft covers v1 to Amendment 2 only; its statement that no
ShiftGuard variant beat never retraining is true for those stages and no longer the full picture.

`retrain_or_refrain.tex` is a short, double-blind IEEE-format draft of the study, titled "ShiftGuard-FM: Safe Model Updating for Foundation-Model Visual Inspection under Distribution Shift" (author names and the
repository link are left out on purpose). Every number in it comes from committed files:
`results/amendment1/analysis.json`, `results/v1/confirmatory.json`, `results/diagnostics/diagnostics.json`
and `docs/RESULTS.md`.

Build (needs `texlive-publishers` for IEEEtran and `pgfplots`):

```
cd docs/paper/conference
python3 make_fig_cost.py        # rewrites fig_cost_terms.tex from ../tables/diag_cost_terms.dat
pdflatex retrain_or_refrain.tex && pdflatex retrain_or_refrain.tex
```

No venue has been chosen and nothing has been submitted.
