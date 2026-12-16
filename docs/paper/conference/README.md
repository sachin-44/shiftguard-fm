# Anonymous conference draft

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
