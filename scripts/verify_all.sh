#!/usr/bin/env bash
# Strict self-check: recompute every pre-registered analysis from the committed per-run results,
# fail if any analysis file changes, then check every number in the paper and reports against them.
# Usage: bash scripts/verify_all.sh   (also `make verify`; runs in CI)
set -euo pipefail
export PYTHONPATH=src
python -m shiftguard.analysis >/dev/null
python -m shiftguard.amendment2 >/dev/null
if [ -f results/amendment3/dinov2_vits14/runs.csv ]; then python -m shiftguard.amendment3 >/dev/null; fi
if [ -f results/amendment4/ksdd2/runs.csv ]; then python -m shiftguard.amendment4 >/dev/null; fi
if [ -f results/amendment5/realiad/runs.csv ]; then python -m shiftguard.amendment5 >/dev/null; fi
if [ -f results/amendment6/realiad/runs.csv ]; then python -m shiftguard.amendment6 >/dev/null; fi
if [ -f results/amendment7/m2ad_view/runs.csv ]; then python -m shiftguard.amendment7 >/dev/null; fi
if [ -f results/amendment8/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment8 >/dev/null; fi
if [ -f results/amendment9/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment9 >/dev/null; fi
if [ -f results/amendment10/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment10 >/dev/null; fi
if [ -f results/amendment12/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment12 >/dev/null; fi
if [ -f results/amendment13/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment13 >/dev/null; fi
if [ -f results/amendment14/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment14 >/dev/null; fi
if [ -f results/amendment15/visa_dinov2/runs.csv ]; then python -m shiftguard.amendment15 >/dev/null; fi
if [ -d results/amendment16/runs ]; then python -m shiftguard.adaptation >/dev/null; fi
if [ -d results/amendment17/runs ]; then python -m shiftguard.adaptation a17 >/dev/null && python -m shiftguard.adaptation design17 >/dev/null; fi
if [ -d results/amendment18/runs ]; then python -m shiftguard.selfadapt >/dev/null; fi
if [ -d results/amendment19/runs ]; then python -m shiftguard.tiered >/dev/null; fi
if [ -d results/amendment20/runs ]; then python -m shiftguard.tiered3 >/dev/null; fi
if [ -d results/amendment21/runs ]; then python -m shiftguard.budget >/dev/null; fi
if [ -d results/amendment22/runs ]; then python -m shiftguard.unified >/dev/null; fi
if [ -d results/amendment23/runs ]; then python -m shiftguard.certified >/dev/null; fi
if [ -d results/amendment24/runs ]; then python -m shiftguard.streamgate >/dev/null; fi
if [ -d results/amendment25/runs ]; then python -m shiftguard.certified25 >/dev/null; fi
if [ -d results/amendment26/runs ]; then python -m shiftguard.clearstream >/dev/null; fi
if [ -d results/amendment27/runs ]; then python -m shiftguard.clearstream27 >/dev/null; fi
if [ -d results/amendment28/runs ]; then python -m shiftguard.clearstream28 >/dev/null; fi
if [ -d results/amendment29/runs ]; then python -m shiftguard.clearstream29 >/dev/null; fi
if [ -d results/amendment30/runs ]; then python -m shiftguard.clearstream30 >/dev/null; fi
python -m shiftguard.lifecycle verify
git diff --exit-code -- results/amendment1/analysis.json results/amendment2/analysis.json \
  results/amendment3/analysis.json results/amendment4/analysis.json results/amendment5/analysis.json \
  results/amendment6/analysis.json results/amendment7/analysis.json results/amendment8/analysis.json results/amendment9/analysis.json \
  results/amendment10/analysis.json results/amendment12/analysis.json \
  results/amendment13/analysis.json \
  results/amendment14/analysis.json results/amendment15/analysis.json \
  results/amendment16/analysis.json results/amendment17/analysis.json results/amendment17/design.json results/amendment18/analysis.json results/amendment19/analysis.json results/amendment20/analysis.json results/amendment21/analysis.json results/amendment22/analysis.json results/amendment23/analysis.json results/amendment24/analysis.json results/amendment25/analysis.json results/amendment26/analysis.json results/amendment27/analysis.json results/amendment28/analysis.json results/amendment29/analysis.json results/amendment30/analysis.json
echo "analyses reproduce from the committed runs"
python docs/paper/iclr/make_tables.py >/dev/null
git diff --exit-code -- docs/paper/iclr/tab_tests_a34.tex docs/paper/iclr/tab_totals_a34.tex docs/paper/iclr/tab_sens_a34.tex docs/paper/iclr/tab_ablations_a34.tex docs/paper/iclr/fig_cost_a34.tex docs/paper/iclr/tab_a6.tex docs/paper/iclr/tab_a7.tex docs/paper/iclr/tab_a8.tex docs/paper/iclr/tab_a9.tex docs/paper/iclr/tab_a10.tex docs/paper/iclr/tab_a12.tex docs/paper/iclr/tab_a13.tex docs/paper/iclr/tab_a14.tex docs/paper/iclr/tab_a15.tex docs/paper/iclr/tab_a16.tex docs/paper/iclr/tab_a18.tex docs/paper/iclr/tab_a19.tex docs/paper/iclr/tab_a20.tex docs/paper/iclr/tab_a21.tex docs/paper/iclr/tab_a22.tex docs/paper/iclr/tab_a23.tex docs/paper/iclr/tab_a24.tex docs/paper/iclr/tab_a25.tex docs/paper/iclr/tab_a26.tex docs/paper/iclr/tab_a27.tex docs/paper/iclr/tab_a28.tex docs/paper/iclr/tab_a29.tex docs/paper/iclr/tab_a30.tex docs/paper/iclr/tab_nn_design.tex
echo "paper tables and figure regenerate unchanged"
python scripts/verify_claims.py
