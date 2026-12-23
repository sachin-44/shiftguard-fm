# Amendment 30: Amendments 27 to 29 on a second real, long-running stream (camera traps, 2008–2013)

Declared on 24 Dec 2026 (IST), before any run on its test seeds (3200–3209) or test labels. Every
earlier result is kept as reported. Free GitHub CPU runners only; no GPU hours. New data access was
approved by the project owner for this round (iWildCam).

## Why

CLEAR-10 was the only long-running real stream so far, and on it the frozen model barely degrades, so
never updating was always cheapest (Amendments 26 to 29). A reviewer would ask what happens when errors
really do rise over time. This round repeats the drift-triggered and cost-aware rules on camera-trap
photographs, where new camera sites come online every year.

## Data (`src/shiftguard/wcs.py`, params `wcs`)

- **Source:** WCS Camera Traps (Wildlife Conservation Society, hosted by LILA BC), the collection the
  iWildCam benchmarks are drawn from. Licence: Community Data License Agreement, permissive variant 1.0
  (read in full: any use, attribution when data is published, no share-alike; results unrestricted).
- **Why not the WILDS iWildCam archive:** it sits on the same download server that cut all four FMoW
  attempts (Amendment 30 was first planned on FMoW-Time; every download was cut at about 7 GB and the
  server refused to resume, so FMoW was dropped and nothing from it was used). The WCS source is served
  photograph by photograph from LILA's public cloud bucket.
- **Choice, fixed before any result:** the ten labels present in every year 2008–2013 (LILA withholds
  photographs of people, so the label human is left out), at most 500 photographs per label and year
  (seeded sample), one period per year (six periods). 25,454 chosen, 25,173 embedded with frozen
  DINOv2-S/14 (281 could not be fetched). Fixed 70/30 train/test split by a hash of the index.
- Camera-trap photographs, not an inspection line. Features stay in an encrypted Actions cache; only
  aggregates are published.

## Design (frozen from here; `src/shiftguard/clearstream30.py`)

Amendment 29's stream code unchanged (`src/shiftguard/clearstream.py`), with periods 1–6 (updates from
period 3, so four update decisions per stream), both starts, clean and 25%-flipped labels, the same
declared costs, drift test and cost-aware threshold (a predicted rise of at least 0.02).

Practice labels (the first three in alphabetical order: aepyceros melampus, bos taurus, empty) with
seeds 100–102 (`results/amendment30/design.json`):

- Errors do rise here: the drift test fired in every period, and the cost-aware rule bought labels in
  53% of fired periods (against 9 of 159 on CLEAR-10).
- Mean cost per stream over the four conditions: cost-aware 1019.1, not updating 1020.4, Amendment
  27's ShiftGuard 1072.7, update every period 1597.5.
- Full start, clean labels: update every period 962.7, cost-aware 1077.9, not updating 1195.4.
- Wrong labels: update every period made about 2 harmful updates per stream; the cost-aware rule none.

The test uses the seven other labels and **fresh seeds 3200–3209**.

## Declared predictions

- **Point prediction:** over all four conditions, the cost-aware policy's mean cost per stream is within
  1% of not updating's (as in Amendment 29).
- **Tests** (family ZD; unit: the seed, 10 seeds, each the mean over the seven labels; Wilcoxon
  signed-rank, two-sided, Holm over 4):
  1. all conditions, cost per stream: cost-aware − update every period **lower**;
  2. all conditions, cost per stream: cost-aware − Amendment 27's ShiftGuard **lower**;
  3. full start, clean labels, cost per stream: cost-aware − not updating **lower** (it beats never
     updating where errors rise);
  4. wrong labels, harmful updates: cost-aware − update every period **lower**.

**Supported** if the point prediction holds and all four tests come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- **Updating every period is expected to be cheapest with a full start and clean labels** (962.7 against
  1077.9 for cost-aware in practice). We do not predict that ShiftGuard beats it there; ShiftGuard's
  advantage is that it does not collapse when labels are wrong.
- With wrong labels the cost-aware rule pays for labels and then rejects the update, so it costs more
  than not updating there (1045.5 against 974.3 in practice).
- Practice margins are small for the point prediction (ratio 0.9987); it can fail on fresh labels.
- Six yearly periods give only four update decisions per stream, fewer than CLEAR-10's eight.
