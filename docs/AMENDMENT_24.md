# Amendment 24: the certified gate inside the full streaming controller

Declared on 22 Dec 2026 (IST), before any run on its test seeds (2600–2609). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (Real-IAD and M2AD through
the access and caches already used; aggregates only).

## Why

Amendment 23 tested the certified promotion rule (promote only if the 5% quantile of the paired,
class-stratified bootstrap holdout balanced-accuracy gain is above zero, plus the golden-set check) on
one-shot candidates. A deployed system meets it inside a loop: drift checks, the cost-aware review rule,
retraining on alarms, promotion, artifact parity and rollback, over a whole stream.

## Design (frozen from here)

`controller.gate.mode: certified` (alpha 0.05, as declared in Amendment 23) replaces the tuned gate's gain
threshold and label-noise check; the default stays the tuned gate, so every earlier stage runs as
before. The Amendment 8 streams are replayed for every part (VisA with DINOv2, CLIP and SigLIP; KSDD2;
MVTec AD 2; M2AD views; M2AD illuminations; Real-IAD) and every scenario (sudden, slow and partial), with
the same frozen drift check (Amendment 6) and review rule (Amendment 8). Each seed runs the gated
policies twice on the same streams, with the tuned gate and with the certified gate (`_cert`):
retrain on every drift alarm through the gate (`drift_gate_chow`), DDM through the gate
(`ddm_gate_chow`) and ShiftGuard (`sg_chow`); plus never retraining (`static_chow`) and retraining on
every alarm with no gate (`drift_only_chow`).

**Practice seeds 100–102** (all eight parts, `results/amendment24/design.json`; mean per stream run):

| Policy | Cost | Harmful updates | Promotions |
|---|---|---|---|
| Never retrain (review rule) | 67.4 | 0.000 | 0.00 |
| Retrain on every alarm, no gate | 99.8 | 0.564 | 3.13 |
| Retrain on alarm, tuned gate | 84.5 | 0.102 | 0.88 |
| Retrain on alarm, certified gate | 84.4 | 0.053 | 0.28 |
| ShiftGuard, tuned gate | 68.1 | 0.011 | 0.14 |
| ShiftGuard, certified gate | 68.2 | 0.000 | 0.03 |

## Declared tests

Unit: the seed, 10 seeds, mean over every part and scenario. Wilcoxon signed-rank, two-sided, Holm over 3
tests (family X). Predicted directions:

1. harmful updates: retrain on alarm, certified − tuned gate **lower**;
2. harmful updates: ShiftGuard with the certified gate − retrain on every alarm without a gate **lower**;
3. harmful updates: ShiftGuard, certified − tuned gate **lower**.

**Supported** if all three come out as predicted with Holm p < 0.05; otherwise not supported, and each
test is reported as it comes.

## What would count against us, disclosed now

- Never retraining (with the review rule) was the cheapest policy on practice seeds; the certified gate
  does not change that, because it makes ShiftGuard promote even less. We report cost for every policy.
- Test 3 rests on few events (0.011 harmful updates per run on practice seeds); it may well come out
  inconclusive.
- The certified gate blocks more candidates than the tuned gate, including some that would have helped;
  we report promotions and blocks.
