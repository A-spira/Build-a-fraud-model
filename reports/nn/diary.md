# Neural Networks extension — experiment diary

> **Sources.** Every number comes from `reports/nn/results/` (`<E>_summary.csv`:
> mean ± SD over 5 seeds; `<E>_history.csv`: per epoch; `final_*.csv`) or
> `reports/v2/results/`; one flagged exception (first E3 run, from Git). No
> experiment uses 1996; only the business reading quotes block 4 (post-hoc).
> Audit protocol: `preregistration.md`. Full tables, per-seed epochs, figures
> and original revision notes: [appendix](diary_appendix.md).

## Summary (one page)

> Updated 2026-12-10 after the audit. E0–E4 keep their original conclusions;
> dated **Revision** notes mark what the audit overturned.

| exp. | question | result (source) | decision |
|---|---|---|---|
| E0 | Does the starter MLP overfit? | Yes: train PR-AUC 0.69 vs 0.13 on 1995; validation loss rises, ranking plateaus (`E0_summary.csv`) | Stop on PR-AUC, not loss |
| E1 | Does `pos_weight` help ranking? | Small MLP: −0.0077 with neg/pos, CI [−0.018, +0.003]; calibration much worse (`E1_summary.csv`, `bootstrap_D.csv`) | **Revised by E5**: keep ≈ 15 |
| E2 | Does regularisation help? | PR-AUC early stopping freezes 2 seeds of 5 at epoch 1–2 (`E2_summary.csv`) | Noisy stopping criterion |
| E3 | One-hot or embeddings? | Warm-up divides SD by ≈ 8 to 16; embeddings +0.0077, seeds CI [+0.004, +0.011], seeds + claims CI [−0.001, +0.019] (`E3_summary.csv`, `bootstrap_D.csv`) | Embeddings kept, **gain not demonstrated** |
| E4 | One network or average of 5? | Average reaches 0.128 despite 2 collapsed members (`E4_summary.csv`) | Average of 5 (insurance) |
| E5 | Does the recommended config, or an ingredient, beat v2 in CV? | No. v2 0.1472 ± 0.0040; warm-up −0.001 (0.4 SE); `pos_weight=1` −0.019 (7.5 SE, seeds + claims CI [−0.0335, −0.0069]; v2 tuned on these folds) (`E5_summary.csv`, `bootstrap_E5.csv`) | **We keep v2** (pre-registered rule) |
| E6 | Why does the final model's validation loss rise ×8? | At equal epoch: v2 ×4.3; lower lr, capacity or `pos_weight=1` (×2.4) reduce it (`E6_summary.csv`) | All three contribute; ranking unaffected |
| E7 | Is "MLP first in CV" robust? | No. 0.1469 ± 0.0052 over 10 ensembles; first 4 times out of 10; selection LR 6, EBM 3, RF 1 (`E7_selection.csv`) | Errata B; **no reselection** |
| business | Does the network beat the business rule at 10 % budget? | No: 42 frauds vs 50 of 213, McNemar p = 0.32 (block 4, 1996) | RF and business rule stay the reference |

**In one sentence.** The network is level with the best classical models
without beating them demonstrably; the diary shows why its training is
fragile and which results fail a noise check.

## Common setup

- **Question.** Does a network add anything, and how does it train reliably on
  ~700 frauds?
- **Metric: PR-AUC** on 1995 (prevalence ≈ 5.8 %; "never fraud" scores ≈ 94 %
  accuracy). It measures **ranking**, what triage needs. Also ROC-AUC, Brier,
  mean predicted probability.
- **One change per experiment.** Starter (E0): [64], ReLU, AdamW, lr 1e-3,
  batch 256, pos_weight 1, no dropout or weight decay, 100 epochs. Early
  stopping validates on the last 15 % of 1994 in `PolicyNumber` order.
- **Noise.** 5 seeds per arm; an effect needs |Δ| > 2 SE,
  `SE = sqrt(σa²/5 + σb²/5)`.

**What we believed → what the audit showed.** "Validation is the temporal end
of training" → `PolicyNumber` ignores months; it spans all of 1994 (*Revision
(2026-12-10, audit, finding C)*). "2 SE is an effect" → this SE ignores the
sampling of ~300 frauds (*Revision (2026-12-10, audit, finding D)*; bootstrap D).

---

## E0 — Starter MLP: exposing overfitting

[Appendix, E0](diary_appendix.md#e0--starter-mlp-exposing-overfitting).

**Observation.** Training loss falls from 0.5536 to 0.0912; mean validation
loss bottoms at epoch 25 (0.2892) and rises to 0.3851 by epoch 100.
**Hypothesis.** The network memorises training data and becomes
**over-confident**; ranking degrades more slowly than loss.
**Action.** 100 fixed epochs, 5 seeds, all metrics logged per epoch.
**Result.** 1995 PR-AUC **0.1274 ± 0.0061**, train 0.6861 ± 0.0037;
validation PR-AUC peaks at 0.1371 (epoch 57), 0.1343 at epoch 100.
**Conclusion.** Overfitting hits mainly **calibration** (mean probability
0.0598 → 0.0485); ranking is flat from epoch 40. Validation loss is the wrong
stopping signal.

## E1 — Class imbalance: positive-class weighting

[Appendix, E1](diary_appendix.md#e1--class-imbalance-positive-class-weighting).

**Observation.** At 6 % fraud, weighting positives is the reflex.
**Hypothesis.** `pos_weight` shifts probabilities up without reordering
claims: same PR-AUC, worse calibration.
**Action.** `pos_weight` = 1, 3.744, 14.017; 5 seeds each.
**Result.** PR-AUC 0.1274 / 0.1219 / 0.1197 (−0.0055, 1.8 SE; −0.0077,
2.5 SE). With neg/pos, mean probability 0.142 vs prevalence ≈ 0.058; Brier
0.0595 → 0.1081.
**Conclusion.** Weighting does not help this small MLP rank; scores shift
without reordering (true for this small MLP only). Calibration needs block 4.

**What we believed → what the audit showed.** "`pos_weight = 1` is enough" →
CI [−0.0183, +0.0028] contains 0, and in v2 `pos_weight=1` hurts (E5).
*Revision (2026-12-10, audit: bootstrap D, E5).*

## E2 — Regularisation: early stopping, dropout, weight decay

[Appendix, E2](diary_appendix.md#e2--regularisation-early-stopping-dropout-weight-decay).

**Observation.** E0 overfits.
**Hypothesis.** Early stopping on validation PR-AUC (patience 15) catches the
best epoch; dropout 0.3 and weight decay 1e-4 shrink the gap.
**Action.** Four cumulative arms, 5 seeds each.
**Result.** Early stopping: 0.1274 → 0.1034 ± 0.0332; epochs per seed 2, 32,
46, 1, 63. Dropout, weight decay: +0.0002 each.
**Conclusion — twist 2.** Validation PR-AUC is noisy early (0.0923 at epoch
1, 0.0766 at epoch 5), so two seeds stop before learning. The drop (−0.024,
1.6 SE) is a **lottery**, not a shift; regularisers cannot be judged.

## E3 — Categories: one-hot vs embeddings, and the warm-up fix

[Appendix, E3](diary_appendix.md#e3--categories-one-hot-vs-embeddings-and-the-warm-up-fix).

**Observation.** A single-seed run (seed 42) showed v2's embeddings collapsed (PR-AUC
0.0503, ROC-AUC 0.4442, epoch 1).
**Hypothesis.** A bug, or E2's stopping defect? A bug would show on training
data too.
**Action.** Six arms × 5 seeds, including a 10-epoch **warm-up** on both
representations and stopping on validation loss.
**Result.** embeddings_min10 0.1366 ± 0.0024 vs onehot_min10 0.1289 ± 0.0040:
+0.0077 (3.8 SE, seeds only). Naive embeddings collapse once in 5 (train
PR-AUC 0.4017).
**Conclusion.** **Twist 1:** a stopping artefact, not a bug. **Twist 3:**
warm-up divides SD by ≈ 16 (embeddings), ≈ 8 (one-hot). The auto-generated
report flags only E1 neg/pos and E3 embeddings as "effect", now with seeds +
claims CIs (`bootstrap_D.csv`): neither is a solid gain. Loss stopping gives
the best Brier, worst PR-AUC.

**What we believed → what the audit showed.** "The only solid gain" → CI
[−0.0007, +0.0185]: **plausible, not demonstrated**. *Revision (2026-12-10,
audit: bootstrap D).*

## E4 — Variance: one network vs the average of 5 networks

[Appendix, E4](diary_appendix.md#e4--variance-one-network-vs-the-average-of-5-networks).

**Observation.** One network is a lottery (SD 0.034); v2 averages 5.
**Hypothesis.** A collapsed network weighs little in a logit average.
**Action.** E2 config: one network (5 seeds) vs one average of those 5.
**Result.** 0.1038 ± 0.0337 vs 0.1278, though the ensemble **contains both
collapsed networks**.
**Conclusion.** Averaging is **insurance**: it matches the stable arms
(0.1289). E4 had one ensemble; E7 measures SD 0.0052 between 10 ensembles.

**What we believed → what the audit showed.** "This explains v2 ranking first
in CV" → true for seed 42 only; first 4 times out of 10 (E7). *Revision
(2026-12-10, audit: E7).*

---

## Final confirmation: the retained v2 config, instrumented

**Action.** v2 hyper-parameters (`best_params.json`: [256, 128], dropout
0.417, lr 0.00659, pos_weight 14.97, 5 seeds) in anchored CV ≤ 1995.
**Result.** **0.1537 ± 0.0469**, the v2 CV exactly (test-checked).
**Conclusion.** Same risk as E2–E3 (fold 2: seeds 45, 46 stop at epoch 3).
Validation loss bottoms at epochs 1–9, then rises up to ×8.1.

**What we believed → what the audit showed.** "Scores come from restored
networks" → `refit_full=True`; E0–E4 inform early stopping, not v2 directly
(*Revision (2026-12-10, audit, finding F)*). "The rise comes from
`pos_weight≈15`" → first revised to "persists with `pos_weight=1`, ×4.6 vs
×5.5" (*finding G*); at equal epoch ×2.4 vs ×4.3: `pos_weight` contributes
(*Revision (2026-12-10, second audit)*, E6).

---

## Audit — E5, E6, E7 and bootstrap D (2026-12-10)

Pre-registered before computing; results **confirmatory**, close to an
independent audit's pilots.

**What we believed → what the audit showed.** "Pilots used other seeds" →
they used v2 seeds 42, 100, 200, 300, 400, 500, 600, 700, and 42–400 for the
recommended config and v2 + both. For shared arms/seeds, E5 and E7 are a **reproduction on another
platform** (macOS instead of Linux), not an independent replication. New:
seeds 800, 900 (E7), arms "warm-up only" and "`pos_weight=1` only" (E5), the
platform. *Revision (2026-12-10, second audit)*; `preregistration.md`,
addendum "the seeds were not new".

### Bootstrap D — do the E1 and E3 gaps survive sampling noise?

**Observation.** The E1–E3 SE holds seed noise only.
**Hypothesis.** With claim noise, gaps of ≈ 0.008 vanish.
**Action.** B = 2000; 1995 claims (stratified, paired) and seeds resampled.
**Result** (`bootstrap_D.csv`, seeds + claims CIs). E3 embeddings +0.0077
[−0.0007, +0.0185]; E1 neg/pos −0.0077 [−0.0183, +0.0028]; E1 sqrt −0.0055
[−0.0150, +0.0038].
**Conclusion.** None of the three gaps tested (E1, E3) is demonstrated; for
E5, see its bootstrap.

### E5 — does the recommended configuration beat v2?

**Observation.** The diary's recommended config (embeddings, [64], lr 1e-3,
`pos_weight=1`, warm-up) was never trained.
**Hypothesis.** If E1–E3 transfer, warm-up and `pos_weight=1` help v2.
**Action.** Anchored CV, 5 arms × 5 ensembles, 2×2 design plus the
recommended config; replace v2 only if beaten by > 2 SE.
**Result** (`E5_summary.csv`, `bootstrap_E5.csv`).

| arm | CV PR-AUC | Δ vs v2 | SE | CI seeds + claims |
|---|---|---|---|---|
| v2 | 0.1472 ± 0.0040 | — | — | — |
| + warm-up | 0.1462 ± 0.0035 | −0.0010 | 0.4 SE | [−0.0104, +0.0091] |
| + `pos_weight=1` | 0.1285 ± 0.0038 | −0.0187 | 7.5 SE | [−0.0335, −0.0069] |
| + both | 0.1300 ± 0.0049 | −0.0172 | 6.1 SE | [−0.0317, −0.0052] |
| recommended | 0.1325 ± 0.0052 | −0.0146 | 5.0 SE | [−0.0295, −0.0017] |

2×2 main effects: warm-up +0.0002 (0.1 SE), `pos_weight=1` −0.0175
(9.5 SE). Seed 42 reproduces the published v2 CV and is the best ensemble.
**Conclusion.** **We keep v2.** Warm-up adds nothing to averaged, refit
networks; `pos_weight≈15` helps the wide, high-lr network. v2 was tuned on
these same folds, an unquantified bias. No v3 lead.

### Bootstrap of E5 — do the gaps survive claim noise?

**Observation.** E5 SEs hold claims fixed.
**Hypothesis.** Claim noise could erase the gaps, as in E1 and E3.
**Action.** Post-hoc (addendum written before computing, after the audit
reported the result): B = 2000, seed 2026, claims resampled within folds,
stratified, paired.
**Result.** The three `pos_weight=1` arms' CIs exclude 0; warm-up's does not.
**Conclusion.** The `pos_weight=1` cost (7.5 SE, CI [−0.0335, −0.0069]) is
robust to seed and claim noise, within this protocol; v2's tuning on these
folds is not corrected.

### E6 — Learning rate, capacity, refit: the validation-loss rise

**Observation.** Final-model validation loss rises up to ×8.1.
**Hypothesis** (pre-registered). `pos_weight≈15` and high lr cause it, not
capacity.
**Action.** 1994 → 1995, one factor at a time, 5 networks per arm. Post-hoc:
rise at equal epoch H = 17 (shortest training).
**Result** (`E6_summary.csv`, medians).

| arm | PR-AUC | rise final/min | rise at H = 17 |
|---|---|---|---|
| v2 | 0.1330 | ×5.5 | ×4.3 |
| lr 3e-4 / 1e-3 / 3e-3 | 0.1262 / 0.1276 / 0.1275 | ×2.2 / ×5.9 / ×6.6 | ×1.1 / ×1.8 / ×3.5 |
| [16] / [64] / [128, 64] | 0.1309 / 0.1342 / 0.1330 | ×2.8 / ×3.5 / ×5.4 | ×1.4 / ×2.1 / ×3.0 |
| `refit_full=False` | 0.1251 | ×5.5 | ×4.3 |
| `pos_weight=1` | 0.1283 | ×4.6 | ×2.4 |

H = 10 and 15 give the same ordering within each factor.
**Conclusion.** Learning rate, capacity **and** `pos_weight` all contribute:
the hypothesis was partly right (pos_weight, lr), partly wrong (capacity).
One-factor-at-a-time cannot split the effect. Ranking barely moves; refit's
+0.008 is plausible, not demonstrated (≈ 1.5 SE).

**What we believed → what the audit showed.** "Loss rises almost as much with
`pos_weight=1`" → ×4.6 vs ×5.5 compared unequal training lengths. *Revision
(2026-12-10, second audit).*

### E7 — is "MLP first in CV" robust?

**Observation.** "MLP first" rested on seed 42.
**Hypothesis.** Ranking and selection depend on the seed.
**Action.** 10 v2 ensembles; v2 selection rule replayed for each.
**Result** (`E7_selection.csv`). 0.1469 ± 0.0052; seed 42 ranks 2nd;
the MLP is first 4 times out of 10; retained LR 6, EBM 3, RF 1.
**Conclusion.** A typical MLP is level with the RF (0.1477). No reselection
(errata B).

### Business reading (block 4, 1996, post-hoc)

At the 10 % budget, of 213 frauds: business rule 50, network 42, RF 41; cost
(`10 × FN + FP`) 1,989, 2,077, 2,088. McNemar rule/network p = 0.32; a paired
bootstrap outside the protocol gives +0.023 PR-AUC, CI [−0.002, +0.062].
**The network does not beat the business rule.**

---

## Final configuration

**The compared MLP stays the v2 MLP** (`best_params.json`, seed 42): the
protocol was frozen (`29d1e28`) and 1996 read (non-pristine holdout).

| choice | value | evidence |
|---|---|---|
| categories | embeddings ≤ 8 | E3: CI [−0.001, +0.019], **not demonstrated** |
| layers | [256, 128], dropout 0.42 | v2 search; E6: PR-AUC flat (0.131 to 0.134), raises loss rise; **no experiment prefers it** |
| lr | 0.0066 | v2 search; E6: best of 4, < 2 SE |
| `pos_weight` | ≈ 15 | E5: −0.019 without (7.5 SE, CI [−0.0335, −0.0069]; tuned on these folds); E6: contributes to the rise, not to ranking |
| stopping | PR-AUC, patience 15, no warm-up | E5: warm-up −0.001 (0.4 SE); E0, E3: loss stops too early |
| `refit_full` | yes | E6: +0.008, **plausible, not demonstrated** |
| networks | average of 5 | E4 (insurance); E7: ±0.005 remains |
| weight decay, batch | 0.00105, 128 | v2 search only; no diary experiment |

**What we believed → what the audit showed.** "The recommended config is a
v3 lead" → 0.1325 vs 0.1472 (CI [−0.0295, −0.0017]). *Revision (2026-12-10,
audit: E5).*

## Limitations

- Anchored CV is temporal only between 1994 and 1995; within 1995, folds
  follow `PolicyNumber` (errata C). Chronological CV (E7c) is deferred.
- Other families have one CV run: their variance is not measured.
- v2 was tuned on the E5/E7 folds; neither SEs nor the post-hoc E5 bootstrap
  correct this bias.
- For shared seeds, E5 and E7 reproduce the audit pilots on another platform.
- E6 varies one factor at a time and cannot apportion the loss rise.
- Determinism: byte-identical CSVs across two runs on the same machine
  (`make nn-audit-determinism`); elsewhere only orders of magnitude.
- Cost: ≈ 37 s per fold per v2 ensemble (`timings.csv`); other families untimed.

**Message.** The network is not demonstrably better than classical ML. The
lasting output is a method: several seeds, CIs that include sampling noise,
and testing whole configurations rather than ingredients.
