# Pre-registration — audit experiments E5, E7 and bootstrap D (block 5)

> Translated from French on 2026-12-10. Content unchanged. Original: tag `fr-original`.

> Written and **committed on 2026-12-10, before any computation** of E5, E7 and
> the bootstrap. The commit order of the `nn-audit` branch is the proof: this
> file precedes every commit of `E5_*`, `E7_*` or `bootstrap_*` results.
> Code: `src/nn_audit.py`. Targets: `make nn-audit` (`make nn-audit-smoke` for
> the quick version).

## Honest status: confirmatory, not pristine

An independent audit has already run pilot versions of these analyses, on
another machine (Linux) and with other seeds: several ensembles of the v2 MLP in
CV, the configuration recommended by the diary, and a bootstrap over claims. We
therefore know orders of magnitude. E5 and E7 are **confirmatory replications**
of these pilots, with seeds fixed here and a decision rule written before we
see our own numbers.

## Common safeguards

- **1996 is never loaded.** All data goes through
  `nn_experiments.load_cv_frame` or `load_pseudo_split`, which call
  `assert_no_1996`.
- The v2 scores (`reports/v2/results/cv_folds.csv`, `fold_info.csv`) are
  **read**, never rewritten.
- **No reselection.** The v2 MLP compared with classical ML and the deployed
  Random Forest stay unchanged, whatever the result. An arm that wins becomes a
  **v3 lead**, and it is **not** evaluated on 1996.
- Result CSVs contain no durations: fit durations go to
  `reports/nn/results/timings.csv`, which is excluded from the determinism
  checks.

## E5 — final configuration

**Question.** Does the configuration recommended by the diary, or one of its
ingredients added to the v2 MLP, do better than the v2 MLP in CV?

**Setup.** Anchored CV ≤ 1995 (`AnchoredTemporalSplit`, 4 folds, the same as
v2). Each arm is an **ensemble of 5 networks** (`n_seeds=5`), with
`refit_full=True` everywhere, as in deployment.

| arm | definition |
|---|---|
| `v2` | hyperparameters from `reports/v2/results/best_params.json`, unchanged |
| `v2+chauffe10` | v2 + `min_epochs=10` (10-epoch warm-up) |
| `v2+pos_weight1` | v2 + `pos_weight=1` |
| `v2+chauffe10+pos_weight1` | v2 + both |
| `reco_journal` | embeddings ≤ 8, layers [64], lr 1e-3, dropout 0.3, weight decay 1e-4, `pos_weight=1`, batch 256, warm-up 10, patience 15, at most 100 epochs (the E3 `embeddings_min10` configuration) |

**Ensemble seeds**: 42, 100, 200, 300, 400. An ensemble with seed `s` uses
networks `s` to `s+4`; the seeds are at least 5 apart, so no network is shared
between two ensembles. Seed 42 is the one of the published v2 run: the `v2` arm
at seed 42 **must reproduce** the per-fold PR-AUC of v2 (anchor point, checked
by a test). The other four seeds are new.

**Metric.** For each ensemble: PR-AUC averaged over the 4 folds. For each arm:
mean and standard deviation of this value over the 5 ensembles.

**Decision rule.** We keep v2 unless an arm beats it by more than **2 standard
errors**: `Δ = mean(arm) − mean(v2)` and `SE = sqrt(σ_arm²/5 + σ_v2²/5)`. A gap
below 2 SE is "indistinguishable from noise". The gap paired by seed is reported
for information.

**2×2 design (arms 1 to 4).** Main effect of the warm-up: mean of the arms with
warm-up minus mean of the arms without. Main effect of `pos_weight=1`: likewise.
Interaction: `(v2+chauffe10+pos_weight1 − v2+pos_weight1) − (v2+chauffe10 − v2)`.
Each effect is given with its SE, computed from the spread between ensembles.

**Known bias, in favour of v2.** The v2 hyperparameters were chosen by random
search **on these same folds**. Its CV PR-AUC is therefore optimistic, and this
bias disadvantages the other arms.

## E7 — robustness of the ranking "MLP first in CV"

**E7a, distribution.** Ten v2 MLP ensembles in anchored CV: the 5 of the `v2`
arm of E5, plus 5 new ones at seeds 500, 600, 700, 800 and 900. We report the
mean, standard deviation, minimum, maximum and the rank of the published value
(seed 42).

**E7b, sensitivity of the 1-SE rule.** For each of the 10 ensembles, we replace
the per-fold PR-AUC of the MLP in `cv_folds.csv` (in-memory copy) with its own.
We then run everything again through `evaluate.select_on_cv` with the v2 config,
and count the best model in CV and the retained model. Planned reading: if the
retained model changes for a non-negligible share of the ensembles, the v2
selection was fragile. This finding is documented in `reports/errata.md`,
**without reselection**.

Limitation known from the start: only the MLP varies. For lack of time, the other
families keep their single v2 run (one seed). The variance of the trees is
therefore not measured here.

**E7c, chronological order.** This part is **postponed**: CV with a true
`(Year, Month, WeekOfMonth)` sort. Only the finding is documented (errata,
finding C): frauds per fold and month coverage.

## Bootstrap D — uncertainty of the E1 and E3 gaps

**Comparisons** (read from `E1_predictions.csv.gz` and
`E3_predictions.csv.gz`, pseudo split 1994 → 1995):
- `embeddings_min10 − onehot_min10` (E3);
- `pos_weight=neg/pos − pos_weight=1` and `pos_weight=sqrt(neg/pos) − pos_weight=1`
  (E1).

**Method.** B = 2000 draws, `numpy` generator with seed 2026. At each draw, we
resample (i) the 1995 claims, stratified by class, with the same indices for
both arms, and (ii) the 5 seeds of each arm, with replacement and independently.
The statistic is the difference of the mean PR-AUCs. We report two 95 % CIs
(percentiles) side by side: **seeds only** (claims fixed) and **seeds + claims**.

**Rule.** A gap is a "solid gain" only if the **seeds + claims** CI excludes 0.
Otherwise, the wording "only solid gain" is removed from the documentation.

## Not done in this pass (submission deadline)

- ~~**E6** is not run~~: see the addendum below.
- **Five seeds** for RF, EBM, CatBoost and XGBoost (see E7b).
- **E7c**, the CV in chronological order.
- **Second pass** for the determinism check of E5 and E7 (determinism is checked
  by the seed-42 anchor and by the existing tests).

These points appear as limitations in the diary.

## Addendum of 2026-12-10 (committed before computing E6)

E6 costs little compute (single networks on the pseudo split): it is run after
all, in a reduced version.

**E6 — learning rate, capacity, refit.** Pseudo split (training on 1994,
evaluation on 1995). Each arm is a **single network** (`n_seeds=1`), at seeds
42, 100, 200, 300 and 400, with epoch-by-epoch tracking (`record_history=True`).
Only one factor changes at a time around v2:
- learning rate ∈ {3e-4, 1e-3, 3e-3}, plus v2 (0.0066);
- layers ∈ {[16], [64], [128, 64]}, plus v2 ([256, 128]);
- `refit_full=False`, plus v2 (`True`);
- `pos_weight=1`, plus v2 (≈ 15). This factor is added to explain the rise of
  the validation loss.

**Descriptive question, without a selection rule.** Which factor explains the
rise of the validation loss of the final model (up to ×8 its minimum in
`final_history.csv`)? Planned reading: we compare, per arm, the median of the
ratio "final validation loss / minimum", the epoch of the loss minimum and the
1995 PR-AUC. Hypothesis: the rise comes mainly from `pos_weight≈15` and the high
learning rate (fast over-confidence), not from capacity. No E6 result changes a
model or is evaluated on 1996.

## Addendum of 2026-12-10 (second audit) — correction: the seeds were not new

Two sentences above are **false**. They stay visible; this addendum corrects
them.

- "with other seeds" (section *Honest status*; French original: « avec d'autres
  seeds »);
- "The other four seeds are new." (section *E5*; French original: « Les quatre
  autres seeds sont nouvelles. »).

**Seeds actually used by the independent audit's pilots** (Linux):
- v2 MLP: ensembles at seeds 42, 100, 200, 300, 400, 500, 600 and 700;
- recommended configuration (`reco_journal`) and v2 + warm-up + `pos_weight=1`
  (`v2+chauffe10+pos_weight1`): seeds 42, 100, 200, 300 and 400.

**What is actually new in E5 and E7:**
- seeds 800 and 900 in E7 (the two v2 ensembles the audit had not run);
- the arms "warm-up only" (`v2+chauffe10`) and "`pos_weight=1` only"
  (`v2+pos_weight1`) in E5;
- the platform: macOS (Darwin arm64) instead of Linux.

**Consequence.** For the arms and seeds shared with the audit (v2 at seeds 42 to
700, `reco_journal` and `v2+chauffe10+pos_weight1` at seeds 42 to 400), E5 and
E7 are a **reproduction on another platform**, not a replication with an
independent draw. Only the seeds and arms listed above bring new random draws.
The decision rule, written before our own numbers, is unaffected.

## Addendum of 2026-12-10 (second audit) — claims bootstrap for E5, written before computing it

**Honest status: post-hoc.** This analysis is decided after E5 was computed and
published, and the second audit has already communicated its result. It is
written down here, before we run our own code, only to fix the method; it is
not a blind test.

**Why.** The "n SE" of E5 only measure the noise **between ensembles**: the
claims of 1995 in each fold are held fixed. This is the error that bootstrap D
corrects for E1 and E3.

**Data.** `reports/nn/results/E5_predictions.csv.gz` (out-of-fold
probabilities of each arm, ensemble seed and fold; no retraining, no 1996).

**Statistic.** For each arm: PR-AUC of each ensemble on each fold, averaged
over the 4 folds, then over the ensembles. Gap = arm − `v2`, for the 4 other
arms.

**Method.** B = 2000 draws, `numpy` generator with seed 2026. At each draw:
(i) the claims are resampled **within each fold**, stratified by class, with the
same indices for all arms (paired); (ii) the 5 ensembles of each arm are
resampled with replacement, independently between arms. Two 95 % CIs
(percentiles) side by side: **seeds only** (claims fixed) and **seeds + claims**.
Output: `reports/nn/results/bootstrap_E5.csv`.

**Reading rule.** A gap is called "robust to seed and claim noise, within this
protocol" only if the **seeds + claims** CI excludes 0. Otherwise it is
"not demonstrated". In both cases, the known bias remains: v2 was tuned on these
same folds, and the bootstrap does not correct this bias. No model changes
(the v2 MLP stays the compared MLP).

**E6, related note.** The E6 reading planned above ("final validation loss /
minimum") compares trainings of different lengths, because early stopping ends
them at different epochs. The second audit adds, post-hoc, the rise **at equal
epoch** (loss at epoch H / minimum up to H, H = the shortest training among all
networks, plus H = 10 and 15), computed from `E6_history.csv` without
retraining.
