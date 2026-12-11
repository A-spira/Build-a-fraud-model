# Errata — corrections to frozen files

> **2026-12-10.** The frozen files (`configs/bloc2*.yaml`, `configs/bloc4.yaml`,
> `reports/bloc2_decisions.md`, `reports/bloc2_v2_decisions.md`,
> `reports/bloc4_decisions.md`, `reports/v2/`, `reports/results/`,
> `reports/predictions/`) are **not modified**: they document what was
> decided, and when. The errors they contain are corrected here. These
> corrections come from an independent audit of the "Neural Networks" extension
> (block 5), checked by us. The numbers come from CSV files produced by the code
> (sources cited). No correction changes a retained model: see
> "Why we do not reselect".
>
> **2026-12-10, second audit.** A second pass of the same audit found three
> further errors, this time in the documents of the Neural Networks extension
> (pre-registration, diary, oral notes, READMEs). They are listed in the last
> section, "Second audit (2026-12-10)". The wrong statements stay visible where
> they were written (pre-registration addenda, "Revision" notes); this file
> records what was wrong and what replaces it.

## C — `PolicyNumber` follows the years, not the months

**What was written.** `PolicyNumber` was presented as a time axis. In
particular:
- `reports/bloc2_v2_decisions.md` (`mlp` row of §4): early stopping of the MLP
  uses « les 15 % de lignes **les plus récentes** du train du fold » (the 15 %
  **most recent** rows of the fold's training set);
- §2 of the same document splits 1995 into « 4 blocs contigus » (4 contiguous
  blocks; true), later read as folds that follow each other in time (false
  within 1995);
- `reports/eda_findings.md`: « ID + proxy temporel » (ID + time proxy).

**What is true.** `PolicyNumber` increases **by year**. The rows of 1994 come
before those of 1995, which come before those of 1996. **Within a year, the
order is not chronological.** Check on the data ≤ 1995
(`data/raw/carclaims.csv`, column `Month`):

| check | 1994 | 1995 |
|---|---|---|
| Spearman correlation month / `PolicyNumber` | 0.083 | −0.093 |
| months covered by the last 15 % of rows (internal validation of the MLP) | 12 of 12 | — |
| months covered by each of the 4 folds of the anchored CV | — | 12 of 12, for every fold |

If 1995 were sorted by actual date (`Month`, `WeekOfMonth`), the four blocks
would hold 115, 26, 53 and 107 frauds, versus 76, 72, 69 and 84 in
`PolicyNumber` order. The prevalence therefore varies strongly with the month.
PR-AUCs of folds with different prevalences cannot be compared directly (the
chance level of the PR-AUC is the prevalence of the fold).

**Scope.**
- **The cut between years remains temporal.** The 1996 holdout does come after
  1994-95, and so does the "pseudo" split (1994 → 1995). The conclusions on 1996
  and on the pseudo split do not change.
- **The anchored CV is temporal only between 1994 and 1995.** Its 4 validation
  folds are 4 samples of 1995, each covering the whole year. The statement "fold
  *j* learns on everything that precedes it" remains true in `PolicyNumber`
  order, not on the calendar. Part of the training set of folds 2 to 4 (the
  preceding blocks of 1995) is therefore **contemporaneous** with the validation
  block. The risk of temporal leakage is low: no variable aggregates information
  across claims, and each row is a distinct claim. But the CV partly measures a
  "same period" performance, which is easier than a true forecast.
- **The internal validation of the network** (early stopping) is not the
  "recent end" of the training set: it is the last 15 % of rows in
  `PolicyNumber` order, which cover the 12 months of the last training year.
- **The change in PR-AUC from one fold to the next** (for example 0.10 → 0.20
  for the MLP) cannot be read as an effect of "more history" alone: the folds
  are not ordered in time.

**Correction applied outside the frozen files.** Docstrings in `src/`
(`estimators`, `nn_experiments`, `evaluate`, `bloc4`), texts of the report
generator, diary, notebook 05 and oral notes: "last rows in `PolicyNumber`
order, which is not chronological within a year".

**Not done (deadline).** Replaying all families in a CV in true chronological
order (planned as E7c in `reports/nn/preregistration.md`, postponed).

## B — the 1-SE rule inherits the variance of a single MLP run

**What was written.** `reports/v2/model_comparison.md`,
`reports/v2/decision_matrix.md` and `reports/v2/results/cv_selection.json`: the
network (MLP) is "best in CV" (PR-AUC 0.1537); the 1-SE rule retains the Random
Forest, the simplest of the models within one standard error of the best.

**What E7 shows** (`reports/nn/results/E7_selection.csv`, protocol
pre-registered in `reports/nn/preregistration.md`). The v2 MLP is an ensemble of
5 networks whose score depends on the seed. We trained **10 v2 ensembles** in
the same anchored CV (seeds 42, 100… 900; seed 42 exactly replays the published
run), then passed each one through `evaluate.select_on_cv`, with the unchanged
v2 scores of the other families.

| | value |
|---|---|
| CV PR-AUC of the MLP, 10 ensembles | mean 0.1469, standard deviation 0.0052, from 0.1392 to 0.1550 |
| published run (seed 42) | 0.1537, 2nd of the 10 |
| RF v2 (a single run) | 0.1477 |
| MLP first in CV | 4 ensembles out of 10 (otherwise the RF is first) |
| model retained by the rule | logistic regression 6 times, EBM 3 times, **RF 1 time** (seed 42) |

**Reading.**
- "The MLP is the best model in CV" is **true for the published run, not in
  general**. A typical MLP ensemble (0.147) is on par with the RF (0.148).
- The 1-SE rule retains the simplest of the models close to the best. The
  "best" changes with the seed of the MLP, so the retained model changes too.
  When the RF is first, the logistic regression is within one standard error
  of it and is retained. When the MLP is first, the retained model depends on
  the profile of its scores **per fold** (the standard error is that of the
  per-fold paired differences), not only on its mean. Seed 700 has a higher mean
  than the published run (0.1550 versus 0.1537) and yet leads to the EBM being
  retained. The RF is retained only with the published run.
- The rule remains **valid**: it was applied as pre-registered. But its result
  depends on a draw it could not see: it compared fold means of **a single
  run** per family. The variance of the other families (RF, EBM…) was not
  measured here (five seeds per family, planned but postponed); their ranking
  could move too.

**Scope.** The gaps between LR, EBM, RF and MLP in CV are of the order of the
variance due to the seeds. On 1996 (post-hoc reading of
`reports/v2/results/holdout_differences.csv`, which is used for no choice), the
RF is indistinguishable from the MLP, the EBM and the business rule. It does,
however, beat the logistic regression (PR-AUC +0.038, CI [+0.005, +0.074]). The
LR, which the rule would have retained 6 times out of 10, would therefore have
done worse on 1996. The choice of the RF is thus defended by the pre-registered
rule and by the criteria of block 4 (interpretability, cost, calibration),
**not** by a demonstrated performance advantage.

## Why we do not reselect

1. **The rule was applied as written before the computations.** Changing the
   model now, after reading 1996 (in v1, in v2 and in block 4), would be an
   after-the-fact selection: exactly what the protocol forbids.
2. **No alternative is demonstrably better.** E7 does not say that the LR or
   the EBM would be better, only that the choice between close models depends
   on noise. On 1996, the gaps between the RF, the MLP and the business rule are
   not significant.
3. **The right answer is methodological, for a v3**: fix several seeds per
   family (averaged ensembles) from the pre-registration onward, and evaluate
   on a new holdout, 1996 having been used up.

The MLP compared with classical ML (v2, seed 42) and the deployed RF therefore
remain **unchanged**.

## Second audit (2026-12-10)

These three entries concern the documents of the Neural Networks extension, not
the frozen files of blocks 2 and 4. None of them changes a retained model or
the decision of E5 (v2 is kept).

### D1 — the E5 and E7 seeds were not new

**What was written.** The pre-registration (`reports/nn/preregistration.md`,
sections *Honest status* and *E5*) and the diary (`reports/nn/diary.md`, audit
section) stated that E5 and E7 used seeds different from those of the
independent audit's pilots ("with other seeds"; "The other four seeds are
new.").

**What is true.** This is false. The audit's pilots (Linux) used the v2 MLP
ensembles at seeds 42, 100, 200, 300, 400, 500, 600 and 700, and seeds 42, 100,
200, 300 and 400 for the configuration recommended by the diary
(`reco_journal`) and for v2 + warm-up + `pos_weight=1`
(`v2+chauffe10+pos_weight1`).

**Consequence.** For the shared arms and seeds, E5 and E7 are a
**reproduction on another platform** (macOS instead of Linux), not an
independent replication. What is actually new: seeds 800 and 900 in E7; the
arms "warm-up only" (`v2+chauffe10`) and "`pos_weight=1` only"
(`v2+pos_weight1`) in E5; the platform. The decision rule, written before our
own numbers, is unaffected. Correction recorded as an addendum of
`reports/nn/preregistration.md`; the original sentences stay visible there.

### D2 — E6: the "last epoch / minimum" ratio compared trainings of different lengths

**What was written.** Diary (E6 section and the revision note of the final
confirmation), notebook 05, oral notes (question 8) and `README_LLM.md` (E6
line): the validation loss "rises almost as much" with `pos_weight=1` (×4.6
versus ×5.5 for v2, median of "validation loss at the last epoch / its
minimum") and "persists" without `pos_weight`, so the rise was attributed
mainly to capacity and learning rate rather than to `pos_weight≈15`.

**What is wrong.** Early stopping ends each training at a different epoch, so
this ratio compares trainings of different lengths. It cannot isolate a factor.

**Revision.** New columns of `reports/nn/results/E6_summary.csv` (post-hoc,
recomputed from `E6_history.csv` without retraining by `make nn-e6-stats`) give
the rise **at equal epoch**: validation loss at epoch H divided by its minimum
up to H, median per arm, with H = 17 (the shortest training among all
networks), plus H = 10 and 15. At H = 17: v2 ×4.3; `pos_weight=1` ×2.4;
learning rate 3e-4 ×1.1, 1e-3 ×1.8, 3e-3 ×3.5; layers [16] ×1.4, [64] ×2.1,
[128, 64] ×3.0. Learning rate, capacity **and** `pos_weight` all contribute to
the rise. The pre-registered hypothesis ("mainly `pos_weight≈15` and the high
learning rate, not capacity") was partly right (`pos_weight`, learning rate)
and partly wrong (capacity matters too). A one-factor-at-a-time design cannot
split the effect between the factors.

### D3 — E5: "7.5 SE" measured only the noise between ensembles

**What was written.** E5: `pos_weight=1` costs −0.019 of CV PR-AUC versus v2,
"7.5 SE" (and the recommended configuration −0.015, "5 SE").

**What is incomplete.** These SE only measure the noise **between ensembles**:
the 1995 claims of each fold are held fixed. This is the error that bootstrap D
corrected for E1 and E3.

**Revision.** Claims bootstrap for E5 (`reports/nn/results/bootstrap_E5.csv`,
post-hoc, method fixed in a pre-registration addendum before running it): B =
2000 draws, seed 2026; claims resampled within each fold, stratified by class,
paired across arms; ensembles resampled. Seeds + claims 95 % CIs of the gap
with v2:

| arm | gap | 95 % CI, seeds + claims |
|---|---|---|
| `v2+pos_weight1` | −0.0187 | [−0.0335, −0.0069] |
| `reco_journal` | −0.0146 | [−0.0295, −0.0017] |
| `v2+chauffe10+pos_weight1` | −0.0172 | [−0.0317, −0.0052] |
| `v2+chauffe10` | −0.0010 | [−0.0104, +0.0091] |

The three gaps involving `pos_weight=1` are **robust to seed and claim noise,
within this protocol**; the warm-up alone remains indistinguishable from noise.
This is not a proof: v2 was tuned on these same folds, and the bootstrap does
not correct that bias. Where notebook 05 previously said that no PR-AUC gap of
the diary was demonstrated, the precise statement is: none of the three gaps
tested (E1, E3) has a seeds + claims CI excluding 0 (bootstrap D); the E5 gaps
above are treated separately by this claims bootstrap.
