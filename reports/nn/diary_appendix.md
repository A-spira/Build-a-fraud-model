# Neural Networks extension — diary appendix

Companion to the [experiment diary](diary.md). The diary keeps the five fields
of each experiment in short form; this appendix keeps everything else: full
tables, epochs per seed, discussion of the figures, and the original revision
notes in full. The French original of the diary is at Git tag `fr-original`
(`git show fr-original:reports/nn/diary.md`). Number format: decimal point,
Unicode minus, CIs as `[low, high]`.

## Sources of the figures (full note)

Every number in the diary is read from a results file:
`reports/nn/results/<E>_summary.csv` (mean ± SD over 5 seeds),
`reports/nn/results/<E>_history.csv` (epoch-by-epoch tracking),
`reports/nn/results/final_summary.csv` / `final_history.csv`, and the v2
results under `reports/v2/results/`. The only flagged exception is the first
single-seed run (see E3, "twist 1"), read from Git history
(`git show e872fcc:reports/nn/results/E3_summary.csv`). No number of the
experiments comes from 1996: training on 1994, evaluation on 1995 ("pseudo"
split), final confirmation in anchored CV ≤ 1995. The business reading quotes
block 4 results on 1996, explicitly post-hoc. Audit (E5 to E7, bootstraps D
and E5): `reports/nn/audit_results.md`, protocol pre-registered in
`reports/nn/preregistration.md`.

## Summary rows as first written after the first audit

Kept for traceability; the diary's summary now shows the corrected rows.

| exp. | result (as first written) | decision (as first written) |
|---|---|---|
| E1 | Small [64] MLP: −0.0077 with neg/pos, seeds + claims CI [−0.018, +0.003]; calibration much worse | **Revised by E5**: in the v2 config, `pos_weight=1` costs −0.019 (7.5 SE). Keep ≈ 15 |
| E5 | No. v2 0.1472 ± 0.0040 (5 ensembles); warm-up −0.001 (0.4 SE); `pos_weight=1` −0.019 (7.5 SE); recommended config −0.015 (5.0 SE) | **We keep v2** (pre-registered rule) |
| E6 | The rise grows with capacity (×2.8 for [16], ×5.5 for [256, 128]) and with the learning rate; it persists with `pos_weight=1` (×4.6) | Over-confidence of a wide network; no effect on ranking |
| E7 | No. 10 ensembles: 0.1469 ± 0.0052 (from 0.139 to 0.155); first 4 times out of 10; the 1-SE rule retains LR 6, EBM 3, RF 1 | Errata B; **no reselection** |

The E5 row's "7.5 SE" is now completed by the seeds + claims CI
[−0.0335, −0.0069] (bootstrap of E5, below); v2 was tuned on these same folds,
a bias the bootstrap does not correct. The E6 row's ratios compare trainings of
different lengths; see the E6 detail below.

## Common setup (full text)

- **Question.** Does a neural network bring anything, and under what
  conditions does it train reliably on ~700 frauds?
- **Main metric: PR-AUC** on 1995. The 1995 prevalence is about 5.8 %: a model
  that always answers "not fraud" would reach about 94 % accuracy and find no
  fraud. PR-AUC measures the quality of the **ranking**, which is what a triage
  tool is expected to deliver. Secondary metrics: ROC-AUC, **Brier**
  (calibration) and **mean predicted probability** (compared with the
  prevalence).
- **One thing changes per experiment.** The starter MLP (E0): one hidden layer
  [64], ReLU, AdamW, lr 1e-3, batch 256, pos_weight 1, no dropout and no weight
  decay, 100 fixed epochs. The internal validation set used for early stopping
  is made of the last 15 % of the 1994 rows in `PolicyNumber` order, which is
  not chronological within a year.
- **Noise.** Each arm = 5 independent runs (seeds 0 to 4). A gap is an effect
  only if it exceeds 2 standard errors of the difference of two means,
  `SE = sqrt(σa²/5 + σb²/5)`. This is the diary's criterion; the
  auto-generated report also applies it since commit `e3c7519`. Before, it
  compared the gap with the SD of the reference alone, a criterion that was
  too generous.

**Original revision notes.**

> *Revision (2026-12-10, audit, finding C).* I wrote "the temporal end of the
> training set". That is false: `PolicyNumber` follows years, not months
> (Spearman correlation month/`PolicyNumber` 0.08 in 1994), and these 15 %
> cover the 12 months of 1994. See `reports/errata.md`.

> *Revision (2026-12-10, audit, finding D).* This SE only measures
> **initialisation** noise (5 seeds on one and the same 1995). It ignores the
> **sampling** uncertainty of the ~300 frauds of 1995. Bootstrap D
> (`bootstrap_D.csv`) also resamples the claims: see the "Audit" section and
> the E3 revision.

---

## E0 — Starter MLP: exposing overfitting

**Observation.** Starter MLP, 100 epochs without stopping (5 seeds,
`E0_history.csv`). The training loss falls steadily, from 0.5536 at epoch 1 to
0.0912 at epoch 100. On the mean curve, the validation loss reaches its trough
at epoch 25 (0.2892), then rises to 0.3851 at epoch 100. The auto-generated
report instead announces a trough at "epoch 21": that is the **mean of the
per-seed minima** (epochs 3, 22, 28, 28 and 25), and the rise there is
+0.0970. Both numbers are correct but do not measure the same thing: 25 is the
minimum of the mean curve, 21 the mean of the individual minima. The
train/validation gap at epoch 100 is +0.2939.

**Hypothesis.** Without regularisation, and with few frauds (1994 alone, i.e.
part of the 710 frauds of 1994–95), the network ends up **memorising** the
training set. My forecast: the validation loss rises because the network
becomes **over-confident**, and the ranking degrades more slowly than the loss.

**Action.** Train 100 fixed epochs, with no regularisation at all, and record
at each epoch the train/validation losses, the validation PR-AUC and ROC-AUC,
the gradient norm and the mean predicted probability.

**Result** (`E0_summary.csv`). 1995 PR-AUC **0.1274 ± 0.0061**; ROC-AUC
0.7064 ± 0.0073; Brier 0.0595 ± 0.0011; PR-AUC on the **training set**
0.6861 ± 0.0037 (train ROC 0.9323). The validation PR-AUC (mean curve,
`E0_history.csv`) peaks at 0.1371 at epoch 57. It is still 0.1343 at epoch
100, while the validation loss has risen from 0.2892 to 0.3851.

**Conclusion.** Overfitting is clear: PR-AUC 0.69 on the training set against
0.13 on 1995, and a validation loss that rises while the training loss falls.
But it mainly affects **calibration**. The mean predicted probability on
validation (mean curve) slides from 0.0598 at the loss trough (epoch 25) to
0.0485 at epoch 100, and the loss penalises over-confident errors. The
**ranking** stays flat between epochs 40 and 100. For a triage tool judged on
PR-AUC, the validation loss is therefore not the right stopping signal. This is
found again in E3 (`embeddings_valloss`).

---

## E1 — Class imbalance: positive-class weighting

**Observation.** We are at 6 % fraud. The classic reflex is to weight the
positive class. We test `pos_weight` = 1, sqrt(neg/pos) = 3.744 and
neg/pos = 14.017, everything else identical to E0.

**Hypothesis.** Weighting the frauds multiplies their weight in the loss. This
**shifts the probabilities upwards** (the model predicts more frauds than there
are), but should not change the **order** of the claims. PR-AUC depends only on
the order: we therefore expect an unchanged PR-AUC and a degraded calibration.

**Action.** Three arms, 5 seeds each. We read the PR-AUC, the Brier, the mean
probability and the score histogram (`figures/E1_scores.png`).

**Result** (`E1_summary.csv`).

| pos_weight | 1995 PR-AUC | Brier | mean probability | train PR-AUC |
|---|---|---|---|---|
| 1 | 0.1274 ± 0.0061 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 |
| 3.744 | 0.1219 ± 0.0030 | 0.0747 ± 0.0017 | 0.0849 ± 0.0039 | 0.6745 |
| 14.017 | 0.1197 ± 0.0029 | 0.1081 ± 0.0037 | 0.1421 ± 0.0059 | 0.5621 |

PR-AUC gaps relative to pos_weight = 1: −0.0055 (SE 0.0030, i.e. 1.8 SE) and
−0.0077 (SE 0.0030, i.e. 2.5 SE).

**Conclusion (original).** For **ranking**, weighting does not help: at best
neutral, at worst slightly harmful (−0.0077 at 2.5 SE for neg/pos, a weak
effect at the edge of noise with 5 seeds). For **calibration**, the effect is
massive and unambiguous: with neg/pos the mean probability goes to 0.142 for a
prevalence of about 0.058, i.e. about 2.5 times too much, and the Brier goes
from 0.0595 to 0.1081. These gaps are worth tens of SDs. This is the expected
mechanism: pos_weight moves the scores without reordering the claims.

**Discussion of the figures.** The reading of the score histogram
(`figures/E1_scores.png`), "weighting shifts scores, not the order", holds
**for this small MLP only**
([64], lr 1e-3, no early stopping): in the v2 configuration, the order does
change (E5). The validation loss of E1 (`figures/E1.png`) explodes with
neg/pos, for the same reason (over-estimated probabilities are penalised by
the loss). For triage by ranking, **pos_weight = 1 is enough** (statement
revised below). If probabilities are wanted, they must be recalibrated, as
block 4 does.

**Original revision note.**

> **Revision (2026-12-10, audit: bootstrap D and E5).** Two nuances.
> (1) When the 1995 claims are resampled too, the 95 % CI of the gap
> neg/pos − 1 becomes [−0.0183, +0.0028]: it contains 0. The "weak effect at
> 2.5 SE" does not hold. (2) Above all, this conclusion held for a **small
> MLP** ([64], lr 1e-3, no early stopping). In the v2 configuration (E5), going
> from `pos_weight≈15` to 1 **lowers** the CV PR-AUC by 0.019 (7.5 SE).
> "pos_weight = 1 is enough" is therefore **not** a general rule. The
> conclusion on calibration remains true.

*Second audit (2026-12-10).* The 7.5 SE of E5 measure noise between
ensembles only; with claims resampled, the CI of the gap is
[−0.0335, −0.0069]: an effect robust to seed and claim noise, within this
protocol. v2 was tuned on these same folds, and the bootstrap does not correct
that bias.

---

## E2 — Regularisation: early stopping, dropout, weight decay

**Observation.** E0 overfits. We add one regulariser at a time: early stopping
on the validation PR-AUC (patience 15), then dropout 0.3, then weight decay
1e-4.

**Hypothesis.** Early stopping should catch the best epoch (≈ 57 according to
E0), and dropout and weight decay should reduce the train/validation gap. We
expect a PR-AUC gain, or at least better stability.

**Action.** Four cumulative arms, 5 seeds each, compared with the starter MLP
without early stopping.

**Result** (`E2_summary.csv`, `E2_history.csv`).

| arm | 1995 PR-AUC | train PR-AUC | selected epoch (mean) |
|---|---|---|---|
| starter (no stopping) | 0.1274 ± 0.0061 | 0.6861 ± 0.0037 | 100 |
| + early stopping | 0.1034 ± 0.0332 | 0.3109 ± 0.2142 | 28.8 |
| + dropout 0.3 | 0.1036 ± 0.0335 | 0.3154 ± 0.2112 | 34.6 |
| + weight decay 1e-4 | 0.1038 ± 0.0337 | 0.3113 ± 0.2073 | 33.6 |

Selected epochs per seed with early stopping (`E2_history.csv`, argmax of the
validation PR-AUC): **2, 32, 46, 1, 63**. Actual stop at epochs 17, 47, 61, 16
and 78.

**Conclusion: twist 2, early stopping on PR-AUC is harmful here.** For 2 seeds
out of 5 (seeds 0 and 3), the network is frozen at epoch 1 or 2. The
explanation is in the history. On average, the validation PR-AUC is 0.0923 at
epoch 1, **drops** to 0.0766 at epoch 5, and only goes back above its initial
value at epoch 12. For the two faulty seeds, the initial peak is higher
(`E0_history.csv`): 0.1254 at epoch 2 for seed 0, exceeded only at epoch 26;
0.1082 at epoch 1 for seed 3, exceeded at epoch 17. With a patience of 15, the
algorithm stops at epochs 17 and 16, before the recovery, and keeps a network
that has learned almost nothing (train PR-AUC ≈ 0.31 on average against 0.69
without stopping). The validation set is small (15 % of 1994, few frauds), and
its PR-AUC is a very noisy signal early in training.

Statistical honesty: the mean drop is −0.024, but it is only 1.6 SE of the
difference (SE 0.0151), because the arm with stopping is very dispersed
(SD 0.033). The real damage is not a mean shift. It is that the result becomes
a **lottery**, with 2 runs out of 5 collapsed. Dropout and weight decay change
nothing (+0.0002 at each addition, for an SE ≈ 0.021): a regulariser cannot be
judged while early stopping freezes the network at random.

**About the figure** `E2.png`. The first version averaged only the seeds still
running, which dropped the early-stopped runs out of the mean (survivorship
bias). This is fixed since commit `e3c7519`: one line per seed, and a mean in
which each stopped run keeps its selected value. The curve of the
early-stopping arm then ends at 0.129, above the table (0.103), because it is
measured on the internal validation set that was used to choose the epoch. The
gap is 0.025 with early stopping against 0.007 for the starter: it is itself a
symptom of stopping on a noise peak.

---

## E3 — Categories: one-hot vs embeddings, and the warm-up fix

**Observation.** The MLP deployed in v2 represents categorical variables with
learned **embeddings**, not one-hot. A first single-seed run (seed 42, commit
`e872fcc`) showed a **collapsed** embeddings network: 1995 PR-AUC **0.0503**,
ROC-AUC **0.4442** (below chance), selected epoch **1**, against 0.1318 for
one-hot with the same protocol.

**Hypothesis.** Two possible explanations: (a) embeddings are unsuitable or
buggy (swapped columns or labels); (b) it is the same early-stopping defect as
in E2, hitting seed 42 by bad luck. The discriminating test is performance on
the **training set**. A bug would give aberrant results even there; stopping
too early would give a merely weak training score.

**Action.** Six arms, 5 seeds each: starter MLP; one-hot with early stopping
(E2 config); **onehot_min10** (10 warm-up epochs during which early stopping
can neither select an epoch nor count patience); naive embeddings;
**embeddings_min10**; embeddings with early stopping on the validation
**loss**. The warm-up is applied to **both** representations, to compare with
the same fix.

**Result** (`E3_summary.csv`, `E3_history.csv`).

| arm | 1995 PR-AUC | 1995 ROC-AUC | Brier | train PR-AUC | selected epochs per seed |
|---|---|---|---|---|---|
| starter | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 | 0.6861 | 100 (fixed) |
| one-hot (PR-AUC stopping) | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 | 0.3113 | 2, 43, 59, 1, 63 |
| **onehot_min10** | **0.1289 ± 0.0040** | 0.7356 ± 0.0047 | 0.0555 | 0.4780 | 63, 43, 59, 69, 63 |
| naive embeddings | 0.1192 ± 0.0391 | 0.6827 ± 0.1344 | 0.0660 | 0.4017 | 41, 1, 50, 92, 85 |
| **embeddings_min10** | **0.1366 ± 0.0024** | 0.7432 ± 0.0100 | 0.0554 | 0.4866 | 41, 67, 50, 92, 85 |
| embeddings (loss stopping) | 0.1028 ± 0.0420 | 0.6496 ± 0.1453 | 0.0550 | 0.2160 | 38, 3, 30, 21, 2 (loss minimum) |

Comparisons (Δ PR-AUC, SE of the difference):
- embeddings_min10 − onehot_min10 = **+0.0077** (SE 0.0021, i.e. **3.8 SE**);
- naive embeddings − onehot_min10 = −0.0097 (SE 0.0176, i.e. 0.6 SE);
- embeddings (loss stopping) − onehot_min10 = −0.0261 (SE 0.0189, i.e. 1.4 SE);
- onehot_min10 − starter = +0.0015 (SE 0.0033, i.e. 0.5 SE).

**Conclusion.**

1. **Twist 1: the seed-42 collapse was an artefact.** Over 5 seeds, naive
   embeddings collapse only once (seed 1, selected epoch 1). They reach 0.4017
   PR-AUC on the training set, far from chance (≈ 0.06), and a train ROC-AUC
   of 0.8110. So it is neither a label swap nor a column problem, but the
   **same** stop on an early noise peak as in E2. A conclusion "embeddings do
   not work", drawn from a single seed, would have been **wrong**.
2. **Twist 3: the `min_epochs=10` fix stabilises.** The SD between seeds goes
   from 0.0391 to **0.0024** for embeddings (divided by ≈ 16) and from 0.0337
   to **0.0040** for one-hot (divided by ≈ 8). The selected epochs show why:
   the warm-up only changes the seeds that had stopped at epoch 1 or 2. For
   embeddings, seeds 0, 2, 3 and 4 select exactly the same epoch in both arms;
   the whole gap comes from seed 1.
3. **(Original text, revised.)** "The only solid gain is embeddings_min10
   against onehot_min10: +0.0077, at 3.8 SE. Both arms are stable (SD 0.0024
   and 0.0040). The other 'effect' gaps of the auto-generated report do not
   hold: with an SD of 0.034 to 0.042, a gap of the order of 0.01 remains
   noise. I write it as it is rather than following the automatic verdict."

   > **Revision (2026-12-10, audit: bootstrap D).** The 3.8 SE only measured
   > initialisation noise (5 seeds, claims fixed). Bootstrap over the seeds
   > **and** the 1995 claims (B = 2000, `bootstrap_D.csv`): 95 % CI
   > [−0.0007, +0.0185], which **contains 0**. The CI over seeds alone,
   > [+0.0041, +0.0113], excluded 0. The embeddings gain is therefore
   > **plausible, but not demonstrated**: it is no longer a "solid gain". The
   > diary no longer counts any solid PR-AUC gain on 1995.

   *Second audit (2026-12-10).* The sentence on "the other 'effect' gaps" was
   inaccurate: the auto-generated report flags only two gaps as "effect", E1
   neg/pos (2.5 SE) and E3 embeddings_min10 (3.8 SE), and now shows next to
   them the seeds + claims CI from `bootstrap_D.csv`; neither is a solid gain.
   "No PR-AUC gain of the diary is demonstrated" should read: none of the three
   gaps tested by bootstrap D (E1, E3) is demonstrated; the E5 gaps are
   treated by the bootstrap of E5, where the three `pos_weight=1` arms are
   robust to seed and claim noise, within that protocol.
4. **Stopping on the validation loss is not the right fix for ranking.** The
   selected epochs (minimum of the validation loss) are earlier: 38, 3, 30, 21
   and 2. Two reasons. First, the loss reaches its minimum (around epoch 25 in
   E0) before the PR-AUC plateau (around epoch 57). Second, the validation
   loss also has a very early noise trough, which two seeds select (epochs 2
   and 3); it is already visible in E0, where seed 0 has its loss minimum at
   epoch 3. This arm has the **best Brier** (0.0550), but the lowest and most
   dispersed PR-AUC. E0's lesson again: loss and ranking do not measure the
   same thing.
5. **To be qualified:** `min_epochs=10` was chosen and then evaluated on the
   same 1995. These numbers are therefore slightly optimistic. The bias applies
   to both representations, so the **comparison** embeddings vs one-hot stays
   fair; the **absolute level** does not.

---

## E4 — Variance: one network vs the average of 5 networks

**Observation.** In E2 and E3, a single network is a lottery (SD 0.034 with
naive early stopping). The v2 MLP averages the logits of 5 networks
(`n_seeds=5`).

**Hypothesis.** Averaging several initialisations reduces variance. A
collapsed (almost constant) network weighs little in a logit average against
4 networks that did learn: the ensemble should recover the performance of a
"good" network.

**Action.** Same regularised config as in E2 (with naive early stopping). We
compare the distribution of one network over 5 seeds with **one** run that
averages 5 networks (seeds 0 to 4).

**Result** (`E4_summary.csv`, `E4_history.csv`).

| arm | 1995 PR-AUC | ROC-AUC | Brier | n_runs |
|---|---|---|---|---|
| 1 network | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 5 |
| average of 5 networks | 0.1278 | 0.7349 | 0.0545 | 1 |

The 5 networks of the ensemble are exactly the 5 runs of the "1 network" arm
(same seeds 0 to 4, same selected epochs 2, 43, 59, 1, 63; `E4_history.csv`).
The ensemble **therefore contains the two collapsed networks**.

**Conclusion.** Despite two collapsed members out of five, the average of 5
networks reaches 0.1278, the level of the stable arms (onehot_min10:
0.1289 ± 0.0040), with a better Brier (0.0545). Logit averaging acts as
**insurance** against a bad seed. It explains why the v2 MLP, which uses naive
early stopping but 5 seeds, could rank first in CV.

**Original revision note.**

> **Revision (2026-12-10, audit: E7).** "First in CV" held for the published
> run (seed 42: 0.1537). Over 10 v2 ensembles, the mean is
> 0.1469 ± 0.0052 (from 0.139 to 0.155), and the MLP is first only 4 times
> out of 10. Averaging 5 networks reduces variance, but does not remove it.

**The curves of `E4.png` are identical by construction.** The history of the
ensemble is that of its 5 members, which are exactly the 5 runs of the
"1 network" arm. The figure therefore cannot show anything: the effect of
averaging **can only be read in the final metrics** above.

**Limitation.** E4 trained a single ensemble (n_runs = 1): no other ensembles
were run on other seed sets within E4, so E4 alone cannot say that 0.1278 is
significantly above a single network. It can only say that an ensemble
containing two collapsed members reaches the level of the stable arms. The
variance of an ensemble of 5 is now measured by E7: SD 0.0052 between 10 v2
ensembles.

*Second audit (2026-12-10).* The original limitation ended with: "The
report's 'indistinguishable from noise' verdict also compares a single value
with the spread of a single network." The auto-generated report no longer
gives any noise verdict for E4 (a single value), so that sentence was removed.

---

## Final confirmation (full text)

**Observation, action and result** (`final_summary.csv`, `final_history.csv`).
The v2 MLP hyper-parameters (`reports/v2/results/best_params.json`: layers
[256, 128], dropout 0.417, lr 0.00659, weight decay 0.00105, batch 128,
pos_weight 14.97, embeddings of dimension at most 8, 5 seeds, early stopping on
PR-AUC, patience 15) run in the anchored CV ≤ 1995 with instrumentation.
PR-AUC per fold: 0.1009 / 0.1296 / 0.1802 / 0.2042, i.e. a mean of
**0.1537 ± 0.0469**. This is the value of the v2 CV
(`reports/v2/results/cv_summary.csv`: 0.1537 ± 0.0469).

**Conclusion.** Instrumentation does not change the scores: the v2 CV is
reproduced, and a test checks it
(`tests/test_v2.py::test_mlp_record_history_does_not_change_scores`). The
history shows that the v2 MLP has the **same risk** as E2 and E3: in fold 2,
two of the five networks (seeds 45 and 46) select epoch 3. Averaging 5 networks
(E4) dampens this risk but does not remove it. The training curves per fold
(notebook 05, section 5) also show the effect of pos_weight ≈ 15: the
validation loss reaches its minimum as early as epochs 1 to 9, then rises up to
8 times this minimum, while the validation PR-AUC oscillates without following
the loss.

**Original revision note.**

> **Revision (2026-12-10, audit: findings F and G).** (1) The final model has
> `refit_full=True` (estimator default, absent from `best_params.json`): its
> scores come from 5 networks **refit on the whole training set** for their
> selected number of epochs, not from the restored networks. E0 to E4 ran with
> `refit_full=False`, a [64] layer and lr 1e-3. Their lessons therefore concern
> early stopping, not the v2 configuration directly. (2) I attributed the rise
> of the loss to `pos_weight≈15`. E6 shows that it persists with
> `pos_weight=1` (×4.6 median against ×5.5) and that it grows mainly with
> capacity and learning rate. The maximum measured in `final_history.csv` is
> ×8.1 (median ×3.8, loss minimum at epochs 1 to 9).

> **Revision (2026-12-10, second audit).** Point (2) above compared ratios
> "last epoch / minimum" over trainings of different lengths (early stopping
> ends them at different epochs). At equal epoch (H = 17), the rise is ×4.3
> for v2 and ×2.4 with `pos_weight=1`: `pos_weight` does contribute, together
> with learning rate and capacity (E6 detail below).

---

## Audit detail (2026-12-10)

**Status (original text).** Protocol written and committed **before** the
computations (`preregistration.md`, then the E6 addendum); numbers in
`audit_results.md` and `reports/nn/results/E5_*`, `E6_*`, `E7_*` and
`bootstrap_D.csv`. **Confirmatory** results: an independent audit had already
produced pilots, on Linux and with other seeds. Our numbers are close to its
own, without being identical.

> **Revision (2026-12-10, second audit).** "With other seeds" is false. The
> audit's pilots (on Linux) used v2 MLP ensembles at seeds 42, 100, 200, 300,
> 400, 500, 600 and 700, and seeds 42, 100, 200, 300 and 400 for the
> recommended configuration (`reco_journal`) and for v2 + warm-up +
> `pos_weight=1` (`v2+chauffe10+pos_weight1`). For the shared arms and seeds,
> E5 and E7 are therefore a **reproduction on another platform** (macOS,
> Darwin arm64, instead of Linux), not a replication with an independent draw.
> What is really new: seeds 800 and 900 in E7, the arms "warm-up only"
> (`v2+chauffe10`) and "`pos_weight=1` only" (`v2+pos_weight1`) in E5, and the
> platform. The decision rule, written before our own numbers, is unaffected.
> See `preregistration.md`, addendum "correction: the seeds were not new".

### Bootstrap D — method and full table

**Observation.** The SE used in E1 to E3 contains only the noise of the 5
seeds; 1995 has only about 300 frauds. **Hypothesis.** With that noise added,
the small gaps (≈ 0.008) are no longer distinguishable from 0. **Action.**
B = 2000 draws; 1995 claims (stratified, paired across arms) and seeds
resampled, from the probabilities saved per run. **Result**
(`bootstrap_D.csv`):

| gap | Δ | CI seeds only | CI seeds + claims |
|---|---|---|---|
| embeddings_min10 − onehot_min10 (E3) | +0.0077 | [+0.0041, +0.0113] | [−0.0007, +0.0185] |
| neg/pos − pos_weight=1 (E1) | −0.0077 | [−0.0127, −0.0020] | [−0.0183, +0.0028] |
| sqrt(neg/pos) − pos_weight=1 (E1) | −0.0055 | [−0.0105, +0.0003] | [−0.0150, +0.0038] |

**Conclusion (original).** None of these gaps is demonstrated once sampling
noise is taken into account. The wording "only solid gain" is withdrawn
(E3 revision). *Second audit:* this concerns the three gaps tested (E1, E3);
for E5, see the bootstrap of E5.

### E5 — full table and original conclusion

Anchored CV ≤ 1995, 5 arms × 5 ensembles of 5 networks, `refit_full=True`.
2×2 design (warm-up × `pos_weight`), plus the recommended configuration. Rule:
v2 is replaced only if an arm beats it by more than 2 SE. CSV arm ids:
`v2`, `v2+chauffe10`, `v2+pos_weight1`, `v2+chauffe10+pos_weight1`,
`reco_journal`.

| arm | CV PR-AUC (5 ensembles) | Δ vs v2 | SE | n SE | verdict |
|---|---|---|---|---|---|
| v2 | 0.1472 ± 0.0040 (0.1440 to 0.1537) | — | — | — | reference |
| v2 + warm-up 10 | 0.1462 ± 0.0035 | −0.0010 | 0.0024 | 0.4 SE | noise |
| v2 + `pos_weight=1` | 0.1285 ± 0.0038 | −0.0187 | 0.0025 | 7.5 SE | below v2 |
| v2 + both | 0.1300 ± 0.0049 | −0.0172 | 0.0028 | 6.1 SE | below v2 |
| recommended config (`reco_journal`) | 0.1325 ± 0.0052 | −0.0146 | 0.0029 | 5.0 SE | below v2 |

2×2 design (`E5_factorial.csv`): main effect of warm-up +0.0002 (0.1 SE); of
`pos_weight=1` −0.0175 (9.5 SE); interaction +0.0025 (0.7 SE). Seed 42 of the
v2 arm gives back exactly the published per-fold PR-AUC (0.1537, checked by a
test): it is **the best of the 5 ensembles**.

**Conclusion (original).** **We keep v2.** Two lessons of the diary do not
transfer to the v2 configuration. (1) The **warm-up** is useless when 5 wide
networks, refit on the whole training set, are averaged: the average already
absorbs the networks frozen early. (2) **`pos_weight≈15` clearly helps** the
wide, high-lr network, whereas it was neutral or harmful on the small MLP of
E1. A plausible, untested explanation: weighting increases the weight of the
few hundred training frauds in each gradient step. Known bias: the v2
hyper-parameters were chosen **with** `pos_weight` on these same folds, which
favours v2 against any variant. This bias cannot be quantified here. No arm is
a v3 lead.

### Bootstrap of E5 — full table

Post-hoc (pre-registration addendum "claims bootstrap for E5, written before
computing it", after the second audit communicated the result). Data:
`E5_predictions.csv.gz` (out-of-fold probabilities, no retraining, no 1996).
Statistic: PR-AUC of each ensemble on each fold, averaged over the 4 folds,
then over the ensembles. B = 2000, `numpy` generator seed 2026; claims
resampled within each fold, stratified by class, same indices for all arms
(paired); the 5 ensembles of each arm resampled with replacement. Output:
`bootstrap_E5.csv`.

| arm − v2 | Δ | CI seeds only | CI seeds + claims | reading |
|---|---|---|---|---|
| v2 + warm-up 10 | −0.0010 | [−0.0053, +0.0029] | [−0.0104, +0.0091] | not demonstrated |
| v2 + `pos_weight=1` | −0.0187 | [−0.0231, −0.0144] | [−0.0335, −0.0069] | robust to seed and claim noise, within this protocol |
| v2 + both | −0.0172 | [−0.0221, −0.0124] | [−0.0317, −0.0052] | robust, within this protocol |
| recommended config | −0.0146 | [−0.0197, −0.0099] | [−0.0295, −0.0017] | robust, within this protocol |

Limitation, each time: v2 was tuned on these same folds, and the bootstrap does
not correct that bias. This is not a "proven effect".

### E6 — full table and original conclusion

Pseudo split (1994 → 1995); one factor at a time around v2; 5 single networks
per arm (seeds 42, 100, 200, 300, 400), tracked epoch by epoch
(`figures/E6.png`). Medians over the 5 networks (`E6_summary.csv`). The rise
"at H" is the loss at epoch H divided by the minimum up to H; H = 17 is the
shortest training among all networks (`h_min`), computed post-hoc from
`E6_history.csv` without retraining.

| arm | 1995 PR-AUC | selected epoch | training length (epochs) | rise final / min | rise at H = 10 | rise at H = 15 | rise at H = 17 |
|---|---|---|---|---|---|---|---|
| v2 ([256, 128], lr 0.0066, `pos_weight≈15`, refit) | 0.1330 ± 0.0038 | 11 | 26 | ×5.5 | ×2.7 | ×3.3 | ×4.3 |
| lr 3e-4 | 0.1262 | 40 | 55 | ×2.2 | ×1.1 | ×1.1 | ×1.1 |
| lr 1e-3 | 0.1276 | 31 | 46 | ×5.9 | ×1.3 | ×1.8 | ×1.8 |
| lr 3e-3 | 0.1275 | 14 | 29 | ×6.6 | ×2.2 | ×3.1 | ×3.5 |
| layers [16] | 0.1309 | 25 | 40 | ×2.8 | ×1.3 | ×1.3 | ×1.4 |
| layers [64] | 0.1342 | 12 | 27 | ×3.5 | ×1.5 | ×1.7 | ×2.1 |
| layers [128, 64] | 0.1330 | 20 | 35 | ×5.4 | ×1.9 | ×2.5 | ×3.0 |
| `refit_full=False` | 0.1251 ± 0.0111 | 11 | 26 | ×5.5 (same validation phase) | ×2.7 | ×3.3 | ×4.3 (same validation phase) |
| `pos_weight=1` | 0.1283 ± 0.0088 | 16 | 31 | ×4.6 | ×1.6 | ×1.9 | ×2.4 |

Within each factor, the ordering is the same at H = 10, 15 and 17 (lr: 3e-4 <
1e-3 < 3e-3 < v2; capacity: [16] < [64] < [128, 64] < v2; `pos_weight=1` <
v2). Across factors, two near-ties swap (at H = 10, [16] ×1.324 vs lr 1e-3
×1.317; at H = 15, lr 1e-3 ×1.769 vs [64] ×1.682).

**Conclusion (original, superseded).** "The hypothesis is **partly refuted**:
with `pos_weight=1`, the loss rises almost as much (×4.6); it is only lower in
level. The rise grows with **capacity** (×2.8 → ×5.5) and **learning rate**. A
wide, high-lr network memorises the training set fast: it becomes over-confident
and the weighted loss amplifies it."

> **Revision (2026-12-10, second audit).** The ratio "last epoch / minimum"
> compares trainings of different lengths (median 26 epochs for v2, 31 with
> `pos_weight=1`, from 26 to 55 across arms). At equal epoch (H = 17): v2 ×4.3;
> `pos_weight=1` ×2.4; lr 3e-4 ×1.1, 1e-3 ×1.8, 3e-3 ×3.5; [16] ×1.4, [64]
> ×2.1, [128, 64] ×3.0; `refit_full=False` ×4.3. Learning rate, capacity
> **and** `pos_weight` all contribute to the rise. The pre-registered
> hypothesis was partly right (`pos_weight` and lr) and partly wrong (capacity
> matters too). A one-factor-at-a-time design cannot split the effect between
> factors (interactions are not measured).

**Unchanged parts of the conclusion.** The **ranking** barely moves (PR-AUC
from 0.125 to 0.134 in all arms, gaps under 2 SE). This is E0's lesson at a
larger scale: the loss measures calibration, PR-AUC measures ranking. The
gradient norm stays bounded (no explosion). The **refit on the whole training
set** gives +0.008 and less spread (SD 0.004 against 0.011), a plausible but
not demonstrated effect (≈ 1.5 SE).

### E7 — per-ensemble table

10 v2 ensembles in CV (the 5 of E5 and 5 more), then the v2 rule
(`evaluate.select_on_cv`) replayed with each ensemble's scores; the other
families keep their v2 run (`E7_selection.csv`).

| seed | MLP CV PR-AUC | MLP rank in CV | best in CV | retained family |
|---|---|---|---|---|
| 42 | 0.1537 | 1 | MLP | RF |
| 100 | 0.1448 | 2 | RF | LR |
| 200 | 0.1440 | 3 | RF | LR |
| 300 | 0.1451 | 2 | RF | LR |
| 400 | 0.1483 | 1 | MLP | EBM |
| 500 | 0.1431 | 4 | RF | LR |
| 600 | 0.1437 | 4 | RF | LR |
| 700 | 0.1550 | 1 | MLP | EBM |
| 800 | 0.1392 | 7 | RF | LR |
| 900 | 0.1520 | 1 | MLP | EBM |

MLP CV PR-AUC 0.1469 ± 0.0052 (from 0.1392 to 0.1550); seed 42 (0.1537) is
2nd of 10; RF v2: 0.1477. The MLP is first 4 times out of 10. Retained model:
logistic regression 6 times, EBM 3 times, RF **once** (seed 42), i.e. LR 6,
EBM 3, RF 1. **Conclusion.** The "MLP first" ranking and the RF choice depend
on a draw. A typical MLP is level with the RF, not above it. The v2 selection
stays that of the protocol, and we **do not reselect**: documented in
`reports/errata.md` (finding B). Limitation: only the MLP varies here; the
variance of the other families is not measured (planned, deferred). Seeds 800
and 900 are the only new draws (see the seeds revision above).

### Business reading (block 4, 1996, post-hoc) — full text

At the operating budget of 10 % (`reports/bloc4/results/threshold_decisions.csv`),
out of 213 frauds in 1996: business rule 50, network 42, RF 41. Cost at a 10:1
ratio (`10 × FN + FP`): 1,989 for the rule, 2,077 for the network, 2,088 for
the RF. McNemar rule/network: p = 0.32 (`threshold_mcnemar.csv`). The paired
bootstrap, **post-hoc and outside the protocol** (notebook 05, section 6 bis),
gives a network − rule PR-AUC of +0.023, CI [−0.002, +0.062], not significant.
**The network does not beat the business rule at the operating budget.**

---

## Final configuration (full text)

**The MLP compared with classical ML remains the v2 MLP, unchanged**
(`best_params.json`, seed 42). The v2 protocol was frozen (commit `29d1e28`),
then 1996 was read once for this version of the protocol (non-pristine
holdout, already read in v1). Changing the network now would be a post-hoc
reselection. Each choice of the configuration, and what supports it:

| choice (v2 MLP) | value | what supports it |
|---|---|---|
| category representation | embeddings, dimension ≤ 8 | v2 search; E3: +0.0077 against one-hot, but seeds + claims CI [−0.001, +0.019] → **not demonstrated** |
| architecture | [256, 128], dropout 0.42 | v2 search; E6: capacity does not change PR-AUC (0.131 to 0.134), it increases over-confidence → **no experiment prefers it** |
| learning rate | 0.0066 | v2 search; E6: the best of the 4 lr tested, but within 2 SE |
| `pos_weight` | ≈ 15 | **E5**: `pos_weight=1` costs −0.019 (7.5 SE; seeds + claims CI [−0.0335, −0.0069]; v2 tuned on these folds, bias not corrected) in this configuration (E1, on a small MLP, said the opposite); E6: contributes to the loss rise (×4.3 vs ×2.4 at equal epoch) |
| early stopping | validation PR-AUC, patience 15, **no warm-up** | **E5**: warm-up brings nothing (−0.001, 0.4 SE) once 5 networks are averaged; E0 and E3: the loss stops too early for ranking |
| `refit_full` | yes | E6: +0.008 and less spread, but ≈ 1.5 SE → **plausible, not demonstrated** |
| number of networks | average of 5 | E4 (insurance against a collapsed seed); E7: ±0.005 remains between ensembles |
| weight decay, batch | 0.00105, 128 | v2 search only; **no diary experiment**; E2: dropout and weight decay without measurable effect on the small MLP |

**Recommended configuration before the audit.** This diary recommended, as a
v3 lead: embeddings, [64], lr 1e-3, dropout 0.3, weight decay 1e-4,
`pos_weight=1`, warm-up 10, average of 5. It rested on E1, E3 and E4.

> **Revision (2026-12-10, audit: E5).** This configuration had **never been
> trained**: I had inferred it from experiments run on another network.
> Trained in CV (E5), it scores 0.1325, against 0.1472 for v2 (−0.015, 5 SE).
> It is not a v3 lead. Lesson: an ingredient tested alone on a small network
> does not necessarily transfer to another configuration.

*Second audit (2026-12-10).* Seeds + claims CI of the gap:
[−0.0295, −0.0017] (robust to seed and claim noise, within this protocol; v2
tuned on these folds).

## Limitations (full text)

- The anchored CV is temporal only between 1994 and 1995: within 1995, the
  folds follow `PolicyNumber`, not the calendar (`reports/errata.md`, C). The
  CV in true chronological order (E7c) is deferred.
- The other families have only one run in CV: their variance is not measured
  (E7b varies only the MLP).
- v2 was tuned on the folds of E5 and E7: neither the SEs nor the E5 bootstrap
  correct this bias, and the E5 bootstrap is post-hoc.
- For the shared arms and seeds, E5 and E7 reproduce the audit's pilots on
  another platform; they are not independent replications.
- E6 varies one factor at a time: it cannot apportion the loss rise between
  learning rate, capacity and `pos_weight`.
- Determinism: two complete runs of E5, E6, E7 and the bootstrap give CSVs
  identical byte for byte (`make nn-audit-determinism`, durations excluded),
  on the same machine. Rerunning E0 to E4 reproduces the original CSVs, and
  seed 42 of E5 reproduces the published v2 CV. On another machine, only
  orders of magnitude are expected (cf. finding I, RF).
- Durations (`timings.csv`, macOS arm64, 6 processes in parallel): one v2
  ensemble fit (5 networks and refit) takes about 37 s per fold (median). A full
  v2 CV therefore takes about 2.5 min. The other families were not timed, so
  the training overhead of the network is not quantified. Inference latency is
  in `reports/v2/results/latency.csv`.

**Message (full text).** The network is not better than classical ML in a
demonstrated way: it is level with the best in CV (E7), does not differ from
the RF on 1996, and does not beat the business rule at the operating budget.
This diary mainly yields a **method**: several seeds before concluding, a CI
that includes sampling noise, and testing a whole configuration rather than
inferring its level from its ingredients.
