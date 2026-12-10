# Neural Networks extension — experiment results

> **Auto-generated** file, written by `src/nn_experiments.py`. Every number comes from a CSV in `reports/nn/results/`. No 1996 row enters any experiment (pseudo split 1994→1995; final confirmation in anchored CV ≤ 1995).

> Protocol: each arm of E0 to E3 is evaluated on **5 independent runs** (seeds 0–4, one network per run), reported as **mean ± standard deviation (SD)**. A gap between two arms is an **effect** only if **|Δ| ≥ 2 standard errors** of the difference, `SE = sqrt(σa²/na + σb²/nb)`; otherwise it is **indistinguishable from noise**. E4 compares the distribution of one network with the mean of 5 networks (a single value, hence no noise verdict).

> **Hypothesis / Action / Conclusion** fields: written in the diary [`diary.md`](diary.md), which adds the noise criterion `SE = sqrt(σa²/5 + σb²/5)`. **Observation / Result / Reading**: filled in automatically. Main metric: PR-AUC on 1995. Figures: `reports/nn/figures/`.


## E0 — Starter MLP (showing overfitting)

![E0](figures/E0.png)

**Observation.** Starter MLP, 100 fixed epochs, tracked epoch by epoch (5 seeds). The evidence of overfitting is the dip in the validation loss followed by its rise while the training loss keeps decreasing.

**Evidence of overfitting** (mean over the seeds, source `reports/nn/results/E0_history.csv`):

- minimum validation loss at epoch **21** (train 0.1828, val 0.2881);
- at epoch 100: train 0.0912, val 0.3851;
- the training loss keeps decreasing while the validation loss RISES by **+0.0970** from its minimum;
- train/validation gap at epoch 100: **+0.2939**.

**Hypothesis.** written in the diary, [`diary.md`](diary.md), section E0 (details in [`diary_appendix.md`](diary_appendix.md)).

**Action.** written in the diary, [`diary.md`](diary.md), section E0 (details in [`diary_appendix.md`](diary_appendix.md)).

**Result** (source: `reports/nn/results/E0_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | mean proba | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | starter MLP (no regularization, 100 fixed epochs) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |



Best arm on 1995: **starter** (PR-AUC = 0.1274).

**Conclusion.** written in the diary, [`diary.md`](diary.md), section E0 (details in [`diary_appendix.md`](diary_appendix.md)).


## E1 — Class imbalance (pos_weight)

![E1](figures/E1.png)

**Observation.** With architecture and regularization held constant, only pos_weight changes. The effect is read on the 1995 PR-AUC, but also on calibration (Brier) and on the mean predicted probability (1995 prevalence ≈ 5.8%).

Score histogram: `figures/E1_scores.png`.

![E1 scores](figures/E1_scores.png)

**Hypothesis.** written in the diary, [`diary.md`](diary.md), section E1 (details in [`diary_appendix.md`](diary_appendix.md)).

**Action.** written in the diary, [`diary.md`](diary.md), section E1 (details in [`diary_appendix.md`](diary_appendix.md)).

**Result** (source: `reports/nn/results/E1_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | mean proba | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pos_weight=1 | pos_weight = 1 (reference) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |
| pos_weight=sqrt(neg/pos) | pos_weight = sqrt(neg/pos) = 3.744 | 0.1219 ± 0.0030 | 0.6958 ± 0.0034 | 0.0747 ± 0.0017 | 0.0849 ± 0.0039 | 0.6745 ± 0.0236 | 100 | 5 |
| pos_weight=neg/pos | pos_weight = neg/pos = 14.017 | 0.1197 ± 0.0029 | 0.6940 ± 0.0041 | 0.1081 ± 0.0037 | 0.1421 ± 0.0059 | 0.5621 ± 0.0336 | 100 | 5 |

**Reading (auto).** Reference: *pos_weight=1* (PR-AUC 0.1274 ± 0.0061). Standard error of the difference of two means: `SE = sqrt(σa²/na + σb²/nb)`. A gap is called an *effect* if |Δ| ≥ 2 SE; otherwise it is *indistinguishable from noise*.
- *pos_weight=sqrt(neg/pos)*: Δ PR-AUC = -0.0055 (SE 0.0030, i.e. 1.8 SE) → **indistinguishable from noise**.
- *pos_weight=neg/pos*: Δ PR-AUC = -0.0077 (SE 0.0030, i.e. 2.5 SE) → **effect**. Seeds + claims 95% CI (`bootstrap_D.csv`): [-0.0183, +0.0028] → **not a solid gain: the CI contains 0**.

Best arm on 1995: **pos_weight=1** (PR-AUC = 0.1274).

**Conclusion.** written in the diary, [`diary.md`](diary.md), section E1 (details in [`diary_appendix.md`](diary_appendix.md)).


## E2 — Regularization (early stopping, dropout, weight decay)

![E2](figures/E2.png)

**Observation.** Starting from the starter MLP, one regularizer is added at a time: early stopping, then dropout 0.3, then weight_decay 1e-4.

**Hypothesis.** written in the diary, [`diary.md`](diary.md), section E2 (details in [`diary_appendix.md`](diary_appendix.md)).

**Action.** written in the diary, [`diary.md`](diary.md), section E2 (details in [`diary_appendix.md`](diary_appendix.md)).

**Result** (source: `reports/nn/results/E2_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | mean proba | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | starter MLP (E0 reference, NO early stopping) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |
| +arret_precoce | early stopping (patience 15) added to the starter MLP | 0.1034 ± 0.0332 | 0.6420 ± 0.1298 | 0.0794 ± 0.0448 | 0.1428 ± 0.1439 | 0.3109 ± 0.2142 | 28.8000 | 5 |
| +dropout0.3 | dropout 0.3 added | 0.1036 ± 0.0335 | 0.6431 ± 0.1303 | 0.0794 ± 0.0454 | 0.1420 ± 0.1458 | 0.3154 ± 0.2112 | 34.6000 | 5 |
| +weight_decay1e-4 | weight_decay 1e-4 added | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 0.1423 ± 0.1456 | 0.3113 ± 0.2073 | 33.6000 | 5 |

**Reading (auto).** Reference: *starter* (PR-AUC 0.1274 ± 0.0061). Standard error of the difference of two means: `SE = sqrt(σa²/na + σb²/nb)`. A gap is called an *effect* if |Δ| ≥ 2 SE; otherwise it is *indistinguishable from noise*.
- *+arret_precoce*: Δ PR-AUC = -0.0240 (SE 0.0151, i.e. 1.6 SE) → **indistinguishable from noise**.
- *+dropout0.3*: Δ PR-AUC = -0.0238 (SE 0.0152, i.e. 1.6 SE) → **indistinguishable from noise**.
- *+weight_decay1e-4*: Δ PR-AUC = -0.0236 (SE 0.0153, i.e. 1.5 SE) → **indistinguishable from noise**.

Best arm on 1995: **starter** (PR-AUC = 0.1274).

**Conclusion.** written in the diary, [`diary.md`](diary.md), section E2 (details in [`diary_appendix.md`](diary_appendix.md)).


## E3 — Categories: one-hot vs NAIVE embeddings vs FIXED embeddings

![E3](figures/E3.png)

**Observation.** Problem detected in the NAIVE embedding network (early stopping on the validation PR-AUC); two fixes tested: 10 warm-up epochs before stopping is allowed, and early stopping on the validation loss.

**Hypothesis.** written in the diary, [`diary.md`](diary.md), section E3 (details in [`diary_appendix.md`](diary_appendix.md)).

**Action.** written in the diary, [`diary.md`](diary.md), section E3 (details in [`diary_appendix.md`](diary_appendix.md)).

**Result** (source: `reports/nn/results/E3_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | mean proba | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | starter MLP (E0 reference, NO early stopping) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |
| one-hot | one-hot + PR-AUC early stopping (E2 config) | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 0.1423 ± 0.1456 | 0.3113 ± 0.2073 | 33.6000 | 5 |
| onehot_min10 | fix: one-hot + 10 warm-up epochs | 0.1289 ± 0.0040 | 0.7356 ± 0.0047 | 0.0555 ± 0.0006 | 0.0489 ± 0.0012 | 0.4780 ± 0.0503 | 59.4000 | 5 |
| embeddings_naif | embeddings + PR-AUC early stopping (naive) | 0.1192 ± 0.0391 | 0.6827 ± 0.1344 | 0.0660 ± 0.0237 | 0.0953 ± 0.1042 | 0.4017 ± 0.2274 | 53.8000 | 5 |
| embeddings_min10 | fix: embeddings + 10 warm-up epochs | 0.1366 ± 0.0024 | 0.7432 ± 0.0100 | 0.0554 ± 0.0015 | 0.0484 ± 0.0034 | 0.4866 ± 0.1211 | 67 | 5 |
| embeddings_valloss | fix: embeddings + early stopping on the validation loss | 0.1028 ± 0.0420 | 0.6496 ± 0.1453 | 0.0550 ± 0.0014 | 0.0645 ± 0.0124 | 0.2160 ± 0.1257 | 18.8000 | 5 |

**Reading (auto).** Reference: *onehot_min10* (PR-AUC 0.1289 ± 0.0040). Standard error of the difference of two means: `SE = sqrt(σa²/na + σb²/nb)`. A gap is called an *effect* if |Δ| ≥ 2 SE; otherwise it is *indistinguishable from noise*.
- *starter*: Δ PR-AUC = -0.0015 (SE 0.0033, i.e. 0.5 SE) → **indistinguishable from noise**.
- *one-hot*: Δ PR-AUC = -0.0251 (SE 0.0152, i.e. 1.7 SE) → **indistinguishable from noise**.
- *embeddings_naif*: Δ PR-AUC = -0.0097 (SE 0.0176, i.e. 0.5 SE) → **indistinguishable from noise**.
- *embeddings_min10*: Δ PR-AUC = +0.0077 (SE 0.0021, i.e. 3.8 SE) → **effect**. Seeds + claims 95% CI (`bootstrap_D.csv`): [-0.0007, +0.0185] → **not a solid gain: the CI contains 0**.
- *embeddings_valloss*: Δ PR-AUC = -0.0261 (SE 0.0189, i.e. 1.4 SE) → **indistinguishable from noise**.

Best arm on 1995: **embeddings_min10** (PR-AUC = 0.1366).

**Conclusion.** written in the diary, [`diary.md`](diary.md), section E3 (details in [`diary_appendix.md`](diary_appendix.md)).


**Collapse check (naive embeddings).** On the TRAINING set: PR-AUC 0.4017, ROC-AUC 0.8110; on 1995: PR-AUC 0.1192, ROC-AUC 0.6827. Weak performance on the training set TOO (rather than a high training ROC with a low test ROC) points to a learning failure (stopping on an early noise peak), not to swapped labels or columns.


## E4 — Network variance (1 network vs mean of 5)

![E4](figures/E4.png)

**Observation.** Same regularized configuration; the distribution of a single network (5 seeds) is compared with the mean of 5 networks (one run).

**Hypothesis.** written in the diary, [`diary.md`](diary.md), section E4 (details in [`diary_appendix.md`](diary_appendix.md)).

**Action.** written in the diary, [`diary.md`](diary.md), section E4 (details in [`diary_appendix.md`](diary_appendix.md)).

**Result** (source: `reports/nn/results/E4_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | mean proba | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_reseau | 1 network (distribution over the seeds) | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 0.1423 ± 0.1456 | 0.3113 ± 0.2073 | 33.6000 | 5 |
| moyenne_5_reseaux | mean of 5 networks (one run, n_seeds=5) | 0.1278 | 0.7349 | 0.0545 | 0.0711 | 0.4676 | 33.6000 | 1 |



Best arm on 1995: **moyenne_5_reseaux** (PR-AUC = 0.1278).

**Conclusion.** written in the diary, [`diary.md`](diary.md), section E4 (details in [`diary_appendix.md`](diary_appendix.md)).


## Final confirmation — retained config (v2) in anchored CV (≤ 1995)

The MLP hyperparameters retained in v2 (`reports/v2/results/best_params.json`), instrumented, run in the anchored CV. The instrumentation therefore works in the real pipeline; `reports/nn/results/final_history.csv` holds the per-fold history.

| fold | n_train | n_val | val_pr_auc | val_roc_auc |
| --- | --- | --- | --- | --- |
| 1 | 6142 | 1299 | 0.1009 | 0.6758 |
| 2 | 7441 | 1299 | 0.1296 | 0.7105 |
| 3 | 8740 | 1299 | 0.1802 | 0.8150 |
| 4 | 10039 | 1298 | 0.2042 | 0.8441 |

Mean PR-AUC over the folds: **0.1537** (± 0.0469).


## Limitations

- **Selection on 1995.** The `min_epochs=10` fix was chosen and then evaluated on the same 1995 data (pseudo split). The 1995 figures for this arm are therefore a **slightly optimistic** estimate; a truly independent evaluation would need a third time period (out of scope, since 1996 stays off-limits here).

- **No impact on deployment.** These experiments do NOT change the configuration retained in v2 (tuned embeddings, 5 seeds, CV PR-AUC ≈ 0.154 at seed 42, reproduced above; its spread across seeds is measured by E7, `audit_results.md`). `min_epochs` / robust early stopping remain a **lead for a v3**, not a change to the deployed model.

- **Small, noisy validation set.** Early stopping relies on the last 15% of the training rows in `PolicyNumber` order (which is not chronological within a year: these rows span the 12 months of 1994), with few frauds: hence the high seed-to-seed variance of the arms with early stopping and no warm-up.
