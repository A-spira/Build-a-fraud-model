# Oral — Neural Networks extension (oral notes)

Numbers read from `reports/nn/results/*.csv`, `reports/v2/results/*.csv` and
`reports/bloc4/results/*.csv`. Details in `reports/nn/diary.md` (E0–E4 in
`reports/nn/diary_appendix.md`), `reports/nn/audit_results.md` and
`notebooks/05_neural_network.ipynb`.
Updated 2026-12-10, after the audit (E5 to E7, bootstrap D) and the second
audit (E6 rise at equal epoch, claims bootstrap for E5).

## Key message (2 sentences)
Our neural network is **on par with the best classical models, without
demonstrably beating them**: over 10 ensembles it is first in CV only
4 times out of 10, it is indistinguishable from the RF on 1996, and it does not
beat the business rule at the investigation budget. The value of the extension is the
**method**: a training process that is tracked and understood, and conclusions
checked against noise, including our own, which the audit corrected.

## 3 numbers to remember
1. **0.147 ± 0.005**: CV PR-AUC of the v2 MLP over 10 ensembles (from 0.139 to
   0.155). The published run (0.154) is the 2nd of the 10; the RF scores 0.148 (E7).
2. **1 time out of 10**: with the scores of each ensemble, the 1-SE rule
   retains the RF only once (LR 6 times, EBM 3 times). The choice of the RF
   rests on the pre-registered rule, not on a measured superiority (errata B).
3. **−0.019 (7.5 SE)**: switching `pos_weight` from 15 to 1 in the v2
   configuration (E5). This is the opposite of the conclusion drawn from E1 on a
   small network. The 7.5 SE only measure noise between ensembles; with the
   claims resampled too, the 95 % CI is `[−0.033, −0.007]` (`bootstrap_E5.csv`,
   post-hoc): an effect robust to seed and claim noise, within this protocol.
   v2 was tuned on these same folds, and the bootstrap does not correct that
   bias.

## Hard questions

**1. The 1-SE rule retained the RF. Isn't that choice luck?**
Partly, yes, and we show it (E7). The rule compares fold means with a single run
per family. The MLP varies by ±0.005 with the seed, which changes the "best"
model, and therefore the simplest one within one SE of it. We do not reselect:
the rule was written before the computations, 1996 has already been read, and no
alternative is demonstrably better. On 1996 (read after the fact, without
choosing anything), the RF even beats the LR, which the rule would retain 6
times out of 10 (+0.038, CI [+0.005, +0.074]). In a v3, several seeds per
family should be fixed from the pre-registration onward.

**2. Is your CV really temporal?**
Across years, yes: 1994 precedes 1995, which precedes 1996. Within a year, no.
`PolicyNumber` follows the years, not the months (Spearman
month/`PolicyNumber` ≈ 0.08), and each of the 4 folds of 1995 covers all 12
months. The CV therefore partly measures a "same period" performance. In true
chronological order, the folds would hold 115, 26, 53 and 107 frauds: PR-AUCs
at such different prevalences could not be compared directly (errata C).

**3. Why `pos_weight ≈ 15`, when E1 said 1 is enough?**
E1 tested a small [64] MLP without early stopping. Even there, the gap does not
survive the claims bootstrap (CI [−0.018, +0.003]). In the v2 configuration,
a wide network with a high learning rate, E5 shows that `pos_weight=1`
**loses** 0.019 of PR-AUC (7.5 SE between ensembles; seeds + claims CI
`[−0.033, −0.007]`, post-hoc). This is an effect robust to seed and claim
noise, within this protocol, not a proof: v2 was tuned on these same folds and
the bootstrap does not correct that bias. The price is calibration: the
probabilities are too high, and block 4 recalibrates before setting a threshold.

**4. What is `refit_full` for?**
Early stopping needs a validation set: the last 15 % of training rows in
`PolicyNumber` order. With `refit_full=True`, once the number of epochs has been
chosen, the network is retrained **from scratch on the whole training set**
(same seed) for that number of epochs: the validation rows are not lost for
learning. The final model uses it (default). E0 to E4 did not, hence the
notebook erratum: the scores come from retrained networks, not restored ones.
E6: +0.008 of PR-AUC and less spread, but only ≈ 1.5 SE.

**5. Walk us through `_train_one` step by step** (`src/estimators.py`).
1. `torch.manual_seed(seed)`: reproducible initialisation of the network.
2. Build the `EmbeddingNet`, the AdamW optimiser and
   `BCEWithLogitsLoss(pos_weight)`.
3. A dedicated generator (`gen`) shuffles the rows at each epoch: same
   mini-batch order for the same seed.
4. For each mini-batch: zero the gradients, compute the loss, backpropagate,
   take an optimiser step. Tracking (`record`) reads the loss and the gradient
   norm before the step, without any random draw.
5. At the end of the epoch, if a validation set is given: validation PR-AUC.
   During the warm-up (`epoch < min_epochs`), no selection is made and patience
   is not counted.
6. If the score beats the best so far, the weights are copied and patience is
   reset to 0. Otherwise patience increases; at 15, training stops.
7. The best weights are restored, then the network and the retained epoch are
   returned. Without validation (refit), training runs exactly `epochs` epochs.

**6. Why keep the RF deployed?**
It was retained by the pre-registered rule. On 1996, no model beats it
significantly. It is easier to read than the network (SHAP, block 4) and it
calibrates well (block 4). What we no longer say: that its selection is robust.
It also depends on noise (E7).

**7. Why not deploy the business rule, if it does as well?**
At the 10 % budget on 1996, it finds 50 frauds, versus 42 for the network and
41 for the RF (out of 213), and no gap is significant (McNemar
rule/network p = 0.32). It is the **reference to beat**, and nobody beats it.
The rule uses only two variables (`Fault`, `BasePolicy`): a fraud rate per
cell. The RF ranks each claim on all variables: a specific claim can be
explained (SHAP) and the threshold can move with the budget. Both remain
defensible: we do not claim that the RF is better.

**8. How do you know the network overfits?**
E0: PR-AUC 0.69 on the training set versus 0.13 on 1995, and the validation
loss rises while the training loss falls. But the validation PR-AUC plateaus:
the network becomes over-confident more than it mis-ranks. E6 asks where the
rise comes from. Read **at equal epoch** (loss at epoch 17, the shortest
training, divided by its minimum up to epoch 17; median per arm), the rise is
×4.3 for v2 and ×2.4 with `pos_weight=1`; it grows with the learning rate
(×1.1 at 3e-4, ×1.8 at 1e-3, ×3.5 at 3e-3) and with capacity (×1.4 for [16],
×2.1 for [64], ×3.0 for [128, 64]). So learning rate, capacity **and**
`pos_weight` all contribute. Our pre-registered hypothesis was partly right
(`pos_weight` and learning rate) and partly wrong (capacity matters too), and a
one-factor-at-a-time design cannot split the effect between factors. We first
compared "last epoch / minimum" ratios (×4.6 with `pos_weight=1` versus ×5.5
for v2), which compare trainings of different lengths because early stopping
ends them at different epochs: that reading was flawed and is corrected
(errata, second audit). The ranking moves little across E6 arms.

**9. The embeddings gain, isn't it noise?**
Maybe, yes. +0.0077 versus one-hot: the CI over seeds alone excludes 0, but
when the 1995 claims are resampled too it is [−0.001, +0.019] and contains 0.
The diary used to present it as our one solid gain; that is revised. In fact,
none of the three gaps tested (E1, E3) has a seeds + claims CI that excludes 0
(bootstrap D); for the E5 gaps, see the claims bootstrap (`bootstrap_E5.csv`).
We keep the embeddings because they are not worse and are already part of v2,
not because they are demonstrated to be better.

**10. The configuration recommended by your diary: did you test it?**
Not before the audit: it was a deduction. Tested in E5, it scores 0.1325
versus 0.1472 for v2 (−0.015, 5 SE; seeds + claims CI `[−0.030, −0.002]`,
post-hoc, with the same caveat: v2 was tuned on these folds). The warm-up adds
nothing when 5 networks are averaged, and `pos_weight=1` hurts. Lesson: a whole
configuration must be tested, not assembled from ingredients tested elsewhere.

**11. Is the comparison with classical ML fair?**
Same data, same anchored CV folds, same shared preprocessing stage, same search
budget (40 iterations), same metric and same pre-registered rule. 1996 was read
once per protocol version: it is a non-pristine holdout in v2, which we
declare. Acknowledged limitation: a single run per family in CV (E7).
