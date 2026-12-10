# Extension Neural Networks — résultats de l'audit (E5, E7, bootstrap D)

> Fichier **auto-généré** par `src/nn_audit.py` ; chaque chiffre vient d'un CSV de `reports/nn/results/`. Protocole pré-enregistré : [`preregistration.md`](preregistration.md). 1996 n'est jamais chargé.


## E5 — configuration finale (CV ancrée ≤ 1995, 5 ensembles de 5 réseaux)

Folds (ordre de `PolicyNumber`) :

| fold | n_train | n_val | n_fraud_val |
| --- | --- | --- | --- |
| 1 | 6142 | 1299 | 76 |
| 2 | 7441 | 1299 | 72 |
| 3 | 8740 | 1299 | 69 |
| 4 | 10039 | 1298 | 84 |

PR-AUC moyenne sur les 4 folds, moyenne ± écart-type **entre ensembles** (source `E5_summary.csv`). Règle : un bras ne remplace v2 que s'il le dépasse de plus de 2 ES, `ES = sqrt(σa²/5 + σb²/5)`.

| arm | n_ensembles | cv_pr_auc_mean | cv_pr_auc_std | cv_pr_auc_min | cv_pr_auc_max | delta_vs_v2 | se_diff | n_se | delta_paired_seed | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 5 | 0.1472 | 0.0040 | 0.1440 | 0.1537 | — | — | — | — | référence |
| v2+chauffe10 | 5 | 0.1462 | 0.0035 | 0.1411 | 0.1496 | -0.0010 | 0.0024 | -0.4 | -0.0010 | non distinguable du bruit |
| v2+pos_weight1 | 5 | 0.1285 | 0.0038 | 0.1245 | 0.1345 | -0.0187 | 0.0025 | -7.5 | -0.0187 | sous v2 (< −2 ES) |
| v2+chauffe10+pos_weight1 | 5 | 0.1300 | 0.0049 | 0.1250 | 0.1374 | -0.0172 | 0.0028 | -6.1 | -0.0172 | sous v2 (< −2 ES) |
| reco_journal | 5 | 0.1325 | 0.0052 | 0.1249 | 0.1375 | -0.0146 | 0.0029 | -5.0 | -0.0146 | sous v2 (< −2 ES) |

**Plan 2×2** (bras 1 à 4, source `E5_factorial.csv`) :

| effect | estimate | se | n_se |
| --- | --- | --- | --- |
| effet principal chauffe 10 | 0.0002 | 0.0018 | 0.1 |
| effet principal pos_weight=1 | -0.0175 | 0.0018 | -9.5 |
| interaction chauffe x pos_weight | 0.0025 | 0.0037 | 0.7 |

**Décision (règle pré-enregistrée).** Aucun bras ne dépasse v2 de plus de 2 ES : **on garde v2**.

Rappel : v2 est **avantagé**, ses hyperparamètres ont été choisis sur ces mêmes folds.


### E5 — claims bootstrap (post-hoc, pre-registration addendum)

B = 2000 draws, seed 2026. Statistic: CV PR-AUC (mean over the 4 folds, then over the ensembles), gap with v2. "Seeds only": the 5 ensembles of each arm resampled, claims fixed. "Seeds + claims": in addition, claims resampled within each fold (stratified by class, same indices for all arms). Source `bootstrap_E5.csv`.

| comparison | delta | CI seeds only | CI seeds + claims | robust (CI excludes 0) |
| --- | --- | --- | --- | --- |
| v2+chauffe10 − v2 | -0.0010 | [-0.0053, +0.0029] | [-0.0104, +0.0091] | no |
| v2+pos_weight1 − v2 | -0.0187 | [-0.0231, -0.0144] | [-0.0335, -0.0069] | yes |
| v2+chauffe10+pos_weight1 − v2 | -0.0172 | [-0.0221, -0.0124] | [-0.0317, -0.0052] | yes |
| reco_journal − v2 | -0.0146 | [-0.0197, -0.0099] | [-0.0295, -0.0017] | yes |

Reading: a gap whose seeds + claims CI excludes 0 is robust to seed and claim noise, **within this protocol**. It is not a proof: v2 was tuned on these same folds, and the bootstrap does not correct this bias.


## E7 — robustesse de « MLP 1er en CV »

**E7a.** 10 ensembles MLP v2 (seeds 42, 100, 200, 300, 400, 500, 600, 700, 800, 900) : PR-AUC CV moyenne **0.1469** (écart-type 0.0052, de 0.1392 à 0.1550). Valeur publiée (seed 42) : 0.1537. RF v2 (une seed) : 0.1477.

**E7b.** Règle 1-SE v2 rejouée avec les scores de chaque ensemble (les autres familles gardent leur run v2 unique) :

| seed | mlp_cv_pr_auc | mlp_rank_cv | best_cv | retained_family | rf_within_one_se_of_best |
| --- | --- | --- | --- | --- | --- |
| 42 | 0.1537 | 1 | mlp | rf | True |
| 100 | 0.1448 | 2 | rf | logreg | — |
| 200 | 0.1440 | 3 | rf | logreg | — |
| 300 | 0.1451 | 2 | rf | logreg | — |
| 400 | 0.1483 | 1 | mlp | ebm | True |
| 500 | 0.1431 | 4 | rf | logreg | — |
| 600 | 0.1437 | 4 | rf | logreg | — |
| 700 | 0.1550 | 1 | mlp | ebm | True |
| 800 | 0.1392 | 7 | rf | logreg | — |
| 900 | 0.1520 | 1 | mlp | ebm | True |

Meilleur en CV : `rf` 6 fois, `mlp` 4 fois. Modèle retenu : `logreg` 6 fois, `ebm` 3 fois, `rf` 1 fois.

Lecture : documentée dans `reports/errata.md`. **Aucune resélection** : la RF déployée reste celle de la v2.


## Bootstrap D — incertitude des écarts E1 et E3 (split 1994 → 1995)

B = 2000 tirages. IC à 95 % (percentiles) de l'écart de PR-AUC moyenne, en rééchantillonnant les seeds seules, puis les seeds **et** les sinistres de 1995 (stratifié, apparié). « Gain solide » : l'IC seeds + sinistres exclut 0.

| comparaison | delta | IC seeds seules | IC seeds + sinistres | gain solide |
| --- | --- | --- | --- | --- |
| E3 : embeddings_min10 − onehot_min10 | 0.0077 | [+0.0041 ; +0.0113] | [-0.0007 ; +0.0185] | non |
| E1 : pos_weight=neg/pos − pos_weight=1 | -0.0077 | [-0.0127 ; -0.0020] | [-0.0183 ; +0.0028] | non |
| E1 : pos_weight=sqrt(neg/pos) − pos_weight=1 | -0.0055 | [-0.0105 ; +0.0003] | [-0.0150 ; +0.0038] | non |


## E6 — learning rate, capacité, refit (1994 → 1995, réseaux seuls)

Un facteur à la fois autour de v2 ; 5 réseaux seuls (`n_seeds=1`) par bras. `val_loss_rise` = loss de validation à la dernière époque / son minimum (par réseau). Source `E6_summary.csv`, figure `figures/E6.png`.

![E6](figures/E6.png)

| arm | n_runs | test_pr_auc_mean | test_pr_auc_std | train_pr_auc_mean | test_mean_proba_mean | best_epoch_median | epoch_val_loss_min_median | val_loss_rise_median | val_loss_rise_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 5 | 0.1330 | 0.0038 | 0.5699 | 0.2219 | 11 | 2 | 5.5 | 6.6 |
| learning_rate=0.0003 | 5 | 0.1262 | 0.0069 | 0.5897 | 0.2096 | 40 | 1 | 2.2 | 4.7 |
| learning_rate=0.001 | 5 | 0.1276 | 0.0056 | 0.7568 | 0.1639 | 31 | 4 | 5.9 | 8.1 |
| learning_rate=0.003 | 5 | 0.1275 | 0.0063 | 0.6461 | 0.2035 | 14 | 2 | 6.6 | 9.3 |
| hidden_layers=[16] | 5 | 0.1309 | 0.0049 | 0.3585 | 0.2723 | 25 | 4 | 2.8 | 2.9 |
| hidden_layers=[64] | 5 | 0.1342 | 0.0062 | 0.5027 | 0.2474 | 12 | 3 | 3.5 | 5.4 |
| hidden_layers=[128, 64] | 5 | 0.1330 | 0.0038 | 0.5681 | 0.2150 | 20 | 2 | 5.4 | 6.3 |
| refit_full=False | 5 | 0.1251 | 0.0111 | 0.4963 | 0.2036 | 11 | 2 | 5.5 | 6.6 |
| pos_weight=1 | 5 | 0.1283 | 0.0088 | 0.7935 | 0.0548 | 16 | 2 | 4.6 | 5.3 |

**Rise at equal epoch** (post-hoc, second audit). The ratio above compares trainings of different lengths (early stopping ends them at different epochs). Here every network is read at the same epoch H: `val_loss(H) / min(val_loss, epochs 1..H)`, median per arm. H = 17 is the shortest training among all networks; H = 10 and 15 show that the reading does not depend on the choice of H. Recomputed without retraining by `python src/nn_audit.py --exp E6stats`.

| arm | n_epochs_median | val_loss_rise_at_h10_median | val_loss_rise_at_h15_median | val_loss_rise_at_hmin_median |
| --- | --- | --- | --- | --- |
| v2 | 26 | 2.69 | 3.29 | 4.31 |
| learning_rate=0.0003 | 55 | 1.08 | 1.13 | 1.12 |
| learning_rate=0.001 | 46 | 1.32 | 1.77 | 1.80 |
| learning_rate=0.003 | 29 | 2.16 | 3.07 | 3.47 |
| hidden_layers=[16] | 40 | 1.32 | 1.34 | 1.41 |
| hidden_layers=[64] | 27 | 1.52 | 1.68 | 2.15 |
| hidden_layers=[128, 64] | 35 | 1.91 | 2.48 | 2.95 |
| refit_full=False | 26 | 2.69 | 3.29 | 4.31 |
| pos_weight=1 | 31 | 1.60 | 1.94 | 2.40 |

Reading: at equal epoch, learning rate, capacity **and** `pos_weight` all contribute to the rise. A one-factor-at-a-time design cannot split the effect between the factors.


## Durées de fit (constat L)

Source `timings.csv` (Darwin arm64, Python 3.12.13, torch 2.14.1, 6 processus en parallèle, torch à 1 thread). Pour E5 et E7, un fit = un ensemble de 5 réseaux (avec refit) sur un fold. Durées indicatives, variables d'une exécution à l'autre.

| experiment | variant | n_fits | médiane (s) | total (s) |
| --- | --- | --- | --- | --- |
| E0 | starter | 5 | 6.3 | 32 |
| E1 | pos_weight=1 | 5 | 2.0 | 13 |
| E1 | pos_weight=sqrt(neg/pos) | 5 | 3.4 | 15 |
| E1 | pos_weight=neg/pos | 5 | 2.8 | 14 |
| E2 | starter | 5 | 2.3 | 12 |
| E2 | +arret_precoce | 5 | 1.6 | 8 |
| E2 | +dropout0.3 | 5 | 2.2 | 10 |
| E2 | +weight_decay1e-4 | 5 | 1.7 | 8 |
| E3 | starter | 5 | 2.1 | 10 |
| E3 | one-hot | 5 | 3.4 | 13 |
| E3 | onehot_min10 | 5 | 2.9 | 15 |
| E3 | embeddings_naif | 5 | 4.1 | 21 |
| E3 | embeddings_min10 | 5 | 4.9 | 25 |
| E3 | embeddings_valloss | 5 | 2.6 | 12 |
| E4 | 1_reseau | 5 | 1.4 | 6 |
| E4 | moyenne_5_reseaux | 1 | 3.6 | 4 |
| E5 | v2 | 20 | 37.4 | 815 |
| E5 | v2+chauffe10 | 20 | 54.5 | 1094 |
| E5 | v2+pos_weight1 | 20 | 40.8 | 826 |
| E5 | v2+chauffe10+pos_weight1 | 20 | 47.3 | 941 |
| E5 | reco_journal | 20 | 38.8 | 786 |
| E7 | v2 | 20 | 46.3 | 1006 |
| E6 | v2 | 5 | 9.7 | 51 |
| E6 | learning_rate=0.0003 | 5 | 16.2 | 105 |
| E6 | learning_rate=0.001 | 5 | 12.5 | 70 |
| E6 | learning_rate=0.003 | 5 | 7.3 | 41 |
| E6 | hidden_layers=[16] | 5 | 5.8 | 24 |
| E6 | hidden_layers=[64] | 5 | 4.0 | 24 |
| E6 | hidden_layers=[128, 64] | 5 | 6.8 | 32 |
| E6 | refit_full=False | 5 | 4.3 | 23 |
| E6 | pos_weight=1 | 5 | 6.9 | 35 |
