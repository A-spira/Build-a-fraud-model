# Extension Neural Networks — résultats des expériences

> Fichier **auto-généré** par `src/nn_experiments.py`. Chaque chiffre vient d'un CSV de `reports/nn/results/`. Aucune ligne de 1996 n'entre dans une expérience (split pseudo 1994→1995 ; confirmation finale en CV ancrée ≤ 1995). Les champs **Hypothèse / Action / Conclusion** sont à rédiger dans le journal (bloc 5) ; **Observation / Résultat** sont remplis automatiquement.

Métrique principale : PR-AUC sur 1995 (évaluation du split pseudo). Figures : `reports/nn/figures/<exp>.png`.


## E0 — MLP de départ (mise en évidence du surapprentissage)

![E0](figures/E0.png)

**Observation.** Sans régularisation ni arrêt précoce, la perte d'apprentissage et la PR-AUC de validation sont suivies époque par époque sur 100 époques.

**Hypothèse.** À RÉDIGER (bloc 5 — journal)

**Action.** À RÉDIGER (bloc 5 — journal)

**Résultat** (source : `reports/nn/results/E0_summary.csv`)

| variant | changed | test_pr_auc | test_roc_auc | val_pr_auc_peak | val_pr_auc_final | overfit_gap | best_epoch_mean | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | MLP de départ (aucune régularisation, 100 époques fixes) | 0.1246 | 0.7142 | 0.1533 | 0.1463 | 0.0070 | 100 | 1 |

Meilleure variante sur 1995 : **starter** (PR-AUC = 0.1246).

**Conclusion.** À RÉDIGER (bloc 5 — journal)


## E1 — Déséquilibre des classes (pos_weight)

![E1](figures/E1.png)

**Observation.** À architecture et régularisation constantes, seul pos_weight change (1, sqrt(neg/pos), neg/pos). On lit l'effet sur la PR-AUC de 1995 et sur la probabilité moyenne prédite.

**Hypothèse.** À RÉDIGER (bloc 5 — journal)

**Action.** À RÉDIGER (bloc 5 — journal)

**Résultat** (source : `reports/nn/results/E1_summary.csv`)

| variant | changed | test_pr_auc | test_roc_auc | val_pr_auc_peak | val_pr_auc_final | overfit_gap | best_epoch_mean | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pos_weight=1 | pos_weight = 1 (référence) | 0.1246 | 0.7142 | 0.1533 | 0.1463 | 0.0070 | 100 | 1 |
| pos_weight=sqrt(neg/pos) | pos_weight = sqrt(neg/pos) = 3.744 | 0.1127 | 0.6924 | 0.1302 | 0.1260 | 0.0042 | 100 | 1 |
| pos_weight=neg/pos | pos_weight = neg/pos = 14.017 | 0.1156 | 0.6957 | 0.1294 | 0.1270 | 0.0024 | 100 | 1 |

Meilleure variante sur 1995 : **pos_weight=1** (PR-AUC = 0.1246).

**Conclusion.** À RÉDIGER (bloc 5 — journal)


## E2 — Régularisation (arrêt précoce, dropout, weight decay)

![E2](figures/E2.png)

**Observation.** On part du MLP de départ et on ajoute une régularisation à la fois : arrêt précoce, puis dropout 0.3, puis weight_decay 1e-4.

**Hypothèse.** À RÉDIGER (bloc 5 — journal)

**Action.** À RÉDIGER (bloc 5 — journal)

**Résultat** (source : `reports/nn/results/E2_summary.csv`)

| variant | changed | test_pr_auc | test_roc_auc | val_pr_auc_peak | val_pr_auc_final | overfit_gap | best_epoch_mean | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| +arret_precoce | arrêt précoce (patience 15) ajouté au MLP de départ | 0.1268 | 0.7184 | 0.1533 | 0.1463 | 0.0070 | 86 | 1 |
| +dropout0.3 | dropout 0.3 ajouté | 0.1314 | 0.7399 | 0.1360 | 0.1319 | 0.0041 | 57 | 1 |
| +weight_decay1e-4 | weight_decay 1e-4 ajouté | 0.1318 | 0.7402 | 0.1357 | 0.1315 | 0.0042 | 57 | 1 |

Meilleure variante sur 1995 : **+weight_decay1e-4** (PR-AUC = 0.1318).

**Conclusion.** À RÉDIGER (bloc 5 — journal)


## E3 — Représentation des catégories (one-hot vs embeddings)

![E3](figures/E3.png)

**Observation.** Même protocole d'entraînement ; seule la représentation des catégories change (one-hot standardisé vs embeddings appris).

**Hypothèse.** À RÉDIGER (bloc 5 — journal)

**Action.** À RÉDIGER (bloc 5 — journal)

**Résultat** (source : `reports/nn/results/E3_summary.csv`)

| variant | changed | test_pr_auc | test_roc_auc | val_pr_auc_peak | val_pr_auc_final | overfit_gap | best_epoch_mean | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one-hot | catégories en one-hot (MLP tabulaire nu) | 0.1318 | 0.7402 | 0.1357 | 0.1315 | 0.0042 | 57 | 1 |
| embeddings | catégories en embeddings appris (estimateur déployé) | 0.0503 | 0.4442 | 0.0960 | 0.0949 | 0.0011 | 1 | 1 |

Meilleure variante sur 1995 : **one-hot** (PR-AUC = 0.1318).

**Conclusion.** À RÉDIGER (bloc 5 — journal)


## E4 — Variance des réseaux (1 réseau vs moyenne de 5)

![E4](figures/E4.png)

**Observation.** Même configuration ; on compare un seul réseau à la moyenne de 5 réseaux (5 initialisations).

**Hypothèse.** À RÉDIGER (bloc 5 — journal)

**Action.** À RÉDIGER (bloc 5 — journal)

**Résultat** (source : `reports/nn/results/E4_summary.csv`)

| variant | changed | test_pr_auc | test_roc_auc | val_pr_auc_peak | val_pr_auc_final | overfit_gap | best_epoch_mean | n_seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_reseau | 1 réseau (une seule initialisation) | 0.1318 | 0.7402 | 0.1357 | 0.1315 | 0.0042 | 57 | 1 |
| moyenne_5_reseaux | moyenne de 5 réseaux (5 seeds) | 0.1332 | 0.7397 | 0.1375 | 0.1359 | 0.0016 | 53.8000 | 5 |

Meilleure variante sur 1995 : **moyenne_5_reseaux** (PR-AUC = 0.1332).

**Conclusion.** À RÉDIGER (bloc 5 — journal)


## Confirmation finale — config retenue (v2) en CV ancrée (≤ 1995)

Les hyperparamètres retenus du MLP en v2 (`reports/v2/results/best_params.json`), instrumentés, tournent dans la CV ancrée. L'instrumentation fonctionne donc dans le pipeline réel ; `reports/nn/results/final_history.csv` contient l'historique par fold.

| fold | n_train | n_val | val_pr_auc | val_roc_auc |
| --- | --- | --- | --- | --- |
| 1 | 6142 | 1299 | 0.1009 | 0.6758 |
| 2 | 7441 | 1299 | 0.1296 | 0.7105 |
| 3 | 8740 | 1299 | 0.1802 | 0.8150 |
| 4 | 10039 | 1298 | 0.2042 | 0.8441 |

PR-AUC moyenne sur les folds : **0.1537** (± 0.0469).
