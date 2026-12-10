# Extension Neural Networks — résultats des expériences

> Fichier **auto-généré** par `src/nn_experiments.py`. Chaque chiffre vient d'un CSV de `reports/nn/results/`. Aucune ligne de 1996 n'entre dans une expérience (split pseudo 1994→1995 ; confirmation finale en CV ancrée ≤ 1995).

> Protocole : chaque bras de E0 à E3 est évalué sur **5 runs indépendants** (seeds 0–4, un réseau par run), rapporté en **moyenne ± écart-type**. Un écart entre deux bras n'est un **effet** que si **|Δ| ≥ 2 erreurs-types** de la différence `ES = sqrt(σa²/na + σb²/nb)` ; sinon il est **non distinguable du bruit**. E4 compare la distribution d'un réseau à la moyenne de 5 réseaux (valeur unique, donc sans verdict de bruit).

> Champs **Hypothèse / Action / Conclusion** : rédigés dans le journal [`diary.md`](diary.md), qui ajoute le critère de bruit `ES = sqrt(σa²/5 + σb²/5)`. **Observation / Résultat / Lecture** : remplis automatiquement. Métrique principale : PR-AUC sur 1995. Figures : `reports/nn/figures/`.


## E0 — MLP de départ (mise en évidence du surapprentissage)

![E0](figures/E0.png)

**Observation.** MLP de départ, 100 époques fixes, suivi époque par époque (5 seeds). La preuve du surapprentissage est le creux de la loss de validation suivi de sa remontée pendant que la loss d'apprentissage continue de baisser.

**Preuve du surapprentissage** (moyenne sur les seeds, source `reports/nn/results/E0_history.csv`) :

- loss de validation minimale à l'époque **21** (train 0.1828, val 0.2881) ;
- à l'époque 100 : train 0.0912, val 0.3851 ;
- la loss d'apprentissage continue de baisser tandis que la loss de validation REMONTE de **+0.0970** depuis son creux ;
- écart train/validation à l'époque 100 : **+0.2939**.

**Hypothèse.** rédigée dans le journal, [`diary.md`](diary.md), section E0.

**Action.** rédigée dans le journal, [`diary.md`](diary.md), section E0.

**Résultat** (source : `reports/nn/results/E0_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | proba moy. | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | MLP de départ (aucune régularisation, 100 époques fixes) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |



Meilleur bras sur 1995 : **starter** (PR-AUC = 0.1274).

**Conclusion.** rédigée dans le journal, [`diary.md`](diary.md), section E0.


## E1 — Déséquilibre des classes (pos_weight)

![E1](figures/E1.png)

**Observation.** À architecture et régularisation constantes, seul pos_weight change. On lit l'effet sur la PR-AUC de 1995, mais aussi sur la calibration (Brier) et la probabilité moyenne prédite (prévalence 1995 ≈ 5,8 %).

Histogramme des scores : `figures/E1_scores.png`.

![E1 scores](figures/E1_scores.png)

**Hypothèse.** rédigée dans le journal, [`diary.md`](diary.md), section E1.

**Action.** rédigée dans le journal, [`diary.md`](diary.md), section E1.

**Résultat** (source : `reports/nn/results/E1_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | proba moy. | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pos_weight=1 | pos_weight = 1 (référence) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |
| pos_weight=sqrt(neg/pos) | pos_weight = sqrt(neg/pos) = 3.744 | 0.1219 ± 0.0030 | 0.6958 ± 0.0034 | 0.0747 ± 0.0017 | 0.0849 ± 0.0039 | 0.6745 ± 0.0236 | 100 | 5 |
| pos_weight=neg/pos | pos_weight = neg/pos = 14.017 | 0.1197 ± 0.0029 | 0.6940 ± 0.0041 | 0.1081 ± 0.0037 | 0.1421 ± 0.0059 | 0.5621 ± 0.0336 | 100 | 5 |

**Lecture (auto).** Référence : *pos_weight=1* (PR-AUC 0.1274 ± 0.0061). Erreur-type de la différence de deux moyennes : `ES = sqrt(σa²/na + σb²/nb)`. On parle d'*effet* si |Δ| ≥ 2 ET, sinon l'écart est *non distinguable du bruit*.
- *pos_weight=sqrt(neg/pos)* : Δ PR-AUC = -0.0055 (ES 0.0030, soit 1.8 ET) → **non distinguable du bruit**.
- *pos_weight=neg/pos* : Δ PR-AUC = -0.0077 (ES 0.0030, soit 2.5 ET) → **effet**.

Meilleur bras sur 1995 : **pos_weight=1** (PR-AUC = 0.1274).

**Conclusion.** rédigée dans le journal, [`diary.md`](diary.md), section E1.


## E2 — Régularisation (arrêt précoce, dropout, weight decay)

![E2](figures/E2.png)

**Observation.** On part du MLP de départ et on ajoute une régularisation à la fois : arrêt précoce, puis dropout 0.3, puis weight_decay 1e-4.

**Hypothèse.** rédigée dans le journal, [`diary.md`](diary.md), section E2.

**Action.** rédigée dans le journal, [`diary.md`](diary.md), section E2.

**Résultat** (source : `reports/nn/results/E2_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | proba moy. | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | MLP de départ (référence E0, SANS arrêt précoce) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |
| +arret_precoce | arrêt précoce (patience 15) ajouté au MLP de départ | 0.1034 ± 0.0332 | 0.6420 ± 0.1298 | 0.0794 ± 0.0448 | 0.1428 ± 0.1439 | 0.3109 ± 0.2142 | 28.8000 | 5 |
| +dropout0.3 | dropout 0.3 ajouté | 0.1036 ± 0.0335 | 0.6431 ± 0.1303 | 0.0794 ± 0.0454 | 0.1420 ± 0.1458 | 0.3154 ± 0.2112 | 34.6000 | 5 |
| +weight_decay1e-4 | weight_decay 1e-4 ajouté | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 0.1423 ± 0.1456 | 0.3113 ± 0.2073 | 33.6000 | 5 |

**Lecture (auto).** Référence : *starter* (PR-AUC 0.1274 ± 0.0061). Erreur-type de la différence de deux moyennes : `ES = sqrt(σa²/na + σb²/nb)`. On parle d'*effet* si |Δ| ≥ 2 ET, sinon l'écart est *non distinguable du bruit*.
- *+arret_precoce* : Δ PR-AUC = -0.0240 (ES 0.0151, soit 1.6 ET) → **non distinguable du bruit**.
- *+dropout0.3* : Δ PR-AUC = -0.0238 (ES 0.0152, soit 1.6 ET) → **non distinguable du bruit**.
- *+weight_decay1e-4* : Δ PR-AUC = -0.0236 (ES 0.0153, soit 1.5 ET) → **non distinguable du bruit**.

Meilleur bras sur 1995 : **starter** (PR-AUC = 0.1274).

**Conclusion.** rédigée dans le journal, [`diary.md`](diary.md), section E2.


## E3 — Catégories : one-hot vs embeddings NAÏF vs embeddings CORRIGÉ

![E3](figures/E3.png)

**Observation.** Problème détecté sur le réseau à embeddings NAÏF (arrêt précoce sur la PR-AUC de validation) ; deux correctifs testés : 10 époques de chauffe avant arrêt, et arrêt précoce sur la loss de validation.

**Hypothèse.** rédigée dans le journal, [`diary.md`](diary.md), section E3.

**Action.** rédigée dans le journal, [`diary.md`](diary.md), section E3.

**Résultat** (source : `reports/nn/results/E3_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | proba moy. | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| starter | MLP de départ (référence E0, SANS arrêt précoce) | 0.1274 ± 0.0061 | 0.7064 ± 0.0073 | 0.0595 ± 0.0011 | 0.0455 ± 0.0025 | 0.6861 ± 0.0037 | 100 | 5 |
| one-hot | one-hot + arrêt précoce PR-AUC (config E2) | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 0.1423 ± 0.1456 | 0.3113 ± 0.2073 | 33.6000 | 5 |
| onehot_min10 | correctif : one-hot + 10 époques de chauffe | 0.1289 ± 0.0040 | 0.7356 ± 0.0047 | 0.0555 ± 0.0006 | 0.0489 ± 0.0012 | 0.4780 ± 0.0503 | 59.4000 | 5 |
| embeddings_naif | embeddings + arrêt précoce PR-AUC (naïf) | 0.1192 ± 0.0391 | 0.6827 ± 0.1344 | 0.0660 ± 0.0237 | 0.0953 ± 0.1042 | 0.4017 ± 0.2274 | 53.8000 | 5 |
| embeddings_min10 | correctif : embeddings + 10 époques de chauffe | 0.1366 ± 0.0024 | 0.7432 ± 0.0100 | 0.0554 ± 0.0015 | 0.0484 ± 0.0034 | 0.4866 ± 0.1211 | 67 | 5 |
| embeddings_valloss | correctif : embeddings + arrêt précoce sur la loss de validation | 0.1028 ± 0.0420 | 0.6496 ± 0.1453 | 0.0550 ± 0.0014 | 0.0645 ± 0.0124 | 0.2160 ± 0.1257 | 18.8000 | 5 |

**Lecture (auto).** Référence : *onehot_min10* (PR-AUC 0.1289 ± 0.0040). Erreur-type de la différence de deux moyennes : `ES = sqrt(σa²/na + σb²/nb)`. On parle d'*effet* si |Δ| ≥ 2 ET, sinon l'écart est *non distinguable du bruit*.
- *starter* : Δ PR-AUC = -0.0015 (ES 0.0033, soit 0.5 ET) → **non distinguable du bruit**.
- *one-hot* : Δ PR-AUC = -0.0251 (ES 0.0152, soit 1.7 ET) → **non distinguable du bruit**.
- *embeddings_naif* : Δ PR-AUC = -0.0097 (ES 0.0176, soit 0.5 ET) → **non distinguable du bruit**.
- *embeddings_min10* : Δ PR-AUC = +0.0077 (ES 0.0021, soit 3.8 ET) → **effet**.
- *embeddings_valloss* : Δ PR-AUC = -0.0261 (ES 0.0189, soit 1.4 ET) → **non distinguable du bruit**.

Meilleur bras sur 1995 : **embeddings_min10** (PR-AUC = 0.1366).

**Conclusion.** rédigée dans le journal, [`diary.md`](diary.md), section E3.


**Vérification de l'effondrement (embeddings naïf).** Sur le TRAIN : PR-AUC 0.4017, ROC-AUC 0.8110 ; sur 1995 : PR-AUC 0.1192, ROC-AUC 0.6827. Des performances faibles AUSSI sur le train (et non une ROC élevée au train mais basse en test) confirment un défaut d'apprentissage (arrêt sur un pic de bruit précoce), pas une inversion de labels ou de colonnes.


## E4 — Variance des réseaux (1 réseau vs moyenne de 5)

![E4](figures/E4.png)

**Observation.** Même configuration régularisée ; on compare la distribution d'un seul réseau (5 seeds) à la moyenne de 5 réseaux (un run).

**Hypothèse.** rédigée dans le journal, [`diary.md`](diary.md), section E4.

**Action.** rédigée dans le journal, [`diary.md`](diary.md), section E4.

**Résultat** (source : `reports/nn/results/E4_summary.csv`)

| variant | changed | PR-AUC(1995) | ROC-AUC(1995) | Brier | proba moy. | PR-AUC(train) | best_epoch | n_runs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_reseau | 1 réseau (distribution sur les seeds) | 0.1038 ± 0.0337 | 0.6437 ± 0.1309 | 0.0794 ± 0.0454 | 0.1423 ± 0.1456 | 0.3113 ± 0.2073 | 33.6000 | 5 |
| moyenne_5_reseaux | moyenne de 5 réseaux (un run, n_seeds=5) | 0.1278 | 0.7349 | 0.0545 | 0.0711 | 0.4676 | 33.6000 | 1 |



Meilleur bras sur 1995 : **moyenne_5_reseaux** (PR-AUC = 0.1278).

**Conclusion.** rédigée dans le journal, [`diary.md`](diary.md), section E4.


## Confirmation finale — config retenue (v2) en CV ancrée (≤ 1995)

Les hyperparamètres retenus du MLP en v2 (`reports/v2/results/best_params.json`), instrumentés, tournent dans la CV ancrée. L'instrumentation fonctionne donc dans le pipeline réel ; `reports/nn/results/final_history.csv` contient l'historique par fold.

| fold | n_train | n_val | val_pr_auc | val_roc_auc |
| --- | --- | --- | --- | --- |
| 1 | 6142 | 1299 | 0.1009 | 0.6758 |
| 2 | 7441 | 1299 | 0.1296 | 0.7105 |
| 3 | 8740 | 1299 | 0.1802 | 0.8150 |
| 4 | 10039 | 1298 | 0.2042 | 0.8441 |

PR-AUC moyenne sur les folds : **0.1537** (± 0.0469).


## Limites

- **Sélection sur 1995.** Le correctif `min_epochs=10` a été choisi puis évalué sur le même 1995 (split pseudo). Les chiffres de 1995 pour ce bras sont donc une estimation **légèrement optimiste** ; une évaluation vraiment indépendante demanderait un troisième jeu temporel (hors du périmètre, 1996 restant interdit ici).

- **Aucun impact sur le déploiement.** Ces expériences ne modifient PAS la configuration retenue en v2 (embeddings tunés, 5 seeds, PR-AUC CV ≈ 0.154 à la seed 42, reproduite ci-dessus ; sa dispersion entre seeds est mesurée par E7, `audit_results.md`). `min_epochs` / l'arrêt précoce robuste restent une **piste d'amélioration** pour une v3, pas un changement du modèle déployé.

- **Petite validation bruitée.** L'arrêt précoce s'appuie sur les 15 % dernières lignes du train dans l'ordre de `PolicyNumber` (qui n'est pas chronologique à l'intérieur d'une année : ces lignes couvrent les 12 mois de 1994), peu de fraudes : d'où la forte variance entre seeds des bras à arrêt précoce sans chauffe.
