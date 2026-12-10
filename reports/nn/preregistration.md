# Pré-enregistrement — expériences d'audit E5, E7 et bootstrap D (bloc 5)

> Rédigé et **commité le 10/12/2026, avant tout calcul** de E5, E7 et du
> bootstrap. L'ordre des commits de la branche `nn-audit` en fait foi : ce
> fichier précède tout commit de résultats `E5_*`, `E7_*` ou `bootstrap_*`.
> Code : `src/nn_audit.py`. Cibles : `make nn-audit` (`make nn-audit-smoke`
> pour la version rapide).

## Statut honnête : confirmatoire, pas vierge

Un audit indépendant a déjà fait tourner, sur une autre machine (Linux) et
avec d'autres seeds, des versions pilotes de ces analyses : plusieurs
ensembles du MLP v2 en CV, la configuration recommandée par le journal, et un
bootstrap des sinistres. Nous connaissons donc des ordres de grandeur. E5 et
E7 sont des **réplications confirmatoires** de ces pilotes, avec des seeds
fixées ici et une règle de décision écrite avant de voir nos propres chiffres.

## Garde-fous communs

- **1996 n'est jamais chargé.** Toutes les données passent par
  `nn_experiments.load_cv_frame` ou `load_pseudo_split`, qui appellent
  `assert_no_1996`.
- Les scores de la v2 (`reports/v2/results/cv_folds.csv`, `fold_info.csv`) sont
  **relus**, jamais réécrits.
- **Pas de resélection.** Le MLP v2 comparé au ML classique et la Random Forest
  déployée restent inchangés, quel que soit le résultat. Un bras qui gagnerait
  devient une **piste v3**, et il n'est **pas** évalué sur 1996.
- Les CSV de résultats ne contiennent aucune durée : les durées de fit vont dans
  `reports/nn/results/timings.csv`, exclu des contrôles de déterminisme.

## E5 — configuration finale

**Question.** La configuration recommandée par le journal, ou l'un de ses
ingrédients ajouté au MLP v2, fait-il mieux que le MLP v2 en CV ?

**Cadre.** CV ancrée ≤ 1995 (`AnchoredTemporalSplit`, 4 folds, les mêmes que la
v2). Chaque bras est un **ensemble de 5 réseaux** (`n_seeds=5`), avec
`refit_full=True` partout, comme au déploiement.

| bras | définition |
|---|---|
| `v2` | hyperparamètres de `reports/v2/results/best_params.json`, inchangés |
| `v2+chauffe10` | v2 + `min_epochs=10` |
| `v2+pos_weight1` | v2 + `pos_weight=1` |
| `v2+chauffe10+pos_weight1` | v2 + les deux |
| `reco_journal` | embeddings ≤ 8, couches [64], lr 1e-3, dropout 0,3, weight decay 1e-4, `pos_weight=1`, batch 256, chauffe 10, patience 15, 100 époques au plus (la config de E3 `embeddings_min10`) |

**Seeds d'ensemble** : 42, 100, 200, 300, 400. Un ensemble de seed `s` utilise
les réseaux `s` à `s+4` ; les seeds sont espacées d'au moins 5, donc aucun
réseau n'est partagé entre deux ensembles. La seed 42 est celle du run v2
publié : le bras `v2` à la seed 42 **doit reproduire** les PR-AUC par fold de
la v2 (point d'ancrage, vérifié par un test). Les quatre autres seeds sont
nouvelles.

**Métrique.** Pour chaque ensemble : PR-AUC moyenne sur les 4 folds. Pour
chaque bras : moyenne et écart-type de cette valeur sur les 5 ensembles.

**Règle de décision.** On garde v2, sauf si un bras le dépasse de plus de
**2 erreurs-types** : `Δ = moyenne(bras) − moyenne(v2)` et
`ES = sqrt(σ_bras²/5 + σ_v2²/5)`. Un écart de moins de 2 ES est « non
distinguable du bruit ». L'écart apparié par seed est rapporté à titre
d'information.

**Plan 2×2 (bras 1 à 4).** Effet principal de la chauffe : moyenne des bras
avec chauffe moins moyenne des bras sans. Effet principal de `pos_weight=1` :
de même. Interaction : `(v2+chauffe10+pos_weight1 − v2+pos_weight1) −
(v2+chauffe10 − v2)`. Chaque effet est donné avec son ES, calculé à partir de
la dispersion entre ensembles.

**Biais connu, en faveur de v2.** Les hyperparamètres de v2 ont été choisis par
recherche aléatoire **sur ces mêmes folds**. Sa PR-AUC en CV est donc optimiste,
et ce biais désavantage les autres bras.

## E7 — robustesse du classement « MLP 1er en CV »

**E7a, distribution.** Dix ensembles MLP v2 en CV ancrée : les 5 du bras `v2`
de E5, plus 5 nouveaux aux seeds 500, 600, 700, 800 et 900. On rapporte la
moyenne, l'écart-type, le minimum, le maximum et le rang de la valeur publiée
(seed 42).

**E7b, sensibilité de la règle 1-SE.** Pour chacun des 10 ensembles, on
remplace les PR-AUC par fold du MLP dans `cv_folds.csv` (copie en mémoire) par
les siennes. On repasse ensuite le tout dans `evaluate.select_on_cv` avec la
config v2, et on compte le meilleur en CV et le modèle retenu. Lecture prévue :
si le modèle retenu change pour une part non négligeable des ensembles, la
sélection v2 était fragile. Ce constat est documenté dans `reports/errata.md`,
**sans resélection**.

Limite connue dès maintenant : seul le MLP varie. Faute de temps, les autres
familles gardent leur run v2 unique (une seed). La variance des arbres n'est
donc pas mesurée ici.

**E7c, ordre chronologique.** Ce volet est **reporté** : CV avec un vrai tri
`(Year, Month, WeekOfMonth)`. Seul le constat est documenté (errata, constat C) :
fraudes par fold et couverture des mois.

## Bootstrap D — incertitude des écarts E1 et E3

**Comparaisons** (relues dans `E1_predictions.csv.gz` et
`E3_predictions.csv.gz`, split pseudo 1994 → 1995) :
- `embeddings_min10 − onehot_min10` (E3) ;
- `pos_weight=neg/pos − pos_weight=1` et `pos_weight=sqrt(neg/pos) − pos_weight=1`
  (E1).

**Méthode.** B = 2000 tirages, générateur `numpy` de seed 2026. À chaque tirage,
on rééchantillonne (i) les sinistres de 1995, de façon stratifiée par classe,
avec les mêmes indices pour les deux bras, et (ii) les 5 seeds de chaque bras,
avec remise et indépendamment. La statistique est la différence des PR-AUC
moyennes. On rapporte côte à côte deux IC à 95 % (percentiles) : **seeds
seules** (sinistres fixés) et **seeds + sinistres**.

**Règle.** Un écart est un « gain solide » seulement si l'IC **seeds +
sinistres** exclut 0. Sinon, la formulation « seul gain solide » est retirée de
la documentation.

## Non réalisé dans cette passe (délai de rendu)

- ~~**E6** n'est pas lancé~~ : voir l'addendum ci-dessous.
- **Cinq seeds** pour RF, EBM, CatBoost et XGBoost (cf. E7b).
- **E7c**, la CV en ordre chronologique.
- **Second passage** pour le contrôle de déterminisme de E5 et E7 (le
  déterminisme est vérifié par l'ancrage seed 42 et par les tests existants).

Ces points figurent comme limites dans le journal.

## Addendum du 10/12/2026 (commité avant le calcul de E6)

E6 coûte peu de calcul (réseaux seuls sur le split pseudo) : il est finalement
lancé, en version réduite.

**E6 — learning rate, capacité, refit.** Split pseudo (apprentissage 1994,
évaluation 1995). Chaque bras est un **réseau seul** (`n_seeds=1`), aux seeds
42, 100, 200, 300 et 400, avec suivi époque par époque (`record_history=True`).
Un seul facteur change à la fois autour de v2 :
- learning rate ∈ {3e-4, 1e-3, 3e-3}, plus v2 (0,0066) ;
- couches ∈ {[16], [64], [128, 64]}, plus v2 ([256, 128]) ;
- `refit_full=False`, plus v2 (`True`) ;
- `pos_weight=1`, plus v2 (≈ 15). Ce facteur est ajouté pour expliquer la
  remontée de la loss de validation.

**Question descriptive, sans règle de sélection.** Quel facteur explique la
remontée de la loss de validation du modèle final (jusqu'à ×8 son minimum dans
`final_history.csv`) ? Lecture prévue : on compare, par bras, la médiane du
rapport « loss de validation finale / minimum », l'époque du minimum de la
loss et la PR-AUC 1995. Hypothèse : la remontée vient surtout de `pos_weight≈15`
et du learning rate élevé (sur-confiance rapide), pas de la capacité. Aucun
résultat de E6 ne modifie un modèle ni n'est évalué sur 1996.
