# Extension Neural Networks — journal d'expériences

> **Sources des chiffres.** Chaque chiffre de ce journal est lu dans un fichier
> de résultats : `reports/nn/results/<E>_summary.csv` (moyenne ± écart-type sur
> 5 seeds), `reports/nn/results/<E>_history.csv` (suivi époque par époque),
> `reports/nn/results/final_summary.csv` / `final_history.csv`, et les résultats
> v2 sous `reports/v2/results/`. Seule exception signalée : le premier run à
> seed unique (§ « Rebondissement 1 »), lu dans l'historique Git
> (`git show e872fcc:reports/nn/results/E3_summary.csv`).
> Aucun chiffre ne vient de 1996 : apprentissage sur 1994, évaluation sur 1995
> (split « pseudo »), confirmation finale en CV ancrée ≤ 1995.

## Cadre commun

- **Question.** Un réseau de neurones apporte-t-il quelque chose, et à quelles
  conditions s'entraîne-t-il de façon fiable sur ~700 fraudes ?
- **Métrique principale : PR-AUC** sur 1995. La prévalence de 1995 est
  d'environ 5,8 % : un modèle qui répond toujours « pas fraude » aurait une
  accuracy d'environ 94 % et ne trouverait aucune fraude. La PR-AUC mesure la
  qualité du **classement**, ce qu'on attend d'un outil de triage.
  Métriques secondaires : ROC-AUC, **Brier** (calibration) et **probabilité
  moyenne prédite** (comparée à la prévalence).
- **Une seule chose change par expérience.** Le MLP de départ (E0) : une couche
  cachée [64], ReLU, AdamW, lr 1e-3, batch 256, pos_weight 1, ni dropout ni
  weight decay, 100 époques fixes. La validation interne pour l'arrêt précoce
  est la fin temporelle du train (15 % de 1994).
- **Bruit.** Chaque bras = 5 runs indépendants (seeds 0 à 4). Le rapport
  auto-généré (`experiments_results.md`) déclare un « effet » si l'écart
  dépasse l'écart-type **de la référence seule**. Ce critère est trop généreux
  quand le bras comparé est lui-même instable. Dans ce journal, j'ajoute donc
  l'erreur-type de la différence de deux moyennes,
  `ES = sqrt(σa²/5 + σb²/5)`, calculée depuis les colonnes
  `test_pr_auc_std` et `n_runs` des CSV, et je ne parle d'effet solide que si
  |Δ| dépasse environ 2 ES.

---

## E0 — MLP de départ : mettre en évidence le surapprentissage

**Observation.** MLP de départ, 100 époques sans arrêt (5 seeds,
`E0_history.csv`). La loss d'apprentissage descend continûment, de 0,5536 à
l'époque 1 à 0,0912 à l'époque 100. Sur la courbe moyenne, la loss de
validation atteint son creux à l'époque 25 (0,2892), puis remonte jusqu'à
0,3851 à l'époque 100. Le rapport auto-généré annonce, lui, un creux à
l'« époque 21 » : c'est la **moyenne des minima par seed** (époques 3, 22,
28, 28 et 25), et la remontée y vaut +0,0970. Les deux chiffres sont exacts
mais ne mesurent pas la même chose : 25 est le minimum de la courbe moyenne,
21 la moyenne des minima individuels. L'écart train/validation à l'époque 100
vaut +0,2939.

**Hypothèse.** Sans régularisation, et avec peu de fraudes (l'année 1994
seule, soit une partie des 710 fraudes de 1994-95), le réseau finit par **mémoriser** le train. Mon pronostic : la loss de validation
remonte parce que le réseau devient **sur-confiant**, et le classement se
dégrade moins vite que la loss.

**Action.** Entraîner 100 époques fixes, sans aucune régularisation, et
enregistrer à chaque époque les loss train/val, la PR-AUC et la ROC-AUC de
validation, la norme des gradients et la probabilité moyenne prédite.

**Résultat** (`E0_summary.csv`). PR-AUC 1995 **0,1274 ± 0,0061** ;
ROC-AUC 0,7064 ± 0,0073 ; Brier 0,0595 ± 0,0011 ; PR-AUC sur le **train**
0,6861 ± 0,0037 (ROC train 0,9323). La PR-AUC de validation (courbe moyenne,
`E0_history.csv`) culmine à 0,1371 à l'époque 57. Elle vaut encore 0,1343 à
l'époque 100, alors que la loss de validation a remonté de 0,2892 à 0,3851.

**Conclusion.** Le surapprentissage est net : PR-AUC 0,69 sur le train contre
0,13 en 1995, et loss de validation qui remonte pendant que celle du train
baisse. Mais il touche surtout la **calibration**. La probabilité moyenne
prédite en validation (courbe moyenne) glisse de 0,0598 au creux de la loss
(époque 25) à 0,0485 à l'époque 100, et
la loss pénalise les erreurs sur-confiantes. Le **classement**, lui, reste à
plat entre les époques 40 et 100. Pour un outil de triage jugé à la PR-AUC, la
loss de validation n'est donc pas le bon signal d'arrêt. On le retrouve en E3
(`embeddings_valloss`).

---

## E1 — Déséquilibre des classes : pos_weight

**Observation.** On est à 6 % de fraudes. Le réflexe classique est de
pondérer la classe positive. On teste `pos_weight` = 1, sqrt(neg/pos) = 3,744 et
neg/pos = 14,017, le reste étant identique à E0.

**Hypothèse.** Pondérer les fraudes multiplie leur poids dans la loss. Cela
**décale les probabilités vers le haut** (le modèle prédit plus de fraudes
qu'il n'y en a), mais ne devrait pas changer l'**ordre** des sinistres. Or la
PR-AUC ne dépend que de l'ordre : on s'attend donc à une PR-AUC inchangée et à
une calibration dégradée.

**Action.** Trois bras, 5 seeds chacun. On lit la PR-AUC, le Brier, la
probabilité moyenne et l'histogramme des scores (`figures/E1_scores.png`).

**Résultat** (`E1_summary.csv`).

| pos_weight | PR-AUC 1995 | Brier | proba moyenne | PR-AUC train |
|---|---|---|---|---|
| 1 | 0,1274 ± 0,0061 | 0,0595 ± 0,0011 | 0,0455 ± 0,0025 | 0,6861 |
| 3,744 | 0,1219 ± 0,0030 | 0,0747 ± 0,0017 | 0,0849 ± 0,0039 | 0,6745 |
| 14,017 | 0,1197 ± 0,0029 | 0,1081 ± 0,0037 | 0,1421 ± 0,0059 | 0,5621 |

Écarts de PR-AUC par rapport à pos_weight = 1 : −0,0055 (ES 0,0030, soit
1,8 ES) et −0,0077 (ES 0,0030, soit 2,5 ES).

**Conclusion.** Pour le **classement**, pondérer n'aide pas : au mieux c'est
neutre, au pire légèrement nuisible (−0,0077 à 2,5 ES pour neg/pos, un effet
faible et à la limite du bruit avec 5 seeds). Pour la **calibration**,
l'effet est massif et sans ambiguïté : avec neg/pos, la probabilité moyenne
passe à 0,142 pour une prévalence d'environ 0,058, soit environ 2,5 fois trop,
et le Brier passe de 0,0595 à 0,1081. Les écarts valent des dizaines
d'écarts-types. C'est le mécanisme attendu : pos_weight déplace les scores sans
réordonner les sinistres. La loss de validation de E1 (`figures/E1.png`)
explose d'ailleurs avec neg/pos, pour la même raison. Pour un triage par
classement, **pos_weight = 1 suffit**. Si l'on veut des probabilités, il faut
recalibrer, comme le fait le bloc 4.

---

## E2 — Régularisation : arrêt précoce, dropout, weight decay

**Observation.** E0 surapprend. On ajoute une régularisation à la fois :
arrêt précoce sur la PR-AUC de validation (patience 15), puis dropout 0,3,
puis weight decay 1e-4.

**Hypothèse.** L'arrêt précoce devrait capter la meilleure époque (≈ 57 d'après
E0), et dropout et weight decay réduire l'écart train/validation. On attend un
gain de PR-AUC, ou au moins une meilleure stabilité.

**Action.** Quatre bras cumulatifs, 5 seeds chacun, à comparer au MLP de
départ sans arrêt précoce.

**Résultat** (`E2_summary.csv`, `E2_history.csv`).

| bras | PR-AUC 1995 | PR-AUC train | époque retenue (moy.) |
|---|---|---|---|
| starter (sans arrêt) | 0,1274 ± 0,0061 | 0,6861 ± 0,0037 | 100 |
| + arrêt précoce | 0,1034 ± 0,0332 | 0,3109 ± 0,2142 | 28,8 |
| + dropout 0,3 | 0,1036 ± 0,0335 | 0,3154 ± 0,2112 | 34,6 |
| + weight decay 1e-4 | 0,1038 ± 0,0337 | 0,3113 ± 0,2073 | 33,6 |

Époques retenues par seed avec arrêt précoce (`E2_history.csv`, argmax de la
PR-AUC de validation) : **2, 32, 46, 1, 63**. Arrêt effectif aux époques 17,
47, 61, 16 et 78.

**Conclusion : rebondissement 2, l'arrêt précoce sur la PR-AUC est nuisible
ici.** Pour 2 seeds sur 5 (seeds 0 et 3), le réseau est figé à l'époque 1 ou 2.
L'explication se lit dans l'historique. En moyenne, la PR-AUC de validation
vaut 0,0923 à l'époque 1, **chute** à 0,0766 à l'époque 5, et ne repasse
au-dessus de sa valeur initiale qu'à l'époque 12. Pour les deux seeds
fautives, le pic initial est plus haut (`E0_history.csv`) : 0,1254 à l'époque 2
pour la seed 0, dépassé seulement à l'époque 26 ; 0,1082 à l'époque 1 pour la
seed 3, dépassé à l'époque 17. Avec une patience de 15, l'algorithme s'arrête
aux époques 17 et 16, avant la remontée, et garde un réseau qui n'a presque
rien appris (PR-AUC **train** ≈ 0,31 en moyenne contre 0,69 sans arrêt). La
validation est petite (15 % de 1994, peu de fraudes), et sa PR-AUC est un
signal très bruité en début d'entraînement.

Honnêteté statistique : la baisse moyenne vaut −0,024, mais elle ne représente
que 1,6 ES de la différence (ES 0,0151), car le bras avec arrêt est très
dispersé (σ 0,033). Le vrai dégât n'est pas un décalage moyen. C'est que le
résultat devient une **loterie**, avec 2 runs sur 5 effondrés. Dropout et
weight decay ne changent rien (+0,0002 à chaque ajout, pour un ES ≈ 0,021) :
on ne peut pas juger un régulariseur tant que l'arrêt précoce fige le réseau
au hasard.

**À propos de la figure** `E2.png` : ses courbes moyennes ne sont calculées
qu'avec les seeds **encore en cours**. Après l'époque 17, les deux runs
effondrés sortent de la moyenne (5 runs jusqu'à l'époque 16, 3 de l'époque 18
à 47, 1 seul après l'époque 61), et la courbe finit vers 0,135. Le notebook 05
(section 3) redessine E2 et E3 depuis les `*_history.csv` : une ligne par seed,
et une moyenne où chaque run arrêté garde sa valeur à l'époque retenue
jusqu'à la fin. La courbe du bras avec arrêt précoce finit alors à 0,129, la
moyenne des 5 réseaux réellement retenus. Elle reste au-dessus du tableau
(0,103), parce qu'elle est mesurée sur la validation interne de 1994, celle
qui a servi à choisir l'époque (donc optimiste), alors que le tableau est
mesuré sur 1995. Cet écart vaut 0,025 avec arrêt précoce contre 0,007 pour le
starter : c'est lui-même un symptôme de l'arrêt sur un pic de bruit.

---

## E3 — Catégories : one-hot vs embeddings, et le correctif de chauffe

**Observation.** Le MLP déployé en v2 représente les variables catégorielles
par des **embeddings** appris, et non par du one-hot. Un premier run à seed
unique (seed 42, commit `e872fcc`) montrait un réseau à embeddings
**effondré** : PR-AUC 1995 **0,0503**, ROC-AUC **0,4442** (sous le hasard),
époque retenue **1**, contre 0,1318 pour le one-hot avec le même protocole.

**Hypothèse.** Deux explications possibles : (a) les embeddings sont
inadaptés ou buggés (inversion de colonnes ou de labels) ; (b) c'est le même
défaut d'arrêt précoce qu'en E2, tombé par malchance sur la seed 42. Le test
discriminant est la performance sur le **train**. Un bug donnerait des
résultats aberrants même là ; un arrêt trop précoce donnerait un train
simplement faible.

**Action.** Six bras, 5 seeds chacun : MLP de départ ; one-hot avec arrêt
précoce (config E2) ; **onehot_min10** (10 époques de « chauffe » pendant
lesquelles l'arrêt précoce ne peut ni choisir une époque ni compter la
patience) ; embeddings naïf ; **embeddings_min10** ; embeddings avec arrêt
précoce sur la **loss** de validation. La chauffe est appliquée aux **deux**
représentations, pour comparer à correctif égal.

**Résultat** (`E3_summary.csv`, `E3_history.csv`).

| bras | PR-AUC 1995 | ROC-AUC 1995 | Brier | PR-AUC train | époques retenues par seed |
|---|---|---|---|---|---|
| starter | 0,1274 ± 0,0061 | 0,7064 ± 0,0073 | 0,0595 | 0,6861 | 100 (fixe) |
| one-hot (arrêt PR-AUC) | 0,1038 ± 0,0337 | 0,6437 ± 0,1309 | 0,0794 | 0,3113 | 2, 43, 59, 1, 63 |
| **onehot_min10** | **0,1289 ± 0,0040** | 0,7356 ± 0,0047 | 0,0555 | 0,4780 | 63, 43, 59, 69, 63 |
| embeddings naïf | 0,1192 ± 0,0391 | 0,6827 ± 0,1344 | 0,0660 | 0,4017 | 41, 1, 50, 92, 85 |
| **embeddings_min10** | **0,1366 ± 0,0024** | 0,7432 ± 0,0100 | 0,0554 | 0,4866 | 41, 67, 50, 92, 85 |
| embeddings (arrêt loss) | 0,1028 ± 0,0420 | 0,6496 ± 0,1453 | 0,0550 | 0,2160 | 38, 3, 30, 21, 2 (min. de la loss) |

Comparaisons (Δ PR-AUC, ES de la différence) :
- embeddings_min10 − onehot_min10 = **+0,0077** (ES 0,0021, soit **3,8 ES**) ;
- embeddings naïf − onehot_min10 = −0,0097 (ES 0,0176, soit 0,6 ES) ;
- embeddings (arrêt loss) − onehot_min10 = −0,0261 (ES 0,0189, soit 1,4 ES) ;
- onehot_min10 − starter = +0,0015 (ES 0,0033, soit 0,5 ES).

**Conclusion.**

1. **Rebondissement 1 : l'effondrement de la seed 42 était un artefact.**
   Sur 5 seeds, l'embeddings naïf ne s'effondre qu'une fois (seed 1, époque
   retenue 1). Il obtient 0,4017 de PR-AUC sur le train, loin du hasard
   (≈ 0,06), et une ROC-AUC train de 0,8110. Ce n'est donc ni une inversion de
   labels ni un problème de colonnes, mais le **même** arrêt sur un pic de
   bruit précoce qu'en E2. Une conclusion « les embeddings ne marchent pas »,
   tirée d'une seule seed, aurait été **fausse**.
2. **Rebondissement 3 : le correctif `min_epochs=10` stabilise.** L'écart-type
   entre seeds passe de 0,0391 à **0,0024** pour les embeddings (divisé par
   ≈ 16) et de 0,0337 à **0,0040** pour le one-hot (divisé par ≈ 8). Les
   époques retenues montrent pourquoi : la chauffe ne change que les seeds qui
   s'étaient arrêtées à l'époque 1 ou 2. Pour les embeddings, les seeds 0, 2,
   3 et 4 retiennent exactement la même époque dans les deux bras ; tout
   l'écart vient de la seed 1.
3. **Le seul gain solide est embeddings_min10 face à onehot_min10 : +0,0077,
   à 3,8 ES.** Les deux bras sont stables (σ 0,0024 et 0,0040). Les autres
   écarts « effet » du rapport auto-généré ne tiennent pas : avec un σ de
   0,034 à 0,042, un écart de l'ordre de 0,01 reste du bruit. Je l'écris tel
   quel plutôt que de suivre le verdict automatique.
4. **Arrêter sur la loss de validation n'est pas le bon correctif pour le
   classement.** Les époques retenues (minimum de la loss de validation) sont
   plus précoces : 38, 3, 30, 21 et 2. Deux raisons à cela. D'abord, la loss
   atteint son minimum (vers l'époque 25 en E0) avant le plateau de la PR-AUC
   (vers l'époque 57). Ensuite, la loss de validation a elle aussi un creux
   de bruit très précoce, que deux seeds retiennent (époques 2 et 3) ; on le
   voit déjà en E0, où la seed 0 a son minimum de loss à l'époque 3. Ce bras a le **meilleur Brier** (0,0550), mais
   la PR-AUC la plus basse et la plus dispersée. On retrouve la leçon de E0 :
   loss et classement ne mesurent pas la même chose.
5. **À relativiser** : `min_epochs=10` a été choisi puis évalué sur le même
   1995. Ces chiffres sont donc légèrement optimistes. Le biais vaut pour les
   deux représentations, donc la **comparaison** embeddings vs one-hot reste
   équitable ; le **niveau absolu** ne l'est pas.

---

## E4 — Variance : un réseau vs la moyenne de 5 réseaux

**Observation.** En E2 et E3, un seul réseau est une loterie (σ 0,034 avec
l'arrêt précoce naïf). Le MLP v2 moyenne les logits de 5 réseaux
(`n_seeds=5`).

**Hypothèse.** Moyenner plusieurs initialisations réduit la variance. Un
réseau effondré (presque constant) pèse peu dans une moyenne de logits face à
4 réseaux qui ont appris : l'ensemble devrait récupérer la performance d'un
« bon » réseau.

**Action.** Même config régularisée qu'en E2 (avec l'arrêt précoce naïf).
On compare la distribution d'un réseau sur 5 seeds à **un** run qui moyenne
5 réseaux (seeds 0 à 4).

**Résultat** (`E4_summary.csv`, `E4_history.csv`).

| bras | PR-AUC 1995 | ROC-AUC | Brier | n_runs |
|---|---|---|---|---|
| 1 réseau | 0,1038 ± 0,0337 | 0,6437 ± 0,1309 | 0,0794 ± 0,0454 | 5 |
| moyenne de 5 réseaux | 0,1278 | 0,7349 | 0,0545 | 1 |

Les 5 réseaux de l'ensemble sont exactement les 5 runs du bras « 1 réseau »
(mêmes seeds 0 à 4, mêmes époques retenues 2, 43, 59, 1, 63 ; `E4_history.csv`).
L'ensemble **contient donc les deux réseaux effondrés**.

**Conclusion.** Malgré deux membres sur cinq effondrés, la moyenne de 5
réseaux atteint 0,1278, le niveau des bras stables (onehot_min10 :
0,1289 ± 0,0040), avec un meilleur Brier (0,0545). La moyenne des logits sert
d'**assurance** contre une mauvaise seed. Elle explique pourquoi le MLP v2, qui
utilise un arrêt précoce naïf mais 5 seeds, a pu se classer 1er en CV.

**Les courbes de `E4.png` sont identiques par construction.** L'historique de
l'ensemble est celui de ses 5 membres, qui sont exactement les 5 runs du bras
« 1 réseau ». La figure ne peut donc rien montrer : l'effet de la moyenne **ne
se lit que dans les métriques finales** ci-dessus.

**Limite.** Un seul ensemble a été entraîné (n_runs = 1) : on n'a pas lancé
plusieurs ensembles sur d'autres jeux de seeds. La variance d'un ensemble de 5
n'est donc pas mesurée, et l'on ne peut pas affirmer que 0,1278 est
significativement au-dessus d'un réseau seul. On peut seulement dire qu'un
ensemble qui contient deux membres effondrés atteint le niveau des bras
stables. Le verdict « non distinguable du bruit » du rapport compare d'ailleurs
une valeur unique à la dispersion d'un réseau seul.

---

## Confirmation finale : la config v2 retenue, instrumentée

**Observation, action et résultat** (`final_summary.csv`, `final_history.csv`).
Les hyperparamètres du MLP retenus en v2 (`reports/v2/results/best_params.json` :
couches [256, 128], dropout 0,417, lr 0,00659, weight decay 0,00105, batch 128,
pos_weight 14,97, embeddings de dimension au plus 8, 5 seeds, arrêt précoce
PR-AUC, patience 15) tournent dans la CV ancrée ≤ 1995 avec l'instrumentation.
PR-AUC par fold : 0,1009 / 0,1296 / 0,1802 / 0,2042, soit une moyenne de
**0,1537 ± 0,0469**. C'est la valeur de la CV v2 (`reports/v2/results/cv_summary.csv` :
0,1537 ± 0,0469).

**Conclusion.** L'instrumentation ne change pas les scores : la CV v2 est
reproduite, et un test le vérifie (`tests/test_v2.py::test_mlp_record_history_does_not_change_scores`).
L'historique montre que le MLP v2 a le **même risque** que E2 et E3 : au fold 2,
deux des cinq réseaux (seeds 45 et 46) retiennent l'époque 3. La moyenne des
5 réseaux (E4) amortit ce risque, mais ne le supprime pas. Les courbes
d'entraînement par fold (notebook 05, section 5) montrent aussi l'effet de
pos_weight ≈ 15 : la loss de validation atteint son minimum dès les époques 1
à 9, puis remonte jusqu'à 8 fois ce minimum, alors que la PR-AUC de validation
oscille sans suivre la loss.

---

## Configuration finale et justification

Deux niveaux à ne pas confondre.

**1. Le modèle comparé au ML classique reste le MLP v2, inchangé.** Le
protocole v2 a été gelé (commit `29d1e28`) puis évalué une seule fois sur 1996.
Changer le réseau après avoir vu 1996 reviendrait à resélectionner sur le
holdout. Le MLP de la comparaison est donc celui de `best_params.json`, en CV
ancrée et sur 1996, comme les 10 autres familles.

C'est pourquoi il garde pos_weight ≈ 15 alors que E1 conclut que 1 suffit. Les
expériences sont un **diagnostic** fait après le gel du protocole et la lecture
de 1996 : y adapter le modèle serait une re-sélection a posteriori. L'effet de
pos_weight sur le classement est d'ailleurs faible (−0,0077 à 2,5 ES en E1) ;
c'est surtout la calibration qui souffre. Or le bloc 4 recalibre
(isotonique) le modèle déployé avant de fixer le seuil, et ferait de même pour
le réseau s'il était choisi. pos_weight = 1 et `min_epochs = 10` sont des
pistes pour une v3.

**2. La configuration recommandée par le journal.** Elle sert de piste pour
une prochaine itération du protocole :

| choix | valeur | justification (expérience) |
|---|---|---|
| représentation des catégories | **embeddings** | +0,0077 face au one-hot à correctif égal, seul gain solide (E3) |
| arrêt précoce | PR-AUC de validation, **chauffe de 10 époques**, patience 15 | sans chauffe, 1 à 2 runs sur 5 figés à l'époque 1 ou 2 (E2, E3) ; σ divisé par ≈ 8 à 16 (E3) |
| critère d'arrêt | PR-AUC, pas la loss | la loss arrête trop tôt pour le classement (E0, E3) |
| pos_weight | **1** | pondérer ne gagne rien en PR-AUC et dégrade fortement la calibration (E1) |
| dropout / weight decay | 0,3 / 1e-4 (sans effet mesurable) | effet nul face au bruit (E2) ; conservés comme régularisation légère |
| nombre de réseaux | **moyenne de 5** | assurance contre une mauvaise seed (E4) |

**Ce qui n'a pas été mesuré.** Chaque ingrédient de cette configuration a été
testé séparément (embeddings et chauffe en E3, moyenne de 5 réseaux en E4),
jamais ensemble, et pos_weight = 1 n'a pas été croisé avec eux. On ne peut
donc pas dire si leurs effets s'additionnent, ni quel serait le niveau de
cette configuration : c'est une hypothèse, pas un résultat. Sa validation se
ferait dans un protocole v3, avec la CV ancrée et un nouveau holdout, puisque
1996 est déjà consommé.

**Autres limites de mesure.** Les CSV de synthèse ne gardent que la moyenne et
l'écart-type de chaque bras, pas la PR-AUC de chaque seed. On ne peut donc pas
faire de test apparié (même seed, deux bras) : l'erreur-type ES suppose des
bras indépendants. Elle est conservatrice si une même seed rapproche les deux
bras, mais on ne peut pas le vérifier. Enfin, la durée d'entraînement n'a pas
été chronométrée : le surcoût du réseau face aux arbres n'est chiffré qu'en
latence d'inférence (`reports/v2/results/latency.csv`).

**Message.** Le réseau n'est pas meilleur que le ML classique de façon
démontrée (voir `notebooks/05_neural_network.ipynb`, section 6). Le journal
montre en revanche **pourquoi** il est fragile (arrêt précoce sur une petite
validation bruitée), **comment** le stabiliser (chauffe, moyenne de seeds) et
**ce qu'il ne faut pas conclure** d'un run à seed unique.
