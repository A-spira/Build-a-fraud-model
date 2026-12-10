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
> Audit (E5 à E7, bootstrap D) : `reports/nn/audit_results.md`, protocole
> pré-enregistré dans `reports/nn/preregistration.md`.

## Résumé (une page)

> Mis à jour le 10/12/2026 après l'audit (E5 à E7, bootstrap D). Les sections
> E0 à E4 gardent leurs conclusions d'origine ; quand l'audit les invalide, une
> note **Révision** datée le dit sur place.

| exp. | question | résultat (source) | décision |
|---|---|---|---|
| E0 | Le MLP de départ surapprend-il ? | Oui : PR-AUC train 0,69 contre 0,13 en 1995 ; la loss de validation remonte, le classement plafonne (`E0_summary.csv`) | Surveiller la PR-AUC, pas la loss, pour arrêter |
| E1 | `pos_weight` aide-t-il à classer ? | Petit MLP [64] : −0,0077 avec neg/pos, IC seeds + sinistres [−0,018 ; +0,003] ; calibration très dégradée (`E1_summary.csv`, `bootstrap_D.csv`) | **Révisé par E5** : dans la config v2, `pos_weight=1` coûte −0,019 (7,5 ES). On garde ≈ 15 |
| E2 | La régularisation aide-t-elle ? | L'arrêt précoce sur la PR-AUC fige 2 seeds sur 5 à l'époque 1-2 ; dropout et weight decay sans effet mesurable (`E2_summary.csv`) | Diagnostic : critère d'arrêt bruité |
| E3 | One-hot ou embeddings ? | Chauffe de 10 époques : σ divisé par ≈ 8 à 16 ; embeddings +0,0077, IC seeds [+0,004 ; +0,011] mais IC seeds + sinistres [−0,001 ; +0,019] (`E3_summary.csv`, `bootstrap_D.csv`) | Embeddings gardés (pas pire, déjà en v2), **gain non démontré** |
| E4 | 1 réseau ou moyenne de 5 ? | La moyenne de 5 atteint 0,128 malgré 2 membres effondrés (`E4_summary.csv`) | Moyenne de 5 réseaux (assurance) |
| E5 | La config recommandée ou ses ingrédients battent-ils v2 en CV ? | Non. v2 0,1472 ± 0,0040 (5 ensembles) ; chauffe −0,001 (0,4 ES) ; `pos_weight=1` −0,019 (7,5 ES) ; config recommandée −0,015 (5,0 ES) (`E5_summary.csv`) | **On garde v2** (règle pré-enregistrée) |
| E6 | D'où vient la remontée ×8 de la loss du modèle final ? | Elle croît avec la capacité (×2,8 pour [16], ×5,5 pour [256, 128]) et le learning rate ; elle persiste avec `pos_weight=1` (×4,6) (`E6_summary.csv`) | Sur-confiance d'un réseau large ; sans effet sur le classement |
| E7 | « MLP 1er en CV » est-il robuste ? | Non. 10 ensembles : 0,1469 ± 0,0052 (de 0,139 à 0,155) ; 1er 4 fois sur 10 ; la règle 1-SE retient LR 6, EBM 3, RF 1 (`E7_selection.csv`) | Errata B ; **pas de resélection** |
| métier | Le réseau bat-il la règle métier au budget de 10 % ? | Non : 42 fraudes contre 50 (sur 213), McNemar p = 0,32 (bloc 4, 1996, post-hoc) | La RF déployée et la règle métier restent la référence |

**En une phrase.** Le réseau est au niveau des meilleurs modèles classiques,
sans les dépasser de façon démontrée. Le journal montre surtout pourquoi son
entraînement est fragile et quels résultats ne survivent pas à un contrôle
du bruit.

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
  est formée des 15 % dernières lignes de 1994 dans l'ordre de `PolicyNumber`,
  qui n'est pas chronologique à l'intérieur d'une année.
  *Révision (10/12/2026, audit, constat C).* J'écrivais « la fin temporelle du
  train ». C'est faux : `PolicyNumber` suit les années, pas les mois (Spearman
  mois/`PolicyNumber` 0,08 en 1994), et ces 15 % couvrent les 12 mois de 1994.
  Voir `reports/errata.md`.
- **Bruit.** Chaque bras = 5 runs indépendants (seeds 0 à 4). Un écart n'est
  un effet que s'il dépasse 2 erreurs-types de la différence de deux moyennes,
  `ES = sqrt(σa²/5 + σb²/5)`. C'est le critère du journal ; le rapport
  auto-généré l'applique aussi depuis le commit `e3c7519`. Avant, il comparait
  l'écart au seul écart-type de la référence, un critère trop généreux.
  *Révision (10/12/2026, audit, constat D).* Cet ES ne mesure que le bruit
  d'**initialisation** (5 seeds sur un même 1995). Il ignore l'incertitude
  d'**échantillonnage** des ~300 fraudes de 1995. Le bootstrap D
  (`bootstrap_D.csv`) rééchantillonne aussi les sinistres : voir la section
  « Audit » et la révision de E3.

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

> **Révision (10/12/2026, audit : bootstrap D et E5).** Deux nuances.
> (1) En rééchantillonnant aussi les sinistres de 1995, l'IC à 95 % de l'écart
> neg/pos − 1 devient [−0,0183 ; +0,0028] : il contient 0. L'« effet faible à
> 2,5 ES » ne tient pas. (2) Surtout, cette conclusion valait pour un **petit
> MLP** ([64], lr 1e-3, sans arrêt précoce). Dans la configuration v2 (E5),
> passer de `pos_weight≈15` à 1 fait **baisser** la PR-AUC en CV de 0,019
> (7,5 ES). « pos_weight = 1 suffit » n'est donc **pas** une règle générale. La
> conclusion sur la calibration, elle, reste vraie.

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

**À propos de la figure** `E2.png`. La première version moyennait les seules
seeds encore en cours, ce qui faisait sortir de la moyenne les runs arrêtés tôt
(biais de survie). C'est corrigé depuis le commit `e3c7519` : une ligne par
seed, et une moyenne où chaque run arrêté garde sa valeur retenue. La courbe du
bras avec arrêt précoce finit alors à 0,129, au-dessus du tableau (0,103),
parce qu'elle est mesurée sur la validation interne qui a servi à choisir
l'époque. L'écart vaut 0,025 avec arrêt précoce contre 0,007 pour le starter :
c'est lui-même un symptôme de l'arrêt sur un pic de bruit.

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

   > **Révision (10/12/2026, audit : bootstrap D).** Les 3,8 ES ne
   > mesuraient que le bruit d'initialisation (5 seeds, sinistres fixés).
   > Bootstrap sur les seeds **et** les sinistres de 1995 (B = 2000,
   > `bootstrap_D.csv`) : IC à 95 % [−0,0007 ; +0,0185], qui **contient 0**.
   > L'IC sur les seeds seules, [+0,0041 ; +0,0113], excluait 0. Le gain des
   > embeddings est donc **probable, mais pas démontré** : ce n'est plus un
   > « gain solide ». Le journal ne compte plus aucun gain de PR-AUC solide sur
   > 1995.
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

> **Révision (10/12/2026, audit : E7).** « 1er en CV » valait pour le run
> publié (seed 42 : 0,1537). Sur 10 ensembles v2, la moyenne est 0,1469 ±
> 0,0052 (de 0,139 à 0,155), et le MLP n'est 1er que 4 fois sur 10. La moyenne
> de 5 réseaux réduit la variance, mais ne la supprime pas.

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

> **Révision (10/12/2026, audit : constats F et G).** (1) Le modèle final a
> `refit_full=True` (défaut de l'estimateur, absent de `best_params.json`) :
> ses scores viennent de 5 réseaux **réentraînés sur tout le train** pendant leur
> nombre d'époques retenu, pas des réseaux restaurés. E0 à E4 tournaient avec
> `refit_full=False`, une couche [64] et lr 1e-3. Leurs leçons portent donc sur
> l'arrêt précoce, pas directement sur la configuration v2. (2) J'attribuais la
> remontée de la loss à `pos_weight≈15`. E6 montre qu'elle persiste avec
> `pos_weight=1` (×4,6 en médiane contre ×5,5) et qu'elle croît surtout avec la
> capacité et le learning rate. Le maximum mesuré dans `final_history.csv` est
> ×8,1 (médiane ×3,8, minimum de la loss aux époques 1 à 9).

---

## Audit — E5, E6, E7 et bootstrap D (10/12/2026)

Protocole écrit et commité **avant** les calculs (`preregistration.md`, puis
addendum E6) ; chiffres dans `audit_results.md` et `reports/nn/results/E5_*`,
`E6_*`, `E7_*` et `bootstrap_D.csv`. Résultats **confirmatoires** : un audit
indépendant avait déjà produit des pilotes, sur Linux et avec d'autres seeds.
Nos chiffres sont proches des siens, sans être identiques.

### Bootstrap D — les écarts de E1 et E3 survivent-ils au bruit d'échantillonnage ?

**Observation.** L'ES utilisée en E1 à E3 ne contient que le bruit des 5 seeds ;
1995 ne compte qu'environ 300 fraudes.
**Hypothèse.** Avec ce bruit ajouté, les petits écarts (≈ 0,008) ne sont plus
distinguables de 0.
**Action.** B = 2000 tirages, sinistres de 1995 (stratifiés, appariés entre bras)
et seeds rééchantillonnés, à partir des probabilités sauvegardées par run.
**Résultat** (`bootstrap_D.csv`).

| écart | Δ | IC seeds seules | IC seeds + sinistres |
|---|---|---|---|
| embeddings_min10 − onehot_min10 (E3) | +0,0077 | [+0,0041 ; +0,0113] | [−0,0007 ; +0,0185] |
| neg/pos − pos_weight=1 (E1) | −0,0077 | [−0,0127 ; −0,0020] | [−0,0183 ; +0,0028] |
| sqrt(neg/pos) − pos_weight=1 (E1) | −0,0055 | [−0,0105 ; +0,0003] | [−0,0150 ; +0,0038] |

**Conclusion.** Aucun de ces écarts n'est démontré une fois le bruit
d'échantillonnage pris en compte. La formulation « seul gain solide » est
retirée (révision de E3).

### E5 — la configuration recommandée bat-elle v2 ?

**Observation.** La configuration recommandée par ce journal (embeddings, [64],
lr 1e-3, `pos_weight=1`, chauffe 10) n'avait jamais été entraînée : ses
ingrédients avaient été testés un par un, sur un petit MLP.
**Hypothèse.** Si les leçons de E1 à E3 se transfèrent, la chauffe et
`pos_weight=1` devraient aider v2, ou au moins ne pas lui nuire.
**Action.** CV ancrée ≤ 1995, 5 bras × 5 ensembles de 5 réseaux,
`refit_full=True`. Plan 2×2 (chauffe × `pos_weight`), plus la configuration
recommandée. Règle : on remplace v2 seulement si un bras le dépasse de plus de
2 ES.
**Résultat** (`E5_summary.csv`, `E5_factorial.csv`).

| bras | PR-AUC CV (5 ensembles) | Δ vs v2 | ES | verdict |
|---|---|---|---|---|
| v2 | 0,1472 ± 0,0040 (0,1440 à 0,1537) | — | — | référence |
| v2 + chauffe 10 | 0,1462 ± 0,0035 | −0,0010 | 0,0024 | bruit (0,4 ES) |
| v2 + `pos_weight=1` | 0,1285 ± 0,0038 | −0,0187 | 0,0025 | sous v2 (7,5 ES) |
| v2 + les deux | 0,1300 ± 0,0049 | −0,0172 | 0,0028 | sous v2 (6,1 ES) |
| config recommandée | 0,1325 ± 0,0052 | −0,0146 | 0,0029 | sous v2 (5,0 ES) |

Plan 2×2 : effet principal de la chauffe +0,0002 (0,1 ES) ; de `pos_weight=1`
−0,0175 (9,5 ES) ; interaction +0,0025 (0,7 ES). La seed 42 du bras v2 redonne
exactement les PR-AUC par fold publiées (0,1537, contrôlé par un test) : c'est
**le meilleur des 5 ensembles**.

**Conclusion.** **On garde v2.** Deux leçons du journal ne se transfèrent pas à
la configuration v2. (1) La **chauffe** ne sert à rien quand on moyenne 5
réseaux larges, réentraînés sur tout le train : la moyenne absorbe déjà les
réseaux figés tôt. (2) **`pos_weight≈15` aide nettement** le réseau large, à
lr élevé, alors qu'il était neutre ou nuisible sur le petit MLP de E1. Une
explication plausible, non testée : la pondération augmente le poids des
quelques centaines de fraudes du train dans chaque pas de gradient. Biais
connu : les hyperparamètres de v2 ont été choisis **avec** `pos_weight` sur ces
mêmes folds, ce qui avantage v2 face à toute variante. Ce biais n'est pas
chiffrable ici. Aucun bras n'est une piste v3.

### E6 — learning rate, capacité et refit : d'où vient la remontée de la loss ?

**Observation.** La loss de validation du modèle final remonte jusqu'à ×8,1
son minimum (`final_history.csv`). Learning rate et capacité n'avaient jamais
été étudiés.
**Hypothèse** (pré-enregistrée). La remontée vient surtout de `pos_weight≈15`
et du learning rate élevé, pas de la capacité.
**Action.** Split 1994 → 1995 ; un facteur à la fois autour de v2 ; 5 réseaux
seuls par bras, suivis époque par époque (`figures/E6.png`).
**Résultat** (`E6_summary.csv`, médianes sur les 5 réseaux).

| bras | PR-AUC 1995 | remontée de la loss (finale / min) | époque retenue |
|---|---|---|---|
| v2 ([256, 128], lr 0,0066, `pos_weight≈15`, refit) | 0,1330 ± 0,0038 | ×5,5 | 11 |
| lr 3e-4 / 1e-3 / 3e-3 | 0,1262 / 0,1276 / 0,1275 | ×2,2 / ×5,9 / ×6,6 | 40 / 31 / 14 |
| couches [16] / [64] / [128, 64] | 0,1309 / 0,1342 / 0,1330 | ×2,8 / ×3,5 / ×5,4 | 25 / 12 / 20 |
| `refit_full=False` | 0,1251 ± 0,0111 | ×5,5 (même phase de validation) | 11 |
| `pos_weight=1` | 0,1283 ± 0,0088 | ×4,6 | 16 |

**Conclusion.** L'hypothèse est **en partie réfutée** : avec `pos_weight=1`, la
loss remonte presque autant (×4,6) ; elle est seulement plus basse en niveau.
La remontée croît avec la **capacité** (×2,8 → ×5,5) et le **learning rate**.
Un réseau large, à lr élevé, mémorise vite le train : il devient sur-confiant
et la loss pondérée l'amplifie. Le **classement**, lui, ne bouge presque pas
(PR-AUC de 0,125 à 0,134 dans tous les bras, écarts sous 2 ES). C'est la leçon
de E0 à plus grande échelle : la loss mesure la calibration, la PR-AUC le
classement. La norme des gradients reste bornée (aucune explosion). Le
**refit sur tout le train** donne +0,008 et moins de dispersion (σ 0,004
contre 0,011), un effet plausible mais non démontré (≈ 1,5 ES).

### E7 — « MLP 1er en CV » est-il robuste ?

**Observation.** Le MLP v2 était « meilleur en CV » avec un seul run (seed 42),
et la règle 1-SE a retenu la RF par rapport à lui.
**Hypothèse.** Ce classement dépend de la seed, et la sélection aussi.
**Action.** 10 ensembles v2 en CV (les 5 de E5 et 5 nouveaux), puis la règle v2
(`evaluate.select_on_cv`) rejouée avec les scores de chaque ensemble ; les
autres familles gardent leur run v2.
**Résultat** (`E7_selection.csv`). PR-AUC CV du MLP : 0,1469 ± 0,0052 (de
0,1392 à 0,1550) ; la seed 42 (0,1537) est 2e sur 10 ; RF v2 : 0,1477. Le MLP
est 1er 4 fois sur 10. Modèle retenu : régression logistique 6 fois, EBM 3
fois, RF **1 fois** (seed 42).
**Conclusion.** Le classement « MLP 1er » et le choix de la RF dépendent d'un
tirage. Un MLP typique est au niveau de la RF, pas au-dessus. La sélection
v2 reste celle du protocole, et on **ne resélectionne pas** : c'est documenté
dans `reports/errata.md` (constat B). Limite : seul le MLP varie ici ; la
variance des autres familles n'est pas mesurée (prévu, reporté).

### Lecture métier (bloc 4, 1996, post-hoc)

Au budget opérationnel de 10 % (`reports/bloc4/results/threshold_decisions.csv`),
sur 213 fraudes en 1996 : règle métier 50, réseau 42, RF 41. Coût au ratio 10:1
(`10 × FN + FP`) : 1 989 pour la règle, 2 077 pour le réseau, 2 088 pour la RF.
McNemar règle/réseau : p = 0,32. Le bootstrap apparié **post-hoc, hors protocole**
(notebook 05, section 6 bis) donne une PR-AUC réseau − règle de +0,023, IC
[−0,002 ; +0,062], non significative. **Le réseau ne bat pas la règle métier au
budget opérationnel.**

---

## Configuration finale

**Le MLP comparé au ML classique reste le MLP v2, inchangé** (`best_params.json`,
seed 42). Le protocole v2 a été gelé (commit `29d1e28`), puis 1996 a été lu une
fois pour cette version du protocole (holdout non vierge, déjà lu en v1).
Changer le réseau maintenant serait une resélection a posteriori. Chaque choix
de cette configuration, et ce qui le soutient :

| choix (MLP v2) | valeur | ce qui le soutient |
|---|---|---|
| représentation des catégories | embeddings, dimension ≤ 8 | recherche v2 ; E3 : +0,0077 contre le one-hot, mais IC seeds + sinistres [−0,001 ; +0,019] → **non démontré** |
| architecture | [256, 128], dropout 0,42 | recherche v2 ; E6 : la capacité ne change pas la PR-AUC (0,131 à 0,134), elle accroît la sur-confiance → **aucune expérience ne la préfère** |
| learning rate | 0,0066 | recherche v2 ; E6 : le meilleur des 4 lr testés, mais à moins de 2 ES |
| `pos_weight` | ≈ 15 | **E5** : `pos_weight=1` coûte −0,019 (7,5 ES) dans cette configuration (E1, sur un petit MLP, disait l'inverse) |
| arrêt précoce | PR-AUC de validation, patience 15, **sans chauffe** | **E5** : la chauffe n'apporte rien (−0,001, 0,4 ES) une fois 5 réseaux moyennés ; E0 et E3 : la loss arrête trop tôt pour le classement |
| `refit_full` | oui | E6 : +0,008 et moins de dispersion, mais ≈ 1,5 ES → **plausible, non démontré** |
| nombre de réseaux | moyenne de 5 | E4 (assurance contre une seed effondrée) ; E7 : il reste ±0,005 entre ensembles |
| weight decay, batch | 0,00105, 128 | recherche v2 seule ; **aucune expérience du journal** ; E2 : dropout et weight decay sans effet mesurable sur le petit MLP |

**Configuration recommandée avant l'audit.** Ce journal recommandait,
comme piste v3 : embeddings, [64], lr 1e-3, dropout 0,3, weight decay 1e-4,
`pos_weight=1`, chauffe 10, moyenne de 5. Elle reposait sur E1, E3 et E4.
> **Révision (10/12/2026, audit : E5).** Cette configuration n'avait **jamais
> été entraînée** : je l'avais déduite d'expériences faites sur un autre réseau.
> Entraînée en CV (E5), elle fait 0,1325, contre 0,1472 pour v2 (−0,015, 5 ES).
> Ce n'est pas une piste v3. Leçon : un ingrédient testé seul sur un petit
> réseau ne se transfère pas forcément à une autre configuration.

**Limites.**
- La CV ancrée n'est temporelle qu'entre 1994 et 1995 : à l'intérieur de 1995,
  les folds suivent `PolicyNumber`, pas le calendrier (`reports/errata.md`, C).
  La CV en vrai ordre chronologique (E7c) est reportée.
- Les autres familles n'ont qu'un run en CV : leur variance n'est pas mesurée
  (E7b fait varier le seul MLP).
- Déterminisme : deux exécutions complètes de E5, E6, E7 et du bootstrap
  donnent des CSV identiques à l'octet près (`make nn-audit-determinism`, durées
  exclues), sur la même machine. La relance de E0 à E4 reproduit les CSV
  d'origine, et la seed 42 de E5 reproduit la CV v2 publiée. Sur une autre
  machine, seuls les ordres de grandeur sont attendus (cf. constat I, RF).
- Durées (`timings.csv`, macOS arm64, 6 processus en parallèle) : un fit
  d'ensemble v2 (5 réseaux et refit) prend environ 37 s par fold en médiane.
  Une CV v2 complète demande donc environ 2,5 min. Les autres familles n'ont
  pas été chronométrées, donc le surcoût du réseau à l'entraînement n'est pas
  chiffré. La latence d'inférence est dans
  `reports/v2/results/latency.csv`.

**Message.** Le réseau n'est pas meilleur que le ML classique de façon
démontrée : il est au niveau des meilleurs en CV (E7), ne se distingue pas de
la RF sur 1996, et ne bat pas la règle métier au budget opérationnel. Ce
journal en tire surtout une **méthode** : plusieurs seeds avant de conclure,
un IC qui inclut le bruit d'échantillonnage, et tester une configuration
entière plutôt qu'en déduire le niveau de ses ingrédients.
