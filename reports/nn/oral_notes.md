# Oral — Extension Neural Networks (fiche d'une page)

Chiffres lus dans `reports/nn/results/*.csv` et `reports/v2/results/*.csv`.
Détails dans `reports/nn/diary.md` et `notebooks/05_neural_network.ipynb`.

## Message clé (2 phrases)
Notre réseau de neurones est le **meilleur modèle en CV**, mais son avance
reste dans le bruit : la règle du 1-SE pré-enregistrée retient la Random
Forest, et sur 1996 les deux ne se distinguent pas. La valeur de l'extension
est ailleurs : un entraînement **suivi et compris**, où le journal a corrigé
une fausse conclusion (« les embeddings ne marchent pas ») et trouvé le vrai
problème, un arrêt précoce qui se fige sur du bruit.

## 3 chiffres à retenir
1. **0,154 contre 0,148** : PR-AUC en CV du MLP contre la RF. Sur 1996, l'écart
   RF − MLP vaut +0,009, IC 95 % [−0,011 ; +0,026] : **non significatif**.
2. **σ divisé par ≈ 16** : avec 10 époques de chauffe avant l'arrêt précoce,
   l'écart-type entre seeds des embeddings passe de 0,039 à 0,002 (E3).
3. **+0,008 (≈ 3,8 erreurs-types)** : embeddings contre one-hot à correctif
   égal (0,137 contre 0,129 sur 1995). C'est le seul gain solide du journal.

## 10 questions probables du jury

**1. Pourquoi un réseau sur des données tabulaires ?**
Les variables sont presque toutes catégorielles. Les embeddings apprennent une
représentation dense de chaque modalité et partagent l'information entre
modalités rares. Le professeur avait ouvert la v2 à toutes les familles, et on
s'attendait à ce que les arbres restent difficiles à battre : c'est ce qu'on
observe.

**2. Pourquoi la PR-AUC et pas l'accuracy ?**
Il y a environ 6 % de fraudes : toujours répondre « pas fraude » donne environ
94 % d'accuracy et zéro fraude détectée. L'outil sert à classer des sinistres
pour enquête, et la PR-AUC mesure ce classement (son niveau de hasard est la
prévalence).

**3. Comment savez-vous que le réseau surapprend ?**
E0 : la loss d'apprentissage descend jusqu'à 0,09 pendant que la loss de
validation remonte de son creux (≈ 0,29) à 0,385 à l'époque 100. La PR-AUC
vaut 0,69 sur le train contre 0,13 sur 1995. Mais la PR-AUC de validation
plafonne au lieu de s'effondrer : le réseau devient sur-confiant (calibration)
plus qu'il ne classe mal.

**4. Pourquoi ne pas pondérer les fraudes (pos_weight) ?**
E1 : pondérer ne change presque pas l'ordre des sinistres (PR-AUC 0,127 →
0,120 avec neg/pos, soit −0,0077 à 2,5 erreurs-types : un effet faible) mais
décale les probabilités : la probabilité moyenne passe à
0,142 pour une prévalence d'environ 0,058, et le Brier double presque. Pour
trier, pos_weight = 1 suffit ; pour des probabilités, il faut recalibrer.

**5. L'arrêt précoce, ce n'est pas justement le remède au surapprentissage ?**
En principe, oui. Ici, la PR-AUC de validation (15 % de 1994, peu de fraudes)
a un pic de bruit à l'époque 1-2, puis chute avant de monter. Avec une
patience de 15, 2 seeds sur 5 s'arrêtent avant la remontée et gardent un
réseau qui n'a rien appris. Le correctif est une chauffe de 10 époques.

**6. Vous aviez vu les embeddings s'effondrer. Pourquoi les garder ?**
Ce constat venait d'un run à **une seule seed** (42) : PR-AUC 0,050, époque
retenue 1. Sur 5 seeds, une seule s'effondre, et le train reste bien appris
(PR-AUC 0,40, ROC-AUC 0,81) : ce n'est donc pas un bug, c'est l'arrêt
précoce. À correctif égal, les embeddings battent le one-hot. La leçon : ne
jamais conclure sur une seed.

**7. Le gain des embeddings, ce n'est pas du bruit ?**
Le rapport automatique compare l'écart au seul σ de la référence, ce qui est
trop généreux pour des bras instables. Nous avons recalculé l'erreur-type de
la différence. Seul embeddings_min10 − onehot_min10 tient (+0,0077, ≈ 3,8 ES,
deux bras stables). Les écarts d'environ 0,01 entre bras dont le σ vaut 0,03
à 0,04 sont du bruit, et nous l'écrivons.

**8. La comparaison avec le ML classique est-elle équitable ?**
Oui : mêmes données et même split temporel, mêmes folds de CV ancrée, même
étage de prétraitement commun, même budget de recherche (40 itérations), même
métrique, et règle de décision pré-enregistrée avant les calculs. 1996 a été
lu une seule fois, avec le même bootstrap apparié pour tous les modèles.
L'arrêt précoce du réseau n'utilise que la fin de **son** train.

**9. Pourquoi ne pas déployer le réseau, s'il est premier en CV ?**
Il est dans 1 SE de la RF (écart 0,006 pour un SE de 0,014), et la règle
pré-enregistrée choisit alors le plus simple. Sur 1996, il ne se distingue pas
de la RF, et il est opaque : note d'interprétabilité minimale dans la matrice
de décision, où il arrive 2e derrière la règle métier. Il reste le
**challenger** du bloc 4.

**10. Pourquoi le modèle final utilise pos_weight ≈ 15 alors que E1 conclut 1 ?**
Les expériences sont un **diagnostic** fait après le gel du protocole v2 et la
lecture de 1996. Changer le modèle maintenant serait une re-sélection a
posteriori sur le holdout. L'effet sur le classement est faible (−0,0077 à
2,5 erreurs-types en E1) : c'est surtout la calibration qui souffre. Or le
bloc 4 recalibre les probabilités (isotonique) du modèle déployé avant de
fixer le seuil, et ferait de même pour le réseau s'il était choisi.
pos_weight = 1 et la chauffe `min_epochs = 10` sont des pistes pour une v3,
avec un nouveau holdout. En attendant, la moyenne de 5 réseaux du MLP v2
amortit le risque d'arrêt précoce (E4 : 0,128 malgré deux membres effondrés).
