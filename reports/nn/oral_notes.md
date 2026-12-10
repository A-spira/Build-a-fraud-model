# Oral — Extension Neural Networks (fiche)

Chiffres lus dans `reports/nn/results/*.csv`, `reports/v2/results/*.csv` et
`reports/bloc4/results/*.csv`. Détails dans `reports/nn/diary.md`,
`reports/nn/audit_results.md` et `notebooks/05_neural_network.ipynb`.
Mise à jour du 10/12/2026, après l'audit (E5 à E7, bootstrap D).

## Message clé (2 phrases)
Notre réseau de neurones est **au niveau des meilleurs modèles classiques,
sans les dépasser de façon démontrée** : sur 10 ensembles, il n'est 1er en CV
que 4 fois, il ne se distingue pas de la RF sur 1996 et il ne bat pas la règle
métier au budget d'enquête. La valeur de l'extension est la **méthode** : un
entraînement suivi et compris, et des conclusions contrôlées contre le bruit,
y compris les nôtres, que l'audit a corrigées.

## 3 chiffres à retenir
1. **0,147 ± 0,005** : PR-AUC en CV du MLP v2 sur 10 ensembles (de 0,139 à
   0,155). Le run publié (0,154) est le 2e des 10 ; la RF fait 0,148 (E7).
2. **1 fois sur 10** : avec les scores de chaque ensemble, la règle 1-SE ne
   retient la RF qu'une fois (LR 6 fois, EBM 3 fois). Le choix de la RF tient à
   la règle pré-enregistrée, pas à une supériorité mesurée (errata B).
3. **−0,019 (7,5 ES)** : passer `pos_weight` de 15 à 1 dans la configuration v2
   (E5). C'est l'inverse de la conclusion tirée de E1 sur un petit réseau.

## Questions difficiles

**1. La règle du 1-SE a retenu la RF. Ce choix n'est-il pas un hasard ?**
En partie, oui, et nous le montrons (E7). La règle compare des moyennes de
folds avec un seul run par famille. Le MLP varie de ±0,005 selon la seed, ce
qui change le « meilleur », donc le plus simple à moins d'un SE de lui. Nous
ne resélectionnons pas : la règle a été écrite avant les calculs, 1996 est déjà
lu, et aucune alternative n'est démontrablement meilleure. Sur 1996 (lu
après coup, sans rien choisir), la RF bat même la LR, que la règle retiendrait
6 fois sur 10 (+0,038, IC [+0,005 ; +0,074]). En v3, il faudrait plusieurs
seeds par famille dès le pré-enregistrement.

**2. Votre CV est-elle vraiment temporelle ?**
Entre années, oui : 1994 précède 1995, qui précède 1996. À l'intérieur d'une
année, non. `PolicyNumber` suit les années, pas les mois (Spearman
mois/`PolicyNumber` ≈ 0,08), et chacun des 4 folds de 1995 couvre les 12 mois.
La CV mesure donc en partie une performance « même période ». En vrai ordre
chronologique, les folds auraient 115, 26, 53 et 107 fraudes : des PR-AUC à
prévalences si différentes ne se compareraient pas directement (errata C).

**3. Pourquoi `pos_weight ≈ 15`, alors que E1 disait que 1 suffit ?**
E1 testait un petit MLP [64] sans arrêt précoce. Même là, l'écart ne survit pas
au bootstrap des sinistres (IC [−0,018 ; +0,003]). Dans la configuration v2,
réseau large et lr élevé, E5 montre que `pos_weight=1` fait **perdre** 0,019 de
PR-AUC (7,5 ES). Le prix est la calibration : les probabilités sont trop
hautes, et le bloc 4 recalibre avant de fixer un seuil.

**4. À quoi sert `refit_full` ?**
L'arrêt précoce a besoin d'une validation : les 15 % dernières lignes du train
dans l'ordre de `PolicyNumber`. Avec `refit_full=True`, une fois le nombre
d'époques choisi, on réentraîne le réseau **depuis zéro sur tout le train**
(même seed) pendant ce nombre d'époques : la validation n'est pas perdue pour
l'apprentissage. Le modèle final l'utilise (défaut). E0 à E4 ne l'utilisaient
pas, d'où l'erratum du notebook : les scores viennent de réseaux réentraînés,
pas restaurés. E6 : +0,008 de PR-AUC et moins de dispersion, mais seulement
≈ 1,5 ES.

**5. Expliquez `_train_one` pas à pas** (`src/estimators.py`).
1. `torch.manual_seed(seed)` : initialisation reproductible du réseau.
2. Construction d'`EmbeddingNet`, de l'optimiseur AdamW et de
   `BCEWithLogitsLoss(pos_weight)`.
3. Un générateur dédié (`gen`) mélange les lignes à chaque époque : même ordre
   des mini-batchs à seed égale.
4. Pour chaque mini-batch : remise à zéro des gradients, perte, rétropropagation,
   pas d'optimisation. Le suivi (`record`) lit la perte et la norme du gradient
   avant le pas, sans tirage aléatoire.
5. Fin d'époque, si une validation est fournie : PR-AUC de validation. Pendant
   la chauffe (`epoch < min_epochs`), on ne sélectionne pas et on ne compte pas
   la patience.
6. Si le score bat le meilleur, on copie les poids et on remet la patience à 0.
   Sinon, la patience augmente ; à 15, on s'arrête.
7. On restaure les meilleurs poids, puis on renvoie le réseau et l'époque
   retenue. Sans validation (refit), on entraîne exactement `epochs` époques.

**6. Pourquoi garder la RF déployée ?**
Elle a été retenue par la règle pré-enregistrée. Sur 1996, aucun modèle ne la
bat significativement. Elle est plus lisible que le réseau (SHAP, bloc 4) et se
calibre (bloc 4). Ce qu'on ne dit plus : que sa sélection serait robuste. Elle
dépend aussi du bruit (E7).

**7. Pourquoi ne pas déployer la règle métier, si elle fait aussi bien ?**
Au budget de 10 % sur 1996, elle trouve 50 fraudes, contre 42 pour le réseau et
41 pour la RF (sur 213), et aucun écart n'est significatif (McNemar
règle/réseau p = 0,32). C'est la **référence à battre**, et personne ne la bat.
La règle n'utilise que deux variables (`Fault`, `BasePolicy`) : un taux de
fraude par case. La RF classe chaque sinistre sur toutes les variables : on
peut expliquer un sinistre précis (SHAP) et déplacer le seuil avec le budget.
Les deux restent défendables : nous ne prétendons pas que la RF est meilleure.

**8. Comment savez-vous que le réseau surapprend ?**
E0 : PR-AUC 0,69 sur le train contre 0,13 sur 1995, et la loss de validation
remonte pendant que celle du train baisse. Mais la PR-AUC de validation
plafonne : le réseau devient sur-confiant plus qu'il ne classe mal. E6 : la
remontée croît avec la capacité et le learning rate, et persiste avec
`pos_weight=1`.

**9. Le gain des embeddings, ce n'est pas du bruit ?**
Si, peut-être. +0,0077 contre le one-hot : l'IC sur les seeds seules exclut 0,
mais en rééchantillonnant aussi les sinistres de 1995 il vaut [−0,001 ; +0,019]
et contient 0. Nous écrivions « seul gain solide » ; c'est révisé dans le
journal. Nous gardons les embeddings parce qu'ils ne sont pas pires et qu'ils
font déjà partie de v2, pas parce qu'ils seraient démontrés meilleurs.

**10. La configuration recommandée par votre journal, l'avez-vous testée ?**
Pas avant l'audit : c'était une déduction. Testée en E5, elle fait 0,1325
contre 0,1472 pour v2 (−0,015, 5 ES). La chauffe n'apporte rien quand on moyenne
5 réseaux, et `pos_weight=1` nuit. Leçon : il faut tester une configuration
entière, pas additionner des ingrédients testés ailleurs.

**11. La comparaison avec le ML classique est-elle équitable ?**
Mêmes données, mêmes folds de CV ancrée, même étage de prétraitement commun,
même budget de recherche (40 itérations), même métrique et même règle
pré-enregistrée. 1996 a été lu une fois par version du protocole : c'est un
holdout non vierge en v2, ce que nous déclarons. Limite reconnue : un seul run
par famille en CV (E7).
