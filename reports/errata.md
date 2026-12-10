# Errata — corrections portant sur des fichiers gelés

> **10/12/2026.** Les fichiers gelés (`configs/bloc2*.yaml`, `configs/bloc4.yaml`,
> `reports/bloc2_decisions.md`, `reports/bloc2_v2_decisions.md`,
> `reports/bloc4_decisions.md`, `reports/v2/`, `reports/results/`,
> `reports/predictions/`) ne sont **pas modifiés** : ils documentent ce qui a été
> décidé, et quand. Les erreurs qu'ils contiennent sont corrigées ici. Ces
> corrections viennent d'un audit indépendant de l'extension « Neural Networks »
> (bloc 5), vérifié par nous. Les chiffres viennent de CSV produits par le code
> (sources citées). Aucune correction ne change un modèle retenu : voir
> « Pourquoi on ne resélectionne pas ».

## C — `PolicyNumber` suit les années, pas les mois

**Ce qui était écrit.** `PolicyNumber` était présenté comme un axe temporel. En
particulier :
- `reports/bloc2_v2_decisions.md` (ligne `mlp` du §4) : l'arrêt précoce du MLP
  utilise « les 15 % de lignes **les plus récentes** du train du fold » ;
- le §2 du même document découpe 1995 en « 4 blocs contigus » (vrai), lus
  ensuite comme des folds successifs dans le temps (faux à l'intérieur de 1995) ;
- `reports/eda_findings.md` : « ID + proxy temporel ».

**Ce qui est vrai.** `PolicyNumber` est croissant **par année**. Les lignes de
1994 précèdent celles de 1995, qui précèdent celles de 1996. **À l'intérieur
d'une année, l'ordre n'est pas chronologique.** Vérification sur les données ≤
1995 (`data/raw/carclaims.csv`, colonne `Month`) :

| contrôle | 1994 | 1995 |
|---|---|---|
| corrélation de Spearman mois / `PolicyNumber` | 0,083 | −0,093 |
| mois couverts par les 15 % dernières lignes (validation interne du MLP) | 12 sur 12 | — |
| mois couverts par chacun des 4 folds de la CV ancrée | — | 12 sur 12, pour chaque fold |

Si l'on triait 1995 vraiment par date (`Month`, `WeekOfMonth`), les quatre blocs
compteraient 115, 26, 53 et 107 fraudes, contre 76, 72, 69 et 84 dans l'ordre de
`PolicyNumber`. La prévalence varie donc fortement selon le mois. Des PR-AUC de
folds à prévalence différente ne se comparent pas directement (le niveau du
hasard de la PR-AUC est la prévalence du fold).

**Portée.**
- **La coupure entre années reste temporelle.** Le holdout 1996 est bien
  postérieur à 1994-95, et le split « pseudo » (1994 → 1995) aussi. Les
  conclusions sur 1996 et sur le split pseudo ne changent pas.
- **La CV ancrée n'est temporelle qu'entre 1994 et 1995.** Ses 4 folds de
  validation sont 4 échantillons de 1995 qui couvrent chacun toute l'année. La
  formule « le fold *j* apprend sur tout ce qui le précède » reste vraie dans
  l'ordre de `PolicyNumber`, pas dans le calendrier. Une partie du train des
  folds 2 à 4 (les blocs de 1995 qui précèdent) est donc **contemporaine** du
  bloc de validation. Le risque de fuite temporelle est faible : aucune variable
  n'agrège d'information sur d'autres sinistres, et chaque ligne est un sinistre
  distinct. Mais la CV mesure en partie une performance « même période », plus
  facile qu'une vraie prévision.
- **La validation interne du réseau** (arrêt précoce) n'est pas la « fin
  récente » du train : ce sont les 15 % dernières lignes dans l'ordre de
  `PolicyNumber`, qui couvrent les 12 mois de la dernière année du train.
- **L'évolution des PR-AUC d'un fold à l'autre** (par exemple 0,10 → 0,20 pour le
  MLP) ne peut pas être lue comme un effet de « plus d'historique » seul : les
  folds ne sont pas ordonnés dans le temps.

**Correction appliquée hors fichiers gelés.** Docstrings de `src/` (`estimators`,
`nn_experiments`, `evaluate`, `bloc4`), textes du générateur de rapport, journal,
notebook 05 et fiche d'oral : « dernières lignes dans l'ordre de
`PolicyNumber`, qui n'est pas chronologique à l'intérieur d'une année ».

**Non fait (délai).** Rejouer toutes les familles dans une CV en vrai ordre
chronologique (prévu comme E7c dans `reports/nn/preregistration.md`, reporté).

## B — la règle du 1-SE hérite de la variance d'un seul run du MLP

**Ce qui était écrit.** `reports/v2/model_comparison.md`, `reports/v2/decision_matrix.md`
et `reports/v2/results/cv_selection.json` : le réseau (MLP) est « meilleur en
CV » (PR-AUC 0,1537) ; la règle du 1-SE retient la Random Forest, le plus simple
des modèles à moins d'une erreur-type du meilleur.

**Ce que montre E7** (`reports/nn/results/E7_selection.csv`, protocole
pré-enregistré dans `reports/nn/preregistration.md`). Le MLP v2 est un ensemble
de 5 réseaux dont le score dépend de la seed. Nous avons entraîné **10
ensembles** v2 dans la même CV ancrée (seeds 42, 100… 900 ; la seed 42 rejoue
exactement le run publié), puis repassé chacun dans `evaluate.select_on_cv`, avec
les scores v2 inchangés des autres familles.

| | valeur |
|---|---|
| PR-AUC CV du MLP, 10 ensembles | moyenne 0,1469, écart-type 0,0052, de 0,1392 à 0,1550 |
| run publié (seed 42) | 0,1537, 2e des 10 |
| RF v2 (un seul run) | 0,1477 |
| MLP 1er en CV | 4 ensembles sur 10 (sinon la RF est 1re) |
| modèle retenu par la règle | régression logistique 6 fois, EBM 3 fois, **RF 1 fois** (seed 42) |

**Lecture.**
- « Le MLP est le meilleur modèle en CV » est **vrai pour le run publié, pas en
  général**. Un ensemble MLP typique (0,147) est au niveau de la RF (0,148).
- La règle du 1-SE retient le plus simple des modèles proches du meilleur. Le
  « meilleur » change avec la seed du MLP, donc le retenu aussi. Quand la RF
  est 1re, la régression logistique est à moins d'une erreur-type d'elle et
  elle est retenue. Quand le MLP est 1er, le retenu dépend du profil de ses
  scores **par fold** (l'erreur-type est celle des différences appariées par
  fold), pas seulement de sa moyenne. La seed 700 a une moyenne plus haute que
  le run publié (0,1550 contre 0,1537) et fait pourtant retenir l'EBM. La RF
  n'est retenue qu'avec le run publié.
- La règle reste **valable** : elle a été appliquée telle que pré-enregistrée.
  Mais son résultat dépend d'un tirage qu'elle ne voyait pas : elle comparait
  des moyennes de folds à **un seul run** par famille. La variance des autres
  familles (RF, EBM…) n'a pas été mesurée ici (cinq seeds par famille, prévu
  mais reporté) ; leur classement pourrait bouger aussi.

**Portée.** Les écarts entre LR, EBM, RF et MLP en CV sont de l'ordre de la
variance due aux seeds. Sur 1996 (relecture post-hoc de
`reports/v2/results/holdout_differences.csv`, qui ne sert à aucun choix), la RF
ne se distingue ni du MLP, ni de l'EBM, ni de la règle métier. Elle bat en
revanche la régression logistique (PR-AUC +0,038, IC [+0,005 ; +0,074]). La
LR, que la règle aurait retenue 6 fois sur 10, aurait donc fait moins bien
sur 1996. Le choix de la RF
se défend donc par la règle pré-enregistrée et par les critères du bloc 4
(interprétabilité, coût, calibration), **pas** par une supériorité de
performance démontrée.

## Pourquoi on ne resélectionne pas

1. **La règle a été appliquée telle qu'écrite avant les calculs.** Changer de
   modèle maintenant, après avoir lu 1996 (en v1, en v2 et au bloc 4), serait
   une sélection a posteriori : exactement ce que le protocole interdit.
2. **Aucune alternative n'est démontrablement meilleure.** E7 ne dit pas que
   la LR ou l'EBM serait meilleure, seulement que le choix entre modèles
   proches dépend du bruit. Sur 1996, les écarts entre la RF, le MLP et la règle
   métier ne sont pas significatifs.
3. **La bonne réponse est méthodologique, pour une v3** : fixer dès le
   pré-enregistrement plusieurs seeds par famille (moyenne d'ensembles), et
   évaluer sur un nouveau holdout, 1996 étant consommé.

Le MLP comparé au ML classique (v2, seed 42) et la RF déployée restent donc
**inchangés**.
