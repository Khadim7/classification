# TP P09 : prédire l'immobilisation d'un bus sous 14 jours

Guide de présentation : ce que contient le travail, comment lire chaque graphique et quoi dire à l'audience.

## 1. Le problème en deux phrases

Une flotte de bus veut faire de la maintenance préventive : à chaque contrôle, on prédit si le bus sera **immobilisé dans les 14 jours** (classification binaire, 1 = immobilisé).
Se tromper coûte différemment : **une panne ratée coûte 8, une inspection inutile coûte 2**. Tout le travail consiste à prédire, puis à décider qui inspecter en tenant compte de ces coûts.

## 2. Contenu du dossier

| Fichier | Rôle |
|---|---|
| `01_audit_nettoyage.py` | Notebook 1 : contrat de prédiction, audit, nettoyage, exploration |
| `02_modelisation.py` | Notebook 2 : séparation, pipeline, 5 modèles, seuil, test, erreurs |
| `data/P09_maintenance_bus_sale.csv` | Données brutes fournies |
| `data/P09_maintenance_bus_propre.csv` | Livrable : données nettoyées (produit par le notebook 1) |
| `data/tableau_cout_seuil.csv` | Livrable : coût pour chaque seuil de 0.01 à 0.99 (produit par le notebook 2) |
| `layouts/` | Configuration du mode présentation (une cellule avec sortie = une diapositive) |
| `Enonce_P09_maintenance_bus.md` | Énoncé |

Le rapport demandé par l'énoncé correspond au contenu des deux notebooks, dans l'ordre de ses sections.

## 3. Lancer et présenter

```bash
pip install marimo scikit-learn pandas matplotlib
marimo edit 01_audit_nettoyage.py      # puis bouton « Present » en haut à droite
marimo edit 02_modelisation.py
```

Exécuter le notebook 1 **avant** le 2 : le second lit le CSV nettoyé produit par le premier.
Le code est masqué en mode présentation : seuls les résultats, figures et commentaires apparaissent.

## 4. Fil de la présentation

**Notebook 1 : préparer les données (environ 8 minutes)**

1. *Contrat de prédiction* : une ligne = un contrôle de bus ; on prédit `immobilisation_14j` ; on n'utilise que ce qui est connu au moment du contrôle ; `bus_id`, `date_controle` et la cible sont exclus de X.
2. *Risque de fuite et métrique* : fuite = laisser le test influencer l'apprentissage (statistiques calculées avant la séparation, doublons des deux côtés). Métrique : l'AP, parce que la classe à repérer est la minorité.
3. *Audit* : le fichier est volontairement sale (unités collées, valeurs impossibles, libellés incohérents, doublons, dates illisibles). Chaque anomalie est comptée.
4. *Nettoyage* : une règle par anomalie, avec le nombre de lignes touchées. Seuls les **18 doublons** sont supprimés (1468 lignes, puis 1450). Les valeurs impossibles deviennent des valeurs manquantes plutôt que d'être « réparées ».
5. *Exploration* : 34 % de bus immobilisés ; quelques variables liées à la cible, aucune ne la sépare à elle seule.

**Notebook 2 : modéliser et décider (environ 15 minutes, la partie principale)**

1. *L'enjeu en clair et le vocabulaire* : à lire lentement, tout le reste en dépend.
2. *Séparation et pipeline* : 1087 bus pour apprendre, 363 pour le test (l'examen final).
3. *Comparaison des modèles* : la régression logistique gagne (AP 0.65).
4. *Seuil* : 0.19, qui minimise le coût sur le train.
5. *Test* : 114 pannes repérées sur 124, 129 alertes inutiles, coût 338.
6. *Erreurs par groupe, variables importantes, limites.*

## 5. Guide des graphiques

### Notebook 1

| Graphique | Ce qu'on voit | Comment le lire | Ce qu'il faut en retenir |
|---|---|---|---|
| **Histogrammes de kilométrage, pression, température** (échelle log) | Distribution brute de trois colonnes, avec les bornes de plausibilité en pointillé orange | Presque tout est dans les bornes ; quelques barres isolées apparaissent de l'autre côté. L'échelle log rend visibles ces rares valeurs | Les valeurs hors bornes (-1000 ou 3 000 000 km, -1 ou 20 bar, 10 ou 200 °C) ressemblent à des codes d'erreur, pas à des mesures. Les bornes viennent de la physique, pas des données |
| **Barres des valeurs manquantes** | Nombre et part de NaN par colonne après nettoyage | Plus la barre est longue, plus il manque de valeurs | Au plus environ 3,5 % de manquants par colonne : la médiane du train suffit, aucune ligne n'est supprimée |
| **Cible, taux par dépôt, taux par type** | Effectifs de chaque classe, puis taux d'immobilisation par groupe, avec n | La barre donne le taux, le trait orange le taux global ; n permet de juger la fiabilité | Environ 1 bus sur 3 est immobilisé ; les groupes diffèrent peu. Les effectifs sont affichés pour ne pas sur-interpréter des pourcentages |
| **Corrélations de Spearman avec la cible** | Lien de chaque variable numérique avec la cible | Une barre à droite de zéro : la valeur monte quand le risque monte. Proche de zéro : pas de lien | Seules quelques variables portent du signal (âge, vibrations, alertes, incidents). Association, pas cause |
| **Boîtes à moustaches des 3 variables les plus liées** | Distribution de chaque variable pour les bus sains et immobilisés | La boîte contient la moitié centrale des bus, le trait au milieu est la médiane | Les deux classes se chevauchent beaucoup : on ne peut pas décider avec une seule variable, d'où un modèle |

### Notebook 2

| Graphique | Ce qu'on voit | Comment le lire | Ce qu'il faut en retenir |
|---|---|---|---|
| **AP par examen blanc** | Un point par pli de validation croisée et par modèle, un losange pour la moyenne, un pointillé pour le Dummy | Plus haut = meilleur classement des bus à risque. Des points dispersés = modèle irrégulier | La régression logistique est la plus haute **et** la plus régulière. Tous les modèles battent nettement le Dummy (0.34) |
| **Coût selon le seuil** (aires empilées) | Le coût total à chaque seuil, séparé en coût des pannes ratées (orange) et des alertes inutiles (bleu) | À gauche on signale presque tout : l'orange est petit, le bleu énorme. À droite, l'inverse. Le point noir est le minimum | C'est le graphique central : un seuil bas ne coûte pas moins cher, il déplace le coût des pannes vers les inspections. Les lignes grises donnent le coût sans modèle |
| **Matrice de confusion (test)** | Les 4 situations possibles avec leurs effectifs | Ligne du haut : bus réellement sains ; ligne du bas : bus réellement immobilisés. Colonne de droite : bus signalés | 114 pannes repérées, 10 ratées, 129 alertes inutiles, 110 bus sains correctement ignorés |
| **Coût des trois stratégies (test)** | Coût de « aucun bus », « tous les bus » et « modèle », décomposé comme le graphique précédent | La plus petite barre gagne | Le modèle ne supprime pas les erreurs, il les répartit : peu de pannes ratées (chères), beaucoup d'alertes (peu chères) |
| **Rappel par dépôt et par type** | Part des pannes repérées dans chaque groupe, avec repérées / réelles écrit au-dessus | Comparer à la ligne orange (rappel global) | Tous les groupes sont bien couverts. Les écarts portent sur 1 ou 2 bus : trop peu pour conclure |
| **Importance par permutation** | Baisse de l'AP quand on mélange une colonne | Barre longue : le modèle s'en sert beaucoup. Proche de zéro : inutile | Âge, vibrations et incidents dominent. C'est une dépendance du modèle, pas une cause |

## 6. Les choix à pouvoir justifier

| Choix | Raison |
|---|---|
| AP comme métrique principale | La classe à repérer est la minorité ; l'AP ignore les bus sains correctement ignorés, nombreux, et ne se laisse pas flatter comme l'accuracy ou le ROC-AUC |
| Médiane pour imputer, dans le `Pipeline` | Valeur typique peu sensible aux extrêmes ; calculée sur le train seulement, donc pas de fuite |
| Mêmes plis pour tous les modèles | Pour comparer à conditions égales |
| Seuil choisi sur les prédictions hors-pli du train | Le test ne sert jamais à choisir : c'est l'examen final |
| Seuil à 0.19 | Rater coûte 4 fois plus qu'inspecter : on inspecte dès que le risque dépasse environ 2 / (8 + 2) = 20 % |
| Valeurs impossibles mises à NaN | On ne devine pas la bonne valeur, on admet qu'elle manque |

## 7. Questions probables et réponses courtes

- **Pourquoi pas l'accuracy ?** Un modèle qui répond toujours « pas d'immobilisation » aurait environ 66 % de bonnes réponses sans jamais repérer une panne.
- **Pourquoi le rappel est-il élevé et la précision faible ?** Parce que le coût d'une panne ratée est 4 fois celui d'une alerte inutile : le modèle est réglé pour préférer la fausse alerte.
- **Pourquoi ne pas viser 100 % de rappel ?** Le tableau coût-seuil montre qu'à un seuil de 0.10 le coût monte (1200 contre 1100 sur le train) : les dernières pannes repérées coûtent plus en inspections que ce qu'elles font économiser.
- **Pourquoi la régression logistique plutôt que la forêt ?** Elle a le meilleur AP, elle est la plus régulière entre plis, et on peut l'expliquer.
- **Le test a un meilleur AP que la validation croisée, est-ce suspect ?** Non : avec 363 bus l'AP est connu à environ ±0.08, et la valeur de validation croisée est dans l'intervalle.
- **Peut-on dire que l'âge cause les pannes ?** Non, c'est une association prédictive dans des données synthétiques.
- **Avez-vous utilisé le test pour choisir quelque chose ?** Non, ni le modèle ni le seuil. Il n'est ouvert qu'une fois, pour mesurer.

## 8. Limites

Test de 363 bus (résultats approximatifs, sous-groupes trop petits), hyperparamètres non optimisés, séparation aléatoire plutôt que chronologique, coûts imposés par l'énoncé, données synthétiques.
