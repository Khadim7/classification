# Projet 07 : prédire un retard de paiement de facture énergétique

Guide de préparation à la présentation.

## 1. Le sujet en une minute

Une entreprise d'énergie (fictive) veut savoir, **au moment où elle émet une facture**, quels clients risquent de la payer avec plus de 30 jours de retard. Elle pourra alors leur envoyer un rappel préventif.

- C'est une **classification binaire supervisée** : on apprend sur des factures dont on connaît l'issue.
- La classe positive ($y = 1$, retard) ne représente qu'environ **10 %** des cas.
- Le modèle **priorise** des rappels. Il ne sanctionne personne.

**Conclusion à retenir :** un modèle simple (régression logistique) fait mieux que le hasard, mais son pouvoir prédictif reste **faible**. Il peut aider à cibler des rappels peu coûteux, pas davantage.

## 2. La démarche

| Étape | Ce qu'on fait | Résultat |
|---|---|---|
| Contrat | Définir cible, moment, variables, métrique | AP comme métrique principale |
| Audit | Chercher les anomalies | texte dans les nombres, valeurs impossibles, dates, doublons |
| Nettoyage | Appliquer des règles fixes et comptées | 1674 lignes, puis 1650 |
| Séparation | 60 / 20 / 20 stratifié | 990 / 330 / 330 |
| Comparaison | 4 modèles, validation croisée à 5 plis | régression logistique |
| Seuil | Minimiser le coût sur la validation | 0,104 |
| Test | Évaluer le modèle retenu | coût 0,442 contre 0,600 sans relance |
| Sous-groupes | Type de client et zone | effectifs trop petits pour conclure |

## 3. Les notions à maîtriser

### 3.1 Les trois jeux de données

| Jeu | Rôle | Analogie |
|---|---|---|
| Apprentissage (train) | ajuster les modèles et les comparer | les exercices |
| Validation | choisir le seuil de décision | l'examen blanc |
| Test | mesurer la performance finale | l'examen |

Une séparation **stratifiée** conserve la même proportion de retards dans chaque jeu.

### 3.2 La validation croisée

Le train est découpé en 5 blocs (les « plis »). Le modèle apprend sur 4 blocs et il est évalué sur le cinquième, cinq fois de suite. On obtient une moyenne et un écart-type. Tous les modèles utilisent les **mêmes plis**, ce qui rend la comparaison équitable.

### 3.3 La fuite de données

Il y a fuite lorsque le modèle utilise une information qu'il n'aurait pas au moment réel de la prédiction. Les scores paraissent alors bons, puis s'effondrent en production. Trois protections ici :

1. `rappel_envoye` est exclue ;
2. les doublons sont supprimés **avant** la séparation ;
3. la médiane, la moyenne et l'écart-type sont appris sur le train seul, grâce au `Pipeline`.

### 3.4 Le prétraitement

- **Imputation par la médiane** : remplace une valeur manquante. La médiane résiste aux valeurs extrêmes. Un indicateur signale en plus que la valeur manquait.
- **Standardisation** : met les variables sur la même échelle,
$$z = \frac{x - \mu}{\sigma}$$
- **Encodage one-hot** : transforme une variable catégorielle en colonnes 0/1 (une par modalité).

### 3.5 La régression logistique

Elle calcule une somme pondérée des variables, puis la transforme en probabilité avec la fonction sigmoïde :

$$\hat p = P(y = 1 \mid x) = \frac{1}{1 + e^{-(\beta_0 + \beta^\top x)}}$$

Les coefficients sont obtenus en minimisant la perte logistique avec une pénalité $L_2$ :

$$\min_{\beta_0,\,\beta} \; \frac{1}{2}\lVert \beta \rVert^2 + C \sum_{i=1}^{n} \Big[ -y_i \ln \hat p_i - (1 - y_i) \ln (1 - \hat p_i) \Big]$$

Plus $C$ est **petit**, plus la régularisation est **forte**. Ici $C = 0{,}01$ : les coefficients sont fortement réduits, ce qui limite le surapprentissage quand le signal est faible.

### 3.6 Les autres modèles

- **Dummy** : prédit pour tous la proportion de retards. C'est la référence à battre.
- **Arbre de décision** : une suite de questions de type « impayés > 1 ? ». Facile à lire, mais instable.
- **Forêt aléatoire** : la moyenne de nombreux arbres construits sur des échantillons différents. Elle est plus stable qu'un seul arbre.

### 3.7 La matrice de confusion (test, seuil 0,104)

| | Pas de relance | Relance |
|---|---|---|
| **Payé à temps** | VN = 211 | FP = 86 |
| **Retard** | FN = 10 | VP = 23 |

$$\text{Précision} = \frac{VP}{VP + FP} = \frac{23}{109} \approx 0{,}21
\qquad
\text{Rappel} = \frac{VP}{VP + FN} = \frac{23}{33} \approx 0{,}70$$

$$F_1 = \frac{2\,VP}{2\,VP + FP + FN} = \frac{46}{142} \approx 0{,}32$$

En mots : on détecte 7 retards sur 10, et environ 1 relance sur 5 vise un vrai retardataire.

### 3.8 Les métriques de classement et de probabilité

**Average Precision (AP).** Elle résume la courbe précision-rappel :

$$AP = \sum_{k} (R_k - R_{k-1}) \, P_k$$

où $P_k$ et $R_k$ sont la précision et le rappel au $k$-ième seuil. Un classement au hasard donne une AP proche de la proportion de retards, soit **0,10**.

**ROC-AUC.** Probabilité qu'un retardataire tiré au hasard reçoive un score plus élevé qu'un bon payeur. Le hasard donne 0,5.

**Score de Brier.** Erreur quadratique moyenne des probabilités, à minimiser :

$$\text{Brier} = \frac{1}{n} \sum_{i=1}^{n} (\hat p_i - y_i)^2$$

### 3.9 Le coût et le seuil

Manquer un retard coûte 6, une relance inutile coûte 1 :

$$\text{coût moyen} = \frac{6 \times FN + 1 \times FP}{n} = \frac{6 \times 10 + 86}{330} \approx 0{,}442$$

**D'où vient le seuil théorique ?** Pour un client de probabilité $p$, ne pas relancer coûte en moyenne $6p$, et relancer coûte $1 - p$. On relance si

$$6p > 1 - p \iff p > \frac{1}{7} \approx 0{,}143$$

Ce résultat suppose des probabilités bien calibrées. Le seuil trouvé sur la validation est 0,104.

### 3.10 Le bootstrap

On tire 2000 fois 330 factures **avec remise** dans le test, et on recalcule la métrique à chaque fois. L'intervalle qui contient 95 % des valeurs mesure l'incertitude : AP entre 0,19 et 0,49, coût entre 0,33 et 0,56.

## 4. Les résultats

Validation croisée sur le train :

| Modèle | AP | ROC-AUC | Brier |
|---|---|---|---|
| Dummy | 0,099 | 0,500 | 0,0892 |
| Régression logistique | **0,144** | 0,570 | 0,0891 |
| Arbre de décision | 0,108 | 0,512 | 0,0929 |
| Forêt aléatoire | 0,132 | 0,568 | 0,0890 |

Test : AP 0,325 ; ROC-AUC 0,737 ; Brier 0,0858.

## 5. Le déroulé des diapositives

### Notebook 1

| N° | Diapositive | Message à dire |
|---|---|---|
| 1 | Titre | On priorise des rappels, on ne sanctionne pas. |
| 2 | Contrat | La prédiction se fait à l'émission de la facture. |
| 3 | Pourquoi l'AP | La classe positive est rare. |
| 4 | Vue d'ensemble | Le fichier est sale : texte, manquants, doublons. |
| 5 | Plages de valeurs | 99999, -50, -5 et 400 sont impossibles. |
| 6 | La cible | 10 % de retards : problème déséquilibré. |
| 7 | Règles de nettoyage | Chaque correction est justifiée et comptée. |
| 8 | Bilan | 1650 factures, une par contrat. |
| 9 | Mode de paiement | 13 écritures ramenées à 4 modes et `inconnu`. |
| 10 | Exploration | Les écarts entre les deux classes sont modestes. |
| 11 | Séparation | Stratifiée, sans doublon entre les jeux. |

### Notebook 2

| N° | Diapositive | Message à dire |
|---|---|---|
| 1 | Titre | La question : à qui envoyer un rappel ? |
| 2 | Coût des erreurs | Rappel inutile : 1. Retard manqué : 6. |
| 3 | Comparaison | Mêmes épreuves pour les quatre méthodes. |
| 4 | Stabilité | Un peu mieux que le hasard, pas davantage. |
| 5 | Seuil | On rappelle au-delà de 10,4 % de risque. |
| 6 | Test | Les chiffres détaillés. |
| 7 | En clair sur 330 factures | 146 points avec le modèle, 198 sans rappel, 297 en rappelant tout le monde. |
| 8 | Rappel et sanction | 79 signalés sur 100 auraient payé à temps. |
| 9 | Diagnostics | Attraper plus de retards coûte plus de rappels inutiles. |
| 10 | Confiance | Le score du test est probablement optimiste. |
| 11 | Erreurs | Les retards manqués ressemblaient à de bons payeurs. |
| 12 | Type de client | Écarts à surveiller, non établis. |
| 13 | Zone | Aucun traitement différent selon la zone. |
| 14 | Variables influentes | Tendances observées, pas causes. |
| 15 | Contrôle du rappel | L'exclure ne coûte presque rien. |
| 16 | Limites | Aide à la décision ; vérifier que les rappels sont efficaces. |

## 6. Lire les graphiques

Pour chaque graphique : ce qu'on voit, comment le lire, et la phrase à retenir.

### Notebook 1

#### 6.1 Plages de valeurs (trois nuages de points)

- **Ce qu'on voit.** Une consommation, un retard moyen et un montant, pour chaque facture. Chaque point est une facture, l'axe horizontal est simplement son numéro de ligne.
- **Comment le lire.** Un nuage compact et continu représente les valeurs normales. Un point isolé, très loin des autres, est suspect. L'échelle de la consommation est logarithmique pour que les points à 99999 et à -50 tiennent sur le même graphique.
- **À retenir.** Les points isolés de la consommation (99999, -50) et du retard moyen (-5, 400) sont impossibles : on les traite. Les montants forment un nuage continu avec une longue queue : on les garde.

#### 6.2 Répartition de la cible (barres horizontales)

- **Ce qu'on voit.** Le nombre de factures payées à temps (1508) et en retard (166).
- **Comment le lire.** Plus la barre est longue, plus il y a de factures.
- **À retenir.** Les retards sont rares (environ 10 %). Un modèle qui répondrait toujours « pas de retard » aurait raison 9 fois sur 10 : l'exactitude est donc trompeuse, d'où le choix de l'AP.

#### 6.3 Exploration (trois graphiques côte à côte)

- **Impayés sur 12 mois.** Chaque barre est le pourcentage de retards parmi les clients ayant ce nombre d'impayés ; le `n` indique la taille du groupe. Le taux passe de 6 % (aucun impayé) à 14 % (deux impayés), puis redescend pour « 3 et plus », un groupe plus petit.
- **Type de client.** Mêmes barres, pour Commerce, Ménage et PME. Les taux sont proches (9 à 11 %).
- **Retard moyen sur 6 mois (boîtes à moustaches).** La boîte contient la moitié centrale des clients, le trait orange est la médiane, les moustaches montrent l'étendue. Les deux boîtes se recouvrent largement.
- **À retenir.** Il existe un lien entre l'historique et le retard, mais il est faible : on peut s'attendre à un modèle peu performant. Un lien n'est pas une cause.

### Notebook 2

#### 6.4 Stabilité des modèles (points et losanges)

- **Ce qu'on voit.** Une ligne par modèle. Chaque point est la note d'AP obtenue sur un des 5 plis, le losange rouge est la moyenne, la ligne pointillée verticale est le hasard (environ 0,10).
- **Comment le lire.** Plus un losange est à droite, meilleur est le modèle. Des points très étalés indiquent un résultat instable.
- **À retenir.** La régression logistique a la meilleure moyenne, mais l'écart avec les autres est petit devant l'étalement des points. L'un de ses plis (environ 0,27) tire la moyenne vers le haut : le gain est réel mais fragile.

#### 6.5 Courbe coût-seuil (validation)

- **Ce qu'on voit.** En abscisse, le seuil de risque à partir duquel on envoie un rappel. En ordonnée, le coût moyen par facture.
- **Comment le lire.**
  - À gauche (seuil très bas), on rappelle presque tout le monde : le coût est proche de 0,90.
  - À droite (seuil élevé), on ne rappelle personne : le coût se stabilise à 0,60, soit 6 fois la proportion de retards.
  - Entre les deux, la courbe passe par un minimum : c'est le **seuil retenu** (ligne rouge, 0,104).
  - La ligne grise pointillée est le seuil théorique $1/7 \approx 0{,}143$. La ligne noire en pointillés courts est le seuil habituel 0,5, qui ne déclenche aucun rappel.
- **À retenir.** Le bon seuil n'est pas 0,5 : comme manquer un retard coûte 6 fois plus qu'un rappel inutile, on accepte de rappeler dès que le risque dépasse environ 10 %. La courbe est irrégulière car elle repose sur seulement 33 retards.

#### 6.6 Coût total sur 330 factures (barres horizontales)

- **Ce qu'on voit.** Le coût total, en points, de trois politiques : ne rappeler personne (198), suivre le modèle (146), rappeler tout le monde (297).
- **Comment le lire.** La barre la plus courte est la meilleure politique.
- **À retenir.** Suivre le modèle coûte le moins. Rappeler tout le monde est le pire choix, car 9 clients sur 10 paient à temps.

#### 6.7 Diagnostics sur le test (trois graphiques)

**Matrice de confusion (à gauche)**

- **Ce qu'on voit.** Quatre cases : 211 clients à temps sans rappel, 86 clients à temps rappelés pour rien, 10 retards manqués, 23 retards détectés. Plus la case est foncée, plus elle contient de factures.
- **Comment le lire.** Les lignes sont la réalité, les colonnes sont la décision. La diagonale (211 et 23) regroupe les bonnes décisions.
- **À retenir.** Sur 33 retards, 23 sont détectés, au prix de 86 rappels inutiles.

**Courbe précision-rappel (au centre)**

- **Ce qu'on voit.** En abscisse, la part des retards détectés (rappel). En ordonnée, la part des rappels réellement utiles (précision). La ligne pointillée horizontale est la précision du hasard (environ 0,10).
- **Comment le lire.** On part des clients les plus risqués (à gauche) et on en ajoute progressivement. En détectant plus de retards, on envoie plus de rappels inutiles, donc la courbe descend. Une courbe au-dessus des pointillés est meilleure que le hasard. L'aire sous la courbe est l'AP.
- **À retenir.** Le début de la courbe est le meilleur : les clients du haut de la liste sont ceux qu'il faut rappeler en premier.

**Courbe ROC (à droite)**

- **Ce qu'on voit.** En abscisse, la part des bons payeurs rappelés à tort. En ordonnée, la part des retards détectés. La diagonale pointillée est le tirage au sort.
- **Comment le lire.** Plus la courbe s'éloigne de la diagonale vers le coin supérieur gauche, mieux c'est. Notre décision correspond à un point de la courbe : environ 29 % des bons payeurs rappelés (86 sur 297) pour 70 % des retards détectés (23 sur 33).
- **À retenir.** Le modèle fait mieux que le hasard, sans être très tranchant.

#### 6.8 Sous-groupes : type de client et zone (deux graphiques en barres chacun)

- **Ce qu'on voit.** Pour chaque groupe, deux barres : à gauche le rappel (part des retards détectés), à droite le coût moyen par facture.
- **Comment le lire.** On compare les barres d'un groupe à l'autre. Un groupe nettement plus bas en rappel ou plus haut en coût serait moins bien servi par le modèle. Le nombre de retards de chaque groupe figure dans le tableau juste au-dessus.
- **À retenir.** Les écarts existent (par exemple un rappel de 0,57 pour les Ménages contre 0,78 pour les PME, ou un coût de 0,28 en Banlieue contre 0,61 à Kaolack). Mais chaque groupe contient très peu de retards, et un seul client suffit à déplacer une barre. Il ne faut donc rien conclure.

#### 6.9 Variables influentes (barres horizontales)

- **Ce qu'on voit.** Les 10 variables qui pèsent le plus dans le score de risque de la régression logistique.
- **Comment le lire.** Une barre rouge (vers la droite) augmente le risque estimé, une barre bleue (vers la gauche) le diminue. Plus la barre est longue, plus le poids est fort. Les variables numériques sont standardisées, leurs poids sont donc comparables entre eux.
- **À retenir.** Les impayés passés, le retard moyen passé et le montant impayé augmentent le risque, un contrat ancien le diminue. Ce sont des associations, pas des causes.

## 7. Les questions probables

### Sur le contrat et les données

**Pourquoi ne pas utiliser l'exactitude (accuracy) ?**
Répondre « jamais de retard » donne environ 90 % d'exactitude et ne détecte aucun retard.

**Pourquoi avoir exclu `rappel_envoye`, alors que l'énoncé la liste dans $X$ ?**
La prédiction sert à décider qui relancer. À ce moment, on ne sait pas encore si un rappel sera envoyé. J'ai vérifié son effet en validation croisée : AP de 0,146 avec, 0,144 sans.

**Pourquoi exclure `contrat_id` et `mois_facture` ?**
L'identifiant n'a aucun sens prédictif et pousserait à mémoriser. Le mois est prévu pour l'audit dans le dictionnaire de données.

**`montant_impaye_fcfa` ne provoque-t-elle pas une fuite ?**
C'est une hypothèse du travail : il s'agit de l'impayé des factures **précédentes**, connu à l'émission. S'il incluait la facture courante, il faudrait l'exclure.

**Pourquoi 10 000 kWh et 183 jours comme limites ?**
183 jours est la durée maximale d'une fenêtre de 6 mois. La borne de 10 000 kWh est un choix large : elle n'écarte que les 99999, en plus des valeurs négatives.

**Pourquoi garder les montants très élevés ?**
Ils forment une queue continue et sont plausibles. Une valeur rare n'est pas forcément une erreur.

**Comment savez-vous que des dates sont inversées ?**
Toutes les autres dates sont au 1er du mois. C'est une déduction, et elle n'a aucun effet sur le modèle puisque le mois n'est pas utilisé.

**Nettoyer avant de séparer, n'est-ce pas une fuite ?**
Non pour des règles fixes, qui ne dépendent pas des autres lignes. Les valeurs calculées à partir des données (médiane, moyenne, écart-type) sont, elles, apprises sur le train.

### Sur la modélisation

**Pourquoi la régression logistique plutôt que la forêt ?**
Elle a la meilleure AP moyenne et elle s'explique facilement. L'écart avec la forêt (0,144 contre 0,132) est petit devant la variabilité entre plis : je ne prétends pas qu'elle soit nettement supérieure.

**Pourquoi les modèles complexes ne font-ils pas mieux ?**
Il y a peu de retards (98 dans le train) et peu de signal. La flexibilité supplémentaire sert surtout à apprendre du bruit.

**Pourquoi ne pas avoir utilisé SMOTE ou `class_weight="balanced"` ?**
Ces techniques modifient les probabilités apprises. Le déséquilibre et les coûts sont traités au niveau du seuil.

**Avez-vous calibré le modèle ?**
Non. J'ai mesuré le Brier, qui est presque au niveau de la baseline. L'écart entre le seuil théorique (0,143) et le seuil trouvé (0,104) peut venir d'un défaut de calibration ou du petit échantillon. Un diagramme de fiabilité serait l'étape suivante.

### Sur le seuil et l'évaluation

**Pourquoi le seuil 0,5 ne relance-t-il personne ?**
Les retards sont rares, et aucune probabilité prédite n'atteint 0,5 sur le test.

**Pourquoi choisir le seuil sur la validation et pas sur le test ?**
Choisir sur le test reviendrait à adapter la décision à l'examen. Le score obtenu serait trop optimiste.

**Pourquoi ne pas réentraîner sur train et validation avant le test ?**
Le seuil a été réglé pour le modèle appris sur le train. Le réentraîner changerait ses probabilités.

**Pourquoi le test (AP 0,325) est-il bien meilleur que la validation croisée (0,144) ?**
Le test ne contient que 33 retards. Un découpage favorable suffit à produire un tel écart. L'intervalle bootstrap (0,19 à 0,49) est très large, et il ne couvre d'ailleurs pas l'incertitude liée au choix du découpage. Je retiens une performance faible à modérée.

**Une précision de 21 %, n'est-ce pas mauvais ?**
C'est le double du hasard (10 %). Un rappel coûte peu : la règle de coût accepte jusqu'à 6 relances inutiles pour un retard évité.

**Le modèle est-il utile ?**
Sur le test, le coût passe de 0,600 à 0,442, soit environ 26 % de moins. Sur la validation, le gain est plus modeste (0,524 contre 0,600), et il est optimiste puisque le seuil y a été choisi.

**Impayés élevés : est-ce la cause des retards ?**
Non. Le modèle repère des associations. Prouver une cause demanderait une expérience ou une méthode d'inférence causale.

**Pourquoi ne pas sanctionner les clients signalés ?**
Environ 79 sur 100 auraient payé à temps. Un rappel envoyé à tort est sans gravité, une pénalité ou une coupure ne l'est pas.

**Les rappels réduisent-ils vraiment les retards ?**
Nos données ne le montrent pas, et le calcul de coût le suppose. Il faudrait comparer des clients rappelés et non rappelés, tirés au sort.

**Comment l'améliorer ?**
Plus d'historique par client, des variables de comportement de paiement, et une validation sur des mois postérieurs à l'apprentissage.

## 8. Lancer la présentation

Depuis le dossier du projet :

```bash
uvx marimo run --sandbox 01_contrat_audit_nettoyage.py
uvx marimo run --sandbox 02_modeles_seuil_evaluation.py
```

- Le dossier `layouts/` doit rester à côté des notebooks.
- Les flèches du clavier changent de diapositive.
- Fais un essai complet avant le jour J, sur la machine utilisée pour présenter : `uvx` télécharge les dépendances au premier lancement.
