# Projet 09 — Prédire l’immobilisation d’un bus sous 14 jours

    ## 1. Positionnement pédagogique
    Ce projet est un exercice **entièrement synthétique** conçu pour appliquer le chapitre sur la classification supervisée. Il ne décrit aucune entreprise, personne ou organisation réelle.

    **Formulation :** classification binaire  
    **Cible :** `immobilisation_14j` ∈ {0,1}

    L'objectif n'est pas seulement d'obtenir un score. L'étudiant doit être capable d'expliquer le contrat de prédiction, la qualité des données, le rôle de chaque jeu (apprentissage/validation/test), le prétraitement, le modèle, les probabilités ou scores, la règle de décision et les erreurs finales.

    ## 2. Contexte
    Une flotte fictive souhaite organiser la maintenance préventive.

    ## 3. Travail attendu avant tout modèle
    Avant d'écrire un `fit`, rédiger en 10 à 15 lignes :
    - l'unité d'observation ;
    - la cible et la classe positive (ou les classes possibles) ;
    - le moment exact de la prédiction ;
    - les variables autorisées dans `X` ;
    - les colonnes à exclure et pourquoi ;
    - le risque principal de fuite de données ;
    - la métrique principale retenue et sa justification.

    ## 4. Dictionnaire de données
    | Colonne | Rôle attendu | Interprétation |
    |---|---|---|
    | `bus_id` | id | bus |
| `date_controle` | audit | contrôle |
| `depot` | X cat | dépôt |
| `type_bus` | X cat | type |
| `age_annees` | X num | âge |
| `kilometrage_total` | X num | km total |
| `km_depuis_maintenance` | X num | km depuis maintenance |
| `conso_l_100km` | X num | consommation |
| `temperature_moteur_c` | X num | température |
| `pression_huile_bar` | X num | pression huile |
| `vibrations_mm_s` | X num | vibration |
| `alertes_tableau_7j` | X num | alertes |
| `incidents_30j` | X num | incidents |
| `immobilisation_14j` | y | immobilisation sous 14 jours |

    ## 5. Le fichier est volontairement « sale »
    Le nettoyage fait partie du projet. Le fichier contient notamment :
    - kilométrage en texte
- unités bar/km
- valeurs techniques impossibles
- types bus incohérents
- dates/manquants/doublons

    **Consigne importante :** ne corriger aucune valeur automatiquement sans justifier la règle. Toute suppression doit être comptée et expliquée. Toute imputation statistique doit être apprise sur le train, idéalement dans un `Pipeline`.

    ## 6. Démarche obligatoire
    1. **Contrat** — prédire immobilisation sous 14 jours.
2. **Audit** — cohérence technique.
3. **Nettoyage** — unités/valeurs.
4. **Comparer** — baseline + 4 modèles.
5. **Validation** — AP principale.
6. **Seuil** — coût FN=8, FP=2.
7. **Test** — métriques.
8. **Erreurs** — dépôt/type bus.

    ## 7. Modèles à comparer
    DummyClassifier, LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier.

    Les modèles doivent être comparés avec les **mêmes plis** de validation croisée et une métrique principale cohérente avec la formulation du problème.

    ## 8. Métriques et diagnostics demandés
    AP, ROC-AUC, précision, rappel, F1, matrice, coût.

    ## 10. Livrables
    - notebook
- CSV nettoyé
- rapport
- tableau coût-seuil

    ## 11. Structure recommandée du rapport
    1. Contrat de prédiction et justification de la cible.  
    2. Audit de qualité des données.  
    3. Nettoyage et règles de cohérence.  
    4. Séparation des jeux et prévention des fuites.  
    5. Prétraitement et Pipeline.  
    6. Comparaison des modèles.  
    7. Choix final et, si applicable, seuil/calibration.  
    8. Évaluation finale sur le test.  
    9. Analyse des erreurs et des sous-groupes.  
    10. Limites et recommandations.


    ## 12. Erreurs majeures pénalisées
    - utiliser le test pour choisir le modèle ou le seuil ;
    - imputer/standardiser avant le partage des données ;
    - introduire une colonne postérieure à la date de prédiction ;
    - ignorer les effectifs et ne rapporter que des pourcentages ;
    - choisir une métrique sans expliquer son dénominateur ;
    - masquer les lignes supprimées ou les anomalies corrigées ;
    - conclure à une causalité à partir d'une simple association prédictive.
