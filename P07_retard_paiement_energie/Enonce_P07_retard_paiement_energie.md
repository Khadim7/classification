# Projet 07 — Prédire un retard de paiement de facture énergétique

    ## 1. Positionnement pédagogique
    Ce projet est un exercice **entièrement synthétique** conçu pour appliquer le chapitre sur la classification supervisée. Il ne décrit aucune entreprise, personne ou organisation réelle.

    **Formulation :** classification binaire  
    **Cible :** `retard_paiement_30j` ∈ {0,1}

    L'objectif n'est pas seulement d'obtenir un score. L'étudiant doit être capable d'expliquer le contrat de prédiction, la qualité des données, le rôle de chaque jeu (apprentissage/validation/test), le prétraitement, le modèle, les probabilités ou scores, la règle de décision et les erreurs finales.

    ## 2. Contexte
    Une entreprise fictive souhaite prioriser les relances préventives sans automatiser une sanction.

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
    | `contrat_id` | id | contrat |
| `mois_facture` | audit | mois |
| `zone` | X cat | zone |
| `type_client` | X cat | type |
| `montant_facture_fcfa` | X num | facture |
| `conso_kwh` | X num | consommation |
| `impayes_12m` | X num | impayés |
| `jours_retard_moy_6m` | X num | retard historique |
| `montant_impaye_fcfa` | X num | impayé |
| `mode_paiement` | X cat | mode |
| `anciennete_contrat_mois` | X num | ancienneté |
| `rappel_envoye` | X cat | rappel avant échéance |
| `retard_paiement_30j` | y | retard >30 jours |

    ## 5. Le fichier est volontairement « sale »
    Le nettoyage fait partie du projet. Le fichier contient notamment :
    - FCFA/kWh intégrés au texte
- valeurs négatives/extrêmes
- dates mois variées
- modes de paiement incohérents
- manquants
- doublons

    **Consigne importante :** ne corriger aucune valeur automatiquement sans justifier la règle. Toute suppression doit être comptée et expliquée. Toute imputation statistique doit être apprise sur le train, idéalement dans un `Pipeline`.

    ## 6. Démarche obligatoire
    1. **Contrat** — prédire un retard >30 jours.
2. **Audit** — contrôler plages et cible.
3. **Nettoyage** — convertir montants/conso.
4. **Split** — train/validation/test.
5. **Comparer** — baseline/logistique/arbre/forêt.
6. **Seuil** — coût FN=6, FP=1.
7. **Test** — métriques décision + classement.
8. **Sous-groupes** — type client/zone.

    ## 7. Modèles à comparer
    DummyClassifier, LogisticRegression, DecisionTreeClassifier, RandomForestClassifier.

    Les modèles doivent être comparés avec les **mêmes plis** de validation croisée et une métrique principale cohérente avec la formulation du problème.

    ## 8. Métriques et diagnostics demandés
    AP, ROC-AUC, précision, rappel, F1, Brier, coût moyen.

    ## 10. Livrables
    - notebook
- CSV nettoyé
- rapport
- courbe coût-seuil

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
