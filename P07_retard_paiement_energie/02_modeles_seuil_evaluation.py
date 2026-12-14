# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "polars", "numpy", "matplotlib", "scikit-learn"]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    layout_file="layouts/02_modeles_seuil_evaluation.slides.json",
)


@app.cell(hide_code=True)
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    DOSSIER = mo.notebook_dir() or Path()
    C_FN, C_FP = 6, 1
    NUM = ["montant_facture_fcfa", "conso_kwh", "impayes_12m", "jours_retard_moy_6m",
           "montant_impaye_fcfa", "anciennete_contrat_mois"]
    CAT = ["zone", "type_client", "mode_paiement"]
    CIBLE = "retard_paiement_30j"

    def table(df):
        entete = "| " + " | ".join(df.columns) + " |"
        ligne = "|" + ":---|" * df.width
        corps = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
        return mo.md("\n".join([entete, ligne, *corps]))

    def cout_moyen(y, alerte):
        return (C_FN * np.sum((y == 1) & ~alerte) + C_FP * np.sum((y == 0) & alerte)) / len(y)

    def pipeline(modele, cat=CAT):
        num = Pipeline([("imputation", SimpleImputer(strategy="median", add_indicator=True)),
                        ("echelle", StandardScaler())])
        pre = ColumnTransformer([("num", num, NUM), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
        return Pipeline([("pre", pre), ("modele", modele)])

    return (
        CAT,
        CIBLE,
        C_FN,
        C_FP,
        DOSSIER,
        DecisionTreeClassifier,
        DummyClassifier,
        GridSearchCV,
        LogisticRegression,
        NUM,
        RandomForestClassifier,
        StratifiedKFold,
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        cout_moyen,
        f1_score,
        mo,
        np,
        pipeline,
        pl,
        plt,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
        table,
    )


@app.cell(hide_code=True)
def _(CAT, CIBLE, DOSSIER, NUM, mo, pl):
    _fichier = DOSSIER / "P07_retard_paiement_propre.csv"
    mo.stop(not _fichier.exists(), mo.md("**Exécuter d'abord le notebook 1**, qui crée le fichier nettoyé."))
    _df = pl.read_csv(_fichier)
    jeux = {j: _df.filter(pl.col("jeu") == j) for j in ["train", "validation", "test"]}
    X = {j: d.select(NUM + CAT) for j, d in jeux.items()}
    y = {j: d[CIBLE].to_numpy() for j, d in jeux.items()}
    return X, jeux, y


@app.cell(hide_code=True)
def _(mo, y):
    mo.md(f"""
    # Prédire un retard de paiement de facture énergétique
    ## Partie 2 : modèles, seuil de décision et évaluation finale

    | Jeu | Factures | Retards |
    |:---|:---|:---|
    | train | {len(y["train"])} | {y["train"].sum()} |
    | validation | {len(y["validation"])} | {y["validation"].sum()} |
    | test | {len(y["test"])} | {y["test"].sum()} |

    **Prétraitement, dans un `Pipeline` appris sur le train uniquement** : imputation par la médiane avec indicateur
    de valeur manquante, standardisation des variables numériques, encodage *one-hot* des variables catégorielles.
    """)
    return


@app.cell(hide_code=True)
def _(
    DecisionTreeClassifier,
    DummyClassifier,
    GridSearchCV,
    LogisticRegression,
    RandomForestClassifier,
    StratifiedKFold,
    X,
    pipeline,
    pl,
    y,
):
    _plis = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    _candidats = {
        "Baseline (Dummy)": (DummyClassifier(strategy="prior"), {}),
        "Régression logistique": (LogisticRegression(max_iter=2000), {"modele__C": [0.01, 0.1, 1]}),
        "Arbre de décision": (DecisionTreeClassifier(min_samples_leaf=30, random_state=42),
                              {"modele__max_depth": [2, 3, 5]}),
        "Forêt aléatoire": (RandomForestClassifier(n_estimators=300, random_state=42),
                            {"modele__min_samples_leaf": [5, 15, 40]}),
    }
    modeles, _lignes, plis_ap = {}, [], {}
    for _nom, (_m, _grille) in _candidats.items():
        _g = GridSearchCV(pipeline(_m), _grille, cv=_plis, refit="average_precision",
                          scoring=["average_precision", "roc_auc", "neg_brier_score"]).fit(X["train"], y["train"])
        _i, _r = _g.best_index_, _g.cv_results_
        modeles[_nom] = _g.best_estimator_
        plis_ap[_nom] = [_r[f"split{k}_test_average_precision"][_i] for k in range(5)]
        _lignes.append({
            "modèle": _nom,
            "AP": round(float(_r["mean_test_average_precision"][_i]), 3),
            "écart-type AP": round(float(_r["std_test_average_precision"][_i]), 3),
            "ROC-AUC": round(float(_r["mean_test_roc_auc"][_i]), 3),
            "Brier": round(float(-_r["mean_test_neg_brier_score"][_i]), 4),
            "réglage retenu": ", ".join(f"{k.split('__')[1]} = {v}" for k, v in _g.best_params_.items()) or "-",
        })
    comparaison = pl.DataFrame(_lignes)
    meilleur = max((n for n in modeles if not n.startswith("Baseline")),
                   key=lambda n: sum(plis_ap[n]))
    return comparaison, meilleur, modeles, plis_ap


@app.cell(hide_code=True)
def _(comparaison, mo, table):
    mo.vstack([
        mo.md("## 5. Comparaison des modèles (validation croisée à 5 plis, mêmes plis, sur le train)"),
        table(comparaison),
        mo.md(r"""
    - **AP** : précision moyenne sur tous les niveaux de rappel. La référence d'un classement au hasard est la proportion de retards.
    - **ROC-AUC** : probabilité qu'un retard reçoive un score plus élevé qu'un non-retard (0,5 = hasard).
    - **Brier** : $\frac{1}{n}\sum_{i=1}^{n}(\hat p_i - y_i)^2$, plus il est faible, meilleures sont les probabilités.

    Les réglages sont choisis sur une petite grille, avec l'AP comme critère.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(comparaison, meilleur, mo, plis_ap, plt, y):
    _fig, _ax = plt.subplots(figsize=(9, 2.5), layout="constrained")
    for _i, (_nom, _v) in enumerate(plis_ap.items()):
        _ax.scatter(_v, [_i] * 5, alpha=0.4, color="#4a6fa5")
        _ax.scatter(sum(_v) / 5, _i, marker="D", color="#c0392b", zorder=3)
    _ax.set_yticks(range(len(plis_ap)), list(plis_ap))
    _ax.invert_yaxis()
    _ax.axvline(y["train"].mean(), ls="--", color="grey", lw=1)
    _ax.set_xlabel("AP par pli (points) et moyenne (losange) ; pointillés : hasard")
    _ap = dict(zip(comparaison["modèle"], comparaison["AP"]))
    mo.vstack([
        mo.md("## 5. Stabilité et choix du modèle"),
        _fig,
        mo.md(f"""
    **Modèle retenu : {meilleur}** (AP moyenne {_ap[meilleur]:.3f} contre {_ap["Baseline (Dummy)"]:.3f} pour la baseline).

    - Gain sur le hasard réel mais **faible**, très variable d'un pli à l'autre (environ 20 retards par pli).
    - Arbre et forêt ne font pas mieux ; la logistique est en plus simple à expliquer.
    - Brier proche de la baseline : l'intérêt du modèle est le **classement**, pas la probabilité.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(X, cout_moyen, meilleur, modeles, np, y):
    final = modeles[meilleur]
    p_val = final.predict_proba(X["validation"])[:, 1]
    seuils = np.linspace(0.01, 0.5, 491)
    couts = np.array([cout_moyen(y["validation"], p_val >= s) for s in seuils])
    seuil = float(seuils[couts.argmin()])
    return couts, final, p_val, seuil, seuils


@app.cell(hide_code=True)
def _(
    C_FN,
    C_FP,
    DOSSIER,
    cout_moyen,
    couts,
    mo,
    p_val,
    plt,
    seuil,
    seuils,
    y,
):
    _theorique = C_FP / (C_FP + C_FN)
    _fig, _ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    _ax.plot(seuils, couts, color="#1f3b5c")
    _ax.axvline(seuil, color="#c0392b", label=f"seuil retenu : {seuil:.3f}")
    _ax.axvline(_theorique, color="grey", ls="--", label=f"seuil théorique : {_theorique:.3f}")
    _ax.axvline(0.5, color="black", ls=":", label="seuil par défaut : 0,5")
    _ax.set_xlabel("seuil de probabilité")
    _ax.set_ylabel("coût moyen par facture")
    _ax.legend(frameon=False)
    _fig.savefig(DOSSIER / "courbe_cout_seuil.png", dpi=160)
    mo.vstack([
        mo.md(r"""
    ## 6. Choix du seuil sur la validation
    $$\text{coût moyen}(s) = \frac{6 \times FN(s) + 1 \times FP(s)}{n}$$
    """),
        _fig,
        mo.md(f"""
    Au seuil **{seuil:.3f}**, le coût est de **{couts.min():.3f}**, contre {cout_moyen(y["validation"], p_val >= 0.5):.3f}
    au seuil 0,5 (aucune relance). Avec des probabilités parfaitement calibrées, l'optimum serait
    $1/(1+6) \\approx 0{{,}}143$. La courbe repose sur {y["validation"].sum()} retards seulement : la position exacte du minimum est incertaine.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(
    X,
    average_precision_score,
    brier_score_loss,
    cout_moyen,
    f1_score,
    final,
    mo,
    np,
    pl,
    precision_score,
    recall_score,
    roc_auc_score,
    seuil,
    table,
    y,
):
    p_test = final.predict_proba(X["test"])[:, 1]
    alerte = p_test >= seuil
    _y = y["test"]
    _classement = pl.DataFrame({
        "AP": [round(float(average_precision_score(_y, p_test)), 3)],
        "ROC-AUC": [round(float(roc_auc_score(_y, p_test)), 3)],
        "Brier": [round(float(brier_score_loss(_y, p_test)), 4)],
    })
    _decision = pl.DataFrame([
        {"politique": nom, "relances": int(a.sum()),
         "précision": round(float(precision_score(_y, a, zero_division=0)), 3),
         "rappel": round(float(recall_score(_y, a)), 3),
         "F1": round(float(f1_score(_y, a)), 3),
         "coût moyen": round(float(cout_moyen(_y, a)), 3)}
        for nom, a in [("Modèle au seuil retenu", alerte), ("Modèle au seuil 0,5", p_test >= 0.5),
                       ("Ne relancer personne", np.zeros(len(_y), bool)),
                       ("Relancer tout le monde", np.ones(len(_y), bool))]
    ])
    mo.vstack([
        mo.md(f"## 7. Évaluation finale sur le test ({len(_y)} factures, {_y.sum()} retards)"),
        mo.md("**Qualité du classement et des probabilités**"),
        table(_classement),
        mo.md("**Qualité de la décision**"),
        table(_decision),
        mo.md(f"""
    Le modèle au seuil retenu détecte **{(alerte & (_y == 1)).sum()} retards sur {_y.sum()}**, au prix de
    {(alerte & (_y == 0)).sum()} relances inutiles. La précision est faible (relances utiles / relances envoyées),
    ce qui reste acceptable pour un simple rappel préventif, peu coûteux.
    """),
    ])
    return alerte, p_test


@app.cell(hide_code=True)
def _(
    alerte,
    average_precision_score,
    confusion_matrix,
    mo,
    np,
    p_test,
    plt,
    precision_recall_curve,
    roc_curve,
    y,
):
    _y = y["test"]
    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    _m = confusion_matrix(_y, alerte)
    _axes[0].imshow(_m, cmap="Blues")
    for (_i, _j), _v in np.ndenumerate(_m):
        _axes[0].text(_j, _i, str(_v), ha="center", va="center", fontsize=13,
                      color="white" if _v > _m.max() / 2 else "black")
    _axes[0].set_xticks([0, 1], ["pas de relance", "relance"])
    _axes[0].set_yticks([0, 1], ["à temps", "retard"])
    _axes[0].set_title("Matrice de confusion")
    _prec, _rap, _ = precision_recall_curve(_y, p_test)
    _axes[1].step(_rap, _prec, where="post")
    _axes[1].axhline(_y.mean(), ls="--", color="grey")
    _axes[1].set(title=f"Précision-rappel (AP = {average_precision_score(_y, p_test):.2f})",
                 xlabel="rappel", ylabel="précision")
    _fpr, _tpr, _ = roc_curve(_y, p_test)
    _axes[2].plot(_fpr, _tpr)
    _axes[2].plot([0, 1], [0, 1], ls="--", color="grey")
    _axes[2].set(title="Courbe ROC", xlabel="taux de faux positifs", ylabel="rappel")
    mo.vstack([
        mo.md("## 7. Évaluation finale : diagnostics"),
        _fig,
        mo.md("""
    Les courbes sont au-dessus des références aléatoires (pointillés), surtout pour les scores les plus élevés.
    Le haut du classement est la partie la plus utile si le nombre de relances est limité.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(
    alerte,
    average_precision_score,
    comparaison,
    cout_moyen,
    meilleur,
    mo,
    np,
    p_test,
    p_val,
    y,
):
    _rng = np.random.default_rng(42)
    _y = y["test"]
    _ap, _cout = [], []
    for _ in range(2000):
        _i = _rng.integers(0, len(_y), len(_y))
        _ap.append(average_precision_score(_y[_i], p_test[_i]))
        _cout.append(cout_moyen(_y[_i], alerte[_i]))
    ic_ap = np.percentile(_ap, [2.5, 97.5])
    ic_cout = np.percentile(_cout, [2.5, 97.5])
    _cv = dict(zip(comparaison["modèle"], comparaison["AP"]))[meilleur]
    mo.md(f"""
    ## 7. Quelle confiance accorder à ces chiffres ?

    | Source | AP |
    |:---|:---|
    | Validation croisée (train) | {_cv:.3f} |
    | Validation | {average_precision_score(y["validation"], p_val):.3f} |
    | Test | {average_precision_score(_y, p_test):.3f} |

    Intervalles à 95 % par *bootstrap* sur le test (2000 rééchantillonnages) :

    - AP : **[{ic_ap[0]:.2f} ; {ic_ap[1]:.2f}]**
    - coût moyen : **[{ic_cout[0]:.2f} ; {ic_cout[1]:.2f}]**

    Le score du test est **nettement meilleur** que ceux de la validation croisée et de la validation.
    Il ne faut pas le présenter comme la performance attendue : avec {_y.sum()} retards, le hasard du découpage pèse lourd.
    Une estimation prudente du pouvoir de classement est **faible à modéré**.
    Sans aucune relance, le coût est de {cout_moyen(_y, np.zeros(len(_y), bool)):.2f} : à comparer à l'intervalle ci-dessus.
    """)
    return


@app.cell(hide_code=True)
def _(NUM, alerte, jeux, mo, pl, table, y):
    _t = jeux["test"].with_columns(pl.Series("alerte", alerte)).filter(pl.col("retard_paiement_30j") == 1)
    _g = _t.group_by("alerte").agg([pl.len().alias("n")] + [pl.col(c).median().round(1) for c in NUM]).sort("alerte")
    _g = _g.with_columns(pl.when(pl.col("alerte")).then(pl.lit("retard détecté"))
                         .otherwise(pl.lit("retard manqué")).alias("alerte")).rename({"alerte": "cas"})
    _lignes = _g.transpose(include_header=True, header_name="médiane", column_names="cas")
    mo.vstack([
        mo.md(f"## 9. Analyse des erreurs : les {y['test'].sum()} retards du test"),
        table(_lignes),
        mo.md("""
    Les retards manqués sont surtout des contrats dont l'historique paraît **sain** : peu ou pas d'impayés et
    un retard moyen court. Aucune variable disponible ne les distingue des bons payeurs.
    Pour les détecter, il faudrait d'autres informations (historique plus long, échéanciers, incidents de paiement).
    """),
    ])
    return


@app.cell(hide_code=True)
def _(alerte, cout_moyen, jeux, mo, pl, plt, table, y):
    _t = jeux["test"]
    _y = y["test"]

    def _sous_groupes(col):
        lignes = []
        for g in sorted(_t[col].unique()):
            m = (_t[col] == g).to_numpy()
            pos, vp = int(_y[m].sum()), int((_y[m] & alerte[m]).sum())
            lignes.append({col: g, "n": int(m.sum()), "retards": pos, "détectés": vp,
                           "relances": int(alerte[m].sum()), "rappel": round(vp / max(pos, 1), 2),
                           "précision": round(vp / max(int(alerte[m].sum()), 1), 2),
                           "coût moyen": round(float(cout_moyen(_y[m], alerte[m])), 2)})
        return pl.DataFrame(lignes)

    def _diapo(col, titre):
        d = _sous_groupes(col)
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.3), layout="constrained")
        for ax, c in zip(axes, ["rappel", "coût moyen"]):
            b = ax.bar(d[col].to_list(), d[c].to_list(), color="#4a6fa5")
            ax.bar_label(b, fmt="%.2f", padding=2)
            ax.set_title(c.capitalize())
            ax.margins(y=0.18)
        return [mo.md(f"## 8. Sous-groupes : {titre}"),
                table(d), fig]

    diapo = _diapo
    return (diapo,)


@app.cell(hide_code=True)
def _(diapo, mo):
    mo.vstack(diapo("type_client", "type de client") + [mo.md("""
    Les écarts de rappel et de coût entre types de client reposent sur une dizaine de retards par groupe :
    **un seul cas** fait varier le rappel d'environ 10 points. Ils sont à surveiller, pas à interpréter comme établis.
    """)])
    return


@app.cell(hide_code=True)
def _(diapo, mo):
    mo.vstack(diapo("zone", "zone") + [mo.md("""
    Avec quelques retards seulement par zone, ces différences ne permettent **aucune conclusion**.
    En production, il faudrait suivre ces indicateurs sur un volume bien plus grand avant d'agir sur une zone.
    """)])
    return


@app.cell(hide_code=True)
def _(final, mo, np, plt):
    _noms = [n.split("__")[1].replace("missingindicator_", "manquant : ")
             for n in final["pre"].get_feature_names_out()]
    _modele = final["modele"]
    _lineaire = hasattr(_modele, "coef_")
    _v = _modele.coef_[0] if _lineaire else _modele.feature_importances_
    _ordre = np.argsort(np.abs(_v))[-10:]
    _fig, _ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    _ax.barh([_noms[i] for i in _ordre], _v[_ordre], color=["#c0392b" if x > 0 else "#4a6fa5" for x in _v[_ordre]])
    _ax.axvline(0, color="black", lw=0.8)
    _ax.set_xlabel("coefficient (variables numériques standardisées)" if _lineaire else "importance")
    mo.vstack([
        mo.md("## Ce que le modèle utilise (10 variables les plus influentes)"),
        _fig,
        mo.md("""
    En rouge, les variables associées à un risque prédit plus élevé ; en bleu, à un risque plus faible.
    Ces coefficients décrivent des **associations apprises**, pas des causes : changer le mode de paiement
    d'un client ne garantit pas qu'il paiera à temps.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(
    CAT,
    GridSearchCV,
    LogisticRegression,
    NUM,
    StratifiedKFold,
    jeux,
    mo,
    pipeline,
    y,
):
    _X = jeux["train"].select(NUM + CAT + ["rappel_envoye"])
    _g = GridSearchCV(pipeline(LogisticRegression(max_iter=2000), CAT + ["rappel_envoye"]),
                      {"modele__C": [0.01, 0.1, 1]}, scoring="average_precision",
                      cv=StratifiedKFold(5, shuffle=True, random_state=42)).fit(_X, y["train"])
    mo.md(f"""
    ## Contrôle : que change l'exclusion de `rappel_envoye` ?

    Le dictionnaire de données classe `rappel_envoye` parmi les variables explicatives. Nous l'avons exclue car la
    prédiction sert à **décider des relances** : au moment où elle est faite, le rappel n'est pas encore connu.

    Régression logistique **avec** cette variable, mêmes plis sur le train : AP = **{_g.best_score_:.3f}**.

    L'apport est négligeable au regard de la variabilité entre plis. L'exclusion ne coûte donc presque rien et évite
    un risque de fuite temporelle.
    """)
    return


@app.cell(hide_code=True)
def _(alerte, cout_moyen, meilleur, mo, np, seuil, y):
    _y = y["test"]
    _gain = 1 - cout_moyen(_y, alerte) / cout_moyen(_y, np.zeros(len(_y), bool))
    mo.md(f"""
    ## 10. Limites et recommandations

    **Limites**

    - Données synthétiques : les résultats ne disent rien d'une entreprise réelle.
    - Peu de retards (164 au total) : métriques instables, surtout par sous-groupe.
    - Signal faible dans les variables disponibles.
    - Découpage aléatoire : la stabilité dans le temps n'a pas été testée.

    **Recommandations**

    - Utiliser {meilleur.lower()} (seuil {seuil:.3f}) comme **aide à la priorisation** des rappels, avec contrôle humain.
      Sur le test, le coût baisse d'environ {_gain:.0%} par rapport à l'absence de relance, avec une forte incertitude.
    - Ne jamais en déduire de pénalité, de coupure ou de refus de service.
    - Collecter davantage d'historique, puis valider sur des mois postérieurs avant tout déploiement.
    - Suivre le taux de retard, le coût et le rappel par type de client et par zone.
    """)
    return


if __name__ == "__main__":
    app.run()
