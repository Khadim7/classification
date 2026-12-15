# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "polars", "numpy", "matplotlib", "scikit-learn"]
# ///
import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", layout_file="layouts/02_modeles_seuil_evaluation.slides.json")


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
    from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                                 precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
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
    LIBELLES = {"montant_facture_fcfa": "Montant de la facture (FCFA)", "conso_kwh": "Consommation (kWh)",
                "impayes_12m": "Impayés sur 12 mois", "jours_retard_moy_6m": "Retard moyen sur 6 mois (jours)",
                "montant_impaye_fcfa": "Montant impayé (FCFA)", "anciennete_contrat_mois": "Ancienneté du contrat (mois)",
                "zone": "Zone", "type_client": "Type de client", "mode_paiement": "Paiement"}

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

    return (CAT, CIBLE, LIBELLES, C_FN, C_FP, DOSSIER, DecisionTreeClassifier, DummyClassifier, GridSearchCV,
            LogisticRegression, NUM, RandomForestClassifier, StratifiedKFold, average_precision_score,
            brier_score_loss, confusion_matrix, cout_moyen, f1_score, mo, np, pipeline, pl, plt,
            precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve, table)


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
def _(mo):
    mo.md(r"""
    # Prédire un retard de paiement de facture énergétique
    ## Partie 2 : modèles, seuil de décision et évaluation finale

    **La question, en clair :** parmi les factures que l'on vient d'émettre, à quels clients envoyer un rappel ?

    Le modèle apprend sur le **train**, on règle la décision sur la **validation**, puis on le juge sur le **test**,
    des factures qu'il n'a pas apprises (990, 330 et 330 factures).
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Pourquoi les deux erreurs ne coûtent pas la même chose

    | Ce qui se passe | Conséquence | Coût |
    |:---|:---|:---|
    | Rappel envoyé à un client qui allait être en retard | Utile : on agit à temps | 0 |
    | Pas de rappel, le client paie à temps | Rien à signaler | 0 |
    | Rappel envoyé à un client qui aurait payé à temps | Un message pour rien, une légère gêne | **1** |
    | Pas de rappel, le client paie avec plus de 30 jours de retard | Argent bloqué, relances et recouvrement, dette qui s'installe | **6** |

    **En clair.** Un rappel (SMS, courriel) est peu coûteux et sans gravité s'il est inutile. Un retard non anticipé
    pèse bien plus lourd. L'énoncé fixe ce rapport à **1 contre 6** : mieux vaut envoyer jusqu'à 6 rappels inutiles
    que manquer un seul retard.

    Ces « points de coût » ne sont pas des francs CFA : ils disent seulement quelle erreur est la plus grave.
    """)
    return


@app.cell(hide_code=True)
def _(DecisionTreeClassifier, DummyClassifier, GridSearchCV, LogisticRegression, RandomForestClassifier,
      StratifiedKFold, X, pipeline, pl, y):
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
    - **Dummy** : une méthode qui n'apprend rien. C'est la barre minimale à dépasser.
    - **AP** et **ROC-AUC** : des notes de classement (les clients à risque sont-ils en tête de liste ?). Plus c'est haut, mieux c'est.
    - **Brier** : erreur sur les probabilités, $\frac{1}{n}\sum_{i=1}^{n}(\hat p_i - y_i)^2$. Plus c'est bas, mieux c'est.

    **En clair** : quatre méthodes passent les mêmes épreuves, cinq fois de suite, pour être comparées équitablement.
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

    **En clair** : la méthode retenue repère les clients à risque **un peu mieux que le hasard**, pas davantage.
    Ses notes changent beaucoup d'une épreuve à l'autre, et les méthodes plus compliquées ne font pas mieux.
    À retenir : un outil pour **orienter** des rappels, pas pour affirmer qu'un client sera en retard.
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
def _(C_FN, C_FP, DOSSIER, cout_moyen, couts, mo, p_val, plt, seuil, seuils, y):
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
    ## 6. À partir de quel risque envoie-t-on un rappel ?
    $$\text{coût moyen}(s) = \frac{6 \times FN(s) + 1 \times FP(s)}{n}$$
    """),
        _fig,
        mo.md(f"""
    **En clair** : on rappelle tout client dont le risque estimé dépasse **{seuil:.1%}**. C'est bas, mais logique :
    un retard manqué coûte 6 fois plus qu'un rappel inutile, d'où un optimum théorique de $1/(1+6) \\approx 14\\,\\%$.
    Attendre 50 % de risque reviendrait à ne rappeler personne (coût {cout_moyen(y["validation"], p_val >= 0.5):.2f}
    contre {couts.min():.2f}). Ce réglage repose sur {y["validation"].sum()} retards seulement : il reste incertain.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(X, average_precision_score, brier_score_loss, cout_moyen, f1_score, final, mo, np, pl,
      precision_score, recall_score, roc_auc_score, seuil, table, y):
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
    **Précision** : part des rappels réellement utiles. **Rappel** (au sens statistique) : part des retards détectés.
    **F1** : moyenne des deux. **Coût moyen** : points de coût par facture, à minimiser.
    """),
    ])
    return alerte, p_test


@app.cell(hide_code=True)
def _(C_FN, C_FP, alerte, mo, np, plt, y):
    _y = y["test"]
    _vp = int((alerte & (_y == 1)).sum())
    _fp = int((alerte & (_y == 0)).sum())
    _fn = int(_y.sum()) - _vp
    _points = [C_FN * int(_y.sum()), C_FN * _fn + C_FP * _fp, C_FP * int((_y == 0).sum())]
    _fig, _ax = plt.subplots(figsize=(9, 2.4), layout="constrained")
    _b = _ax.barh(["Ne rappeler personne", "Suivre le modèle", "Rappeler tout le monde"], _points,
                  color=["#9aa5b1", "#1f3b5c", "#9aa5b1"])
    _ax.bar_label(_b, fmt="%d points", padding=4)
    _ax.invert_yaxis()
    _ax.set_xlim(0, max(_points) * 1.18)
    _ax.set_xlabel("coût total sur les factures du test (plus c'est court, mieux c'est)")
    mo.vstack([
        mo.md(f"## En clair : ce que cela change sur {len(_y)} factures"),
        mo.md(f"""
    Sur ces factures, **{int(_y.sum())}** finissent en retard. Le modèle conseille **{int(alerte.sum())} rappels** :
    **{_vp}** visent un vrai retard, **{_fp}** sont inutiles, et **{_fn}** retards lui échappent.
    Il détecte environ **{round(10 * _vp / int(_y.sum()))} retards sur 10**.
    """),
        _fig,
        mo.md("""
    Rappeler tout le monde est le pire choix : la grande majorité des clients paie à temps, et les messages inutiles
    s'accumulent (au risque que plus personne ne les lise).
    """),
    ])
    return


@app.cell(hide_code=True)
def _(alerte, mo, y):
    _sur100 = round(100 * int((alerte & (y["test"] == 1)).sum()) / int(alerte.sum()))
    mo.md(f"""
    ## Un rappel, oui. Une sanction, non.

    Sur **100 clients signalés** par le modèle, environ **{_sur100}** seraient réellement en retard
    et **{100 - _sur100}** auraient payé à temps.

    | Si l'on se trompe avec... | Pour le client | Pour l'entreprise | Réparable ? |
    |:---|:---|:---|:---|
    | un **rappel** | un message de trop | un coût d'envoi faible | oui, sans dommage |
    | une **pénalité** | il paie alors qu'il n'a rien fait | réclamations, perte de confiance | difficilement |
    | une **coupure** | plus d'électricité : foyer ou activité à l'arrêt | litiges, image dégradée | non pour le préjudice subi |

    **En clair.** Sanctionner sur la base de ce modèle reviendrait à punir environ **{100 - _sur100} personnes sur 100
    signalées** pour un retard qu'elles n'auraient pas commis, et à en punir d'autres avant toute faute.
    La prédiction sert à **prévenir**, jamais à punir.
    """)
    return


@app.cell(hide_code=True)
def _(alerte, average_precision_score, confusion_matrix, mo, np, p_test, plt, precision_recall_curve,
      roc_curve, y):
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
    - **À gauche**, les quatre situations : les cases « retard / relance » et « à temps / pas de relance » sont les bonnes décisions.
    - **Au centre**, plus on veut attraper de retards (vers la droite), plus on envoie de rappels inutiles (la courbe descend).
    - **À droite**, une courbe au-dessus des pointillés signifie que le modèle fait mieux qu'un tirage au sort.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(alerte, average_precision_score, comparaison, cout_moyen, meilleur, mo, np, p_test, p_val, y):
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

    **Et avec d'autres factures ?** On simule 2000 tirages à partir du test (*bootstrap*). Dans 95 % des cas :

    - AP : **[{ic_ap[0]:.2f} ; {ic_ap[1]:.2f}]**
    - coût moyen : **[{ic_cout[0]:.2f} ; {ic_cout[1]:.2f}]**

    **En clair** : le résultat du test est nettement meilleur que les deux autres, probablement en partie par chance
    ({_y.sum()} retards seulement). Il ne faut pas le promettre. Sans aucun rappel, le coût moyen est de
    {cout_moyen(_y, np.zeros(len(_y), bool)):.2f} : le gain est plausible, son ampleur est incertaine.
    """)
    return


@app.cell(hide_code=True)
def _(LIBELLES, NUM, alerte, jeux, mo, pl, table, y):
    _t = jeux["test"].with_columns(pl.Series("alerte", alerte)).filter(pl.col("retard_paiement_30j") == 1)
    _g = _t.group_by("alerte").agg([pl.len().alias("n")] + [pl.col(c).median().round(1) for c in NUM]).sort("alerte")
    _g = _g.with_columns(pl.when(pl.col("alerte")).then(pl.lit("retard détecté"))
                         .otherwise(pl.lit("retard manqué")).alias("alerte")).rename({"alerte": "cas"})
    _lignes = _g.transpose(include_header=True, header_name="médiane", column_names="cas").with_columns(
        pl.col("médiane").replace({**LIBELLES, "n": "Nombre de clients"}))
    mo.vstack([
        mo.md(f"## 9. Analyse des erreurs : les {y['test'].sum()} retards du test"),
        table(_lignes),
        mo.md("""
    La médiane est la valeur du client « du milieu ».

    **En clair** : les retards manqués viennent de clients qui ressemblaient à de **bons payeurs** (peu ou pas
    d'impayés, retards courts). Rien dans les données ne les annonçait. Il faudrait d'autres informations
    (historique plus long, échéanciers, incidents de paiement).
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
    **En clair** : on vérifie que le modèle ne sert pas un groupe nettement moins bien qu'un autre. Avec une dizaine
    de retards par groupe, **un seul client** déplace le rappel d'environ 10 points : à surveiller, sans conclure.
    """)])
    return


@app.cell(hide_code=True)
def _(diapo, mo):
    mo.vstack(diapo("zone", "zone") + [mo.md("""
    **En clair** : avec si peu de retards par zone, ces écarts peuvent être dus au hasard. Ils **ne disent pas**
    que les clients d'une zone paient moins bien, et ne doivent justifier aucun traitement différent.
    """)])
    return


@app.cell(hide_code=True)
def _(LIBELLES, final, mo, np, plt):
    _noms = [n.split("__")[1].replace("missingindicator_", "manquant : ")
             for n in final["pre"].get_feature_names_out()]

    def _lisible(nom):
        if nom.startswith("manquant : "):
            return "Valeur absente : " + LIBELLES[nom.removeprefix("manquant : ")]
        for col in ["type_client", "mode_paiement", "zone"]:
            if nom.startswith(col + "_"):
                return f"{LIBELLES[col]} : {nom.removeprefix(col + '_')}"
        return LIBELLES.get(nom, nom)

    _noms = [_lisible(n) for n in _noms]
    _modele = final["modele"]
    _lineaire = hasattr(_modele, "coef_")
    _v = _modele.coef_[0] if _lineaire else _modele.feature_importances_
    _ordre = np.argsort(np.abs(_v))[-10:]
    _fig, _ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
    _ax.barh([_noms[i] for i in _ordre], _v[_ordre], color=["#c0392b" if x > 0 else "#4a6fa5" for x in _v[_ordre]])
    _ax.axvline(0, color="black", lw=0.8)
    _ax.set_xlabel("poids dans le score de risque" if _lineaire else "importance")
    mo.vstack([
        mo.md("## Ce que le modèle utilise (10 variables les plus influentes)"),
        _fig,
        mo.md("""
    **En clair** : en rouge, ce qui fait monter le risque estimé (des impayés et des retards passés) ; en bleu, ce qui
    le fait baisser (un contrat ancien). Ce sont des **tendances observées**, pas des causes : la zone où l'on habite
    ne « provoque » pas un retard.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(CAT, GridSearchCV, NUM, StratifiedKFold, LogisticRegression, jeux, mo, pipeline, y):
    _X = jeux["train"].select(NUM + CAT + ["rappel_envoye"])
    _g = GridSearchCV(pipeline(LogisticRegression(max_iter=2000), CAT + ["rappel_envoye"]),
                      {"modele__C": [0.01, 0.1, 1]}, scoring="average_precision",
                      cv=StratifiedKFold(5, shuffle=True, random_state=42)).fit(_X, y["train"])
    mo.md(f"""
    ## Contrôle : que change l'exclusion de `rappel_envoye` ?

    Le dictionnaire de données classe `rappel_envoye` parmi les variables explicatives. Nous l'avons exclue car la
    prédiction sert à **décider des relances** : au moment où elle est faite, le rappel n'est pas encore connu.

    Régression logistique **avec** cette variable, mêmes plis sur le train : AP = **{_g.best_score_:.3f}**.

    **En clair** : au moment de choisir qui rappeler, on ne sait pas encore qui aura reçu un rappel. Utiliser cette
    information reviendrait à tricher, et elle n'apporte presque rien.
    """)
    return


@app.cell(hide_code=True)
def _(cout_moyen, meilleur, mo, np, seuil, alerte, y):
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

    - Utiliser le modèle pour **choisir qui rappeler en priorité**, avec un contrôle humain (seuil {seuil:.1%}).
      Sur le test, le coût baisse d'environ {_gain:.0%} par rapport à l'absence de rappel, avec une forte incertitude.
    - Ne jamais en déduire de pénalité, de coupure ou de refus de service.
    - **Vérifier que les rappels réduisent vraiment les retards** : nos données ne le montrent pas. On peut
      comparer des clients rappelés et non rappelés, tirés au sort.
    """)
    return


if __name__ == "__main__":
    app.run()
