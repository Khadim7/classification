import marimo

__generated_with = "0.23.0"
app = marimo.App(
    width="medium",
    layout_file="layouts/02_modelisation.slides.json",
)


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.compose import ColumnTransformer
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import (
        StratifiedKFold,
        cross_val_predict,
        cross_validate,
        train_test_split,
    )
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
        }
    )
    BLEU, ORANGE, GRIS = "#2f6690", "#d1603d", "#8a8a8a"
    COUT_FN, COUT_FP = 8, 2
    GRAINE = 42

    def md_table(df):
        """DataFrame -> tableau markdown (rendu statique, lisible en présentation)."""
        lignes = ["| " + " | ".join(map(str, df.columns)) + " |"]
        lignes.append("|" + "|".join("---" for _ in df.columns) + "|")
        for _, r in df.iterrows():
            lignes.append("| " + " | ".join(map(str, r.values)) + " |")
        return "\n".join(lignes)

    return (
        BLEU,
        COUT_FN,
        COUT_FP,
        ColumnTransformer,
        DecisionTreeClassifier,
        DummyClassifier,
        GRAINE,
        GRIS,
        KNeighborsClassifier,
        LogisticRegression,
        ORANGE,
        OneHotEncoder,
        Pipeline,
        RandomForestClassifier,
        SimpleImputer,
        StandardScaler,
        StratifiedKFold,
        average_precision_score,
        confusion_matrix,
        cross_val_predict,
        cross_validate,
        f1_score,
        md_table,
        mo,
        np,
        pd,
        permutation_importance,
        plt,
        precision_score,
        recall_score,
        roc_auc_score,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet 09 : prédire l'immobilisation d'un bus sous 14 jours

    **Partie 2 sur 2 : choisir un modèle, décider qui inspecter, mesurer ce que ça rapporte**

    Entrée : le fichier nettoyé produit par le notebook 1, une ligne par bus.

    Règle de travail : le jeu de test est l'examen final. On ne l'ouvre qu'une seule fois, à la fin.
    """)
    return


@app.cell(hide_code=True)
def _(COUT_FN, COUT_FP, md_table, mo, pd):
    _t = pd.DataFrame(
        {
            "Type d'erreur": ["Panne ratée (faux négatif)", "Alerte inutile (faux positif)"],
            "Ce qui se passe": [
                "Le bus n'est pas signalé et tombe en panne : service coupé, dépannage en urgence, voyageurs laissés à quai",
                "Le bus est signalé, inspecté, et tout allait bien : quelques heures de mécanicien et de bus indisponible",
            ],
            "Coût": [COUT_FN, COUT_FP],
        }
    )
    mo.md(
        "## L'enjeu, en clair\n\n"
        "À chaque contrôle, la maintenance doit décider **quels bus envoyer au garage avant qu'ils ne tombent en panne** dans les 14 jours. "
        "Le modèle aide à choisir. Il peut se tromper de deux façons :\n\n"
        + md_table(_t)
        + f"\n\n**Rater une panne coûte {COUT_FN // COUT_FP} fois plus cher qu'une inspection inutile.** "
        "C'est la logique du détecteur de fumée : on accepte quelques fausses alarmes pour ne pas manquer le vrai incendie. "
        "Mais pas à n'importe quel prix : inspecter tous les bus tout le temps coûterait aussi très cher. Tout le travail ci-dessous cherche le bon équilibre."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Le vocabulaire, sans jargon

    | Terme | Ce que ça veut dire ici |
    |---|---|
    | **Probabilité** (le score) | Le risque d'immobilisation estimé par le modèle pour un bus, comme une prévision météo : « 30 % de risque de pluie » |
    | **Seuil** | La règle de décision : on envoie le bus au garage dès que son risque dépasse ce seuil |
    | **Rappel** | Sur 100 bus qui allaient être immobilisés, combien le modèle en a **repérés** |
    | **Précision** | Sur 100 bus signalés, combien allaient **vraiment** être immobilisés (le reste, ce sont des inspections inutiles) |
    | **AP** (précision moyenne) | Une note de 0 à 1 : le modèle met-il les bus vraiment à risque **en haut de la liste** ? Le hasard donne le taux d'immobilisations, 1 est parfait |
    | **Validation croisée** | Des examens blancs : le train est coupé en 5 parts, chacune sert à son tour d'examen pour le modèle appris sur les 4 autres |

    **Rappel et précision tirent en sens contraire.** Signaler beaucoup de bus donne un rappel élevé mais une précision faible (beaucoup d'inspections inutiles).
    Signaler peu de bus donne des alertes fiables mais des pannes ratées. Le coût de chaque erreur dit où s'arrêter.
    """)
    return


@app.cell
def _(mo, pd):
    donnees = pd.read_csv(mo.notebook_dir() / "data" / "P09_maintenance_bus_propre.csv")
    COL_CAT = ["depot", "type_bus"]
    COL_NUM = [
        "age_annees",
        "kilometrage_total",
        "km_depuis_maintenance",
        "conso_l_100km",
        "temperature_moteur_c",
        "pression_huile_bar",
        "vibrations_mm_s",
        "alertes_tableau_7j",
        "incidents_30j",
    ]
    return COL_CAT, COL_NUM, donnees


@app.cell(hide_code=True)
def _(COL_CAT, COL_NUM, GRAINE, donnees, md_table, mo, pd, train_test_split):
    X = donnees[COL_CAT + COL_NUM]
    y = donnees["immobilisation_14j"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=GRAINE
    )
    _eff = pd.DataFrame(
        {
            "Jeu": ["Apprentissage (train)", "Test"],
            "Bus": [len(y_train), len(y_test)],
            "Immobilisés": [int(y_train.sum()), int(y_test.sum())],
            "Taux": [f"{y_train.mean():.1%}", f"{y_test.mean():.1%}"],
            "Rôle": [
                "Apprendre, comparer les modèles, choisir le seuil",
                "Mesure finale, une seule fois",
            ],
        }
    )
    mo.md(
        "## Séparation des jeux : l'examen final\n\n"
        + md_table(_eff)
        + "\n\n**En clair.** Un élève qui a vu les sujets d'examen à l'avance a une note qui ne prouve rien. "
        "Le test joue le rôle de l'examen final : le modèle ne l'a jamais vu et on ne le regarde qu'à la fin. "
        "La séparation est **stratifiée** : les deux jeux ont le même taux d'immobilisations. "
        "Chaque bus n'apparaît qu'une fois dans le fichier, donc aucun bus ne se trouve à la fois dans le train et le test."
    )
    return X_test, X_train, y_test, y_train


@app.cell
def _(
    COL_CAT,
    COL_NUM,
    ColumnTransformer,
    DecisionTreeClassifier,
    DummyClassifier,
    KNeighborsClassifier,
    LogisticRegression,
    OneHotEncoder,
    Pipeline,
    RandomForestClassifier,
    SimpleImputer,
    StandardScaler,
):
    preproc = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imputation", SimpleImputer(strategy="median")), ("echelle", StandardScaler())]),
                COL_NUM,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputation", SimpleImputer(strategy="most_frequent")),
                        ("encodage", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                COL_CAT,
            ),
        ]
    )
    modeles = {
        "Dummy (prior)": DummyClassifier(strategy="prior"),
        "Régression logistique": LogisticRegression(max_iter=1000),
        "KNN (k = 25)": KNeighborsClassifier(n_neighbors=25),
        "Arbre (prof. 4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=20, random_state=0),
        "Forêt aléatoire": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1),
    }
    return modeles, preproc


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prétraitement : préparer les données sans tricher

    | Colonnes | Traitement | Pourquoi |
    |---|---|---|
    | 9 numériques | valeur manquante remplacée par la **médiane**, puis mise à la même échelle | la médiane est la valeur typique, peu sensible aux extrêmes ; sans même échelle, l'âge (0 à 15) écraserait le kilométrage (jusqu'à 650 000) |
    | `depot`, `type_bus` | valeur manquante remplacée par la plus fréquente, puis une colonne 0/1 par modalité | un modèle ne lit que des nombres, et un dépôt n'est pas « plus grand » qu'un autre |

    **Un seul `Pipeline` par modèle.** La médiane et l'échelle sont calculées sur le train seulement, et recalculées à chaque examen blanc.
    Si on les calculait sur tout le fichier, le modèle aurait déjà « entrevu » le test : c'est la fuite de données.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Les cinq modèles en une phrase

    | Modèle | L'idée |
    |---|---|
    | **Dummy** | Répond toujours le taux moyen d'immobilisation, sans regarder le bus. Sert de plancher : un vrai modèle doit faire mieux |
    | **Régression logistique** | Donne un poids à chaque mesure (âge, vibrations, alertes...) et les additionne pour obtenir un risque. Simple et lisible |
    | **KNN** | Cherche les 25 bus les plus ressemblants dans le passé et reprend leur sort |
    | **Arbre de décision** | Enchaîne des questions oui/non (« vibrations > x ? ») jusqu'à une décision |
    | **Forêt aléatoire** | 300 arbres qui votent ensemble |

    Les réglages sont fixés à l'avance pour ne pas trop coller aux données. Tous sont comparés sur **les mêmes 5 découpes**,
    avec la même note : l'**AP**, car on cherche surtout à bien repérer la classe rare et coûteuse, les bus qui vont être immobilisés.
    """)
    return


@app.cell
def _(
    GRAINE,
    Pipeline,
    StratifiedKFold,
    X_train,
    cross_validate,
    modeles,
    pd,
    preproc,
    y_train,
):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)
    scores = {}
    for _nom, _m in modeles.items():
        _pipe = Pipeline([("prep", preproc), ("modele", _m)])
        _r = cross_validate(_pipe, X_train, y_train, cv=cv, scoring={"ap": "average_precision", "auc": "roc_auc"})
        scores[_nom] = {"ap": _r["test_ap"], "auc": _r["test_auc"]}
    resume = pd.DataFrame(
        {
            "AP moyen": {n: s["ap"].mean() for n, s in scores.items()},
            "AP écart type": {n: s["ap"].std() for n, s in scores.items()},
            "ROC-AUC moyen": {n: s["auc"].mean() for n, s in scores.items()},
            "ROC-AUC écart type": {n: s["auc"].std() for n, s in scores.items()},
        }
    ).sort_values("AP moyen", ascending=False)
    nom_final = resume.index[0]
    return cv, nom_final, resume, scores


@app.cell(hide_code=True)
def _(md_table, mo, nom_final, resume, y_train):
    _t = resume.reset_index().rename(columns={"index": "Modèle"})
    _t["AP (moyenne ± écart type)"] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(_t["AP moyen"], _t["AP écart type"])]
    _t["ROC-AUC"] = [f"{a:.3f} ± {s:.3f}" for a, s in zip(_t["ROC-AUC moyen"], _t["ROC-AUC écart type"])]
    _second = resume.index[1]
    _ecart = resume["AP moyen"].iloc[0] - resume["AP moyen"].iloc[1]
    mo.md(
        "## Quel modèle classe le mieux les bus à risque ?\n\n"
        + md_table(_t[["Modèle", "AP (moyenne ± écart type)", "ROC-AUC"]])
        + f"\n\n**En clair.** Un modèle sans information obtient {y_train.mean():.2f} (le taux d'immobilisations). "
        f"**{nom_final}** obtient {resume['AP moyen'].iloc[0]:.2f} : c'est le plus performant, devant {_second} ({resume['AP moyen'].iloc[1]:.2f}), soit {_ecart:.2f} de plus. "
        "Le ± indique à quel point la note varie d'un examen blanc à l'autre : plus il est petit, plus le modèle est régulier."
    )
    return


@app.cell
def _(BLEU, GRIS, ORANGE, mo, nom_final, plt, resume, scores, y_train):
    _ordre = list(resume.index)
    _fig, _ax = plt.subplots(figsize=(8.5, 3.8))
    for _i, _n in enumerate(_ordre):
        _ap = scores[_n]["ap"]
        _ax.scatter([_i] * len(_ap), _ap, color=GRIS, s=35, zorder=3)
        _ax.scatter(_i, _ap.mean(), color=BLEU if _i == 0 else ORANGE, marker="D", s=70, zorder=4)
    _ax.axhline(y_train.mean(), color="black", ls="--", lw=1)
    _ax.text(len(_ordre) - 0.5, y_train.mean() + 0.01, "Dummy", ha="right")
    _ax.set_xticks(range(len(_ordre)))
    _ax.set_xticklabels(_ordre, rotation=15)
    _ax.set_ylabel("AP par examen blanc")
    _ax.grid(axis="x", visible=False)
    _fig.tight_layout()
    _pm = resume["AP écart type"].drop(["Dummy (prior)", nom_final]).max()
    _sf = resume.loc[nom_final, "AP écart type"]
    mo.hstack(
        [
            _fig,
            mo.md(
                "**Un point gris = un examen blanc, le losange = la moyenne.**\n\n"
                f"**En clair.** Le meilleur modèle est aussi le plus régulier : ses 5 notes varient de ±{_sf:.2f}, contre jusqu'à ±{_pm:.2f} pour les autres. "
                "L'arbre et le KNN sont nettement derrière, la forêt est plus proche mais très irrégulière.\n\n"
                "Les modèles plus complexes ne font pas mieux ici : avec environ 1 100 bus d'entraînement et des mesures peu tranchées, "
                "un modèle simple suffit, et il est plus facile à expliquer à la maintenance."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell
def _(
    Pipeline,
    X_train,
    average_precision_score,
    cross_val_predict,
    cv,
    modeles,
    nom_final,
    preproc,
    y_train,
):
    pipe_final = Pipeline([("prep", preproc), ("modele", modeles[nom_final])])
    # Probabilités hors-pli : chaque bus est noté par un modèle qui ne l'a pas vu
    proba_oof = cross_val_predict(pipe_final, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    ap_oof = average_precision_score(y_train, proba_oof)
    return ap_oof, pipe_final, proba_oof


@app.cell
def _(COUT_FN, COUT_FP, mo, np, pd, proba_oof, y_train):
    _lignes = []
    for _s in np.round(np.arange(0.01, 1.0, 0.01), 2):
        _pred = proba_oof >= _s
        _vp = int((_pred & (y_train == 1)).sum())
        _fp = int((_pred & (y_train == 0)).sum())
        _fn = int((~_pred & (y_train == 1)).sum())
        _vn = int((~_pred & (y_train == 0)).sum())
        _lignes.append(
            {
                "seuil": _s,
                "VP": _vp,
                "FP": _fp,
                "FN": _fn,
                "VN": _vn,
                "precision": _vp / (_vp + _fp) if _vp + _fp else np.nan,
                "rappel": _vp / (_vp + _fn),
                "cout": COUT_FN * _fn + COUT_FP * _fp,
            }
        )
    tableau_seuil = pd.DataFrame(_lignes)
    seuil = float(tableau_seuil.loc[tableau_seuil["cout"].idxmin(), "seuil"])
    # Livrable : tableau coût-seuil
    tableau_seuil.to_csv(mo.notebook_dir() / "data" / "tableau_cout_seuil.csv", index=False)
    return seuil, tableau_seuil


@app.cell
def _(BLEU, COUT_FN, COUT_FP, GRIS, ORANGE, mo, plt, seuil, tableau_seuil, y_train):
    _n_pos, _n_neg = int(y_train.sum()), int((y_train == 0).sum())
    _cout_rien = COUT_FN * _n_pos
    _cout_tous = COUT_FP * _n_neg
    _c_min = int(tableau_seuil.loc[tableau_seuil["seuil"] == seuil, "cout"].iloc[0])
    _theo = COUT_FP / (COUT_FP + COUT_FN)
    _x = tableau_seuil["seuil"]
    _c_fn = COUT_FN * tableau_seuil["FN"]
    _c_fp = COUT_FP * tableau_seuil["FP"]
    _fig, _ax = plt.subplots(figsize=(8.5, 4))
    _ax.fill_between(_x, 0, _c_fn, color=ORANGE, alpha=0.8, label="Coût des pannes ratées")
    _ax.fill_between(_x, _c_fn, _c_fn + _c_fp, color=BLEU, alpha=0.8, label="Coût des alertes inutiles")
    _ax.axhline(_cout_rien, color=GRIS, ls="--")
    _ax.axhline(_cout_tous, color=GRIS, ls=":")
    _ax.text(0.99, _cout_rien + 20, "aucun bus signalé", ha="right", color=GRIS)
    _ax.text(0.99, _cout_tous + 20, "tous les bus signalés", ha="right", color=GRIS)
    _ax.scatter([seuil], [_c_min], color="black", s=70, zorder=5)
    _ax.annotate(f"seuil {seuil:.2f}", (seuil, _c_min), (seuil + 0.05, _c_min - 330), arrowprops={"arrowstyle": "->"})
    _ax.set_xlabel("Seuil : on signale un bus dès que son risque dépasse cette valeur")
    _ax.set_ylabel("Coût total (train, hors-pli)")
    _ax.set_ylim(0, _cout_rien * 1.1)
    _ax.legend(loc="upper center", frameon=False)
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(
                "## Où placer le seuil ?\n\n"
                "**Comment lire.** À gauche, on signale presque tous les bus : peu de pannes ratées (orange), mais beaucoup d'inspections inutiles (bleu). "
                "À droite, l'inverse. La hauteur totale est le coût à payer.\n\n"
                f"**Seuil retenu : {seuil:.2f}**, coût {_c_min}. C'est {1 - _c_min / min(_cout_rien, _cout_tous):.0%} de moins que la meilleure stratégie sans modèle "
                f"(signaler tous les bus : {_cout_tous}).\n\n"
                f"**Pourquoi environ {_theo:.2f} ?** Pour un bus à risque p, ne rien faire coûte en moyenne {COUT_FN} x p, inspecter coûte {COUT_FP} x (1 - p). "
                f"Les deux sont égaux pour p = {_theo:.2f} : au-dessus, mieux vaut inspecter."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(ap_oof, md_table, mo, nom_final, np, seuil, tableau_seuil):
    _grille = sorted(set(np.round(np.arange(0.1, 0.71, 0.1), 2)) | {seuil})
    _t = tableau_seuil[tableau_seuil["seuil"].isin(_grille)].copy()
    _t["seuil"] = [f"**{s:.2f}**" if s == seuil else f"{s:.2f}" for s in _t["seuil"]]
    _t["precision"] = _t["precision"].map("{:.2f}".format)
    _t["rappel"] = _t["rappel"].map("{:.2f}".format)
    _t = _t.rename(columns={"precision": "précision", "cout": "coût"})
    _l = tableau_seuil.set_index("seuil")
    _c, _b, _h = _l.loc[seuil], _l.loc[0.10], _l.loc[0.40]
    mo.md(
        "## Tableau coût-seuil : pourquoi ne pas viser 100 % de détection\n\n"
        + md_table(_t)
        + f"\n\nVP : pannes repérées, FP : alertes inutiles, FN : pannes ratées, VN : bus sains non signalés. Modèle : {nom_final}, AP hors-pli {ap_oof:.2f}.\n\n"
        f"- **Viser un rappel maximal coûte cher.** Passer à un seuil de 0.10 repérerait {int(_c['FN'] - _b['FN'])} pannes de plus, "
        f"mais déclencherait {int(_b['FP'] - _c['FP'])} inspections inutiles de plus : le coût monte de {int(_c['cout'])} à {int(_b['cout'])}.\n"
        f"- **Trop de prudence sur les alertes coûte aussi.** À 0.40, il y a {int(_c['FP'] - _h['FP'])} inspections inutiles de moins, "
        f"mais {int(_h['FN'] - _c['FN'])} pannes ratées de plus : le coût monte à {int(_h['cout'])}.\n\n"
        "Le tableau complet (seuils de 0.01 à 0.99) est dans `data/tableau_cout_seuil.csv`."
    )
    return


@app.cell
def _(
    X_test,
    X_train,
    average_precision_score,
    confusion_matrix,
    f1_score,
    np,
    pd,
    pipe_final,
    precision_score,
    recall_score,
    roc_auc_score,
    seuil,
    y_test,
    y_train,
):
    # Premier et unique usage du test : on ajuste sur tout le train, puis on mesure
    pipe_final.fit(X_train, y_train)
    proba_test = pipe_final.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= seuil).astype(int)
    vn, fp, fn, vp = confusion_matrix(y_test, pred_test).ravel()
    _rng = np.random.default_rng(0)
    _idx = [_rng.integers(0, len(y_test), len(y_test)) for _ in range(1000)]
    ap_ic = np.percentile(
        [average_precision_score(y_test.iloc[i], proba_test[i]) for i in _idx], [2.5, 97.5]
    )
    mesures = pd.Series(
        {
            "AP": average_precision_score(y_test, proba_test),
            "ROC-AUC": roc_auc_score(y_test, proba_test),
            "Précision": precision_score(y_test, pred_test),
            "Rappel": recall_score(y_test, pred_test),
            "F1": f1_score(y_test, pred_test),
        }
    )
    return ap_ic, fn, fp, mesures, pred_test, proba_test, vn, vp


@app.cell
def _(COUT_FN, COUT_FP, fn, fp, y_test):
    cout_test = COUT_FN * fn + COUT_FP * fp
    cout_rien = COUT_FN * int(y_test.sum())
    cout_tous = COUT_FP * int((y_test == 0).sum())
    return cout_rien, cout_test, cout_tous


@app.cell
def _(fn, fp, mo, nom_final, np, plt, seuil, vn, vp, y_test):
    _cm = np.array([[vn, fp], [fn, vp]])
    _noms = [["Bien ignorés", "Alertes inutiles"], ["Pannes ratées", "Pannes repérées"]]
    _fig, _ax = plt.subplots(figsize=(5.6, 4.2))
    _ax.imshow(_cm, cmap="Blues")
    for (_i, _j), _v in np.ndenumerate(_cm):
        _c = "white" if _v > _cm.max() / 2 else "black"
        _ax.text(_j, _i - 0.08, _v, ha="center", va="center", fontsize=20, color=_c)
        _ax.text(_j, _i + 0.22, _noms[_i][_j], ha="center", va="center", fontsize=11, color=_c)
    _ax.set_xticks([0, 1], ["Non signalé", "Signalé"])
    _ax.set_yticks([0, 1], ["Réellement sain", "Réellement immobilisé"])
    _ax.grid(False)
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(
                f"## Sur le test : ce que le modèle a fait ({len(y_test)} bus)\n\n"
                f"{nom_final}, seuil {seuil:.2f} fixé sur le train.\n\n"
                f"**En clair.** Parmi les {vp + fn} bus qui allaient réellement être immobilisés, le modèle en a **repéré {vp}** et **raté {fn}**.\n\n"
                f"Il a signalé {vp + fp} bus en tout : {vp} étaient vraiment à risque, **{fp} étaient des inspections inutiles**. "
                "C'est le prix à payer pour ne presque rien rater : le modèle préfère la prudence, comme le coût le lui demande."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(ap_ic, md_table, mesures, mo, pd, y_test):
    _t = pd.DataFrame(
        {
            "Mesure": ["Rappel", "Précision", "AP", "ROC-AUC", "F1"],
            "Valeur": [f"{mesures[k]:.2f}" for k in ["Rappel", "Précision", "AP", "ROC-AUC", "F1"]],
            "Ce que ça veut dire": [
                f"Sur 100 bus qui allaient être immobilisés, {mesures['Rappel'] * 100:.0f} sont repérés",
                f"Sur 100 bus signalés, {mesures['Précision'] * 100:.0f} allaient vraiment être immobilisés",
                f"Qualité du classement des bus du plus au moins risqué (hasard : {y_test.mean():.2f}, parfait : 1)",
                f"Chance de {mesures['ROC-AUC'] * 100:.0f} % qu'un bus réellement immobilisé reçoive un score plus haut qu'un bus sain",
                "Moyenne équilibrée du rappel et de la précision ; ignore les coûts, utile pour comparer",
            ],
        }
    )
    mo.md(
        "## Les mesures sur le test, traduites\n\n"
        + md_table(_t)
        + f"\n\nAvec seulement {len(y_test)} bus de test, ces valeurs sont approximatives : l'AP est compris entre **{ap_ic[0]:.2f} et {ap_ic[1]:.2f}** "
        "(intervalle à 95 % obtenu en retirant des bus au hasard, 1000 fois)."
    )
    return


@app.cell
def _(COUT_FN, COUT_FP, GRIS, ORANGE, BLEU, cout_rien, cout_test, cout_tous, fn, fp, mo, plt, y_test):
    _noms = ["Aucun bus signalé", "Tous les bus signalés", "Avec le modèle"]
    _c_fn = [cout_rien, 0, COUT_FN * fn]
    _c_fp = [0, cout_tous, COUT_FP * fp]
    _fig, _ax = plt.subplots(figsize=(7.5, 4))
    _ax.bar(_noms, _c_fn, color=ORANGE, label="Pannes ratées")
    _ax.bar(_noms, _c_fp, bottom=_c_fn, color=BLEU, label="Alertes inutiles")
    for _i, (_a, _b) in enumerate(zip(_c_fn, _c_fp)):
        _ax.text(_i, _a + _b + 10, str(_a + _b), ha="center", fontweight="bold")
    _ax.set_ylabel("Coût total sur le test")
    _ax.set_ylim(0, cout_rien * 1.15)
    _ax.legend(frameon=False)
    _ax.grid(axis="x", visible=False)
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(
                "## Ce que ça rapporte\n\n"
                f"**En clair.** Sans modèle, deux réflexes sont possibles : ne rien signaler (coût {cout_rien}, toutes les pannes sont subies) "
                f"ou tout inspecter (coût {cout_tous}, tous les bus passent au garage).\n\n"
                f"Avec le modèle, le coût est de **{cout_test}**, soit {1 - cout_test / cout_rien:.0%} de moins que ne rien faire "
                f"et {1 - cout_test / cout_tous:.0%} de moins que tout inspecter.\n\n"
                f"Le modèle n'évite pas les erreurs : il les répartit mieux. Il accepte {fp} alertes inutiles (peu chères) pour ne rater que {fn} pannes (très chères)."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(X_test, md_table, mo, pd, pred_test, y_test):
    _e = X_test.copy()
    _e["y"] = y_test.values
    _e["VP"] = (_e["y"] == 1) & (pred_test == 1)
    _e["FN"] = (_e["y"] == 1) & (pred_test == 0)
    _e["FP"] = (_e["y"] == 0) & (pred_test == 1)
    _blocs = []
    for _c in ["depot", "type_bus"]:
        _g = _e.groupby(_c)[["y", "VP", "FN", "FP"]].sum().astype(int)
        _g["n"] = _e.groupby(_c).size()
        _g.index = [f"{_c} : {i}" for i in _g.index]
        _blocs.append(_g)
    par_groupe = pd.concat(_blocs)
    par_groupe["rappel"] = par_groupe["VP"] / (par_groupe["VP"] + par_groupe["FN"])
    par_groupe["precision"] = par_groupe["VP"] / (par_groupe["VP"] + par_groupe["FP"])
    par_groupe["cout_par_bus"] = (8 * par_groupe["FN"] + 2 * par_groupe["FP"]) / par_groupe["n"]
    _t = par_groupe.reset_index().rename(columns={"index": "Groupe", "y": "Positifs"})
    _t = _t[["Groupe", "n", "Positifs", "FN", "FP", "rappel", "precision", "cout_par_bus"]]
    _t.columns = ["Groupe", "Bus", "Immobilisés", "FN", "FP", "Rappel", "Précision", "Coût par bus"]
    for _k in ["Rappel", "Précision", "Coût par bus"]:
        _t[_k] = _t[_k].map("{:.2f}".format)
    mo.md(
        "## Où le modèle se trompe-t-il ? Dépôts et types de bus (test)\n\n"
        + md_table(_t)
        + f"\n\n**En clair.** Chaque groupe ne compte que {int(par_groupe['y'].min())} à {int(par_groupe['y'].max())} bus réellement immobilisés. "
        "Un rappel de 0.85 contre 0.95 représente un ou deux bus de différence : "
        "on ne peut pas affirmer qu'un dépôt ou un type de bus est moins bien couvert, seulement qu'il faudra le surveiller quand il y aura plus de données."
    )
    return (par_groupe,)


@app.cell
def _(BLEU, GRIS, ORANGE, mesures, mo, par_groupe, plt):
    _fig, _ax = plt.subplots(figsize=(8.5, 4))
    _g = par_groupe.reset_index()
    _couleurs = [BLEU if i.startswith("depot") else GRIS for i in _g["index"]]
    _ax.bar(range(len(_g)), _g["rappel"], color=_couleurs)
    for _i, _r in _g.iterrows():
        _ax.text(_i, _r["rappel"] + 0.01, f"{int(_r['VP'])}/{int(_r['VP'] + _r['FN'])}", ha="center")
    _ax.axhline(mesures["Rappel"], color=ORANGE, ls="--")
    _ax.set_xticks(range(len(_g)))
    _ax.set_xticklabels([i.split(" : ")[1] for i in _g["index"]], rotation=15)
    _ax.set_ylim(0, 1.1)
    _ax.set_ylabel("Rappel (part des pannes repérées)")
    _ax.grid(axis="x", visible=False)
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(
                "**Pannes repérées par groupe.** Au-dessus de chaque barre : bus repérés / bus réellement immobilisés. "
                "Bleu : dépôts ; gris : types ; pointillé orange : résultat global.\n\n"
                "**En clair.** Dans tous les groupes, le modèle repère la grande majorité des pannes. "
                "Les écarts entre barres portent sur très peu de bus : ils ne sont pas assez solides pour en tirer une conclusion."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell
def _(BLEU, COL_CAT, COL_NUM, X_test, mo, permutation_importance, pipe_final, plt, y_test):
    _imp = permutation_importance(
        pipe_final, X_test, y_test, scoring="average_precision", n_repeats=20, random_state=0
    )
    _s = dict(zip(COL_CAT + COL_NUM, _imp.importances_mean))
    _s = dict(sorted(_s.items(), key=lambda kv: kv[1]))
    _fig, _ax = plt.subplots(figsize=(7, 4.2))
    _ax.barh(list(_s), list(_s.values()), color=BLEU)
    _ax.axvline(0, color="black", lw=0.8)
    _ax.set_xlabel("Baisse de l'AP quand on brouille la variable (test)")
    _ax.grid(axis="y", visible=False)
    _fig.tight_layout()
    _haut = list(_s)[::-1][:3]
    mo.hstack(
        [
            _fig,
            mo.md(
                "## Sur quoi le modèle s'appuie-t-il ?\n\n"
                f"**Méthode.** On mélange au hasard une colonne et on regarde de combien le modèle se dégrade. Plus la baisse est forte, plus il s'en servait.\n\n"
                f"**En clair.** Le modèle s'appuie surtout sur `{_haut[0]}`, `{_haut[1]}` et `{_haut[2]}`, ce que le notebook 1 laissait déjà voir. "
                "Les barres proches de zéro désignent des mesures qui n'apportent rien.\n\n"
                "**Attention.** C'est ce que le modèle utilise pour prédire, pas la cause des immobilisations. "
                "Remplacer un capteur ou rajeunir un bus ne garantit rien."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell(hide_code=True)
def _(cout_rien, cout_test, cout_tous, fn, fp, mesures, mo, nom_final, seuil, vp, y_test):
    mo.md(f"""
    ## Ce qu'il faut retenir

    - **Le modèle choisi est simple** ({nom_final}) : il fait mieux que des modèles plus complexes, et on peut expliquer à la maintenance quelles mesures pèsent dans le risque.
    - **Il repère {mesures['Rappel']:.0%} des bus qui allaient être immobilisés** ({vp} sur {vp + fn} sur le test), avec un seuil de {seuil:.2f}.
    - **En contrepartie, plus de la moitié des alertes sont inutiles** ({fp} sur {vp + fp}). C'est voulu : une inspection inutile coûte 4 fois moins cher qu'une panne ratée.
    - **Gain mesuré sur le test** : coût de {cout_test}, contre {cout_tous} si on inspecte tout et {cout_rien} si on ne fait rien.
    - **Ce n'est pas de la prédiction parfaite** : le signal des capteurs est faible, le modèle sert à **classer les bus par priorité d'inspection**, pas à garantir une panne.
    """)
    return


@app.cell(hide_code=True)
def _(ap_ic, mesures, mo, y_test):
    mo.md(f"""
    ## Limites et recommandations

    **Limites**
    - Test de {len(y_test)} bus seulement : l'AP est connu à plus ou moins {(ap_ic[1] - ap_ic[0]) / 2:.2f} environ. L'AP du test ({mesures['AP']:.2f}) est plus haut que celui des examens blancs, mais dans cet intervalle : ce n'est pas une amélioration prouvée.
    - Réglages des modèles fixés à l'avance, non optimisés. Une recherche systématique pourrait aider la forêt ou le KNN, sans garantie de battre le modèle simple.
    - Séparation aléatoire. En réalité on prédit l'avenir : une séparation par date serait plus exigeante.
    - Les coûts 8 et 2 viennent de l'énoncé. Le seuil dépend directement de leur rapport : si la maintenance mesure d'autres coûts, il faut recalculer le seuil.
    - Données synthétiques : aucune conclusion sur une vraie flotte, et seulement des associations, pas des causes.

    **Recommandations**
    - Utiliser le score pour **classer** les bus à inspecter en priorité, plutôt que comme verdict absolu.
    - Recalculer le seuil si les coûts réels changent (tableau coût-seuil fourni).
    - Vérifier à la source que `alertes_tableau_7j` et `incidents_30j` s'arrêtent bien à la date du contrôle.
    """)
    return


if __name__ == "__main__":
    app.run()
