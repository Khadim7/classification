# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo", "polars", "numpy", "matplotlib", "scikit-learn"]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    layout_file="layouts/01_contrat_audit_nettoyage.slides.json",
)


@app.cell(hide_code=True)
def _():
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from sklearn.model_selection import train_test_split

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    DOSSIER = mo.notebook_dir() or Path()

    def table(df):
        entete = "| " + " | ".join(df.columns) + " |"
        ligne = "|" + ":---|" * df.width
        corps = ["| " + " | ".join(str(v) for v in r) + " |" for r in df.iter_rows()]
        return mo.md("\n".join([entete, ligne, *corps]))

    return DOSSIER, mo, np, pl, plt, table, train_test_split


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Prédire un retard de paiement de facture énergétique
    ## Partie 1 : contrat, audit, nettoyage et séparation des données

    Projet 07 : classification supervisée (données entièrement synthétiques)

    **Question métier.** Quels contrats relancer en priorité, avant qu'un retard de plus de 30 jours ne se produise ?
    La sortie du modèle sert à **prioriser une relance préventive**, jamais à sanctionner automatiquement.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Contrat de prédiction

    | Élément | Choix |
    |:---|:---|
    | Unité d'observation | Une facture d'un contrat (`contrat_id`), pour un mois donné |
    | Cible | `retard_paiement_30j` ; classe positive $y = 1$ : retard de plus de 30 jours |
    | Moment de la prédiction | À l'**émission de la facture**, avant tout rappel et avant l'échéance |
    | Variables de $X$ | zone, type de client, mode de paiement, montant, consommation, impayés sur 12 mois, retard moyen sur 6 mois, montant impayé, ancienneté |
    | Colonnes exclues | `contrat_id` (identifiant), `mois_facture` (audit), `rappel_envoye` (postérieur à la prédiction) |
    | Risque principal de fuite | Une information connue après l'émission (rappel, régularisation), ou une même facture présente dans deux jeux |
    | Métrique principale | **Average Precision** (aire sous la courbe précision-rappel) |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Pourquoi l'Average Precision ?

    La classe positive est rare et l'usage est un **classement** des contrats à relancer.
    L'exactitude serait trompeuse : répondre « jamais de retard » est juste environ 9 fois sur 10 et ne détecte rien.
    La décision finale est ensuite jugée par le coût métier (faux négatif = 6, faux positif = 1).
    """)
    return


@app.cell(hide_code=True)
def _(DOSSIER, pl):
    brut = pl.read_csv(DOSSIER / "P07_retard_paiement_energie_sale.csv", infer_schema_length=0)
    NUM = ["montant_facture_fcfa", "conso_kwh", "impayes_12m", "jours_retard_moy_6m",
           "montant_impaye_fcfa", "anciennete_contrat_mois"]
    return NUM, brut


@app.cell(hide_code=True)
def _(NUM, brut, mo, pl, table):
    _n_exacts = brut.height - brut.unique().height
    _manquants = pl.DataFrame({
        "colonne": brut.columns,
        "manquants": [brut[c].null_count() for c in brut.columns],
    }).filter(pl.col("manquants") > 0).with_columns(
        (100 * pl.col("manquants") / brut.height).round(1).alias("% des lignes")
    )
    _texte = pl.DataFrame({
        "colonne": NUM,
        "valeurs non numériques": [
            brut.filter(pl.col(c).is_not_null() & pl.col(c).cast(pl.Float64, strict=False).is_null()).height
            for c in NUM
        ],
    }).filter(pl.col("valeurs non numériques") > 0)
    mo.vstack([
        mo.md(f"""
    ## 2. Audit : vue d'ensemble

    **{brut.height} lignes**, {brut.width} colonnes, {brut["contrat_id"].n_unique()} contrats distincts,
    **{_n_exacts} doublons exacts**.
    """),
        mo.hstack([table(_manquants), table(_texte)], widths="equal", align="start"),
        mo.md("""
    Les montants et consommations contiennent du texte (`FCFA`, `kWh`, virgule décimale, suffixe `_corrige`).
    Un import direct les traiterait comme des chaînes de caractères. Les manquants restent limités (environ 3 % par colonne).
    """),
    ])
    return


@app.cell(hide_code=True)
def _(NUM, brut, pl):
    def en_nombre(c):
        return (pl.col(c).str.replace_all(r"(?i)fcfa|kwh|_corrige", "").str.strip_chars()
                .str.replace(",", ".").cast(pl.Float64, strict=False).fill_nan(None))

    converti = brut.with_columns([en_nombre(c) for c in NUM]).with_columns(
        pl.col("retard_paiement_30j").cast(pl.Int8)
    )
    return (converti,)


@app.cell(hide_code=True)
def _(converti, mo, np, plt):
    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.3), layout="constrained")
    for _ax, _c, _titre in zip(_axes, ["conso_kwh", "jours_retard_moy_6m", "montant_facture_fcfa"],
                               ["Consommation (kWh)", "Retard moyen sur 6 mois (jours)", "Montant (FCFA)"]):
        _v = converti[_c].drop_nulls().to_numpy()
        _ax.scatter(np.arange(len(_v)), _v, s=5, alpha=0.5)
        _ax.set_title(_titre)
        _ax.set_xlabel("ligne")
    _axes[0].set_yscale("symlog")
    mo.vstack([
        mo.md("## 2. Audit : plages de valeurs"),
        _fig,
        mo.md("""
    - **Consommation** : des valeurs à 99999 (code d'erreur) et à -50 (impossible). Échelle logarithmique sur ce graphique.
    - **Retard moyen** : des valeurs à -5 et à 400 jours, alors qu'une fenêtre de 6 mois compte au plus 183 jours.
    - **Montant** : une longue queue à droite, mais sans rupture nette. Ces montants élevés sont plausibles et sont **conservés**.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(converti, mo, plt):
    _n = converti["retard_paiement_30j"].value_counts().sort("retard_paiement_30j")
    _fig, _ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
    _barres = _ax.barh(["Pas de retard (0)", "Retard > 30 j (1)"], _n["count"].to_list(), color=["#9aa5b1", "#c0392b"])
    _ax.bar_label(_barres, padding=4)
    _ax.set_xlim(0, max(_n["count"].to_list()) * 1.12)
    _ax.set_title("Répartition de la cible (données brutes)")
    mo.vstack([
        mo.md("## 2. Audit : la cible"),
        _fig,
        mo.md(f"""
    La cible ne contient que 0 et 1, sans manquant. La classe positive représente
    **{converti["retard_paiement_30j"].mean():.1%}** des lignes : le problème est **déséquilibré**.
    Conséquences : séparation stratifiée, métrique centrée sur la classe positive et seuil de décision différent de 0,5.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(brut, converti, pl):
    _modes = {"prélèvement": "prelevement", "momo": "mobilemoney", "mobile money": "mobilemoney", "bank": "banque"}
    _conso_ok = pl.col("conso_kwh").is_between(0, 10000)
    _retard_ok = pl.col("jours_retard_moy_6m").is_between(0, 183)

    compte = {
        "conso": converti.filter(pl.col("conso_kwh").is_not_null() & ~_conso_ok).height,
        "retard": converti.filter(pl.col("jours_retard_moy_6m").is_not_null() & ~_retard_ok).height,
    }

    # Dates : le mois de facturation est toujours daté du 1er. Une date "2025-01-05"
    # correspond donc à une inversion jour/mois (mai 2025).
    _iso = pl.col("mois_facture").str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False)
    _inverse = (_iso.dt.month() == 1) & (_iso.dt.day() > 1)
    compte["dates_inversees"] = converti.filter(_inverse).height
    compte["dates_invalides"] = converti.filter(_iso.is_null()).height

    normalise = converti.with_columns(
        pl.when(_conso_ok).then("conso_kwh").alias("conso_kwh"),
        pl.when(_retard_ok).then("jours_retard_moy_6m").alias("jours_retard_moy_6m"),
        pl.col("mode_paiement").str.to_lowercase().replace(_modes).fill_null("inconnu"),
        pl.when(_inverse).then(pl.date(_iso.dt.year(), _iso.dt.day(), 1)).otherwise(_iso).alias("mois_facture"),
    )
    propre = normalise.unique(maintain_order=True)
    compte["doublons_exacts"] = brut.height - brut.unique().height
    compte["supprimees"] = converti.height - propre.height
    return compte, propre


@app.cell(hide_code=True)
def _(compte, mo):
    mo.md(f"""
    ## 3. Nettoyage : règles appliquées

    | Anomalie | Règle | Justification | Effet |
    |:---|:---|:---|:---|
    | Texte dans les nombres | Retrait de `FCFA`, `kWh`, `_corrige` ; virgule en point | Même information, autre écriture | conversion en nombres |
    | Consommation < 0 ou > 10 000 | Remplacée par « manquant » | Impossible physiquement ou code d'erreur | {compte["conso"]} valeurs |
    | Retard moyen < 0 ou > 183 j | Remplacée par « manquant » | Hors de la fenêtre de 6 mois | {compte["retard"]} valeurs |
    | Jour et mois inversés | Remise au 1er du bon mois | Toutes les autres dates sont au 1er du mois | {compte["dates_inversees"]} dates |
    | Dates impossibles | « manquant » | Aucune reconstruction fiable | {compte["dates_invalides"]} dates |
    | Mode de paiement | Minuscules et regroupement des synonymes ; vide = `inconnu` | Mêmes modalités écrites différemment | 4 modes + `inconnu` |
    | Doublons | Suppression après normalisation | Une facture ne doit compter qu'une fois | **{compte["supprimees"]} lignes** |
    """)
    return


@app.cell(hide_code=True)
def _(compte, mo, propre):
    mo.md(f"""
    ## 3. Nettoyage : bilan

    Les {compte["supprimees"]} lignes supprimées se répartissent en {compte["doublons_exacts"]} doublons exacts et
    {compte["supprimees"] - compte["doublons_exacts"]} copies marquées `_corrige`, identiques une fois le suffixe retiré.

    **Résultat : {propre.height} lignes pour {propre["contrat_id"].n_unique()} contrats**, soit une ligne par contrat.
    Aucune imputation statistique ici : elle sera apprise sur le seul jeu d'apprentissage, dans le `Pipeline`.
    """)
    return


@app.cell(hide_code=True)
def _(brut, mo, pl, table):
    _modes = {"prélèvement": "prelevement", "momo": "mobilemoney", "mobile money": "mobilemoney", "bank": "banque"}
    _g = (brut.select(pl.col("mode_paiement").fill_null("(vide)").alias("brut"))
          .with_columns(pl.col("brut").str.to_lowercase().replace(_modes).replace("(vide)", "inconnu").alias("modalité"))
          .group_by("modalité")
          .agg(pl.col("brut").unique().sort().str.join(", ").alias("écritures trouvées"),
               pl.len().alias("lignes brutes"))
          .sort("lignes brutes", descending=True))
    mo.vstack([
        mo.md("## 3. Nettoyage : exemple du mode de paiement"),
        table(_g),
        mo.md(f"**{brut['mode_paiement'].drop_nulls().n_unique()} écritures** différentes ramenées à "
              f"**4 modes de paiement**, plus `inconnu` pour les valeurs vides."),
    ])
    return


@app.cell(hide_code=True)
def _(NUM, np, pl, propre, train_test_split):
    _y = propre["retard_paiement_30j"].to_numpy()
    _idx = np.arange(propre.height)
    _train, _reste = train_test_split(_idx, test_size=0.4, stratify=_y, random_state=42)
    _val, _test = train_test_split(_reste, test_size=0.5, stratify=_y[_reste], random_state=42)
    _jeu = np.full(propre.height, "train", dtype=object)
    _jeu[_val] = "validation"
    _jeu[_test] = "test"
    final = propre.with_columns(pl.Series("jeu", _jeu.tolist()))
    resume = final.group_by("jeu").agg(
        pl.len().alias("lignes"),
        pl.col("retard_paiement_30j").sum().alias("retards"),
        (100 * pl.col("retard_paiement_30j").mean()).round(1).alias("% retards"),
    ).sort("lignes", "jeu", descending=[True, True])
    manquants_train = final.filter(pl.col("jeu") == "train").select(NUM).null_count()
    return final, resume


@app.cell(hide_code=True)
def _(final, mo, np, pl, plt):
    # Exploration sur le seul jeu d'apprentissage
    _tr = final.filter(pl.col("jeu") == "train")
    _fig, _axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    for _ax, _c, _titre in zip(_axes, ["impayes_12m", "type_client", "jours_retard_moy_6m"],
                               ["Nombre d'impayés sur 12 mois", "Type de client", "Retard moyen sur 6 mois"]):
        if _c == "jours_retard_moy_6m":
            _d = _tr.drop_nulls(_c)
            _ax.boxplot([_d.filter(pl.col("retard_paiement_30j") == k)[_c].to_numpy() for k in (0, 1)],
                        tick_labels=["pas de retard", "retard"], showfliers=False)
            _ax.set_ylabel("jours")
        else:
            _expr = pl.col(_c).cast(pl.Int64).clip(upper_bound=3) if _c == "impayes_12m" else pl.col(_c)
            _g = _tr.group_by(_expr.alias("g")).agg(pl.col("retard_paiement_30j").mean().alias("taux"), pl.len()).sort("g")
            _labels = [("3 et plus" if _c == "impayes_12m" and v == 3 else str(v)) for v in _g["g"]]
            _b = _ax.bar([f"{l}\n(n={n})" for l, n in zip(_labels, _g["len"])], 100 * np.array(_g["taux"]))
            _ax.bar_label(_b, fmt="%.1f %%", padding=2)
            _ax.set_ylabel("% de retards")
            _ax.margins(y=0.15)
        _ax.set_title(_titre)
    mo.vstack([
        mo.md("## Exploration (jeu d'apprentissage uniquement)"),
        _fig,
        mo.md("""
    Le taux de retard augmente de 0 à 2 impayés (il redescend pour « 3 et plus », groupe plus petit), et les contrats en retard ont un historique
    de retard un peu plus élevé. Les écarts restent **modestes** et les distributions se recouvrent largement :
    il faut s'attendre à un modèle de performance limitée. Ce sont des associations, pas des causes.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(DOSSIER, final, mo, resume, table):
    final.write_csv(DOSSIER / "P07_retard_paiement_propre.csv")
    mo.vstack([
        mo.md("## 4. Séparation apprentissage / validation / test (60 / 20 / 20)"),
        table(resume),
        mo.md("""
    | Jeu | Rôle |
    |:---|:---|
    | train | imputation, encodage, apprentissage et comparaison des modèles (validation croisée) |
    | validation | choix du seuil de décision |
    | test | évaluation finale, une seule fois |

    - Séparation **stratifiée** : la proportion de retards est la même dans les trois jeux.
    - Doublons supprimés **avant** le partage : aucune facture ne peut se trouver dans deux jeux.
    - Le fichier nettoyé, avec la colonne `jeu`, est exporté dans `P07_retard_paiement_propre.csv`.
    """),
    ])
    return


if __name__ == "__main__":
    app.run()
