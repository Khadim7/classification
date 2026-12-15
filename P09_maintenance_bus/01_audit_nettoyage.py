import marimo

__generated_with = "0.23.0"
app = marimo.App(
    width="medium",
    layout_file="layouts/01_audit_nettoyage.slides.json",
)


@app.cell(hide_code=True)
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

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

    def md_table(df):
        """DataFrame -> tableau markdown (rendu statique, lisible en présentation)."""
        lignes = ["| " + " | ".join(map(str, df.columns)) + " |"]
        lignes.append("|" + "|".join("---" for _ in df.columns) + "|")
        for _, r in df.iterrows():
            lignes.append("| " + " | ".join(map(str, r.values)) + " |")
        return "\n".join(lignes)

    return BLEU, GRIS, ORANGE, md_table, mo, np, pd, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Projet 09 : prédire l'immobilisation d'un bus sous 14 jours

    **Partie 1 sur 2 : contrat de prédiction, audit et nettoyage des données**

    Apprentissage supervisé, classification binaire.
    Jeu de données entièrement synthétique, volontairement dégradé.

    Partie 2 : comparaison des modèles, seuil de décision, évaluation sur le test.
    """)
    return


@app.cell(hide_code=True)
def _(md_table, mo, pd):
    _contrat = pd.DataFrame(
        {
            "Élément": [
                "Unité d'observation",
                "Cible",
                "Classe positive",
                "Moment de la prédiction",
                "Variables autorisées (X)",
                "Colonnes exclues",
            ],
            "Choix": [
                "Un contrôle d'un bus à une date donnée",
                "`immobilisation_14j`",
                "1 : bus immobilisé dans les 14 jours suivant le contrôle",
                "Au moment du contrôle (`date_controle`)",
                "Dépôt, type, âge, km total, km depuis maintenance, consommation, température, pression d'huile, vibrations, alertes 7 j, incidents 30 j",
                "`bus_id`, `date_controle`, `immobilisation_14j`",
            ],
            "Justification": [
                "Une ligne = une décision de maintenance à prendre",
                "Événement que la maintenance préventive cherche à éviter",
                "Les erreurs coûtent cher sur cette classe (FN = 8, FP = 2)",
                "On ne doit connaître que ce qui existe à cet instant",
                "Mesures du bus au contrôle ; fenêtres 7 j et 30 j qui se terminent au contrôle",
                "Identifiant sans pouvoir de généralisation ; date réservée à l'audit ; cible",
            ],
        }
    )
    mo.md("## Contrat de prédiction\n\n" + md_table(_contrat))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Risque de fuite et métrique retenue

    **Risque principal de fuite de données**

    - Calculer médiane, moyenne ou écart type sur tout le jeu avant la séparation : le test influencerait le prétraitement.
      Toutes ces statistiques seront apprises sur le train, dans un `Pipeline`.
    - Les doublons doivent être supprimés avant la séparation, sinon un même contrôle peut se retrouver dans le train et dans le test.
    - `alertes_tableau_7j` et `incidents_30j` doivent se terminer au contrôle. C'est une hypothèse sur la source, non vérifiable dans le fichier.

    **Métrique principale : la précision moyenne (AP)**

    - Elle résume la courbe précision-rappel : à chaque niveau de rappel, la part de vrais positifs parmi les bus signalés (dénominateur : bus signalés).
    - Elle ignore les vrais négatifs, nombreux ici, contrairement à la ROC-AUC qui peut paraître flatteuse.
    - Le seuil de décision sera choisi ensuite avec le coût métier (FN = 8, FP = 2).
    """)
    return


@app.cell
def _(mo, pd):
    brut = pd.read_csv(mo.notebook_dir() / "data" / "P09_maintenance_bus_sale.csv")
    return (brut,)


@app.cell(hide_code=True)
def _(brut, mo):
    mo.md(f"""
    ## Le fichier brut

    **{len(brut)} lignes, {brut.shape[1]} colonnes.** Aperçu des premières lignes ci-dessous.

    Deux colonnes numériques sont lues comme du texte (`kilometrage_total` et `pression_huile_bar`),
    ce qui annonce des unités collées aux valeurs.
    """)
    return


@app.cell
def _(brut):
    brut.head(6)
    return


@app.cell
def _(brut, md_table, mo, pd):
    _canon = {"Diesel", "Hybride", "Electrique"}
    km_brut = pd.to_numeric(
        brut["kilometrage_total"].str.replace(" km", "", regex=False), errors="coerce"
    )
    pression_brute = pd.to_numeric(
        brut["pression_huile_bar"]
        .str.replace(" bar", "", regex=False)
        .str.replace(",", ".", regex=False),
        errors="coerce",
    )
    _dates = pd.to_datetime(brut["date_controle"], errors="coerce")
    _constats = pd.DataFrame(
        [
            ("Doublons exacts", "toutes", int(brut.duplicated().sum())),
            (
                "Même bus, même date, valeurs différentes",
                "`bus_id`, `date_controle`",
                int(brut.duplicated(["bus_id", "date_controle"]).sum() - brut.duplicated().sum()),
            ),
            ("Libellé de type non canonique", "`type_bus`", int((~brut["type_bus"].isin(_canon)).sum())),
            ("Unité collée (suffixe km)", "`kilometrage_total`", int(brut["kilometrage_total"].str.contains("km").sum())),
            (
                "Unité ou virgule décimale",
                "`pression_huile_bar`",
                int(brut["pression_huile_bar"].str.contains("bar|,", na=False).sum()),
            ),
            ("Kilométrage impossible (négatif ou > 1 000 000)", "`kilometrage_total`", int(((km_brut <= 0) | (km_brut > 1e6)).sum())),
            ("Pression impossible (négative ou > 10 bar)", "`pression_huile_bar`", int(((pression_brute <= 0) | (pression_brute > 10)).sum())),
            ("Température impossible (hors 30-130 °C)", "`temperature_moteur_c`", int(((brut["temperature_moteur_c"] < 30) | (brut["temperature_moteur_c"] > 130)).sum())),
            ("Km depuis maintenance > km total", "deux colonnes km", int((brut["km_depuis_maintenance"] > km_brut).sum())),
            ("Date illisible", "`date_controle`", int(_dates.isna().sum())),
            (
                "Valeurs manquantes",
                "conso, pression, vibrations",
                f"{int(brut['conso_l_100km'].isna().sum())}, {int(brut['pression_huile_bar'].isna().sum())}, {int(brut['vibrations_mm_s'].isna().sum())}",
            ),
        ],
        columns=["Constat", "Colonne", "Lignes (brut)"],
    )
    mo.md("## Audit : ce que contient réellement le fichier\n\n" + md_table(_constats))
    return km_brut, pression_brute


@app.cell
def _(BLEU, GRIS, ORANGE, brut, km_brut, mo, plt, pression_brute):
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.6))
    _specs = [
        (km_brut, "Kilométrage total (km)", (0, 1e6), 40),
        (pression_brute, "Pression d'huile (bar)", (0.5, 10), 40),
        (brut["temperature_moteur_c"], "Température moteur (°C)", (30, 130), 40),
    ]
    for _ax, (_x, _titre, (_lo, _hi), _bins) in zip(_axes, _specs):
        _ax.hist(_x.dropna(), bins=_bins, color=BLEU)
        _ax.axvline(_lo, color=ORANGE, ls="--")
        _ax.axvline(_hi, color=ORANGE, ls="--")
        _ax.set_title(_titre)
        _ax.set_yscale("log")
    _axes[0].set_ylabel("Effectif (échelle log)")
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md("## Valeurs techniquement impossibles"),
            _fig,
            mo.md(
                "Les pointillés orange sont les bornes de plausibilité fixées a priori (physique du véhicule), "
                "non estimées sur les données. Les valeurs isolées hors bornes (-1000 et 3 000 000 km, -1 et 20 bar, "
                "10 et 200 °C) ressemblent à des codes d'erreur de saisie, pas à des mesures extrêmes."
            ),
        ]
    )
    return


@app.cell
def _(brut, np, pd):
    _d = brut.copy()
    journal = []

    # 1. Doublons : on garde la première occurrence de chaque (bus, date)
    _n_exact = int(_d.duplicated().sum())
    _n_cle = int(_d.duplicated(["bus_id", "date_controle"]).sum())
    _d = _d.drop_duplicates(["bus_id", "date_controle"], keep="first")
    journal.append(("Doublons (même bus, même date)", f"{_n_cle} dont {_n_exact} exacts", "Suppression, 1re occurrence conservée"))

    # 2. Types de bus
    _types = {
        "diesel": "Diesel",
        "hybride": "Hybride",
        "hybrid": "Hybride",
        "electrique": "Electrique",
        "électrique": "Electrique",
        "ev": "Electrique",
    }
    _avant = _d["type_bus"].copy()
    _d["type_bus"] = _d["type_bus"].str.strip().str.lower().map(_types)
    journal.append(("Libellés de `type_bus` harmonisés (9 vers 3)", int((_avant != _d["type_bus"]).sum()), "Table de correspondance explicite"))

    # 3. Unités : texte vers nombre
    _n_km = int(_d["kilometrage_total"].str.contains("km").sum())
    _n_bar = int(_d["pression_huile_bar"].str.contains("bar|,", na=False).sum())
    _d["kilometrage_total"] = pd.to_numeric(
        _d["kilometrage_total"].str.replace(" km", "", regex=False)
    )
    _d["pression_huile_bar"] = pd.to_numeric(
        _d["pression_huile_bar"].str.replace(" bar", "", regex=False).str.replace(",", ".", regex=False)
    )
    journal.append(("Suffixe ' km' (km total)", _n_km, "Conversion en float, valeur inchangée"))
    journal.append(("Suffixe ' bar' ou virgule décimale (pression)", _n_bar, "Conversion en float, valeur inchangée"))

    # 4. Valeurs impossibles -> NaN (bornes physiques fixées a priori)
    _regles = [
        ("kilometrage_total", "Km total <= 0 ou > 1 000 000", lambda s: (s <= 0) | (s > 1e6)),
        ("pression_huile_bar", "Pression <= 0 ou > 10 bar", lambda s: (s <= 0) | (s > 10)),
        ("temperature_moteur_c", "Température < 30 ou > 130 °C", lambda s: (s < 30) | (s > 130)),
    ]
    for _col, _txt, _f in _regles:
        _m = _f(_d[_col])
        _d.loc[_m, _col] = np.nan
        journal.append((_txt, int(_m.sum()), "Mise à NaN, ligne conservée"))

    # 5. Cohérence entre les deux colonnes de kilométrage
    _m = _d["km_depuis_maintenance"] > _d["kilometrage_total"]
    _d.loc[_m, "kilometrage_total"] = np.nan
    journal.append(("Km depuis maintenance > km total", int(_m.sum()), "Km total mis à NaN (il ne peut être inférieur)"))

    # 6. Dates
    _d["date_controle"] = pd.to_datetime(_d["date_controle"], errors="coerce")
    journal.append(("Dates illisibles (31/02, texte)", int(_d["date_controle"].isna().sum()), "NaT, colonne réservée à l'audit"))

    propre = _d.reset_index(drop=True)
    journal = pd.DataFrame(journal, columns=["Règle", "Lignes concernées", "Action"])
    return journal, propre


@app.cell(hide_code=True)
def _(brut, journal, md_table, mo, propre):
    mo.md(
        "## Nettoyage : journal des règles\n\n"
        + md_table(journal)
        + f"\n\n**{len(brut)} lignes avant, {len(propre)} après.** Seuls les doublons sont supprimés ({len(brut) - len(propre)} lignes). "
        "Aucune imputation ici : les valeurs manquantes seront imputées dans le `Pipeline`, avec la médiane du train uniquement."
    )
    return


@app.cell
def _(BLEU, mo, plt, propre):
    _na = propre.drop(columns="date_controle").isna().sum()
    _na = _na[_na > 0].sort_values()
    _fig, _ax = plt.subplots(figsize=(7, 3))
    _ax.barh(_na.index, _na.values, color=BLEU)
    for _i, _v in enumerate(_na.values):
        _ax.text(_v + 0.5, _i, f"{_v} ({_v / len(propre):.1%})", va="center")
    _ax.set_xlim(0, _na.max() * 1.3)
    _ax.set_xlabel("Valeurs manquantes après nettoyage")
    _ax.grid(axis="y", visible=False)
    _fig.tight_layout()
    mo.hstack(
        [
            _fig,
            mo.md(
                f"**Après nettoyage**, {len(_na)} colonnes ont des manquants, au plus {_na.max()} lignes "
                f"({_na.max() / len(propre):.1%}). C'est peu : la médiane du train suffira, sans supprimer de ligne."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return


@app.cell
def _(BLEU, GRIS, ORANGE, mo, plt, propre):
    _y = propre["immobilisation_14j"]
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1, 2, 2]})
    _axes[0].bar(["0", "1"], _y.value_counts().sort_index().values, color=[GRIS, ORANGE])
    for _i, _v in enumerate(_y.value_counts().sort_index().values):
        _axes[0].text(_i, _v + 10, str(_v), ha="center")
    _axes[0].set_title("Cible")
    for _ax, _col in zip(_axes[1:], ["depot", "type_bus"]):
        _g = propre.groupby(_col)["immobilisation_14j"].agg(["mean", "size"]).sort_values("mean")
        _ax.barh(_g.index, _g["mean"], color=BLEU)
        for _i, (_m, _n) in enumerate(zip(_g["mean"], _g["size"])):
            _ax.text(_m + 0.005, _i, f"{_m:.0%} (n={_n})", va="center")
        _ax.axvline(_y.mean(), color=ORANGE, ls="--")
        _ax.set_xlim(0, 0.6)
        _ax.set_title(f"Taux d'immobilisation par {_col}")
        _ax.grid(axis="y", visible=False)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md("## La cible et les groupes"),
            _fig,
            mo.md(
                f"**{_y.sum()} bus immobilisés sur {len(_y)} ({_y.mean():.1%}).** Déséquilibre modéré : on garde l'accuracy de côté. "
                "Les taux par dépôt et par type varient peu autour de la moyenne (pointillé orange) "
                "avec des effectifs d'environ 360 par dépôt et de 300 à 800 par type : ces écarts de quelques points ne sont pas assez nets pour conclure."
            ),
        ]
    )
    return


@app.cell
def _(BLEU, mo, plt, propre):
    _num = [
        "age_annees",
        "vibrations_mm_s",
        "alertes_tableau_7j",
        "incidents_30j",
        "km_depuis_maintenance",
        "temperature_moteur_c",
        "conso_l_100km",
        "pression_huile_bar",
        "kilometrage_total",
    ]
    corr = propre[_num].corrwith(propre["immobilisation_14j"], method="spearman").sort_values()
    _fig, _ax = plt.subplots(figsize=(7, 4))
    _ax.barh(corr.index, corr.values, color=BLEU)
    _ax.axvline(0, color="black", lw=0.8)
    _ax.set_xlabel("Corrélation de Spearman avec la cible")
    _ax.grid(axis="y", visible=False)
    _fig.tight_layout()
    _top = corr.sort_values(ascending=False).head(4)
    mo.hstack(
        [
            _fig,
            mo.md(
                "**Signal univarié, avant tout modèle.**\n\n"
                f"Les quatre variables les plus liées à la cible sont `{_top.index[0]}` ({_top.iloc[0]:.2f}), "
                f"`{_top.index[1]}` ({_top.iloc[1]:.2f}), `{_top.index[2]}` ({_top.iloc[2]:.2f}) et "
                f"`{_top.index[3]}` ({_top.iloc[3]:.2f}).\n\n"
                "Consommation, pression d'huile et kilométrage total sont presque sans lien avec la cible.\n\n"
                "Ce sont des associations prédictives. Elles n'indiquent pas ce qui cause une immobilisation."
            ),
        ],
        widths=[3, 2],
        align="center",
    )
    return (corr,)


@app.cell
def _(BLEU, ORANGE, corr, mo, plt, propre):
    _vars = list(corr.sort_values(ascending=False).index[:3])
    _fig, _axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for _ax, _v in zip(_axes, _vars):
        _data = [propre.loc[propre["immobilisation_14j"] == _c, _v].dropna() for _c in (0, 1)]
        _bp = _ax.boxplot(_data, tick_labels=["Pas d'immobilisation", "Immobilisé"], showfliers=False, patch_artist=True)
        for _patch, _c in zip(_bp["boxes"], [BLEU, ORANGE]):
            _patch.set_facecolor(_c)
            _patch.set_alpha(0.7)
        _ax.set_title(_v)
        _ax.grid(axis="x", visible=False)
    _fig.tight_layout()
    mo.vstack(
        [
            mo.md("## Les trois variables les plus liées à la cible"),
            _fig,
            mo.md(
                "Les distributions se chevauchent largement : aucune variable ne sépare les deux classes à elle seule. "
                "On peut donc s'attendre à un score modéré, et à un gain limité d'un modèle complexe par rapport à un modèle linéaire."
            ),
        ]
    )
    return


@app.cell
def _(mo, propre):
    _sortie = mo.notebook_dir() / "data" / "P09_maintenance_bus_propre.csv"
    propre.to_csv(_sortie, index=False)
    mo.md(f"""
    ## Bilan et suite

    - Fichier nettoyé : `{_sortie.name}`, **{len(propre)} lignes**, {propre.shape[1]} colonnes, une ligne par bus.
    - Chaque correction est tracée dans le journal ; les valeurs impossibles sont mises à NaN plutôt que remplacées.
    - Les manquants restent à imputer : cette étape appartient au `Pipeline` du notebook 2, pour que la médiane vienne du train.
    - Limite connue : l'âge et le kilométrage total sont peu cohérents entre eux (certains bus ont plus de 150 000 km par an). Aucune règle objective ne permet de corriger, on le signale sans y toucher.

    **Notebook 2 : séparation train/test, comparaison des modèles, seuil de décision, évaluation finale.**
    """)
    return


if __name__ == "__main__":
    app.run()
