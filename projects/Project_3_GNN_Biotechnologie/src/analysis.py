"""Analyse exploratoire du dataset et comparaison des modeles.

Ce fichier LIT les resultats sauvegardes (results/*_auc.csv via evaluate.load_results) :
plus aucune AUC n'est ecrite a la main dans le code.

    python analysis.py          # stats par tache, distribution des scaffolds, comparaison

Fonctions :
    task_statistics(data)            stats par tache (taille, desequilibre, concentration)
    eda_table(data, results)         stats + AUC de chaque modele evalue (jointure par tache)
    scaffold_distribution(data)      distribution des molecules par scaffold (+ figure)
    correlation_heatmap(df)          heatmap de correlation d'un tableau numerique
    plot_comparison(results)         AUC par tache, tous modeles cote a cote
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sauvegarde sans affichage
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG_DIR
from dataset import TASK_NAMES, Data
from evaluate import load_results, per_task_table, summarize


# ======================================================================= tableaux
def task_statistics(data) -> pd.DataFrame:
    """Une ligne par tache : taille du jeu annote, desequilibre et concentration des
    positifs par famille de scaffold.

    n_annotated, annotated_share (%), n_pos, pos_rate (%),
    n_scaffolds_pos      nombre de familles distinctes contenant au moins un positif,
    top3_share (%)       part des POSITIFS qui tombent dans les 3 familles qui en
                         contiennent le plus (100 % = tous dans 3 familles)."""
    Y, n = data.labels, len(data.df)
    rows = []
    for t, name in enumerate(TASK_NAMES):
        y = Y[:, t]
        n_ann = int((~np.isnan(y)).sum())
        pos = np.where(y == 1)[0]
        pos_per_family = Counter(data.scaffolds[i] for i in pos)
        top3 = sum(c for _, c in pos_per_family.most_common(3))
        rows.append(
            {
                "task": name,
                "n_annotated": n_ann,
                "annotated_share (%)": round(100 * n_ann / n, 1),
                "n_pos": len(pos),
                "pos_rate (%)": round(100 * len(pos) / max(n_ann, 1), 2),
                "n_scaffolds_pos": len(pos_per_family),
                "top3_share (%)": round(100 * top3 / len(pos), 1) if len(pos) else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("task")


def eda_table(data, results=None, subset="test") -> pd.DataFrame:
    """task_statistics + une colonne AUC par modele evalue (lue dans `results`, le tableau
    long d'evaluate.py ; None = pas de colonnes AUC). Les AUC sont des moyennes sur les seeds."""
    table = task_statistics(data)
    if results is not None:
        auc = per_task_table(results, subset)
        auc.columns = [f"AUC_{m}_{v}_{s}" for m, v, s in auc.columns]
        table = table.join(auc)
    return table


# ======================================================================== figures
def scaffold_distribution(data, out=None) -> dict:
    """Distribution des molecules par scaffold. Retourne un dict de statistiques et ecrit
    une figure a double volet :
      - gauche : histogramme des tailles de familles (echelle log),
      - droite : courbe de Pareto (part cumulee des molecules selon les k plus grosses familles)."""
    sizes = np.array([len(g) for g in data.scaffold_groups])
    n = len(data.df)
    stats = {
        "n_molecules": n,
        "n_scaffolds": len(sizes),
        "mean_family_size": float(sizes.mean()),
        "median_family_size": float(np.median(sizes)),
        "max_family_size": int(sizes.max()),
        "n_singletons": int((sizes == 1).sum()),  # familles d'UNE molecule
        "top10_share": float(np.sort(sizes)[-10:].sum() / n),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.hist(np.log10(sizes), bins=40, color="#4C72B0", edgecolor="white")
    ax1.set_xlabel("log10(taille de la famille)")
    ax1.set_ylabel("Nombre de familles")
    ax1.set_title(f"{stats['n_scaffolds']} familles de scaffolds")
    ax1.axvline(np.log10(np.median(sizes)), color="red", linestyle="--",
                label=f"mediane = {stats['median_family_size']:.0f}")
    ax1.legend()

    cumul = np.cumsum(np.sort(sizes)[::-1]) / n
    ax2.plot(np.arange(1, len(sizes) + 1), cumul, color="#C44E52")
    ax2.axhline(0.8, color="gray", linestyle=":", label="80% des molecules")
    ax2.set_xlabel("k plus grosses familles")
    ax2.set_ylabel("Part cumulee des molecules")
    ax2.set_title("Courbe de Pareto : concentration du dataset")
    ax2.legend()

    fig.suptitle("Distribution des molecules par scaffold (Tox21)")
    fig.tight_layout()
    out = Path(out) if out is not None else FIG_DIR / "scaffold_distribution.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardee : {out}")
    return stats


def correlation_heatmap(df, title="Matrice de correlation", out=None) -> Path:
    """Heatmap de correlation (RdBu), divergente autour de 0 : rouge = correlation positive,
    bleu = negative. Ne regarde que les colonnes numeriques. Avec 12 taches, les
    correlations sont tres instables : a lire comme une indication, pas une preuve."""
    corr = df.corr(numeric_only=True)
    labels = list(corr.columns)

    fig, ax = plt.subplots(figsize=(2 + 0.6 * len(labels), 1.5 + 0.5 * len(labels)))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.iloc[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, label="Correlation de Pearson", shrink=0.8)
    ax.set_title(title)
    fig.tight_layout()
    out = Path(out) if out is not None else FIG_DIR / "correlation_heatmap.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardee : {out}")
    return out


def plot_comparison(results, subset="test", out=None) -> Path:
    """AUC par tache (moyenne sur les seeds), un groupe de barres par configuration
    (modele, variante, split) evaluee dans `results`."""
    table = per_task_table(results, subset)
    table.columns = [f"{m} ({v}, {s})" for m, v, s in table.columns]

    fig, ax = plt.subplots(figsize=(9, 0.55 * len(table) + 2))
    table.plot(kind="barh", ax=ax, width=0.8)
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1)
    ax.set_xlabel(f"AUC ROC ({subset})")
    ax.set_title("Comparaison des modeles - AUC par tache")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = Path(out) if out is not None else FIG_DIR / f"comparison_{subset}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Figure sauvegardee : {out}")
    return out


# ============================================================================ main
if __name__ == "__main__":
    data = Data()
    print(f"\nNettoyage : {data.df_report}\n")

    try:
        results = load_results()
    except FileNotFoundError:
        results = None
        print("Pas de resultats dans results/ : lancez `python run.py train ...` d'abord.\n")

    table = eda_table(data, results)
    print(table.to_string())
    for k, v in scaffold_distribution(data).items():
        print(f"{k:>22} : {v}")

    if results is not None:
        print("\n" + summarize(results).to_string(index=False))
        plot_comparison(results, "test" if (results["subset"] == "test").any() else "val")
        correlation_heatmap(table, "Statistiques par tache et AUC")
