"""Analyse exploratoire (EDA) de Tox21 + comparaison des modeles.

    python analysis.py                    # EDA complete : points d'attention, tableaux, figures, rapport
    python analysis.py --no-figures       # tableaux + rapport seulement
    python analysis.py --seed 1           # seed utilise pour les splits analyses

Sorties : figures dans results/figures/, tableaux CSV + `eda_report.md` dans results/eda/.
Rien n'est ecrit a la main : tous les chiffres (et les "points d'attention") sont calcules sur
les donnees. La comparaison des modeles LIT les resultats sauvegardes (evaluate.load_results).

Ce que l'EDA met en avant (ce qui change vraiment la facon d'entrainer et d'evaluer) :
  1. labels MANQUANTS (la matrice molecules x taches est creuse) -> loss masquee, AUC sur
     des sous-ensembles differents selon la tache,
  2. DESEQUILIBRE des classes et nombre de positifs par tache dans val/test -> bruit de l'AUC,
  3. structure en SCAFFOLDS (familles, singletons, famille "acyclique") -> ce que mesure le split,
  4. nouveaute reelle du test (similarite au train) et FUITES possibles (stereo-isomeres),
  5. composition chimique (sels, metaux, ions) non nettoyee, et effet sur les taux de positifs,
  6. correlation entre taches (interet du multitache) et plancher des descripteurs triviaux.

Fonctions (tableaux) :
    molecule_properties(data)              descripteurs simples par molecule (+ scaffold sans stereo)
    task_statistics(data)                  stats par tache (taille, desequilibre, concentration)
    label_structure(data)                  manquants, positifs par molecule, correlation des labels
    scaffold_stats(data)                   familles de scaffolds (taille, singletons, famille vide)
    subgroup_rates(data, props)            taux de positifs par sous-groupe chimique
    descriptor_baselines(data, props)      AUC de descripteurs triviaux (MW, logP, ...) par tache
    split_report(data, props, split, seed) composition d'un split + similarite test/train
    auc_noise(report)                      erreur-type theorique de l'AUC test par tache
    key_findings(...)                      liste de points d'attention calcules
    eda_table(data, results)               stats + AUC de chaque modele evalue
Fonctions (figures) :
    plot_task_overview, plot_label_structure, plot_properties, plot_subgroup_rates,
    plot_split_comparison, scaffold_distribution, correlation_heatmap, plot_comparison
    run_eda(data, results)                 enchaine tout et ecrit le rapport
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sauvegarde sans affichage
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from config import DEFAULT_SPLIT, FIG_DIR, RESULTS_DIR, SPLITS
from dataset import TASK_NAMES, Data
from evaluate import load_results, masked_auc, per_task_table, summarize

EDA_DIR = RESULTS_DIR / "eda"
COMMON_ELEMENTS = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}  # H C N O F P S Cl Br I
DISSIMILAR = 0.4    # Tanimoto ECFP4 en dessous duquel une molecule est "structurellement differente"
MIN_TEST_POS = 20   # en dessous, l'AUC d'une tache est tres bruitee (voir auc_noise)
ASSUMED_AUC = 0.78  # AUC supposee pour le calcul d'erreur-type (ordre de grandeur des modeles)

# noms des sous-groupes (partages entre subgroup_rates, key_findings et les figures)
G_ALL, G_FRAG, G_UNUSUAL = "tous", "multi-fragments (sels, melanges)", "element inhabituel (metaux...)"
G_NOC, G_ION, G_ACYC, G_CYC = "sans carbone", "ion (charge nette)", "acyclique (scaffold vide)", "cyclique"


def _save(fig, out, default) -> Path:
    out = Path(out) if out is not None else default
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure sauvegardee : {out}")
    return out


# ================================================================ proprietes par molecule
def molecule_properties(data) -> pd.DataFrame:
    """Une ligne par molecule (alignee avec data.df) : descripteurs simples, composition,
    scaffold utilise par les splits (`scaffold`, avec stereochimie) et sa version SANS
    stereochimie (`scaffold_flat`) pour detecter les stereo-isomeres separes par le split."""
    rows = []
    for m, scaf in zip(data.mols, data.scaffolds):
        atoms = [a.GetAtomicNum() for a in m.GetAtoms()]
        rows.append(
            {
                "heavy_atoms": m.GetNumHeavyAtoms(),
                "mol_weight": Descriptors.MolWt(m),
                "logp": Crippen.MolLogP(m),
                "n_rings": rdMolDescriptors.CalcNumRings(m),
                "n_fragments": len(Chem.GetMolFrags(m)),
                "unusual_element": any(z not in COMMON_ELEMENTS for z in atoms),
                "no_carbon": 6 not in atoms,
                "charged_ion": Chem.GetFormalCharge(m) != 0,  # charge NETTE (le nitro ne compte pas)
                "acyclic": scaf == "",
                "scaffold": scaf,
                "scaffold_flat": Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m), isomericSmiles=False),
                "smiles_flat": Chem.MolToSmiles(m, isomericSmiles=False),
            }
        )
    props = pd.DataFrame(rows)
    props["family_size"] = props.groupby("scaffold")["scaffold"].transform("size")
    props["fp_bits"] = data.features.sum(axis=1)  # 0 = fingerprint vide (similarite nulle avec tout)
    return props


# ============================================================================= tableaux
def task_statistics(data) -> pd.DataFrame:
    """Une ligne par tache : taille du jeu annote, desequilibre et concentration des
    positifs par famille de scaffold.

    n_annotated, annotated_share (%), n_pos, pos_rate (%),
    n_scaffolds_pos      nombre de familles distinctes contenant au moins un positif,
    top3_share (%)       part des POSITIFS qui tombent dans les 3 familles qui en
                         contiennent le plus (100 % = tous dans 3 familles)."""
    from collections import Counter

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


def label_structure(data) -> dict:
    """Structure de la matrice de labels (n, 12).
    annotated_per_molecule   nombre de taches annotees par molecule (0..12),
    positives_per_molecule   nombre de taches positives par molecule (0..12),
    corr                     correlation de Pearson (= phi pour des 0/1) entre taches, calculee par
                             paires sur les molecules annotees des DEUX cotes,
    co_annotation            nombre de molecules annotees pour chaque couple de taches."""
    Y = data.labels
    annotated = ~np.isnan(Y)
    return {
        "missing_share": float(np.isnan(Y).mean()),
        "annotated_per_molecule": annotated.sum(axis=1),
        "positives_per_molecule": (Y == 1).sum(axis=1),
        "corr": pd.DataFrame(Y, columns=TASK_NAMES).corr(),
        "co_annotation": pd.DataFrame(
            annotated.T.astype(int) @ annotated.astype(int), index=TASK_NAMES, columns=TASK_NAMES
        ),
    }


def scaffold_stats(data) -> dict:
    """Statistiques sur les familles de scaffolds Murcko. `empty_scaffold_*` : famille de
    scaffold vide = molecules SANS cycle (acycliques), souvent la plus grosse du dataset."""
    sizes = np.array([len(g) for g in data.scaffold_groups])
    n = len(data.df)
    empty = sum(len(g) for g in data.scaffold_groups if data.scaffolds[g[0]] == "")
    return {
        "n_molecules": n,
        "n_scaffolds": len(sizes),
        "mean_family_size": float(sizes.mean()),
        "median_family_size": float(np.median(sizes)),
        "max_family_size": int(sizes.max()),
        "n_singletons": int((sizes == 1).sum()),  # familles d'UNE molecule
        "singleton_molecule_share": float((sizes == 1).sum() / n),
        "n_families_ge_10": int((sizes >= 10).sum()),
        "empty_scaffold_size": int(empty),
        "empty_scaffold_share": float(empty / n),
        "top10_share": float(np.sort(sizes)[-10:].sum() / n),
    }


def subgroup_rates(data, props, min_n=30) -> pd.DataFrame:
    """Taux de positifs (%) par sous-groupe chimique (lignes) et par tache (colonnes).
    NaN si le groupe a moins de `min_n` molecules annotees pour la tache. Descriptif : sert a
    reperer des effets de composition (sels, metaux, taille), pas a tester une hypothese."""
    Y = data.labels
    mw = props["mol_weight"]
    q1, q2 = mw.quantile([1 / 3, 2 / 3])
    groups = {
        G_ALL: np.ones(len(props), bool),
        G_FRAG: (props["n_fragments"] > 1).to_numpy(),
        G_UNUSUAL: props["unusual_element"].to_numpy(),
        G_NOC: props["no_carbon"].to_numpy(),
        G_ION: props["charged_ion"].to_numpy(),
        G_ACYC: props["acyclic"].to_numpy(),
        G_CYC: (~props["acyclic"]).to_numpy(),
        f"MW < {q1:.0f}": (mw < q1).to_numpy(),
        f"MW {q1:.0f}-{q2:.0f}": ((mw >= q1) & (mw <= q2)).to_numpy(),
        f"MW > {q2:.0f}": (mw > q2).to_numpy(),
    }
    rows = {}
    for name, mask in groups.items():
        y = Y[mask]
        n_pos, n_ann = (y == 1).sum(axis=0), (~np.isnan(y)).sum(axis=0)
        rate = np.where(n_ann >= min_n, 100 * n_pos / np.maximum(n_ann, 1), np.nan)
        rows[name] = {"n_molecules": int(mask.sum()), **dict(zip(TASK_NAMES, rate))}
    out = pd.DataFrame(rows).T
    out["n_molecules"] = out["n_molecules"].astype(int)
    return out


def descriptor_baselines(data, props, descriptors=("mol_weight", "logp", "heavy_atoms", "n_rings")):
    """AUC par tache obtenue en utilisant UN descripteur trivial comme score, sur tout le
    dataset annote. 0.5 = hasard ; < 0.5 = relation inversee. C'est le plancher a depasser
    (un modele qui fait moins bien n'a rien appris de la chimie)."""
    Y = data.labels
    out = {}
    for d in descriptors:
        scores = np.repeat(props[d].to_numpy(float)[:, None], Y.shape[1], axis=1)
        out[d] = masked_auc(Y, scores)
    return pd.DataFrame(out, index=TASK_NAMES)


def _indices(data, split, seed):
    """('random' = reference aleatoire, non scaffold) ou une strategie de Data.get_split."""
    if split == "random":
        perm = np.random.default_rng(seed).permutation(len(data.df))
        k = int(0.1 * len(perm))
        return perm[2 * k :], perm[:k], perm[k : 2 * k]
    return data.get_split(seed, split)


def split_report(data, props, split=DEFAULT_SPLIT, seed=0) -> dict:
    """Composition d'un split (train/val/test) et NOUVEAUTE du val/test par rapport au train.
    summary    : une ligne par subset (taille, familles, singletons, acycliques, multi-fragments,
                 similarite Tanimoto au plus proche voisin du train, scaffold deja vu en train),
    positives  : n_pos / n_neg / taux de positifs par tache et par subset,
    nn         : similarites au plus proche voisin du train (val, test), pour les figures."""
    train, val, test = _indices(data, split, seed)
    Y, gram, n = data.labels, data.gram_tanimoto, len(data.df)
    train_scaf = set(props["scaffold_flat"].iloc[train])
    summary, pos, nn = {}, {}, {}
    for name, idx in (("train", train), ("val", val), ("test", test)):
        sub = props.iloc[idx]
        row = {
            "n": len(idx),
            "share (%)": 100 * len(idx) / n,
            "n_families": sub["scaffold"].nunique(),
            "singleton_family (%)": 100 * (sub["family_size"] == 1).mean(),
            "acyclic (%)": 100 * sub["acyclic"].mean(),
            "multi_fragments (%)": 100 * (sub["n_fragments"] > 1).mean(),
            "mean_mol_weight": sub["mol_weight"].mean(),
        }
        if name != "train":
            sim = gram[np.ix_(idx, train)].max(axis=1)
            nn[name] = sim
            row.update(
                {
                    "nn_sim_median": float(np.median(sim)),
                    f"nn_sim<{DISSIMILAR} (%)": 100 * float((sim < DISSIMILAR).mean()),
                    "nn_identique (%)": 100 * float((sim >= 0.999).mean()),
                    "scaffold_deja_en_train (%)": 100 * float(sub["scaffold_flat"].isin(train_scaf).mean()),
                }
            )
        summary[name] = row
        y = Y[idx]
        n_pos, n_neg = (y == 1).sum(axis=0), (y == 0).sum(axis=0)
        pos[f"{name}_n_pos"], pos[f"{name}_n_neg"] = n_pos, n_neg
        pos[f"{name}_pos_rate (%)"] = 100 * n_pos / np.maximum(n_pos + n_neg, 1)
    return {
        "split": split,
        "seed": seed,
        "summary": pd.DataFrame(summary).T.astype(float),
        "positives": pd.DataFrame(pos, index=TASK_NAMES),
        "nn": nn,
    }


def auc_noise(report, subset="test", assumed_auc=ASSUMED_AUC) -> pd.DataFrame:
    """Erreur-type theorique de l'AUC par tache (formule de Hanley & McNeil, 1982), pour une
    AUC supposee `assumed_auc`, a partir du nombre de positifs/negatifs du subset. Plus il y
    a peu de positifs, plus un ecart d'AUC entre deux modeles est du bruit."""
    p = report["positives"]
    n1, n0 = p[f"{subset}_n_pos"].to_numpy(float), p[f"{subset}_n_neg"].to_numpy(float)
    a = assumed_auc
    q1, q2 = a / (2 - a), 2 * a**2 / (1 + a)
    ok = (n1 >= 1) & (n0 >= 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (a * (1 - a) + (n1 - 1) * (q1 - a**2) + (n0 - 1) * (q2 - a**2)) / (n1 * n0)
    se = np.where(ok, np.sqrt(np.clip(var, 0, None)), np.nan)
    return pd.DataFrame(
        {"n_pos": n1.astype(int), "n_neg": n0.astype(int), "se_auc": se,
         "ic95_demi_largeur": 1.96 * se, "peu_de_positifs": n1 < MIN_TEST_POS},
        index=TASK_NAMES,
    )


def eda_table(data, results=None, subset="test") -> pd.DataFrame:
    """task_statistics + une colonne AUC par modele evalue (lue dans `results`, le tableau
    long d'evaluate.py ; None = pas de colonnes AUC). Les AUC sont des moyennes sur les seeds."""
    table = task_statistics(data)
    if results is not None:
        auc = per_task_table(results, subset)
        auc.columns = [f"AUC_{m}_{v}_{s}" for m, v, s in auc.columns]
        table = table.join(auc)
    return table


# =================================================================== points d'attention
def _largest_gap(sub, groups):
    """Plus gros ecart (en points de %) entre le taux de positifs d'un groupe et celui de tout
    le dataset, parmi `groups` x taches (cellules non NaN). Descriptif, pas un test."""
    ref, best = sub.loc[G_ALL, TASK_NAMES], None
    for g in groups:
        if g not in sub.index:
            continue
        diff = (sub.loc[g, TASK_NAMES] - ref).dropna()
        if diff.empty:
            continue
        t = diff.abs().idxmax()
        if best is None or abs(diff[t]) > abs(best[2]):
            best = (g, t, float(diff[t]))
    if best is None:
        return None
    g, t, d = best
    return g, t, float(sub.loc[g, t]), float(ref[t]), int(sub.loc[g, "n_molecules"])


def key_findings(data, props, tstats, labs, scaf, splits, noise, baselines, subgroups) -> list:
    """Points d'attention calcules sur les donnees. Chaque element : {topic, text, warn}.
    `warn` = a prendre en compte dans l'entrainement ou l'interpretation des resultats."""
    out = []

    def add(topic, text, warn=False):
        out.append({"topic": topic, "text": text, "warn": bool(warn)})

    # --- nettoyage
    rep, n = data.df_report, len(data.df)
    removed = rep["n_initial"] - rep["n_final"]
    add("Nettoyage",
        f"{rep['n_initial']} -> {rep['n_final']} molecules ({removed} entrees ecartees ou fusionnees : "
        f"{rep['n_invalid_smiles']} SMILES invalides, {rep['n_conflicting_molecules_removed']} molecules "
        f"aux labels contradictoires supprimees, {rep['n_duplicates_merged']} doublons fusionnes, "
        f"{rep['n_duplicates_identical']} doublons identiques).",
        warn=removed / rep["n_initial"] > 0.05)

    # --- labels manquants
    ann = labs["annotated_per_molecule"]
    share = tstats["annotated_share (%)"]
    add("Labels manquants",
        f"{100 * labs['missing_share']:.1f}% des couples (molecule, tache) n'ont pas de label ; seules "
        f"{100 * (ann == 12).mean():.1f}% des molecules sont annotees sur les 12 taches (mediane : "
        f"{np.median(ann):.0f}). Taux d'annotation par tache : de {share.min():.1f}% ({share.idxmin()}) a "
        f"{share.max():.1f}% ({share.idxmax()}). Consequences : loss masquee obligatoire, et chaque AUC est "
        f"calculee sur un sous-ensemble de molecules different selon la tache.", warn=True)

    # --- desequilibre
    rate = tstats["pos_rate (%)"]
    rare = rate.idxmin()
    add("Desequilibre des classes",
        f"Taux de positifs de {rate.min():.1f}% ({rare}, {int(tstats.loc[rare, 'n_pos'])} positifs) a "
        f"{rate.max():.1f}% ({rate.idxmax()}) ; mediane {rate.median():.1f}%. Tache la plus rare : environ 1 "
        f"positif pour {(100 - rate.min()) / max(rate.min(), 1e-9):.0f} negatifs. Utiliser l'AUC (pas "
        f"l'accuracy) et une loss ponderee.", warn=rate.min() < 5)

    # --- fiabilite de l'AUC test
    for s in SPLITS:
        nz, p = noise[s], splits[s]["positives"]
        few = nz.index[nz["peu_de_positifs"]].tolist()
        add(f"Fiabilite de l'AUC test ({s})",
            f"{len(few)} taches sur {len(nz)} ont moins de {MIN_TEST_POS} positifs dans le test"
            + (f" (minimum : {nz['n_pos'].idxmin()} = {int(nz['n_pos'].min())})" if len(nz) else "")
            + f". Erreur-type theorique de l'AUC (Hanley-McNeil, AUC supposee {ASSUMED_AUC}) : mediane "
            f"{nz['se_auc'].median():.3f} (IC95 +/- {nz['ic95_demi_largeur'].median():.2f}), jusqu'a "
            f"{nz['se_auc'].max():.3f} pour {nz['se_auc'].idxmax()}. Un ecart d'AUC inferieur a ces valeurs, "
            f"sur une tache, n'est pas interpretable : moyenner sur les taches et les seeds, et faire un test apparie.",
            warn=bool(few))

    # --- scaffolds
    add("Structure en scaffolds",
        f"{scaf['n_scaffolds']} familles Murcko pour {n} molecules ; {scaf['n_singletons']} familles d'une seule "
        f"molecule ({100 * scaf['singleton_molecule_share']:.0f}% des molecules) ; la famille sans cycle "
        f"(scaffold vide) regroupe {scaf['empty_scaffold_size']} molecules ({100 * scaf['empty_scaffold_share']:.0f}%) ; "
        f"les 10 plus grosses familles = {100 * scaf['top10_share']:.0f}% du dataset.",
        warn=scaf["empty_scaffold_share"] > 0.10 or scaf["singleton_molecule_share"] > 0.2)

    # --- split : nouveaute du test
    ref = splits["random"]["summary"].loc["test"]
    for s in SPLITS:
        r = splits[s]["summary"]
        t, tr = r.loc["test"], r.loc["train"]
        add(f"Nouveaute du test ({s})",
            f"{t['singleton_family (%)']:.0f}% des molecules de test sont dans une famille d'une seule molecule "
            f"(train : {tr['singleton_family (%)']:.0f}%) ; similarite Tanimoto mediane au plus proche voisin du "
            f"train = {t['nn_sim_median']:.2f} (split aleatoire de reference : {ref['nn_sim_median']:.2f}) ; "
            f"{t[f'nn_sim<{DISSIMILAR} (%)']:.0f}% des molecules de test n'ont aucun voisin train a plus de "
            f"{DISSIMILAR}. Plus la mediane est basse, plus le test mesure la generalisation a de nouvelles chimies "
            f"(et plus l'AUC sera basse).")
        leak, ident = t["scaffold_deja_en_train (%)"], t["nn_identique (%)"]
        add(f"Fuite train/test possible ({s})",
            f"{leak:.1f}% des molecules de test ont un scaffold (sans stereochimie) deja present en train ; "
            f"{ident:.1f}% ont un fingerprint ECFP4 identique a une molecule de train.",
            warn=leak > 1 or ident > 1)

    # --- stereo-isomeres
    n_dup = int(props["smiles_flat"].duplicated(keep=False).sum())
    merged = props["scaffold"].nunique() - props["scaffold_flat"].nunique()
    add("Stereo-isomeres",
        f"{n_dup} molecules partagent leur SMILES 2D avec une autre (stereo-isomeres ou formes voisines, "
        f"gardees distinctes par le nettoyage) ; {merged} familles de scaffolds ne different que par la "
        f"stereochimie, donc le split peut les separer entre train et test.", warn=n_dup > 0 or merged > 0)

    # --- composition chimique
    nf = 100 * (props["n_fragments"] > 1).mean()
    nu = 100 * props["unusual_element"].mean()
    add("Composition chimique",
        f"{nf:.1f}% des molecules sont multi-fragments (sels, melanges), {nu:.1f}% contiennent un element "
        f"inhabituel (metaux, B, Si, Se...), {int(props['no_carbon'].sum())} n'ont aucun carbone, "
        f"{int((props['fp_bits'] == 0).sum())} ont un fingerprint ECFP4 vide. clean_dataset ne retire pas les "
        f"contre-ions : ils entrent dans les fingerprints, le graphe et le scaffold.", warn=nf > 5)
    gap = _largest_gap(subgroups, (G_FRAG, G_UNUSUAL, G_ACYC))
    if gap:
        g, t, rate_g, rate_all, n_g = gap
        add("Plus gros effet de composition",
            f"Tache {t} : {rate_g:.1f}% de positifs dans le groupe '{g}' (n={n_g}) contre {rate_all:.1f}% sur "
            f"l'ensemble. Observation descriptive (plusieurs comparaisons, pas de test).")

    # --- correlation entre taches
    c = labs["corr"].where(np.triu(np.ones(labs["corr"].shape, bool), 1)).stack()
    full = labs["annotated_per_molecule"] == 12
    sel = full if full.sum() >= 30 else np.ones(len(full), bool)
    multi = (labs["positives_per_molecule"][sel] >= 3).mean()
    add("Correlation entre taches",
        f"Paire la plus correlee : {c.idxmax()[0]} / {c.idxmax()[1]} (phi = {c.max():.2f}) ; mediane des "
        f"correlations entre paires = {c.median():.2f} ; {100 * multi:.1f}% des molecules "
        f"{'annotees sur les 12 taches ' if full.sum() >= 30 else ''}sont positives sur 3 taches ou plus "
        f"(composes cytotoxiques / promiscuites). Interet du multitache, mais aussi risque de signal non specifique.")

    # --- plancher
    m = baselines.mean()
    d = (m - 0.5).abs().idxmax()
    add("Plancher des descripteurs triviaux",
        f"Le seul descripteur '{d}' donne deja une AUC moyenne de {m[d]:.3f} sur tout le dataset (max "
        f"{baselines[d].max():.3f} sur {baselines[d].idxmax()}). Un modele doit depasser ce niveau, pas 0.5.",
        warn=abs(m[d] - 0.5) > 0.05)
    return out


# ================================================================================ figures
def plot_task_overview(data, out=None) -> Path:
    """Par tache : parts de negatifs / positifs / non testes (% des molecules), nombre de positifs."""
    st, n = task_statistics(data), len(data.df)
    pos, ann = st["n_pos"], st["n_annotated"]
    order = st["pos_rate (%)"].sort_values().index
    neg, miss = (ann - pos)[order], (n - ann)[order]
    p = pos[order]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    y = np.arange(len(order))
    ax.barh(y, 100 * neg / n, color="#4C72B0", label="negatifs")
    ax.barh(y, 100 * p / n, left=100 * neg / n, color="#C44E52", label="positifs")
    ax.barh(y, 100 * miss / n, left=100 * (neg + p) / n, color="#CCCCCC", label="non teste (NaN)")
    for i, t in enumerate(order):
        ax.text(101, i, f"{int(pos[t])} pos. ({st.loc[t, 'pos_rate (%)']:.1f}% des annotes)", va="center", fontsize=8)
    ax.set_yticks(y, order)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% des molecules")
    ax.set_title(f"Tox21 : labels par tache ({n} molecules)")
    ax.legend(loc="lower left", fontsize=8)
    return _save(fig, out, FIG_DIR / "eda_task_overview.png")


def plot_label_structure(data, labs, out=None) -> Path:
    """Distribution du nombre de taches annotees et de taches positives par molecule."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    k = np.arange(13)
    ax1.bar(k, np.bincount(labs["annotated_per_molecule"], minlength=13), color="#4C72B0")
    ax1.set_xlabel("Taches annotees par molecule")
    ax1.set_ylabel("Molecules")
    ax1.set_title("Couverture des labels")
    ax2.bar(k, np.bincount(labs["positives_per_molecule"], minlength=13), color="#C44E52")
    ax2.set_yscale("log")
    ax2.set_xlabel("Taches positives par molecule")
    ax2.set_title("Promiscuite (echelle log)")
    return _save(fig, out, FIG_DIR / "eda_label_structure.png")


def plot_properties(props, out=None) -> Path:
    """Distributions des descripteurs simples et part des groupes chimiques particuliers."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    ax = axes.ravel()
    for a, col, label in ((ax[0], "heavy_atoms", "Atomes lourds"), (ax[1], "mol_weight", "Masse molaire"),
                          (ax[2], "logp", "logP (Crippen)")):
        v = props[col]
        a.hist(v.clip(v.quantile(0.005), v.quantile(0.995)), bins=40, color="#4C72B0", edgecolor="white")
        a.set_xlabel(label + " (tronque aux percentiles 0.5-99.5)")
        a.set_ylabel("Molecules")
    for a, col, cap, label in ((ax[3], "n_rings", 6, "Nombre de cycles"), (ax[4], "n_fragments", 4, "Nombre de fragments")):
        s = props[col].clip(upper=cap).value_counts().sort_index()
        a.bar([f"{i}+" if i == cap else str(i) for i in s.index], s.values, color="#55A868")
        a.set_xlabel(label)
        a.set_yscale("log")
    shares = {
        "multi-fragments": 100 * (props["n_fragments"] > 1).mean(),
        "element inhabituel": 100 * props["unusual_element"].mean(),
        "ion (charge nette)": 100 * props["charged_ion"].mean(),
        "sans carbone": 100 * props["no_carbon"].mean(),
        "acyclique": 100 * props["acyclic"].mean(),
        "fingerprint vide": 100 * (props["fp_bits"] == 0).mean(),
    }
    ax[5].barh(list(shares), list(shares.values()), color="#C44E52")
    ax[5].set_xlabel("% des molecules")
    ax[5].invert_yaxis()
    fig.suptitle("Tox21 : composition chimique du dataset (apres nettoyage)")
    return _save(fig, out, FIG_DIR / "eda_properties.png")


def plot_subgroup_rates(sub, out=None) -> Path:
    """Heatmap : taux de positifs par sous-groupe et par tache. Couleur = log2 du rapport au
    taux global de la tache (rouge = sur-represente), texte = taux en %."""
    d = sub.drop(columns="n_molecules").dropna(how="all")
    ref = d.loc[G_ALL]
    ratio = np.log2((d + 0.1) / (ref + 0.1))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("#DDDDDD")
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(d) + 2.5))
    im = ax.imshow(np.ma.masked_invalid(ratio.to_numpy(float)), cmap=cmap, vmin=-2, vmax=2, aspect="auto")
    ax.set_xticks(range(d.shape[1]), d.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(d)), [f"{g} (n={int(sub.loc[g, 'n_molecules'])})" for g in d.index])
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d.iloc[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="log2(taux du groupe / taux global)", shrink=0.8)
    ax.set_title("Taux de positifs (%) par sous-groupe chimique (gris : moins de 30 molecules annotees)")
    return _save(fig, out, FIG_DIR / "eda_subgroup_rates.png")


def plot_split_comparison(splits, out=None) -> Path:
    """Gauche : nouveaute du test (similarite au plus proche voisin du train), pour un split
    aleatoire de reference et les splits scaffold. Droite : positifs par tache dans le test."""
    colors = {"random": "gray", "deterministic": "#C44E52", "balanced_random": "#4C72B0"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    for s, r in splits.items():
        sim = np.sort(r["nn"]["test"])
        ax1.plot(sim, np.arange(1, len(sim) + 1) / len(sim), color=colors.get(s),
                 label=f"{s} (mediane {np.median(sim):.2f})")
    ax1.axvline(DISSIMILAR, color="black", linestyle=":", linewidth=1)
    ax1.set_xlabel("Similarite Tanimoto au plus proche voisin du train")
    ax1.set_ylabel("Part cumulee des molecules de test")
    ax1.set_title("Nouveaute du test : a gauche = plus difficile")
    ax1.legend(fontsize=8, loc="upper left")
    y, h = np.arange(len(TASK_NAMES)), 0.38
    for j, s in enumerate(SPLITS):
        ax2.barh(y + (j - 0.5) * h, splits[s]["positives"]["test_n_pos"].to_numpy(), h, label=s, color=colors.get(s))
    ax2.axvline(MIN_TEST_POS, color="red", linestyle="--", linewidth=1, label=f"{MIN_TEST_POS} positifs")
    ax2.set_yticks(y, TASK_NAMES)
    ax2.invert_yaxis()
    ax2.set_xlabel("Positifs dans le test")
    ax2.set_title("Combien de positifs pour estimer l'AUC ?")
    ax2.legend(fontsize=8, loc="lower right")
    return _save(fig, out, FIG_DIR / "eda_split_comparison.png")


def scaffold_distribution(data, out=None) -> dict:
    """Distribution des molecules par scaffold. Retourne un dict de statistiques (voir
    scaffold_stats) et ecrit une figure a double volet :
      - gauche : histogramme des tailles de familles (echelle log),
      - droite : courbe de Pareto (part cumulee des molecules selon les k plus grosses familles)."""
    stats = scaffold_stats(data)
    sizes = np.array([len(g) for g in data.scaffold_groups])
    n = len(data.df)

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
    ax2.annotate(f"famille sans cycle : {100 * stats['empty_scaffold_share']:.0f}%", xy=(1, cumul[0]),
                 xytext=(len(sizes) * 0.1, cumul[0] * 0.8), arrowprops={"arrowstyle": "->"}, fontsize=8)
    ax2.set_xlabel("k plus grosses familles")
    ax2.set_ylabel("Part cumulee des molecules")
    ax2.set_title("Courbe de Pareto : concentration du dataset")
    ax2.legend()

    fig.suptitle("Distribution des molecules par scaffold (Tox21)")
    _save(fig, out, FIG_DIR / "scaffold_distribution.png")
    return stats


def correlation_heatmap(df, title="Matrice de correlation", out=None) -> Path:
    """Heatmap de correlation (RdBu), divergente autour de 0 : rouge = correlation positive,
    bleu = negative. Ne regarde que les colonnes numeriques. Attention a la taille de
    l'echantillon : sur un tableau a 12 lignes (une par tache), les correlations sont tres
    instables (|r| > ~0.58 requis pour 5 %) : a lire comme une indication, pas une preuve."""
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
    return _save(fig, out, FIG_DIR / "correlation_heatmap.png")


def plot_comparison(results, subset="test", out=None) -> Path:
    """AUC par tache (moyenne sur les seeds), un groupe de barres par configuration
    (modele, variante, split) evaluee dans `results`. Legende hors du graphique."""
    table = per_task_table(results, subset)
    table.columns = [f"{m} ({v}, {s})" for m, v, s in table.columns]

    fig, ax = plt.subplots(figsize=(11, 0.55 * len(table) + 2))
    table.plot(kind="barh", ax=ax, width=0.8)
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1)
    ax.set_xlim(0.4, 1)
    ax.set_xlabel(f"AUC ROC ({subset})")
    ax.set_title("Comparaison des modeles - AUC par tache")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    return _save(fig, out, FIG_DIR / f"comparison_{subset}.png")


# ================================================================================ rapport
def _md(df, digits=2) -> str:
    """DataFrame -> tableau Markdown (sans dependance a tabulate)."""
    d = df.rename_axis("").reset_index()

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def write_report(findings, tables, figures, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    L = ["# EDA Tox21", "", "## Points d'attention", "",
         "`[!]` = a prendre en compte dans l'entrainement ou l'interpretation des resultats.", ""]
    L += [f"- {'[!] ' if f['warn'] else ''}**{f['topic']}** : {f['text']}" for f in findings]
    L += ["", "## Figures", ""]
    L += [f"![{Path(p).stem}]({os.path.relpath(p, path.parent)})" for p in figures] or ["(figures desactivees)"]
    L += ["", "## Tableaux", ""]
    for name, df in tables.items():
        L += [f"### {name}", "", _md(df), ""]
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"Rapport sauvegarde : {path}")
    return path


# ===================================================================================== EDA
def run_eda(data, results=None, figures=True, seed=0, out_dir=EDA_DIR) -> dict:
    """Calcule tous les tableaux, affiche les points d'attention, sauvegarde figures, CSV et
    rapport Markdown. `results` (evaluate.load_results) ajoute la comparaison des modeles."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    props = molecule_properties(data)
    tstats = task_statistics(data)
    labs = label_structure(data)
    scaf = scaffold_stats(data)
    sub = subgroup_rates(data, props)
    base = descriptor_baselines(data, props)
    splits = {s: split_report(data, props, s, seed) for s in ("random",) + tuple(SPLITS)}
    noise = {s: auc_noise(splits[s]) for s in SPLITS}
    findings = key_findings(data, props, tstats, labs, scaf, splits, noise, base, sub)

    print("\n=== POINTS D'ATTENTION ===")
    for f in findings:
        print(f"{'[!]' if f['warn'] else '   '} {f['topic']} : {f['text']}\n")

    tables = {
        "Statistiques par tache": eda_table(data, results) if results is not None else tstats,
        "Taux de positifs par sous-groupe (%)": sub,
        "AUC de descripteurs triviaux (tout le dataset)": base,
        "Correlation des labels entre taches": labs["corr"],
    }
    for s in SPLITS:
        tables[f"Split {s} : composition (seed {seed})"] = splits[s]["summary"]
        tables[f"Split {s} : positifs par tache"] = splits[s]["positives"]
        tables[f"Split {s} : bruit theorique de l'AUC test"] = noise[s]
    tables["Split aleatoire de reference : composition"] = splits["random"]["summary"]
    for name, df in tables.items():
        safe = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
        df.to_csv(out_dir / f"{safe}.csv")

    figs = []
    if figures:
        figs += [
            plot_task_overview(data),
            plot_label_structure(data, labs),
            correlation_heatmap(pd.DataFrame(data.labels, columns=TASK_NAMES),
                                "Correlation des labels entre taches (phi)", FIG_DIR / "eda_label_correlation.png"),
            plot_properties(props),
            plot_subgroup_rates(sub),
            plot_split_comparison(splits),
        ]
        scaffold_distribution(data)
        figs.append(FIG_DIR / "scaffold_distribution.png")
        if results is not None:
            figs.append(plot_comparison(results, "test" if (results["subset"] == "test").any() else "val"))
            correlation_heatmap(tables["Statistiques par tache"], "Statistiques par tache et AUC")
            figs.append(FIG_DIR / "correlation_heatmap.png")
    write_report(findings, tables, figs, out_dir / "eda_report.md")
    return {"props": props, "findings": findings, "tables": tables, "splits": splits, "noise": noise}


# ============================================================================ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="EDA detaillee de Tox21 + comparaison des modeles.")
    ap.add_argument("--no-figures", action="store_true", help="tableaux et rapport seulement")
    ap.add_argument("--seed", type=int, default=0, help="seed des splits analyses")
    args = ap.parse_args()

    data = Data()
    print(f"\nNettoyage : {data.df_report}\n")
    try:
        results = load_results()
    except FileNotFoundError:
        results = None
        print("Pas de resultats dans results/ : lancez `python run.py train ...` pour la comparaison.\n")

    out = run_eda(data, results, figures=not args.no_figures, seed=args.seed)
    print(out["tables"]["Statistiques par tache"].to_string())
    for s in SPLITS:
        print(f"\nSplit {s} (seed {args.seed}) :\n{out['splits'][s]['summary'].round(2).to_string()}")
    if results is not None:
        print("\n" + summarize(results).to_string(index=False))