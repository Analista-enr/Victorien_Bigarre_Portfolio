"""Fabrique de donnees factices pour les tests : de vrais graphes PyG (from_smiles) avec
des labels a 12 taches dont certains portent un signal apprenable. Aucun telechargement."""

import numpy as np
import torch
from rdkit import Chem
from torch_geometric.utils import from_smiles

N_TASKS = 12

CORES = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccc2ccccc2c1", "C1CCNCC1", "c1ccsc1",
         "C1CCOC1", "c1ccc2[nH]ccc2c1", "C1CC1", "c1cnc2ccccc2c1", "C1CCC2CCCCC2C1",
         "c1ccoc1", "C1CCSC1", "c1ccc(cc1)O"]
RINGS = ["", "", "c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccsc1", "C1CCOC1"]
PIECES = ["C", "O", "N", "CC", "CN", "CO", "C(C)C", "Cl", "F", "C(=O)O", "C(F)(F)F", "S"]


def make_graph(smiles, y):
    """Graphe PyG d'une molecule avec y de forme (1, 12) (NaN = non teste)."""
    g = from_smiles(smiles)
    g.y = torch.tensor([list(y)], dtype=torch.float32)
    return g


def random_smiles(rng, n):
    """n SMILES valides et distincts (plusieurs dizaines de familles de scaffolds)."""
    out = set()
    while len(out) < n:
        if rng.random() < 0.12:  # quelques molecules acycliques
            s = "C" * int(rng.integers(3, 12)) + str(rng.choice(PIECES[:6]))
        else:
            s = (str(rng.choice(CORES)) + str(rng.choice(RINGS))
                 + "".join(rng.choice(PIECES, size=int(rng.integers(1, 4)))))
        if Chem.MolFromSmiles(s) is not None:
            out.add(s)
    return sorted(out)


def fake_tox21(n=700, seed=1):
    """n graphes. Tache 0 : signal 'contient N' ; tache 10 : signal 'contient Cl' (10 % de
    bruit) ; tache 11 : une seule classe (jamais apprenable) ; les autres : bruit."""
    rng = np.random.default_rng(seed)
    graphs = []
    for s in random_smiles(rng, n):
        y = np.full(N_TASKS, np.nan, dtype=np.float32)
        annotated = rng.random(N_TASKS) > 0.3
        y[annotated] = (rng.random(N_TASKS) < 0.08)[annotated]
        if rng.random() > 0.15:
            y[0] = float(("N" in s) ^ (rng.random() < 0.1))
        if rng.random() > 0.15:
            y[10] = float(("Cl" in s) ^ (rng.random() < 0.1))
        y[11] = 0.0 if rng.random() > 0.2 else np.nan
        graphs.append(make_graph(s, y))
    return graphs
