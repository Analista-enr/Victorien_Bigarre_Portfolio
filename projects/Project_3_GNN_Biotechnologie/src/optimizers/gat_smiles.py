"""Optimisation du modele hybride GAT_SMILES (graphe + SMILES).

Meme budget que le GAT (50 essais x 3 seeds) pour que la comparaison soit equitable.
Tous les parametres sont des int/float : aucun type 'categorical' n'est necessaire, et il
n'y a pas de contrainte hidden % heads (les tetes sont moyennees, pas concatenees).
heads, max_len, batch_size, patience et les drapeaux use_graph / use_smiles /
smiles_augment restent fixes. Pour une ablation, lancer l'optimisation avec
fixed_params = {"verbose": False, "use_smiles": False} (graphe seul) ou "use_graph": False.
"""

from .base import Apollon


class GATSmilesOptimizer(Apollon):
    model_name = "GAT_SMILES"
    search_space = {
        "hidden": ("int", 32, 256, True),
        "smiles_emb": ("int", 16, 128, True),
        "smiles_dim": ("int", 16, 128, True),
        "lr": ("float", 1e-4, 1e-2, True),
        "weight_decay": ("float", 1e-6, 0.1, True),
        "dropout": ("float", 0.0, 0.5, False),
        "n_layers": ("int", 2, 4, False),
    }
    fixed_params = {"verbose": False}
    n_trials = 50
    n_seeds = 3