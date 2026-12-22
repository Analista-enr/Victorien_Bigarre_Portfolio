"""Optimisation du modele hybride GAT_SMILES (graphe + SMILES), version ECONOME.

Le cout d'un essai = n_seeds x (nombre d'epochs) x (cout d'une epoch, qui croit vite avec
hidden et n_layers). Pour garder 50 essais sans attendre des jours :
  - espace de recherche plafonne : hidden <= 128, smiles_* <= 64, n_layers <= 3
    (les configurations 256 unites x 4 couches coutaient ~3x plus cher pour un gain douteux),
  - epochs=40 / patience=8 PENDANT LA RECHERCHE seulement : on classe des configurations,
    pas besoin de converger au bout (le run final `train --params best` garde 100 / 15
    sauf si load_best_params relit aussi fixed_params, auquel cas ajoutez-les au run final),
  - n_seeds=2 (3 si le temps le permet, 1 pour un premier balayage : le cout est lineaire),
  - verbose=False coupe la barre tqdm par epoch, qui polluerait la sortie des essais.
Tous les parametres sont des int/float : aucun type 'categorical' n'est necessaire.
heads, max_len, batch_size et les drapeaux use_graph / use_smiles / smiles_augment restent
fixes. Ablation : fixed_params = {..., "use_smiles": False} (graphe seul) ou "use_graph": False.
"""

from .base import Apollon


class GATSmilesOptimizer(Apollon):
    model_name = "GAT_SMILES"
    search_space = {
        "hidden": ("int", 32, 128, True),
        "smiles_emb": ("int", 16, 64, True),
        "smiles_dim": ("int", 16, 64, True),
        "lr": ("float", 1e-4, 1e-2, True),
        "weight_decay": ("float", 1e-6, 0.1, True),
        "dropout": ("float", 0.0, 0.5, False),
        "n_layers": ("int", 2, 3, False),
    }
    fixed_params = {"verbose": True, "epochs": 30, "patience": 6}
    n_trials = 20
    n_seeds = 1