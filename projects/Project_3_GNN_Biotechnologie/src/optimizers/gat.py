"""Optimisation du GAT : de loin le plus couteux (un reseau entraine par seed et par essai).
Peu d'essais, une seule seed. hidden et heads restent fixes (hidden doit rester multiple
de heads). verbose=False coupe la barre par epoch, qui polluerait la sortie des essais."""

from .base import Apollon


class GATOptimizer(Apollon):
    model_name = "GAT"
    search_space = {
        "hidden_per_head": ("int",8,64,True),  # ou ("int", 8, 64, True)
        "heads": ("int",2,8,False),
        # "lr": ("float", 1e-4, 1e-1, True),
        # "weight_decay": ("float", 1e-6, 0.1, True),
        # "dropout": ("float", 0.0, 0.5, False),
        "n_layers": ("int", 2, 4, False),
    }
    fixed_params = {"verbose": True}
    n_trials = 20
    n_seeds = 1
