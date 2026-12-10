"""Optimiseurs d'hyperparametres : un fichier par modele, boucle Optuna commune dans base.py.
Pour ajouter un modele : creer optimizers/<modele>.py (sous-classe d'Apollon) et l'ajouter ici."""

from .base import Apollon, best_params_path, load_best_params
from .gat import GATOptimizer
from .lgbm import LGBMOptimizer
from .svm_linear import SVMLinearOptimizer
from .svm_tanimoto import SVMTanimotoOptimizer


from .gat_smiles import GATSmilesOptimizer



OPTIMIZERS = {
    cls.model_name: cls
    for cls in (SVMLinearOptimizer, SVMTanimotoOptimizer, LGBMOptimizer, GATOptimizer,GATSmilesOptimizer)
}


def get_optimizer_class(model_name):
    if model_name not in OPTIMIZERS:
        raise ValueError(f"Pas d'optimiseur pour {model_name!r}. Choix : {list(OPTIMIZERS)}")
    return OPTIMIZERS[model_name]
