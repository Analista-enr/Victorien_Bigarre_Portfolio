"""Optimisation du SVM Tanimoto : un seul hyperparametre, mais chaque essai fait
12 SVC sur une Gram jusqu'a ~6000 x 6000 : budget plus modeste que le SVM lineaire."""

from .base import Apollon


class SVMTanimotoOptimizer(Apollon):
    model_name = "SVM_Tanimoto"
    search_space = {"C": ("float", 0.001, 10, True)}
    n_trials = 20
    n_seeds = 2
