"""Optimisation du SVM lineaire : un seul hyperparametre, tres rapide."""

from .base import Apollon


class SVMLinearOptimizer(Apollon):
    model_name = "SVM_Linear"
    search_space = {"C": ("float", 0.001, 10, True)}
    n_trials = 30
    n_seeds = 3
