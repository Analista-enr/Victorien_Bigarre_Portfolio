"""Optimisation de LightGBM : le plus lent des modeles classiques (12 forets par seed),
donc peu de seeds par essai."""

from .base import Apollon


class LGBMOptimizer(Apollon):
    model_name = "LGBM"
    search_space = {
        "num_leaves": ("int", 8, 63, False),
        "n_estimators": ("int", 100, 800, False),
        "learning_rate": ("float", 0.01, 0.3, True),
        "L2": ("float", 0.001, 100, True),
        "L1": ("float", 1e-7, 100, True),
        "min_child_samples": ("int", 5, 100, False),
        "colsample_bytree": ("float", 0.2, 1.0, False),
    }
    n_trials = 30
    n_seeds = 2
