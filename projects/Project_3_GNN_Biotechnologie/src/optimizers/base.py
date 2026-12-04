"""Optimisation d'hyperparametres (Optuna) : boucle GENERIQUE, partagee par tous les modeles.

Un fichier par modele (svm_linear.py, lgbm.py...) ne contient que ce qui differe :
l'espace de recherche, les parametres fixes et le budget (essais, seeds). Toute la
mecanique est ici, ecrite une seule fois.

Protocole : l'objectif est l'AUC de VALIDATION moyenne (evaluate_runs ne predit que la
validation par defaut). Le test n'est JAMAIS touche pendant l'optimisation.

Sortie : results/best_params/{model}_{split}.json, relu par `run.py train --params best`
(via load_best_params). Le fichier depend du split : la validation change avec lui.
"""

import json
from datetime import datetime
from pathlib import Path

import optuna

from config import BEST_PARAMS_DIR, DEFAULT_SPLIT
from evaluate import evaluate_runs, summarize
from models import get_model_class
from train import Gaia


def best_params_path(model_name, split=DEFAULT_SPLIT, out_dir=BEST_PARAMS_DIR) -> Path:
    return Path(out_dir) / f"{model_name}_{split}.json"


def load_best_params(model_name, split=DEFAULT_SPLIT, out_dir=BEST_PARAMS_DIR) -> dict:
    """Relit les meilleurs hyperparametres sauvegardes par Apollon.optimize()."""
    path = best_params_path(model_name, split, out_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Pas de meilleurs parametres pour {model_name} / {split} ({path}). "
            f"Lancez d'abord : python run.py tune --model {model_name} --split {split}"
        )
    with open(path) as f:
        return json.load(f)["best_params"]


class Apollon:
    """Optimisation Optuna generique. Les sous-classes definissent :
        model_name    nom du modele dans models/ ("LGBM"...)
        search_space  {param: (type, min, max, echelle_log)}, type = "int" | "float"
        fixed_params  parametres constants pendant la recherche (ex. {"verbose": False})
        n_trials, n_seeds   budget par defaut (surchargeable a la construction)
    `data` est le Data deja construit : il est reutilise par tous les essais."""

    model_name = None
    search_space = {}
    fixed_params = {}
    n_trials = 30
    n_seeds = 2

    def __init__(self, data, split=DEFAULT_SPLIT, n_trials=None, n_seeds=None, sampler_seed=0):
        self._check_space()
        self.data = data
        self.split = split
        self.n_trials = n_trials if n_trials is not None else self.n_trials
        self.n_seeds = n_seeds if n_seeds is not None else self.n_seeds
        self.sampler_seed = sampler_seed
        self.gaia = Gaia(data)

    # ------------------------------------------------------------------ garde-fous
    def _check_space(self):
        """Erreur immediate (et claire) si l'espace de recherche est incoherent avec le modele."""
        valid = set(get_model_class(self.model_name).default_params)
        names = set(self.search_space) | set(self.fixed_params)
        if names - valid:
            raise ValueError(
                f"{self.model_name} : parametres inconnus {sorted(names - valid)} "
                f"(valides : {sorted(valid)})"
            )
        both = set(self.search_space) & set(self.fixed_params)
        if both:
            raise ValueError(f"{self.model_name} : {sorted(both)} a la fois cherches et fixes")
        for name, (kind, low, high, log) in self.search_space.items():
            if kind not in ("int", "float") or not low < high:
                raise ValueError(f"{self.model_name}.{name} : espace invalide {(kind, low, high, log)}")

    # --------------------------------------------------------------------- Optuna
    def propose_params(self, trial) -> dict:
        """Parametres d'un essai : fixes + valeurs proposees par Optuna."""
        params = dict(self.fixed_params)
        for name, (kind, low, high, log) in self.search_space.items():
            if kind == "int":
                params[name] = trial.suggest_int(name, low, high, log=log)
            else:
                params[name] = trial.suggest_float(name, low, high, log=log)
        return params

    def objective(self, trial) -> float:
        """AUC de validation moyenne (sur n_seeds seeds) pour les parametres de l'essai."""
        params = self.propose_params(trial)
        runs = self.gaia.train(self.model_name, range(self.n_seeds), params, self.split,
                               progress=False)
        df = evaluate_runs(self.data, runs)          # validation SEULEMENT
        return float(summarize(df)["auc_mean"].iloc[0])

    def optimize(self, out_dir=BEST_PARAMS_DIR, show_progress=True) -> dict:
        """Lance la recherche, sauvegarde le JSON des meilleurs parametres et le retourne."""
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.sampler_seed)
        )
        study.optimize(self.objective, n_trials=self.n_trials, show_progress_bar=show_progress)

        result = {
            "model": self.model_name,
            "split": self.split,
            "best_params": study.best_params,        # uniquement les parametres cherches
            "best_val_auc": study.best_value,
            "n_trials": self.n_trials,
            "n_seeds": self.n_seeds,
            "fixed_params": self.fixed_params,
            "search_space": {k: list(v) for k, v in self.search_space.items()},
            "date": datetime.now().isoformat(timespec="seconds"),
        }
        path = best_params_path(self.model_name, self.split, out_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Meilleur AUC val : {study.best_value:.4f}")
        print(f"Meilleurs params : {study.best_params}")
        print(f"Sauvegarde : {path}")
        return result
