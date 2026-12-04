"""Entrainement d'un modele du catalogue (models/) sur plusieurs seeds.

Ce fichier ENTRAINE ; il ne calcule aucune metrique (voir evaluate.py) et ne fait aucune
optimisation (voir optimizers/). Il retourne une liste de Run : le split utilise + le
modele entraine, un par seed.
"""

from dataclasses import dataclass

import numpy as np
from tqdm import tqdm

from config import DEFAULT_SPLIT
from dataset import Data
from models import get_model_class


@dataclass
class Run:
    """Resultat d'entrainement pour UNE seed : le split utilise + le modele entraine.
    `split` est le NOM de la strategie ('deterministic', 'balanced_random') : evaluate.py
    l'ecrit dans ses resultats pour qu'on sache toujours sur quel protocole ils reposent."""

    seed: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    model: object  # tout modele de models/ (interface : name, params, fit, predict)
    split: str = DEFAULT_SPLIT


class Gaia:
    """Entraine un modele du catalogue sur plusieurs seeds. Ne calcule aucune metrique.
    Le constructeur ne lance rien : Gaia(data) est instantane. Passez toujours le meme
    `Data` (construit une fois) : le re-creer recharge et renettoie tout le dataset."""

    def __init__(self, data=None):
        self.DATA = data if data is not None else Data()

    def train(self, model_name, seed_list=(0, 1, 2), params=None, split=DEFAULT_SPLIT,
              progress=True):
        """Retourne une liste de Run, un par seed.
        - split : 'deterministic' ou 'balanced_random' (voir Data.get_split),
        - params : hyperparametres du modele (les manquants prennent default_params).
        La validation est transmise a fit() : seul le GAT l'utilise (early stopping)."""
        cls = get_model_class(model_name)
        runs = []
        for seed in tqdm(list(seed_list), desc=model_name, disable=not progress):
            train, val, test = self.DATA.get_split(seed, split)
            model = cls(params, seed=seed).fit(self.DATA, train, val)
            runs.append(
                Run(seed=seed, train=train, val=val, test=test, model=model, split=split)
            )
        return runs
