"""Configuration commune : chemins et valeurs par defaut, definis UNE seule fois.

Les chemins sont ancres sur le dossier du projet (et non sur le dossier de lancement) :
`python run.py ...` fonctionne depuis n'importe ou.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"                      # Tox21 telecharge par PyG (ignore par git)
RESULTS_DIR = ROOT / "results"                # CSV / JSON des evaluations
FIG_DIR = RESULTS_DIR / "figures"
BEST_PARAMS_DIR = RESULTS_DIR / "best_params"  # sortie de l'optimisation, relue par run.py
TENSORBOARD_DIR = RESULTS_DIR / "tensorboard"

# Strategies de split (voir Data.get_split) et valeur par defaut.
SPLITS = ("deterministic", "balanced_random")
DEFAULT_SPLIT = "deterministic"

# Nombre de seeds du run final (l'optimisation a son propre budget, par modele).
N_SEEDS_TRAIN = 10
