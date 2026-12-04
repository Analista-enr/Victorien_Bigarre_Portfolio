import json

import numpy as np
import pytest

from models import MODELS
from optimizers import OPTIMIZERS, Apollon, get_optimizer_class, load_best_params
from optimizers.svm_linear import SVMLinearOptimizer


def test_registry_covers_every_model():
    assert set(OPTIMIZERS) == set(MODELS)
    with pytest.raises(ValueError, match="Pas d'optimiseur"):
        get_optimizer_class("oops")


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_every_search_space_is_valid_for_its_model(data, name):
    opt = OPTIMIZERS[name](data)                       # _check_space() leve si incoherent
    assert opt.model_name == name and opt.n_trials > 0 and opt.n_seeds > 0
    assert set(opt.search_space) <= set(MODELS[name].default_params)


def test_inconsistent_space_is_rejected(data):
    class BadName(Apollon):
        model_name = "SVM_Linear"
        search_space = {"nope": ("float", 0.1, 1.0, False)}

    class BadBounds(Apollon):
        model_name = "SVM_Linear"
        search_space = {"C": ("float", 5.0, 1.0, False)}

    class Overlap(Apollon):
        model_name = "SVM_Linear"
        search_space = {"C": ("float", 0.1, 1.0, False)}
        fixed_params = {"C": 1.0}

    for cls in (BadName, BadBounds, Overlap):
        with pytest.raises(ValueError):
            cls(data)


def test_optimize_writes_loadable_best_params(data, tmp_path):
    opt = SVMLinearOptimizer(data, n_trials=3, n_seeds=1)
    result = opt.optimize(out_dir=tmp_path, show_progress=False)

    path = tmp_path / "SVM_Linear_deterministic.json"
    assert path.exists()
    saved = json.load(open(path))
    assert saved["model"] == "SVM_Linear" and saved["split"] == "deterministic"
    assert saved["n_trials"] == 3 and saved["n_seeds"] == 1 and 0.0 < saved["best_val_auc"] <= 1.0
    best = load_best_params("SVM_Linear", "deterministic", tmp_path)
    assert best == result["best_params"] and 0.001 <= best["C"] <= 10


def test_optimization_is_reproducible(data, tmp_path):
    a = SVMLinearOptimizer(data, n_trials=4, n_seeds=1, sampler_seed=7).optimize(tmp_path / "a", False)
    b = SVMLinearOptimizer(data, n_trials=4, n_seeds=1, sampler_seed=7).optimize(tmp_path / "b", False)
    assert a["best_params"] == b["best_params"]


def test_optimization_never_predicts_the_test_set(data, tmp_path):
    from models.svm_linear import SVMLinear

    split = data.get_split(0, "deterministic")
    val, test = split[1], split[2]
    seen, original = [], SVMLinear.predict
    SVMLinear.predict = lambda self, d, idx: (seen.append(np.asarray(idx)), original(self, d, idx))[1]
    try:
        SVMLinearOptimizer(data, n_trials=2, n_seeds=1).optimize(tmp_path, show_progress=False)
    finally:
        SVMLinear.predict = original
    assert seen and all(np.array_equal(idx, val) for idx in seen)
    assert not any(np.array_equal(idx, test) for idx in seen)


def test_fixed_params_reach_the_model(data):
    class Fixed(Apollon):
        model_name = "LGBM"
        search_space = {"learning_rate": ("float", 0.05, 0.3, True)}
        fixed_params = {"n_estimators": 20}

    class Trial:  # faux essai : renvoie la borne basse
        def suggest_float(self, name, low, high, log=False):
            return low

    assert Fixed(data).propose_params(Trial()) == {"n_estimators": 20, "learning_rate": 0.05}


def test_load_best_params_missing_file_explains_what_to_do(tmp_path):
    with pytest.raises(FileNotFoundError, match="run.py tune --model LGBM"):
        load_best_params("LGBM", "deterministic", tmp_path)
