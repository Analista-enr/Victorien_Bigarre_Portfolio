import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

from models import MODELS, get_model_class
from models.base import N_TASKS
from train import Gaia

CLASSICAL = ["SVM_Linear", "SVM_Tanimoto", "LGBM"]
FAST = {"LGBM": {"n_estimators": 40}}              # LGBM par defaut : 746 arbres, trop lent ici


def params_for(name):
    return FAST.get(name)


def test_registry():
    assert set(MODELS) == {"SVM_Linear", "SVM_Tanimoto", "LGBM", "GAT"}
    with pytest.raises(ValueError, match="Modele inconnu"):
        get_model_class("oops")


@pytest.mark.parametrize("name", list(MODELS))
def test_unknown_hyperparameter_is_rejected(name):
    with pytest.raises(ValueError, match="hyperparametres inconnus"):
        MODELS[name]({"not_a_param": 1})


@pytest.mark.parametrize("name", list(MODELS))
def test_every_model_exposes_the_common_interface(name):
    cls = MODELS[name]
    assert cls.name == name and isinstance(cls.default_params, dict)
    model = cls({}, seed=3)
    assert model.params == cls.default_params and model.seed == 3
    assert callable(model.fit) and callable(model.predict)


def test_partial_params_are_completed_by_defaults():
    model = MODELS["LGBM"]({"L2": 3.0})
    assert model.params["L2"] == 3.0 and model.params["L1"] == 0.0


def test_gaia_constructor_is_instant_and_lazy(data):
    from dataset import Data
    fresh = Data.__new__(Data)           # aucun calcul : Gaia ne touche pas a la Gram
    Gaia(fresh)
    assert "gram_tanimoto" not in fresh.__dict__


@pytest.mark.parametrize("name", CLASSICAL)
def test_training_prediction_and_signal(data, name):
    runs = Gaia(data).train(name, [0, 1], params_for(name), progress=False)
    assert [r.seed for r in runs] == [0, 1] and all(r.split == "deterministic" for r in runs)

    r = runs[0]
    scores = r.model.predict(data, r.val)
    assert scores.shape == (len(r.val), N_TASKS)
    assert np.isnan(scores[:, 11]).all()               # tache a une seule classe : non apprise
    assert not np.isnan(scores[:, :11]).any()

    ok = ~np.isnan(data.labels[r.val, 0])
    auc = roc_auc_score(data.labels[r.val, 0][ok].astype(int), scores[ok, 0])
    assert auc > 0.7, f"{name} n'apprend pas le signal plante (AUC {auc:.3f})"


@pytest.mark.parametrize("name", CLASSICAL)
def test_no_leakage_between_train_val_test(data, name):
    r = Gaia(data).train(name, [0], params_for(name), progress=False)[0]
    assert not set(r.train) & set(r.val) and not set(r.train) & set(r.test)
    for t in range(N_TASKS):
        if r.model.rows[t] is not None:
            assert np.isin(r.model.rows[t], r.train).all()
            assert not np.isnan(data.labels[r.model.rows[t], t]).any()


def test_svm_tanimoto_equals_a_hand_built_svc(data):
    r = Gaia(data).train("SVM_Tanimoto", [0], progress=False)[0]
    rows = r.model.rows[0]
    G = data.gram_tanimoto
    ref = SVC(kernel="precomputed", C=0.605, class_weight="balanced").fit(
        G[np.ix_(rows, rows)], data.labels[rows, 0].astype(int))
    assert np.allclose(ref.decision_function(G[np.ix_(r.val, rows)]),
                       r.model.predict(data, r.val)[:, 0])


def test_lgbm_is_reproducible_and_uses_the_seed(data):
    a = Gaia(data).train("LGBM", [0], params_for("LGBM"), progress=False)[0]
    b = Gaia(data).train("LGBM", [0], params_for("LGBM"), progress=False)[0]
    assert a.model.seed == 0
    assert np.allclose(a.model.predict(data, a.val), b.model.predict(data, b.val), equal_nan=True)


def test_balanced_split_reaches_the_runs(data):
    r = Gaia(data).train("SVM_Linear", [0], split="balanced_random", progress=False)[0]
    assert r.split == "balanced_random"
    assert np.array_equal(r.val, data.get_split(0, "balanced_random")[1])
