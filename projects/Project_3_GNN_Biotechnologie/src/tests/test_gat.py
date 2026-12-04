import numpy as np
import pytest

from evaluate import evaluate_runs
from models.gat import GATModel, history_df, plot_all_seeds, plot_history, save_history
from train import Gaia

SMALL = {"hidden": 16, "heads": 2, "n_layers": 2, "epochs": 4, "patience": 4,
         "batch_size": 64, "verbose": False}


@pytest.fixture(scope="module")
def runs(data):
    return Gaia(data).train("GAT", [0, 1], SMALL, progress=False)


def test_fit_requires_a_validation_set(data):
    with pytest.raises(ValueError, match="idx_val"):
        GATModel(SMALL).fit(data, np.arange(50))


def test_predict_before_fit_is_an_error(data):
    with pytest.raises(RuntimeError, match="fit"):
        GATModel(SMALL).predict(data, np.arange(5))


def test_hidden_must_be_a_multiple_of_heads(data):
    with pytest.raises(AssertionError):
        GATModel({**SMALL, "hidden": 15, "heads": 2}).fit(data, np.arange(100), np.arange(100, 150))


def test_gaia_passes_the_validation_set_to_fit(data, runs):
    for r in runs:
        assert r.model.history and 1 <= r.model.best_epoch <= len(r.model.history)
        assert r.model.epochs_run == len(r.model.history) <= SMALL["epochs"]
        assert r.model.best_val_auc == max(h["val_auc"] for h in r.model.history)


def test_predict_follows_the_order_of_idx(data, runs):
    r = runs[0]
    scores = r.model.predict(data, r.val)
    assert scores.shape == (len(r.val), 12) and scores.dtype == np.float64
    assert not np.isnan(scores).any()                    # le reseau score les 12 taches
    half = r.model.predict(data, r.val[:7])              # sous-ensemble : memes scores
    assert np.allclose(half, scores[:7], atol=1e-5)
    assert r.model.predict(data, r.val[:0]).shape == (0, 12)


def test_training_is_reproducible_for_a_given_seed(data):
    a = Gaia(data).train("GAT", [3], SMALL, progress=False)[0]
    b = Gaia(data).train("GAT", [3], SMALL, progress=False)[0]
    assert np.allclose(a.model.predict(data, a.val), b.model.predict(data, b.val), atol=1e-5)
    assert [h["val_auc"] for h in a.model.history] == pytest.approx(
        [h["val_auc"] for h in b.model.history], nan_ok=True)


def test_model_selection_uses_the_best_checkpoint_not_the_last(data, runs):
    r = runs[0]
    # la meilleure AUC val de l'historique est celle du checkpoint restaure : on la retrouve
    from evaluate import masked_auc
    scores = r.model.predict(data, r.val)
    auc = np.nanmean(masked_auc(data.labels[r.val], scores))
    assert auc == pytest.approx(r.model.best_val_auc, abs=1e-4)


def test_evaluate_runs_accepts_gat_like_any_other_model(data, runs):
    df = evaluate_runs(data, runs, subsets=("val", "test"))
    assert set(df["model"]) == {"GAT"} and len(df) == 2 * 2 * 12
    assert df[df.task == "SR-p53"]["auc"].isna().all()   # tache a une seule classe


def test_training_curves_and_history(runs, tmp_path):
    df = history_df(runs)
    assert set(df.columns) == {"seed", "epoch", "train_loss", "val_loss", "val_auc", "lr"}
    assert save_history(runs, tmp_path / "h.csv").exists()
    assert plot_history(runs[0], tmp_path / "one.png").stat().st_size > 2000
    assert plot_all_seeds(runs, tmp_path / "all.png").stat().st_size > 2000
