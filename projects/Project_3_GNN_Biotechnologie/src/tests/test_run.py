import json

import pandas as pd
import pytest

import run


def test_parser_rejects_unknown_model():
    with pytest.raises(SystemExit):
        run.main(["train", "--model", "oops"])
    with pytest.raises(SystemExit):
        run.main(["tune", "--model", "oops"])
    with pytest.raises(SystemExit):
        run.main([])


def test_train_validation_only_by_default(data, tmp_path):
    df = run.main(["train", "--model", "SVM_Linear", "--seeds", "2",
                   "--results-dir", str(tmp_path)], data=data)
    assert set(df["subset"]) == {"val"}
    csv = tmp_path / "SVM_Linear_default_deterministic_auc.csv"
    assert csv.exists() and set(pd.read_csv(csv)["subset"]) == {"val"}   # test jamais ecrit
    assert (tmp_path / "figures" / "SVM_Linear_default_deterministic_val_auc_per_task.png").exists()


def test_test_flag_evaluates_the_test_set(data, tmp_path):
    df = run.main(["train", "--model", "SVM_Linear", "--seeds", "2", "--test",
                   "--results-dir", str(tmp_path)], data=data)
    assert set(df["subset"]) == {"val", "test"}


def test_no_save_writes_nothing(data, tmp_path):
    run.main(["train", "--model", "SVM_Linear", "--seeds", "1", "--no-save",
              "--results-dir", str(tmp_path)], data=data)
    assert list(tmp_path.iterdir()) == []


def test_best_params_without_tuning_fails_clearly(data, tmp_path):
    with pytest.raises(FileNotFoundError, match="run.py tune"):
        run.main(["train", "--model", "SVM_Linear", "--params", "best",
                  "--results-dir", str(tmp_path)], data=data)


def test_tune_then_train_best_keeps_both_variants(data, tmp_path):
    common = ["--results-dir", str(tmp_path)]
    result = run.main(["tune", "--model", "SVM_Linear", "--trials", "3", "--seeds", "1"] + common,
                      data=data)
    assert (tmp_path / "best_params" / "SVM_Linear_deterministic.json").exists()

    run.main(["train", "--model", "SVM_Linear", "--seeds", "2"] + common, data=data)
    run.main(["train", "--model", "SVM_Linear", "--seeds", "2", "--params", "best", "--test"]
             + common, data=data)

    default = tmp_path / "SVM_Linear_default_deterministic_summary.json"
    tuned = tmp_path / "SVM_Linear_tuned_deterministic_summary.json"
    assert default.exists() and tuned.exists()                     # aucun ecrasement
    assert json.load(open(tuned))["params"]["C"] == result["best_params"]["C"]
    assert json.load(open(default))["params"]["C"] == 0.605


def test_train_gat_writes_training_curves(data, tmp_path, monkeypatch):
    """Branche specifique au GAT de run.py : historique CSV + courbes toutes seeds."""
    from models.gat import GATModel

    small = {**GATModel.default_params, "hidden": 16, "heads": 2, "n_layers": 2,
             "epochs": 3, "patience": 3, "batch_size": 64, "verbose": False}
    monkeypatch.setattr(GATModel, "default_params", small)
    df = run.main(["train", "--model", "GAT", "--seeds", "2", "--results-dir", str(tmp_path)],
                  data=data)
    assert set(df["model"]) == {"GAT"}
    assert (tmp_path / "GAT_default_deterministic_history.csv").exists()
    assert (tmp_path / "figures" / "GAT_default_deterministic_training_all_seeds.png").exists()
