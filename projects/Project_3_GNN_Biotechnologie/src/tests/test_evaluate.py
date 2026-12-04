import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

import evaluate as ev
from dataset import TASK_NAMES
from train import Gaia

FAST_LGBM = {"n_estimators": 30}


@pytest.fixture(scope="module")
def runs(data):
    g = Gaia(data)
    out = g.train("SVM_Linear", [0, 1, 2], progress=False)
    out += g.train("LGBM", [0, 1, 2], FAST_LGBM, progress=False)
    return out


# ------------------------------------------------------------------ masked_auc
def test_masked_auc_edge_cases():
    Y = np.array([[1, 0, np.nan], [0, 0, 1], [1, 0, 0], [0, 0, np.nan], [1, np.nan, 1]], float)
    S = np.array([[.9, .1, .3], [.2, .3, .6], [.8, .2, .1], [.1, .9, .5], [.7, .4, np.nan]], float)
    a = ev.masked_auc(Y, S)
    assert a[0] == 1.0                                  # classement parfait
    assert np.isnan(a[1])                               # une seule classe : AUC indefinie
    ok = ~np.isnan(Y[:, 2]) & ~np.isnan(S[:, 2])        # masque sur le label ET sur le score
    assert a[2] == roc_auc_score(Y[ok, 2].astype(int), S[ok, 2])
    S2 = S.copy()
    S2[:, 0] = np.nan                                   # tache non apprise par le modele
    assert np.isnan(ev.masked_auc(Y, S2)[0])
    with pytest.raises(AssertionError):
        ev.masked_auc(Y, S[:, :2])


# -------------------------------------------------------------- evaluate_runs
def test_validation_only_by_default_and_table_format(data, runs):
    df = ev.evaluate_runs(data, runs)
    assert set(df["subset"]) == {"val"}
    assert list(df.columns) == ["model", "variant", "split", "seed", "subset", "task", "auc"]
    assert len(df) == len(runs) * 12 and set(df["variant"]) == {"default"}
    assert set(df["model"]) == {"SVM_Linear", "LGBM"}


def test_test_set_is_never_predicted_unless_asked(data, runs):
    run = runs[0]
    seen, original = [], run.model.predict
    run.model.predict = lambda d, idx: (seen.append(np.asarray(idx)), original(d, idx))[1]
    try:
        ev.evaluate_runs(data, [run])
        assert len(seen) == 1 and np.array_equal(seen[0], run.val)
        ev.evaluate_runs(data, [run], subsets=("val", "test"))
        assert np.array_equal(seen[-1], run.test)
    finally:
        run.model.predict = original


def test_unknown_subset_is_rejected(data, runs):
    with pytest.raises(ValueError, match="subset inconnu"):
        ev.evaluate_runs(data, runs, subsets=("oops",))


def test_auc_matches_a_manual_computation(data, runs):
    run = next(r for r in runs if r.model.name == "LGBM" and r.seed == 1)
    df = ev.evaluate_runs(data, [run], subsets=("test",))
    scores, Y = run.model.predict(data, run.test), data.labels[run.test]
    ok = ~np.isnan(Y[:, 0])
    manual = roc_auc_score(Y[ok, 0].astype(int), scores[ok, 0])
    assert np.isclose(df[df.task == "NR-AR"]["auc"].item(), manual)


def test_unlearnable_task_is_reported_as_nan(data, runs):
    df = ev.evaluate_runs(data, runs)
    assert df[df.task == "SR-p53"]["auc"].isna().all()
    assert df[df.task == "NR-AR"]["auc"].notna().all()


# ------------------------------------------------------------------ summarize
def test_summarize_matches_manual_means(data, runs):
    df = ev.evaluate_runs(data, runs, subsets=("val", "test"))
    s = ev.summarize(df)
    row = s[(s.model == "LGBM") & (s.subset == "val")].iloc[0]
    per_seed = [df[(df.model == "LGBM") & (df.subset == "val") & (df.seed == k)]["auc"].mean()
                for k in (0, 1, 2)]
    assert np.isclose(row.auc_mean, np.mean(per_seed))
    assert np.isclose(row.auc_std, np.std(per_seed, ddof=1)) and row.n_seeds == 3


def test_summarize_single_seed_has_no_std(data, runs):
    s = ev.summarize(ev.evaluate_runs(data, runs[:1]))
    assert np.isnan(s.auc_std.iloc[0]) and s.n_seeds.iloc[0] == 1


def test_per_task_table_layout(data, runs):
    t = ev.per_task_table(ev.evaluate_runs(data, runs, subsets=("test",)), "test")
    assert list(t.index) == TASK_NAMES and t.shape == (12, 2)
    assert list(t.columns.names) == ["model", "variant", "split"]


# --------------------------------------------------------- save / load / figure
def test_default_and_tuned_variants_coexist_on_disk(data, runs, tmp_path):
    lgbm = [r for r in runs if r.model.name == "LGBM"]
    default = ev.evaluate_runs(data, lgbm, subsets=("val", "test"), variant="default")
    tuned = ev.evaluate_runs(data, lgbm, subsets=("val", "test"), variant="tuned")
    ev.save_results(default, lgbm, tmp_path)
    ev.save_results(tuned, lgbm, tmp_path)
    assert (tmp_path / "LGBM_default_deterministic_auc.csv").exists()
    assert (tmp_path / "LGBM_tuned_deterministic_auc.csv").exists()

    back = ev.load_results(tmp_path)
    assert len(back) == len(default) + len(tuned) and set(back["variant"]) == {"default", "tuned"}
    summary = json.load(open(tmp_path / "LGBM_tuned_deterministic_summary.json"))
    assert summary["variant"] == "tuned" and summary["seeds"] == [0, 1, 2]
    assert summary["params"]["num_leaves"] == 56


def test_roundtrip_preserves_the_table(data, runs, tmp_path):
    df = ev.evaluate_runs(data, runs, subsets=("val", "test"))
    ev.save_results(df, runs, tmp_path)
    back = ev.load_results(tmp_path)
    key = ["model", "variant", "split", "seed", "subset", "task"]
    a, b = df.sort_values(key).reset_index(drop=True), back.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_load_results_without_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        ev.load_results(tmp_path)


def test_plot_auc_per_task(data, runs, tmp_path):
    df = ev.evaluate_runs(data, runs, subsets=("test",))
    out = ev.plot_auc_per_task(df, "LGBM", "deterministic", "test", out=tmp_path / "f.png")
    assert out.exists() and out.stat().st_size > 2000
    with pytest.raises(ValueError, match="Aucun resultat"):
        ev.plot_auc_per_task(df, "LGBM", "deterministic", "test", variant="tuned",
                             out=tmp_path / "g.png")
