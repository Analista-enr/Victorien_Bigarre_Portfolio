import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

import analysis
from dataset import Data
from evaluate import evaluate_runs
from helpers import make_graph
from train import Gaia


def y0(value):
    return [value] + [np.nan] * 11          # un label sur la tache 0, rien sur les autres


@pytest.fixture(scope="module")
def toy():
    """4 familles de scaffolds portant des positifs (3, 2, 1, 1) + 2 negatifs : sur la tache 0,
    7 positifs / 9 annotes ; les 3 plus grosses familles en contiennent 3 + 2 + 1 = 6."""
    pos = ["c1ccccc1C", "c1ccccc1CC", "c1ccccc1CCC",      # benzene   : 3 positifs
           "c1ccncc1C", "c1ccncc1CC",                     # pyridine  : 2
           "C1CCCCC1C",                                   # cyclohexane : 1
           "c1ccsc1C"]                                    # thiophene : 1
    neg = ["c1ccccc1O", "C1CCNCC1C"]
    graphs = [make_graph(s, y0(1.0)) for s in pos] + [make_graph(s, y0(0.0)) for s in neg]
    with patch.object(Data, "load_tox21", lambda self, root=None: graphs):
        return Data()


def test_task_statistics_on_a_hand_checked_example(toy):
    t = analysis.task_statistics(toy)
    row = t.loc["NR-AR"]
    assert row["n_annotated"] == 9 and row["n_pos"] == 7
    assert row["pos_rate (%)"] == pytest.approx(77.78)
    assert row["n_scaffolds_pos"] == 4
    assert row["top3_share (%)"] == pytest.approx(85.7)        # 6 / 7, et jamais > 100
    assert t.loc["SR-p53", "n_pos"] == 0 and np.isnan(t.loc["SR-p53", "top3_share (%)"])


def test_top3_share_is_a_proper_percentage(data):
    t = analysis.task_statistics(data)
    shares = t["top3_share (%)"].dropna()
    assert ((shares > 0) & (shares <= 100)).all()
    assert (t["annotated_share (%)"] <= 100).all()


def test_eda_table_joins_the_auc_of_each_evaluated_model(data, tmp_path):
    runs = Gaia(data).train("SVM_Linear", [0, 1], progress=False)
    results = evaluate_runs(data, runs, subsets=("val", "test"))
    table = analysis.eda_table(data, results, subset="test")
    assert "AUC_SVM_Linear_default_deterministic" in table.columns
    assert list(table.index) == list(analysis.TASK_NAMES)
    assert analysis.eda_table(data).shape[1] == 6                 # sans resultats : stats seules


def test_scaffold_distribution(data, tmp_path):
    stats = analysis.scaffold_distribution(data, tmp_path / "s.png")
    assert stats["n_molecules"] == len(data.df)
    assert stats["n_scaffolds"] == len(data.scaffold_groups)
    assert (tmp_path / "s.png").stat().st_size > 2000


def test_heatmap_and_comparison_figures(data, tmp_path):
    g = Gaia(data)
    results = evaluate_runs(data, g.train("SVM_Linear", [0, 1], progress=False),
                            subsets=("test",), variant="default")
    tuned = evaluate_runs(data, g.train("SVM_Linear", [0, 1], {"C": 0.1}, progress=False),
                          subsets=("test",), variant="tuned")
    both = pd.concat([results, tuned], ignore_index=True)
    assert analysis.plot_comparison(both, "test", tmp_path / "c.png").stat().st_size > 2000
    table = analysis.eda_table(data, both)
    assert analysis.correlation_heatmap(table, out=tmp_path / "h.png").stat().st_size > 2000
