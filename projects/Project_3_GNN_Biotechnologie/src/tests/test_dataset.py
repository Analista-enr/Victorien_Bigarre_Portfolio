import numpy as np
import pytest
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from unittest.mock import patch

from dataset import TASK_NAMES, Data
from helpers import make_graph

NAN = np.nan


def y(*vals):
    return list(vals) + [NAN] * (12 - len(vals))


def build(graphs):
    with patch.object(Data, "load_tox21", lambda self, root=None: graphs):
        return Data()


def test_clean_dataset_duplicates_and_invalid():
    a = make_graph("CCCCCCCCC", y(1, NAN, 0))
    b = make_graph("CCCCCCCCC", y(NAN, 1, 0))          # complementaire de a -> fusion
    c = make_graph("CCCCCCCCCC", y(1, 0))
    d = make_graph("CCCCCCCCCC", y(0, 0))              # conflit 0/1 avec c -> supprime
    e = make_graph("CCCCCCCCCC", y(1, 0))              # 3e copie apres un conflit
    same = make_graph("CCO", y(1, 0))
    graphs = [a, b, c, d, e, same, make_graph("CCO", y(1, 0)),   # doublon identique
              make_graph("not_a_smiles", y(1))]                   # invalide
    a_before, b_before = a.y.clone(), b.y.clone()

    data = build(graphs)
    r = data.df_report
    assert r["n_invalid_smiles"] == 1
    assert r["n_duplicates_merged"] == 1
    assert r["n_duplicates_identical"] == 2            # CCO + 3e copie identique a la 1re
    assert r["n_conflicting_molecules_removed"] == 1
    assert r["n_final"] == 2 == len(data.df) == len(data.mols) == len(data.labels)

    smiles = [Chem.MolToSmiles(m) for m in data.mols]
    assert "CCCCCCCCCC" not in smiles
    merged = data.labels[smiles.index("CCCCCCCCC")]
    assert merged[0] == 1 and merged[1] == 1 and merged[2] == 0
    # les graphes d'entree ne sont jamais modifies en place
    assert torch.equal(a.y.nan_to_num(-1), a_before.nan_to_num(-1))
    assert torch.equal(b.y.nan_to_num(-1), b_before.nan_to_num(-1))


def test_expensive_quantities_are_lazy(data):
    fresh = build([make_graph(s, y(1, 0)) for s in ["CCO", "c1ccccc1", "CCN", "C1CCCCC1C"]])
    assert "features" not in fresh.__dict__ and "gram_tanimoto" not in fresh.__dict__
    X = fresh.features
    assert fresh.features is X                          # mis en cache
    assert X.dtype == np.float32 and X.shape == (4, 2048)


def test_tanimoto_matches_rdkit(data):
    G = data.gram_tanimoto
    assert G.dtype == np.float32 and not np.isnan(G).any()
    assert np.allclose(G, G.T) and np.allclose(np.diag(G), 1.0)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in data.mols]
    assert np.allclose(G[5], DataStructs.BulkTanimotoSimilarity(fps[5], fps), atol=1e-6)


def test_tanimoto_empty_fingerprints_give_zero_not_nan(data):
    Z = np.zeros((2, 8), np.float32)
    Z[1, :2] = 1
    K = data.tanimoto_kernel(Z, Z)
    assert K.tolist() == [[0.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize("split", ["deterministic", "balanced_random"])
def test_split_partitions_the_dataset(data, split):
    for seed in range(3):
        train, val, test = data.get_split(seed, split)
        assert len(val) > 0 and len(test) > 0
        assert len(train) + len(val) + len(test) == len(data.df)
        assert len(set(train) | set(val) | set(test)) == len(data.df)
        assert all(s.dtype == np.int64 for s in (train, val, test))
        assert all(np.array_equal(a, b) for a, b in
                   zip(data.get_split(seed, split), (train, val, test)))   # reproductible


def test_scaffold_families_never_straddle_splits(data):
    train, val, test = data.get_split(0, "deterministic")
    where = {i: "train" for i in train} | {i: "val" for i in val} | {i: "test" for i in test}
    for group in data.scaffold_groups:
        assert len({where[i] for i in group}) == 1


def test_balanced_split_changes_with_seed(data):
    a = data.get_split(0, "balanced_random")[2]
    b = data.get_split(1, "balanced_random")[2]
    assert not np.array_equal(a, b)


def test_get_split_unknown_name(data):
    with pytest.raises(ValueError, match="split inconnu"):
        data.get_split(0, "oops")


def test_scaffold_split_rejects_foreign_dataset(data):
    with pytest.raises(ValueError):
        data.scaffold_split(data.df[:5])


def test_labels_shape_matches_tasks(data):
    assert data.labels.shape == (len(data.df), len(TASK_NAMES))
