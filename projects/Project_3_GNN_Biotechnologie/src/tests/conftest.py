"""Fixtures communes. Le projet est a plat : on ajoute sa racine au chemin d'import."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset import Data  # noqa: E402
from helpers import fake_tox21  # noqa: E402


@pytest.fixture(scope="session")
def data():
    """Un Data factice (700 molecules), construit UNE fois pour toute la session."""
    graphs = fake_tox21()
    with patch.object(Data, "load_tox21", lambda self, root=None: graphs):
        return Data()
