import numpy as np
import pytest

from src import data as datamod
from src.common import ROOT
from src.neighbours import neighbour_kwargs


def test_recipe_replay_exact(gen, base_cfg):
    again = datamod.replay_all(gen["templates"], gen["y"], gen["recipes"], base_cfg["data"])
    assert np.abs(again - gen["raw"]).max() == 0


def test_matches_library_if_available(gen):
    mnist1d = pytest.importorskip("mnist1d.data")
    ds = mnist1d.make_dataset(mnist1d.get_dataset_args())
    assert np.abs(ds["x"] - gen["x_train"]).max() == 0
    assert (ds["y"] == gen["y_train"]).all()


@pytest.mark.parametrize("direction", ["shear", "scale", "shift"])
def test_zero_step_reproduces_anchor(gen, base_cfg, direction):
    args = base_cfg["data"]
    index, _ = datamod.select_anchors(gen, args, base_cfg["anchors"])
    for idx in index[:: max(1, len(index) // 25)]:
        rec = datamod.recipe_row(gen["recipes"], idx)
        raw = datamod.render(gen["templates"][gen["y_train"][idx]], rec, args, **neighbour_kwargs(direction, 0))
        x = (raw - float(gen["mean"])) / float(gen["std"])
        assert np.abs(x - gen["x_train"][idx]).max() == 0


def test_anchor_selection(gen, base_cfg):
    index, coeff = datamod.select_anchors(gen, base_cfg["data"], base_cfg["anchors"])
    assert len(index) == 200
    assert (np.bincount(gen["y_train"][index]) == 20).all()
    assert np.abs(coeff).max() <= 0.175
    assert 0.40 < (np.abs(datamod.shear_coefficient(gen["recipes"]["u_shear"][: gen["n_train"]], base_cfg["data"])) <= 0.175).mean() < 0.55


def test_dataset_sizes(gen):
    assert gen["x_train"].shape == (4000, 40)
    assert gen["x_test"].shape == (1000, 40)
