import hashlib

import numpy as np
import pandas as pd

from src import exploratory
from src.common import load_config


def test_directions_unit_and_orthogonal_to_ramp():
    dirs = exploratory.fixed_directions(40)
    for name, u in dirs.items():
        assert abs(np.linalg.norm(u) - 1) < 1e-12
        assert abs(u.sum()) < 1e-10
        if name != "ramp":
            assert abs(u @ dirs["ramp"]) < 1e-10


def test_ramp_matches_shear_and_distances_matched(tiny_run, tiny_cfg):
    exploratory.run_exploratory(tiny_run, tiny_cfg, verbose=False)
    cos = pd.read_csv(tiny_run / "exploratory" / "direction_cosines.csv").set_index("direction")
    assert cos.loc["ramp", "min_cos_with_shear_neighbour_difference"] > 0.999
    n = np.load(tiny_run / "data" / "neighbours.npz")
    f = np.load(tiny_run / "exploratory" / "fixed_controls.npz")
    for name in exploratory.NAMES:
        dist = np.linalg.norm(f[f"{name}_control"] - n["anchor_x"][:, None, :], axis=-1)
        assert np.abs(dist - n["shear_dist"]).max() < 1e-12


def test_exploratory_outputs_reproducible(tiny_run, tiny_cfg):
    names = ["alignment_fixed.csv", "effects_fixed.csv", "summary_fixed.csv"]
    digest = lambda: {n: hashlib.sha256((tiny_run / "exploratory" / n).read_bytes()).hexdigest() for n in names}
    exploratory.analyse_fixed(tiny_run, tiny_cfg)
    first = digest()
    exploratory.analyse_fixed(tiny_run, tiny_cfg)
    assert digest() == first
    s = pd.read_csv(tiny_run / "exploratory" / "summary_fixed.csv")
    assert any(s["direction"].str.startswith("contrast_ramp_minus_"))
