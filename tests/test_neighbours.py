import numpy as np


def test_matched_distance(tiny_run):
    n = np.load(tiny_run / "data" / "neighbours.npz")
    anchor = n["anchor_x"][:, None, :]
    for d in ("shear", "scale", "shift"):
        assert (n[f"{d}_dist"] > 0).all()
        for control in ("smooth", "white"):
            dist = np.linalg.norm(n[f"{d}_{control}"] - anchor, axis=-1)
            assert np.abs(dist - n[f"{d}_dist"]).max() < 1e-12
        own = np.linalg.norm(n[f"{d}_nbr"] - anchor, axis=-1)
        assert np.abs(own - n[f"{d}_dist"]).max() < 1e-12
