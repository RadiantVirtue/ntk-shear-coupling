import numpy as np
import pandas as pd
import torch

from .common import DIRECTIONS
from .kernel import coupling
from .model import params_float64


def load_params(path):
    state = torch.load(path, weights_only=True)
    return params_float64(state)


def measure_params(params, nbrs, anchors, steps, meta):
    frames = []
    anchor_x = nbrs["anchor_x"]
    n_anchor = len(anchor_x)
    for direction in DIRECTIONS:
        values = np.asarray(steps[direction])
        n_step = len(values)
        rep = np.repeat(anchor_x, n_step, axis=0)
        flat = {
            key: nbrs[f"{direction}_{key}"].reshape(n_anchor * n_step, -1)
            for key in ("nbr", "smooth", "white")
        }
        frames.append(
            pd.DataFrame(
                {
                    **meta,
                    "direction": direction,
                    "step_value": np.tile(values, n_anchor),
                    "anchor_id": np.repeat(anchors["anchor_id"].to_numpy(), n_step),
                    "anchor_class": np.repeat(anchors["class"].to_numpy(), n_step),
                    "distance": nbrs[f"{direction}_dist"].reshape(-1),
                    "S_neighbour": coupling(params, rep, flat["nbr"]),
                    "S_smooth": coupling(params, rep, flat["smooth"]),
                    "S_white": coupling(params, rep, flat["white"]),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
