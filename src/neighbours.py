import numpy as np
from scipy.ndimage import gaussian_filter

from .common import DIRECTIONS
from .data import dilated_length, interpolate, recipe_row, render


def neighbour_kwargs(direction, value):
    if direction == "shear":
        return {"shear_delta": value}
    if direction == "scale":
        return {"scale_mult": 1.0 + value}
    if direction == "shift":
        return {"shift_delta": int(value)}
    raise ValueError(direction)


def unit(v):
    return v / np.linalg.norm(v)


def smooth_direction(rs, args):
    noise = gaussian_filter(rs.standard_normal(dilated_length(args)), 2)
    return unit(interpolate(noise, args["final_seq_length"]))


def white_direction(rs, args):
    return unit(rs.standard_normal(args["final_seq_length"]))


def build_neighbours(gen, args, anchor_index, steps, controls_seed):
    rs = np.random.RandomState(controls_seed)
    mean, std = float(gen["mean"]), float(gen["std"])
    n_anchor = len(anchor_index)
    length = args["final_seq_length"]
    out = {"anchor_x": gen["x_train"][anchor_index]}
    for direction in DIRECTIONS:
        values = steps[direction]
        shape = (n_anchor, len(values), length)
        nbr = np.empty(shape)
        smooth = np.empty(shape)
        white = np.empty(shape)
        dist = np.empty((n_anchor, len(values)))
        for a, idx in enumerate(anchor_index):
            rec = recipe_row(gen["recipes"], idx)
            tmpl = gen["templates"][gen["y_train"][idx]]
            anchor = out["anchor_x"][a]
            for s, value in enumerate(values):
                raw = render(tmpl, rec, args, **neighbour_kwargs(direction, value))
                nbr[a, s] = (raw - mean) / std
                dist[a, s] = np.linalg.norm(nbr[a, s] - anchor)
                smooth[a, s] = anchor + dist[a, s] * smooth_direction(rs, args)
                white[a, s] = anchor + dist[a, s] * white_direction(rs, args)
        out[f"{direction}_nbr"] = nbr
        out[f"{direction}_smooth"] = smooth
        out[f"{direction}_white"] = white
        out[f"{direction}_dist"] = dist
    return out
