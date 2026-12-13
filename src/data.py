import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter

EPS = 1e-8


def templates():
    d0 = np.asarray([5, 6, 6.5, 6.75, 7, 7, 7, 7, 6.75, 6.5, 6, 5])
    d1 = np.asarray([5, 3, 3, 3.4, 3.8, 4.2, 4.6, 5, 5.4, 5.8, 5, 5])
    d2 = np.asarray([5, 6, 6.5, 6.5, 6, 5.25, 4.75, 4, 3.5, 3.5, 4, 5])
    d3 = np.asarray([5, 6, 6.5, 6.5, 6, 5, 5, 6, 6.5, 6.5, 6, 5])
    d4 = np.asarray([5, 4.4, 3.8, 3.2, 2.6, 2.6, 5, 5, 5, 5, 5, 5])
    d5 = np.asarray([5, 3, 3, 3, 3, 5, 6, 6.5, 6.5, 6, 4.5, 5])
    d6 = np.asarray([5, 4, 3.5, 3.25, 3, 3, 3, 3, 3.25, 3.5, 4, 5])
    d7 = np.asarray([5, 7, 7, 6.6, 6.2, 5.8, 5.4, 5, 4.6, 4.2, 5, 5])
    d8 = np.asarray([5, 4, 3.5, 3.5, 4, 5, 5, 4, 3.5, 3.5, 4, 5])
    d9 = np.asarray([5, 4, 3.5, 3.5, 4, 5, 5, 5, 5, 4.7, 4.3, 5])
    x = np.stack([d0, d1, d2, d3, d4, d5, d6, d7, d8, d9])
    x -= x.mean(1, keepdims=True)
    x /= x.std(1, keepdims=True)
    x -= x[:, :1]
    return x / 6.0


def interpolate(x, n):
    scale = np.linspace(0, 1, len(x))
    new_scale = np.linspace(0, 1, n)
    return interp1d(scale, x, axis=0, kind="linear")(new_scale)


def dilated_length(args):
    return args["template_len"] + args["padding"][-1]


def draw_recipe(rs, args):
    length = dilated_length(args)
    return {
        "u_pad": rs.rand(),
        "u_scale": rs.rand(),
        "shift": rs.choice(args["max_translation"]),
        "n_corr": rs.randn(length),
        "n_iid": rs.randn(length),
        "u_shear": rs.rand(),
    }


def shear_coefficient(u_shear, args):
    return args["shear_scale"] * (u_shear - 0.5)


def render(template, recipe, args, shear_delta=0.0, scale_mult=1.0, shift_delta=0):
    low, high = args["padding"]
    length = dilated_length(args)
    p = low + int(recipe["u_pad"] * (high - low + 1))
    x = np.concatenate([template + EPS, np.zeros(p)])
    x = interpolate(x, length)
    x = x * (1 + args["scale_coeff"] * (recipe["u_scale"] - 0.5))
    x = x * scale_mult
    x = np.roll(x, int(recipe["shift"]) + int(shift_delta))
    mask = x != 0
    corr = gaussian_filter(args["corr_noise_scale"] * recipe["n_corr"], 2)
    x = mask * x + (1 - mask) * corr
    x = x + args["iid_noise_scale"] * recipe["n_iid"]
    coeff = shear_coefficient(recipe["u_shear"], args) + shear_delta
    x = x - coeff * np.linspace(-0.5, 0.5, len(x))
    return interpolate(x, args["final_seq_length"])


def recipe_row(recipes, i):
    return {k: recipes[k][i] for k in recipes}


def generate(args):
    rs = np.random.RandomState(args["seed"])
    tmpl = templates()
    per_class = args["num_samples"] // len(tmpl)
    rows, labels = [], []
    for label in range(len(tmpl)):
        for _ in range(per_class):
            rec = draw_recipe(rs, args)
            rows.append(rec)
            labels.append(label)
    order = rs.permutation(len(labels))
    recipes = {k: np.stack([np.asarray(r[k]) for r in rows])[order] for k in rows[0]}
    recipes["shift"] = recipes["shift"].astype(np.int64)
    y = np.asarray(labels, dtype=np.int64)[order]
    raw = replay_all(tmpl, y, recipes, args)
    mean, std = raw.mean(), raw.std()
    n_train = int(len(y) * args["train_split"])
    x = (raw - mean) / std
    return {
        "x_train": x[:n_train],
        "y_train": y[:n_train],
        "x_test": x[n_train:],
        "y_test": y[n_train:],
        "raw": raw,
        "y": y,
        "recipes": recipes,
        "mean": np.float64(mean),
        "std": np.float64(std),
        "templates": tmpl,
        "n_train": n_train,
    }


def replay_all(tmpl, y, recipes, args, **deltas):
    out = np.empty((len(y), args["final_seq_length"]))
    for i in range(len(y)):
        out[i] = render(tmpl[y[i]], recipe_row(recipes, i), args, **deltas)
    return out


def select_anchors(gen, args, anchor_cfg):
    coeff = shear_coefficient(gen["recipes"]["u_shear"][: gen["n_train"]], args)
    ok = np.abs(coeff) <= anchor_cfg["max_abs_shear"]
    rs = np.random.RandomState(anchor_cfg["seed"])
    picked = []
    for label in range(10):
        pool = np.flatnonzero(ok & (gen["y_train"] == label))
        picked.extend(np.sort(rs.choice(pool, anchor_cfg["per_class"], replace=False)))
    picked = np.asarray(picked, dtype=np.int64)
    return picked, coeff[picked]


def class_counts(y):
    return np.bincount(y, minlength=10)
