
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import t_interval
from .common import CONDITIONS, DIRECTIONS, network_dir, now, plan_pairs, read_frame, update_manifest
from .exploratory import NAMES as FIXED_NAMES
from .exploratory import fixed_directions
from .measure import load_params

CHECKPOINTS = ("init", "final", "common")
CONTROLS = ("nbr", "smooth", "white")
COLOURS = {"init": "#999999", "clean": "#0072B2", "shuffled": "#D55E00"}
BANNER = "EXPLORATORY: added after the confirmatory run"


def _out(run_dir):
    out = Path(run_dir) / "exploratory" / "mechanism"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _forward(p, x):
    pre = x @ p["W1"].T + p["b1"]
    return pre > 0, np.maximum(pre, 0) @ p["W2"].T + p["b2"]


def _paired(df, value, keys, level):
    wide = df.pivot_table(index=keys + ["pair_seed"], columns="condition", values=value).reset_index()
    wide["d"] = wide["clean"] - wide["shuffled"]
    rows = []
    for key, g in wide.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        d = g["d"].to_numpy()
        sd, lo, hi = t_interval(d, level)
        rows.append({**dict(zip(keys, key)), "n_pairs": len(d), "clean": g["clean"].mean(),
                     "shuffled": g["shuffled"].mean(), "mean_d": d.mean(), "sd_d": sd, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def decomposition(run_dir):
    m = read_frame(Path(run_dir) / "measure")
    s = m.groupby(["width", "pair_seed", "condition", "checkpoint", "direction"], as_index=False)[
        ["S_neighbour", "S_smooth", "S_white"]].mean()
    init = s[s["checkpoint"] == "init"].drop(columns="checkpoint")
    s = s[s["checkpoint"] != "init"].merge(init, on=["width", "pair_seed", "condition", "direction"], suffixes=("", "_init"))
    for c in ("S_neighbour", "S_smooth", "S_white"):
        s[f"d{c}"] = s[c] - s[f"{c}_init"]
    s["protection"] = 1 - s["dS_neighbour"] / s["dS_smooth"]
    return s


def network_table(run_dir, cfg, verbose=True):
    run_dir = Path(run_dir)
    nbrs = np.load(run_dir / "data" / "neighbours.npz")
    anchors = nbrs["anchor_x"]
    dirs = fixed_directions(anchors.shape[1])
    big = None
    rows = []
    for width, seed in plan_pairs(cfg):
        for cond in CONDITIONS:
            for ck in CHECKPOINTS:
                path = network_dir(run_dir, width, seed, cond) / f"{ck}.pt"
                if not path.exists():
                    continue
                p = load_params(path)
                base = {"width": width, "pair_seed": seed, "condition": cond, "checkpoint": ck}

                w = p["W1"] / np.linalg.norm(p["W1"], axis=1, keepdims=True)
                c = (p["W2"] ** 2).sum(axis=0)
                for name in FIXED_NAMES:
                    cos = np.abs(w @ dirs[name])
                    rows.append({**base, "quantity": "weight_cos", "direction": name, "kind": "mean", "value": cos.mean()})
                    rows.append({**base, "quantity": "weight_cos", "direction": name, "kind": "c_weighted", "value": (c * cos).sum() / c.sum()})

                mask_a, logit_a = _forward(p, anchors)
                pred_a = logit_a.argmax(1)
                for direction in DIRECTIONS:
                    for kind in CONTROLS:
                        x = nbrs[f"{direction}_{kind}"]
                        n_a, n_s, _ = x.shape
                        if big is None:
                            big = [0, n_s - 1]
                        mask_b, logit_b = _forward(p, x.reshape(n_a * n_s, -1))
                        mask_b = mask_b.reshape(n_a, n_s, -1)
                        inter = (mask_a[:, None, :] & mask_b).sum(-1)
                        union = (mask_a[:, None, :] | mask_b).sum(-1)
                        flip = logit_b.argmax(1).reshape(n_a, n_s) != pred_a[:, None]
                        for q, v in (("unit_overlap", (inter / np.maximum(union, 1)).mean()),
                                     ("flip_rate", flip.mean()),
                                     ("flip_rate_largest", flip[:, big].mean())):
                            rows.append({**base, "quantity": q, "direction": direction, "kind": kind, "value": v})
            if verbose:
                print(f"mechanism: width {width} pair {seed} done")
    return pd.DataFrame(rows)


def class_effects(run_dir, checkpoint="final"):
    run_dir = Path(run_dir)
    m = read_frame(run_dir / "measure")
    m = m[m["direction"] == "shear"].assign(A=lambda t: t["S_neighbour"] - t["S_smooth"])
    anchors = pd.read_csv(run_dir / "data" / "anchors.csv")

    def per(level):
        a = m.groupby(["width", "pair_seed", "condition", "checkpoint", level], as_index=False)["A"].mean()
        a = a[a["checkpoint"].isin(["init", checkpoint])].pivot_table(
            index=["width", "pair_seed", "condition", level], columns="checkpoint", values="A").reset_index()
        a["dA"] = a[checkpoint] - a["init"]
        return a

    cls = _paired(per("anchor_class").rename(columns={"anchor_class": "anchor_class"}), "dA", ["width", "anchor_class"], 0.95)
    anc = per("anchor_id")
    wide = anc.pivot_table(index=["width", "anchor_id"], columns="condition", values="dA").reset_index()
    wide = wide.assign(d=wide["clean"] - wide["shuffled"]).merge(anchors[["anchor_id", "shear_coeff"]], on="anchor_id")
    rho = [{"width": w, "spearman_rho": stats.spearmanr(g["d"], g["shear_coeff"].abs())[0],
            "p_value": stats.spearmanr(g["d"], g["shear_coeff"].abs())[1], "n_anchors": len(g)}
           for w, g in wide.groupby("width")]
    return cls, pd.DataFrame(rho)


def width_scaling(run_dir):
    s = pd.read_csv(Path(run_dir) / "summary.csv")
    s = s[(s["direction"] == "shear") & (s["comparison"] == "final")].sort_values("width")
    slope, intercept = np.polyfit(np.log(s["width"]), np.log(s["mean_d"]), 1)
    return pd.DataFrame([{"widths": ",".join(map(str, s["width"])), "slope": slope, "intercept": intercept}])


def summarise(decomp, nets, level):
    d = decomp[decomp["checkpoint"] == "final"]
    dec = pd.concat([_paired(d, v, ["width", "direction"], level).assign(quantity=v)
                     for v in ("dS_neighbour", "dS_smooth", "protection")], ignore_index=True)
    f = nets[nets["checkpoint"] == "final"]
    net = _paired(f, "value", ["width", "quantity", "direction", "kind"], level)
    init = (nets[nets["checkpoint"] == "init"].groupby(["width", "quantity", "direction", "kind"], as_index=False)["value"]
            .mean().rename(columns={"value": "init"}))
    return dec, net.merge(init, on=["width", "quantity", "direction", "kind"], how="left")


def figure_mechanism(out, decomp, nets, width=256):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))

    ax = axes[0]
    d = decomp[(decomp["checkpoint"] == "final") & (decomp["direction"] == "shear")]
    widths = sorted(d["width"].unique())
    xs = np.arange(len(widths))
    for j, (cond, col) in enumerate((("clean", "dS_neighbour"), ("clean", "dS_smooth"),
                                     ("shuffled", "dS_neighbour"), ("shuffled", "dS_smooth"))):
        g = d[d["condition"] == cond].groupby("width")[col]
        ax.bar(xs + (j - 1.5) * 0.2, g.mean().values, 0.2, yerr=g.std().values, capsize=2,
               color=COLOURS[cond], alpha=1.0 if col == "dS_neighbour" else 0.4,
               label=f"{cond}: {'shear neighbour' if col == 'dS_neighbour' else 'smooth control'}")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs, [str(w) for w in widths])
    ax.set_xlabel("width")
    ax.set_ylabel("change in mean S from init")
    ax.set_title("(a) Training lowers coupling;\nclean labels spare shear", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    ax = axes[1]
    w = nets[(nets["width"] == width) & (nets["quantity"] == "weight_cos") & (nets["kind"] == "c_weighted")]
    xs = np.arange(len(FIXED_NAMES))
    groups = (("init", w[(w["checkpoint"] == "init") & (w["condition"] == "clean")]),
              ("clean", w[(w["checkpoint"] == "final") & (w["condition"] == "clean")]),
              ("shuffled", w[(w["checkpoint"] == "final") & (w["condition"] == "shuffled")]))
    for j, (name, g) in enumerate(groups):
        agg = g.groupby("direction")["value"].agg(["mean", "std"]).reindex(FIXED_NAMES)
        ax.bar(xs + (j - 1) * 0.27, agg["mean"], 0.27, yerr=agg["std"], capsize=2, color=COLOURS[name],
               label="initialisation" if name == "init" else f"{name}, final")
    ax.axhline(np.sqrt(2 / (np.pi * 40)), color="black", ls=":", lw=1, label="random direction")
    ax.set_xticks(xs, ["ramp\n(shear)", "quadratic", "half-cos", "full cos"], fontsize=8)
    ax.set_ylabel("|cos(w_j, u)|, weighted by c_j")
    ax.set_title(f"(b) Clean training turns units\naway from the ramp (width {width})", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    ax = axes[2]
    u = nets[(nets["width"] == width) & (nets["quantity"] == "unit_overlap") & (nets["kind"].isin(["nbr", "smooth"]))]
    labels, k = [], 0
    for direction in DIRECTIONS:
        for kind in ("nbr", "smooth"):
            for j, (name, ck, cond) in enumerate((("init", "init", "clean"), ("clean", "final", "clean"),
                                                   ("shuffled", "final", "shuffled"))):
                g = u[(u["direction"] == direction) & (u["kind"] == kind) & (u["checkpoint"] == ck) & (u["condition"] == cond)]
                ax.bar(k + (j - 1) * 0.27, g["value"].mean(), 0.27, yerr=g["value"].std(), capsize=2,
                       color=COLOURS[name], alpha=1.0 if kind == "nbr" else 0.4)
            labels.append(f"{direction}\n{'nbr' if kind == 'nbr' else 'ctrl'}")
            k += 1
    ax.set_xticks(np.arange(k), labels, fontsize=8)
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Jaccard overlap of active units")
    ax.set_title(f"(c) Shared active units with anchor\n(width {width}; faded = control)", fontsize=10)

    fig.suptitle(BANNER, fontsize=9, color="#a00000")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig7_mechanism.{ext}", dpi=200)
    plt.close(fig)


def figure_flips(out, nets, width=256):
    f = nets[(nets["width"] == width) & (nets["quantity"] == "flip_rate") & (nets["kind"].isin(["nbr", "smooth"]))]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    labels, k = [], 0
    for direction in DIRECTIONS:
        for kind in ("nbr", "smooth"):
            for j, (name, ck, cond) in enumerate((("init", "init", "clean"), ("clean", "final", "clean"),
                                                   ("shuffled", "final", "shuffled"))):
                g = f[(f["direction"] == direction) & (f["kind"] == kind) & (f["checkpoint"] == ck) & (f["condition"] == cond)]
                ax.bar(k + (j - 1) * 0.27, g["value"].mean(), 0.27, yerr=g["value"].std(), capsize=2,
                       color=COLOURS[name], alpha=1.0 if kind == "nbr" else 0.4,
                       label=(("initialisation" if name == "init" else f"{name}, final") if k == 0 else None))
            labels.append(f"{direction}\n{'neighbour' if kind == 'nbr' else 'control'}")
            k += 1
    ax.set_xticks(np.arange(k), labels, fontsize=8)
    ax.set_ylabel("predicted class differs from anchor")
    ax.set_title(f"Prediction flips under each perturbation (width {width}; faded = matched smooth control)", fontsize=9)
    ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(BANNER, fontsize=9, color="#a00000")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig8_prediction_flips.{ext}", dpi=200)
    plt.close(fig)


def run_mechanism(run_dir, cfg=None, verbose=True):
    from .common import load_config

    run_dir = Path(run_dir)
    cfg = cfg or load_config(run_dir / "config.yaml")
    level = cfg["analysis"]["ci_level"]
    out = _out(run_dir)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    decomp = decomposition(run_dir)
    nets = network_table(run_dir, cfg, verbose)
    dec_sum, net_sum = summarise(decomp, nets, level)
    cls, rho = class_effects(run_dir)
    scaling = width_scaling(run_dir)

    decomp.to_csv(out / "decomposition.csv", index=False)
    nets.to_csv(out / "network_measures.csv", index=False)
    dec_sum.to_csv(out / "summary_decomposition.csv", index=False)
    net_sum.to_csv(out / "summary_network_measures.csv", index=False)
    cls.to_csv(out / "class_effects.csv", index=False)
    rho.to_csv(out / "anchor_shear_correlation.csv", index=False)
    scaling.to_csv(out / "width_scaling.csv", index=False)

    figure_mechanism(fig_dir, decomp, nets)
    figure_flips(fig_dir, nets)
    update_manifest(run_dir, mechanism_added=now())
    return out

