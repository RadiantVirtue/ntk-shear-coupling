import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis
from .common import CONDITIONS, network_dir, now, plan_pairs, read_frame, update_manifest, write_frame
from .kernel import coupling
from .measure import load_params

NAMES = ("ramp", "quadratic", "half_cosine", "full_cosine")
LABELS = {
    "ramp": "Ramp (the shear direction)",
    "quadratic": "Centred quadratic",
    "half_cosine": "Half-cosine",
    "full_cosine": "Full cosine",
}


def project_out(v, basis):
    for b in basis:
        v = v - (v @ b) * b
    return v


def unit(v):
    return v / np.linalg.norm(v)


def fixed_directions(n=40):
    t = np.linspace(0.0, 1.0, n)
    const = unit(np.ones(n))
    ramp = unit(project_out(np.linspace(-0.5, 0.5, n), [const]))
    quad = unit(project_out((t - 0.5) ** 2, [const, ramp]))
    half = unit(project_out(np.cos(np.pi * t), [const, ramp, quad]))
    full = unit(project_out(np.cos(2 * np.pi * t), [const, ramp, quad, half]))
    return {"ramp": ramp, "quadratic": quad, "half_cosine": half, "full_cosine": full}


def build_fixed_controls(run_dir, cfg):
    run_dir = Path(run_dir)
    out = run_dir / "exploratory"
    out.mkdir(exist_ok=True)
    nbrs = np.load(run_dir / "data" / "neighbours.npz")
    steps = np.asarray(cfg["steps"]["shear"], dtype=float)
    sign = -np.sign(steps)[None, :, None]
    dist = nbrs["shear_dist"][:, :, None]
    anchor = nbrs["anchor_x"][:, None, :]
    dirs = fixed_directions(anchor.shape[-1])
    controls = {name: anchor + sign * dist * u[None, None, :] for name, u in dirs.items()}
    np.savez(out / "fixed_controls.npz", **{f"{k}_control": v for k, v in controls.items()}, **{f"{k}_vector": u for k, u in dirs.items()})
    diff = nbrs["shear_nbr"] - anchor
    diff = diff / np.linalg.norm(diff, axis=-1, keepdims=True)
    rows = []
    for name, u in dirs.items():
        cos_real = (diff * (sign * u[None, None, :])).sum(-1)
        row = {"direction": name, "min_cos_with_shear_neighbour_difference": cos_real.min(), "mean_cos_with_shear_neighbour_difference": cos_real.mean()}
        for other, v in dirs.items():
            row[f"cos_with_{other}"] = float(u @ v)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "direction_cosines.csv", index=False)
    return controls


def measure_fixed(run_dir, cfg, verbose=True):
    run_dir = Path(run_dir)
    out = run_dir / "exploratory"
    controls = build_fixed_controls(run_dir, cfg)
    nbrs = np.load(run_dir / "data" / "neighbours.npz")
    anchors = pd.read_csv(run_dir / "data" / "anchors.csv")
    steps = np.asarray(cfg["steps"]["shear"], dtype=float)
    n_anchor, n_step = len(anchors), len(steps)
    anchor_rep = np.repeat(nbrs["anchor_x"], n_step, axis=0)
    smooth = nbrs["shear_smooth"].reshape(n_anchor * n_step, -1)
    flat = {k: v.reshape(n_anchor * n_step, -1) for k, v in controls.items()}
    frames = []
    for width, seed in plan_pairs(cfg):
        for cond in CONDITIONS:
            netdir = network_dir(run_dir, width, seed, cond)
            for ck in ("init", "common", "final"):
                path = netdir / f"{ck}.pt"
                if not path.exists():
                    continue
                params = load_params(path)
                s_smooth = coupling(params, anchor_rep, smooth)
                for name in NAMES:
                    frames.append(
                        pd.DataFrame(
                            {
                                "width": width,
                                "pair_seed": seed,
                                "condition": cond,
                                "checkpoint": ck,
                                "direction": name,
                                "step_value": np.tile(steps, n_anchor),
                                "anchor_id": np.repeat(anchors["anchor_id"].to_numpy(), n_step),
                                "distance": nbrs["shear_dist"].reshape(-1),
                                "S_fixed": coupling(params, anchor_rep, flat[name]),
                                "S_smooth": s_smooth,
                            }
                        )
                    )
        if verbose:
            print(f"exploratory measurement: width {width} pair {seed}")
    m = pd.concat(frames, ignore_index=True)
    write_frame(m, out / "measure_fixed", both=True)
    return m


def analyse_fixed(run_dir, cfg):
    run_dir = Path(run_dir)
    out = run_dir / "exploratory"
    protocol = analysis.load_protocol(run_dir)
    m = read_frame(out / "measure_fixed")
    runs = pd.read_csv(run_dir / "runs.csv")
    m = m.assign(diff=m["S_fixed"] - m["S_smooth"])
    keys = analysis.KEYS + ["direction"]
    a = m.groupby(keys, as_index=False).agg(A=("diff", "mean"), n_anchors=("anchor_id", "nunique"), n_steps=("step_value", "nunique"))
    a["direction"] = "fixed_" + a["direction"]
    a = a.sort_values(keys).reset_index(drop=True)
    flags = analysis.both_reached_flags(runs)
    eff = []
    for comp in analysis.COMPARISONS:
        if comp in set(a["checkpoint"]):
            e = analysis._paired_change(a, "A", ["width", "pair_seed", "direction"], comp)
            e.insert(3, "comparison", comp)
            eff.append(e)
    effects = pd.concat(eff, ignore_index=True).merge(flags, on=["width", "pair_seed"], how="left")
    ramp = effects[effects["direction"] == "fixed_ramp"].set_index(["width", "pair_seed", "comparison"])
    contrasts = []
    for name in NAMES[1:]:
        other = effects[effects["direction"] == f"fixed_{name}"].set_index(["width", "pair_seed", "comparison"])
        c = pd.DataFrame({"d": ramp["d"] - other["d"], "both_reached": ramp["both_reached"]}).dropna().reset_index()
        c["direction"] = f"contrast_ramp_minus_{name}"
        c["dA_clean"] = np.nan
        c["dA_shuffled"] = np.nan
        contrasts.append(c[effects.columns])
    effects = pd.concat([effects] + contrasts, ignore_index=True)
    effects = effects.sort_values(["width", "direction", "comparison", "pair_seed"]).reset_index(drop=True)
    summary = analysis.summarise(effects, protocol["delta_min"], cfg["analysis"])
    a.to_csv(out / "alignment_fixed.csv", index=False)
    effects.to_csv(out / "effects_fixed.csv", index=False)
    summary.to_csv(out / "summary_fixed.csv", index=False)
    return a, effects, summary


def figure_fixed(run_dir, cfg):
    import matplotlib.pyplot as plt

    from .figures import save_figure

    run_dir = Path(run_dir)
    protocol = analysis.load_protocol(run_dir)
    s = pd.read_csv(run_dir / "exploratory" / "summary_fixed.csv")
    w = protocol["primary_width"]
    s = s[(s["width"] == w) & (s["comparison"] == "final")].set_index("direction")
    order = [f"fixed_{n}" for n in NAMES] + [f"contrast_ramp_minus_{n}" for n in NAMES[1:]]
    order = [o for o in order if o in s.index]
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(order) + 2))
    y = np.arange(len(order))[::-1]
    ax.axvspan(-protocol["delta_min"], protocol["delta_min"], color="#bbbbbb", alpha=0.4, label="±δ_min")
    ax.axvline(0, color="black", lw=1)
    labels = []
    for yi, name in zip(y, order):
        r = s.loc[name]
        ax.errorbar(r["mean_d"], yi, xerr=[[r["mean_d"] - r["ci_low"]], [r["ci_high"] - r["mean_d"]]], fmt="o", color="black" if name.startswith("fixed_") else "#CC79A7", capsize=4)
        base = name.replace("fixed_", "").replace("contrast_ramp_minus_", "")
        labels.append((LABELS[base] if name.startswith("fixed_") else f"Ramp minus {LABELS[base].lower()}") + f"  (n={int(r['n_pairs'])})")
    ax.set_yticks(y, labels)
    ax.set_xlabel("Paired effect d  [coupling S]\n(mean, 95% t-interval)")
    ax.set_title("EXPLORATORY: added after the confirmatory run", fontsize=9, color="#a00000")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    data = s.loc[order].reset_index()
    save_figure(fig, data, run_dir, "fig6_fixed_directions", f"Exploratory. Width {w}, final checkpoint. Interval: 95% t-interval across pairs. Pink rows: paired difference between the ramp effect and each other fixed direction.")


def run_exploratory(run_dir, cfg=None, verbose=True):
    from .common import load_config

    run_dir = Path(run_dir)
    cfg = cfg or load_config(run_dir / "config.yaml")
    measure_fixed(run_dir, cfg, verbose)
    analyse_fixed(run_dir, cfg)
    figure_fixed(run_dir, cfg)
    update_manifest(run_dir, exploratory_added=now())
    return run_dir / "exploratory"
