import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .common import read_frame

KEYS = ["width", "pair_seed", "condition", "checkpoint"]
VARIANTS = {
    "shear": ("shear", "S_smooth", None),
    "scale": ("scale", "S_smooth", None),
    "shift": ("shift", "S_smooth", None),
    "shear_white": ("shear", "S_white", None),
    "shear_core": ("shear", "S_smooth", "core"),
}
COMPARISONS = ("final", "common")


def load_protocol(run_dir):
    return json.loads((Path(run_dir) / "protocol.json").read_text())


def alignment_tables(measure, anchors, core_abs):
    per_step, overall = [], []
    for name, (direction, control, subset) in VARIANTS.items():
        m = measure[measure["direction"] == direction]
        if subset == "core":
            keep = anchors.loc[anchors["shear_coeff"].abs() <= core_abs, "anchor_id"]
            m = m[m["anchor_id"].isin(keep)]
        m = m.assign(diff=m["S_neighbour"] - m[control])
        s = m.groupby(KEYS + ["step_value"], as_index=False).agg(
            mean_diff=("diff", "mean"), n_anchors=("anchor_id", "nunique")
        )
        s.insert(4, "direction", name)
        per_step.append(s)
        a = m.groupby(KEYS, as_index=False).agg(
            A=("diff", "mean"), n_anchors=("anchor_id", "nunique"), n_steps=("step_value", "nunique")
        )
        a.insert(4, "direction", name)
        overall.append(a)
    sort_a = KEYS + ["direction"]
    alignment = pd.concat(overall, ignore_index=True).sort_values(sort_a).reset_index(drop=True)
    steps = pd.concat(per_step, ignore_index=True).sort_values(sort_a + ["step_value"]).reset_index(drop=True)
    return alignment, steps


def _paired_change(table, value, group, checkpoint):
    init = table[table["checkpoint"] == "init"].rename(columns={value: "v_init"})
    ck = table[table["checkpoint"] == checkpoint].rename(columns={value: "v_ck"})
    on = group + ["condition"]
    merged = ck.merge(init[on + ["v_init"]], on=on)
    merged["dA"] = merged["v_ck"] - merged["v_init"]
    wide = merged.pivot(index=group, columns="condition", values="dA").reset_index()
    wide.columns.name = None
    wide = wide.dropna(subset=["clean", "shuffled"])
    wide = wide.rename(columns={"clean": "dA_clean", "shuffled": "dA_shuffled"})
    wide["d"] = wide["dA_clean"] - wide["dA_shuffled"]
    return wide


def both_reached_flags(runs):
    r = runs.pivot_table(index=["width", "pair_seed"], columns="condition", values="reached_target", aggfunc="first")
    r["both_reached"] = r["clean"].astype(bool) & r["shuffled"].astype(bool)
    return r[["both_reached"]].reset_index()


def effects_tables(alignment, steps, runs):
    flags = both_reached_flags(runs)
    eff, eff_steps = [], []
    for comp in COMPARISONS:
        if comp not in set(alignment["checkpoint"]):
            continue
        e = _paired_change(alignment, "A", ["width", "pair_seed", "direction"], comp)
        e.insert(3, "comparison", comp)
        eff.append(e)
        s = _paired_change(steps, "mean_diff", ["width", "pair_seed", "direction", "step_value"], comp)
        s.insert(4, "comparison", comp)
        eff_steps.append(s)
    effects = pd.concat(eff, ignore_index=True).merge(flags, on=["width", "pair_seed"], how="left")
    esteps = pd.concat(eff_steps, ignore_index=True).merge(flags, on=["width", "pair_seed"], how="left")
    effects = effects.sort_values(["width", "direction", "comparison", "pair_seed"]).reset_index(drop=True)
    esteps = esteps.sort_values(["width", "direction", "comparison", "step_value", "pair_seed"]).reset_index(drop=True)
    return effects, esteps


def conclusion(ci_low, ci_high, delta_min):
    if np.isnan(ci_low):
        return "insufficient pairs"
    if ci_low > 0:
        return "Label-dependent alignment in this setting"
    if ci_low > -delta_min and ci_high < delta_min:
        return "Effect bounded as negligible"
    if ci_high < 0:
        return "Opposite-sign label-dependent effect"
    return "Inconclusive"


def t_interval(d, level):
    n = len(d)
    if n < 2:
        return np.nan, np.nan, np.nan
    sd = d.std(ddof=1)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * sd / np.sqrt(n)
    return sd, d.mean() - half, d.mean() + half


def bootstrap_interval(d, level, resamples, seed):
    if len(d) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(resamples, len(d)))].mean(axis=1)
    lo, hi = np.quantile(means, [0.5 - level / 2, 0.5 + level / 2])
    return lo, hi


def summarise(effects, delta_min, acfg):
    rows = []
    groups = effects.groupby(["width", "direction", "comparison"], sort=True)
    for i, ((width, direction, comp), g) in enumerate(groups):
        used = g[g["both_reached"]] if comp == "final" else g
        d = used["d"].to_numpy()
        sd, lo, hi = t_interval(d, acfg["ci_level"])
        blo, bhi = bootstrap_interval(d, acfg["ci_level"], acfg["bootstrap_resamples"], [acfg["bootstrap_seed"], i])
        rows.append(
            {
                "width": width,
                "direction": direction,
                "comparison": comp,
                "n_pairs": len(d),
                "n_excluded": len(g) - len(d),
                "mean_d": d.mean() if len(d) else np.nan,
                "sd_d": sd,
                "ci_low": lo,
                "ci_high": hi,
                "boot_low": blo,
                "boot_high": bhi,
                "delta_min": delta_min,
                "conclusion": conclusion(lo, hi, delta_min),
            }
        )
    return pd.DataFrame(rows)


def training_fit_table(runs):
    rows = []
    for (width, cond), g in runs.groupby(["width", "condition"], sort=True):
        hit = g[g["reached_target"].astype(bool)]["updates_to_target"]
        rows.append(
            {
                "width": width,
                "condition": cond,
                "n_networks": len(g),
                "n_reached": int(g["reached_target"].astype(bool).sum()),
                "median_updates_to_target": hit.median() if len(hit) else np.nan,
                "min_updates_to_target": hit.min() if len(hit) else np.nan,
                "max_updates_to_target": hit.max() if len(hit) else np.nan,
                "mean_final_train_err": g["final_train_err"].mean(),
                "mean_final_test_err": g["final_test_err"].mean(),
            }
        )
    return pd.DataFrame(rows)


def _zscore(v):
    sd = v.std(ddof=0)
    return (v - v.mean()) / sd if sd > 0 else v * 0.0


def error_probe(alignment, runs):
    a = alignment[(alignment["checkpoint"] == "final") & (alignment["direction"] == "shear")]
    m = a.merge(runs, on=["width", "pair_seed", "condition"])
    rows = []
    for (width, cond), g in m.groupby(["width", "condition"], sort=True):
        n = len(g)
        row = {"width": width, "condition": cond, "n": n, "spearman_rho": np.nan, "delta_R2": np.nan, "p_value": np.nan}
        if n >= 8:
            y = g["final_test_err"].to_numpy(dtype=float)
            ctrl = [np.ones(n), _zscore(np.log(g["final_update"].to_numpy(dtype=float))), _zscore(g["final_train_loss"].to_numpy(dtype=float))]
            x0 = np.column_stack(ctrl)
            x1 = np.column_stack(ctrl + [_zscore(g["A"].to_numpy(dtype=float))])
            tot = ((y - y.mean()) ** 2).sum()
            if tot > 0:
                r2 = [1 - ((y - x @ np.linalg.lstsq(x, y, rcond=None)[0]) ** 2).sum() / tot for x in (x0, x1)]
                dof = n - x1.shape[1]
                f = (r2[1] - r2[0]) / max((1 - r2[1]) / dof, 1e-300)
                row.update(
                    spearman_rho=stats.spearmanr(g["A"], y)[0],
                    delta_R2=r2[1] - r2[0],
                    p_value=stats.f.sf(f, 1, dof),
                )
        rows.append(row)
    return pd.DataFrame(rows)


def primary_table(summary, width):
    t = summary[(summary["width"] == width) & (summary["direction"] == "shear") & (summary["comparison"] == "final")]
    return t[["width", "n_pairs", "mean_d", "ci_low", "ci_high", "boot_low", "boot_high", "delta_min", "conclusion"]]


def secondary_table(summary, width):
    t = summary[~((summary["width"] == width) & (summary["direction"] == "shear") & (summary["comparison"] == "final"))]
    return t[["direction", "width", "comparison", "n_pairs", "mean_d", "ci_low", "ci_high"]]


def run_analysis(run_dir, acfg, anchors=None):
    run_dir = Path(run_dir)
    protocol = load_protocol(run_dir)
    measure = read_frame(run_dir / "measure")
    runs = pd.read_csv(run_dir / "runs.csv")
    anchors = pd.read_csv(run_dir / "data" / "anchors.csv")
    alignment, steps = alignment_tables(measure, anchors, protocol["core_abs_shear"])
    effects, esteps = effects_tables(alignment, steps, runs)
    summary = summarise(effects, protocol["delta_min"], acfg)
    tables = run_dir / "tables"
    tables.mkdir(exist_ok=True)
    outputs = {
        "alignment.csv": alignment,
        "alignment_steps.csv": steps,
        "effects.csv": effects,
        "effects_steps.csv": esteps,
        "summary.csv": summary,
        "tables/table1_primary.csv": primary_table(summary, protocol["primary_width"]),
        "tables/table2_training_fit.csv": training_fit_table(runs),
        "tables/table3_secondary.csv": secondary_table(summary, protocol["primary_width"]),
        "test_error_probe.csv": error_probe(alignment, runs),
    }
    for name, df in outputs.items():
        df.to_csv(run_dir / name, index=False)
    return outputs
