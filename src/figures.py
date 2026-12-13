from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import load_protocol
from .common import ROOT

COLOURS = {"clean": "#0072B2", "shuffled": "#D55E00"}
LABELS = {"clean": "Clean labels", "shuffled": "Shuffled labels"}
DIRECTION_NAMES = {
    "shear": "Shear",
    "scale": "Scale",
    "shift": "Shift",
    "shear_white": "Shear vs white noise",
    "shear_core": "Shear, anchors within ±0.15",
}


def update_captions(out, name, caption):
    path = out / "captions.md"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    lines = [l for l in lines if not l.startswith(f"**{name}**")] + [f"**{name}**: {caption}"]
    path.write_text("\n\n".join(sorted(lines)) + "\n", encoding="utf-8")


def save_figure(fig, data, run_dir, name, caption):
    out = Path(run_dir) / "figures"
    out.mkdir(exist_ok=True)
    update_captions(out, name, caption)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    data.to_csv(out / f"{name}.csv", index=False)
    plt.close(fig)


def t_band(values, level=0.95):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    if n < 2:
        return mean, mean, mean
    half = stats.t.ppf(0.5 + level / 2, n - 1) * values.std(ddof=1) / np.sqrt(n)
    return mean, mean - half, mean + half


def primary_row(summary, width, direction="shear", comparison="final"):
    r = summary[(summary["width"] == width) & (summary["direction"] == direction) & (summary["comparison"] == comparison)]
    return r.iloc[0]


def figure_main(run_dir, protocol, summary, effects):
    w = protocol["primary_width"]
    e = effects[(effects["width"] == w) & (effects["direction"] == "shear") & (effects["comparison"] == "final") & effects["both_reached"]]
    row = primary_row(summary, w)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    for _, r in e.iterrows():
        ax1.plot([0, 1], [r["dA_shuffled"], r["dA_clean"]], color="#777777", alpha=0.6, marker="o", ms=3, lw=1)
    ax1.set_xticks([0, 1], ["Shuffled labels", "Clean labels"])
    ax1.set_ylabel("ΔA = A(final) − A(init)  [coupling S]")
    ax1.set_title("Each training pair")
    rng = np.random.default_rng(0)
    ax2.scatter(rng.uniform(-0.08, 0.08, len(e)), e["d"], color="#444444", s=18, zorder=3)
    ax2.errorbar([0], [row["mean_d"]], yerr=[[row["mean_d"] - row["ci_low"]], [row["ci_high"] - row["mean_d"]]],
                 fmt="D", color="black", capsize=6, zorder=4, label="mean, 95% t-interval")
    ax2.axhline(0, color="black", lw=1)
    ax2.axhspan(-protocol["delta_min"], protocol["delta_min"], color="#bbbbbb", alpha=0.4, label="±δ_min")
    ax2.set_xlim(-0.5, 0.5)
    ax2.set_xticks([])
    ax2.set_ylabel("d = ΔA_clean − ΔA_shuffled  [coupling S]")
    ax2.set_title("Paired effect per pair")
    ax2.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    caption = f"n = {len(e)} pairs at width {w}. Interval: 95% t-interval across pairs; d_i is the paired difference per pair."
    save_figure(fig, e[["pair_seed", "dA_clean", "dA_shuffled", "d"]], run_dir, "fig1_main_result", caption)


def figure_steps(run_dir, protocol, steps):
    w = protocol["primary_width"]
    s = steps[(steps["width"] == w) & (steps["direction"] == "shear") & steps["checkpoint"].isin(["init", "final"])]
    rows = []
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cond in ("clean", "shuffled"):
        for ck, ls in (("init", "--"), ("final", "-")):
            g = s[(s["condition"] == cond) & (s["checkpoint"] == ck)]
            xs, mean, lo, hi = [], [], [], []
            for v, gv in g.groupby("step_value"):
                m, l, h = t_band(gv["mean_diff"])
                xs.append(v), mean.append(m), lo.append(l), hi.append(h)
                rows.append({"condition": cond, "checkpoint": ck, "step_value": v, "mean": m, "ci_low": l, "ci_high": h, "n_pairs": len(gv)})
            ax.plot(xs, mean, ls, color=COLOURS[cond], marker="o", ms=3, label=f"{LABELS[cond]}, {ck}")
            ax.fill_between(xs, lo, hi, color=COLOURS[cond], alpha=0.15, lw=0)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Signed shear step (generator shear units)")
    ax.set_ylabel("Mean S(shear) − S(smooth control)  [coupling S]")
    ax.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    n = g["pair_seed"].nunique()
    save_figure(fig, pd.DataFrame(rows), run_dir, "fig2_alignment_by_step", f"n = {n} pairs at width {w}. Bands: 95% t-interval across pairs.")


def figure_fit(run_dir, protocol):
    w = protocol["primary_width"]
    files = sorted((Path(run_dir) / "train_log").glob(f"{w}_*_*.csv"))
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    rows = []
    for f in files:
        _, seed, cond = f.stem.split("_")
        log = pd.read_csv(f)
        ax.plot(log["update"], log["train_loss"], color=COLOURS[cond], alpha=0.35, lw=1)
        rows.append(log.assign(pair_seed=int(seed), condition=cond))
    ax.axhline(protocol["L_star"], color="black", ls="--", lw=1, label=f"L* = {protocol['L_star']:.3g}")
    if protocol.get("U_c"):
        ax.axvline(protocol["U_c"], color="black", ls=":", lw=1, label=f"U_c = {protocol['U_c']}")
    for cond in COLOURS:
        ax.plot([], [], color=COLOURS[cond], label=LABELS[cond])
    ax.set_yscale("log")
    ax.set_xlabel("Updates")
    ax.set_ylabel("Training cross-entropy (own labels)")
    ax.legend(fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    n = len({f.stem.split("_")[1] for f in files})
    save_figure(fig, pd.concat(rows, ignore_index=True), run_dir, "fig3_matched_fit", f"{n} pairs at width {w}; one line per network.")


def figure_forest(run_dir, protocol, summary):
    w = protocol["primary_width"]
    rows = []
    for d in ("shear", "scale", "shift", "shear_white"):
        r = summary[(summary["width"] == w) & (summary["direction"] == d) & (summary["comparison"] == "final")]
        if len(r):
            rows.append((f"{DIRECTION_NAMES[d]} (w={w})", r.iloc[0]))
    for width in sorted(summary["width"].unique()):
        if width == w:
            continue
        r = summary[(summary["width"] == width) & (summary["direction"] == "shear") & (summary["comparison"] == "final")]
        if len(r):
            rows.append((f"Shear (w={width})", r.iloc[0]))
    r = summary[(summary["width"] == w) & (summary["direction"] == "shear") & (summary["comparison"] == "common")]
    if len(r):
        rows.append((f"Shear at common update count (w={w})", r.iloc[0]))
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(rows) + 1.8))
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-protocol["delta_min"], protocol["delta_min"], color="#bbbbbb", alpha=0.4, label="±δ_min")
    ax.axvline(0, color="black", lw=1)
    for yi, (label, r) in zip(y, rows):
        ax.errorbar(r["mean_d"], yi, xerr=[[r["mean_d"] - r["ci_low"]], [r["ci_high"] - r["mean_d"]]], fmt="o", color="black", capsize=4)
    ax.set_yticks(y, [f"{l}  (n={int(r['n_pairs'])})" for l, r in rows])
    ax.set_xlabel("Paired effect d  [coupling S]\n(mean, 95% t-interval)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    data = pd.DataFrame([{"row": l, **r[["width", "direction", "comparison", "n_pairs", "mean_d", "ci_low", "ci_high"]].to_dict()} for l, r in rows])
    save_figure(fig, data, run_dir, "fig4_robustness", "Interval: 95% t-interval across pairs; n is the number of pairs in each row.")


def figure_motivation(run_dir, cfg):
    path = (ROOT / cfg["motivation"]["measure_csv"]).resolve()
    if not path.exists():
        return False
    m = pd.read_csv(path)
    m = m[m["nbr_type"] == cfg["motivation"]["nbr_type"]]
    last = m["epoch"].max()
    g = m[m["epoch"].isin([0, last])].groupby(["width", "epoch"])["d_half"].agg(["mean", "std", "count"]).reset_index()
    wide = g.pivot(index="width", columns="epoch", values="mean")
    ratio = wide[last] / wide[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8))
    for epoch, style in ((0, "--"), (last, "-")):
        s = g[g["epoch"] == epoch]
        ax1.errorbar(s["width"], s["mean"], yerr=s["std"], ls=style, marker="o", ms=3, capsize=2, color="black", label="Initial" if epoch == 0 else "Trained")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("Hidden width")
    ax1.set_ylabel("d½ (input distance at half coupling)")
    ax1.legend(fontsize=8)
    ax2.plot(ratio.index, ratio.values, marker="o", ms=3, color="black")
    ax2.axhline(1, color="#777777", lw=0.8)
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("Hidden width")
    ax2.set_ylabel("Trained d½ / initial d½")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    n = int(g["count"].max())
    data = g.merge(ratio.rename("ratio").reset_index(), on="width")
    save_figure(fig, data, run_dir, "fig5_motivation", f"Coursework run, {n} seeds per width; bars are ±1 sd across seeds. d½ is measured to test-set neighbours.")
    return True


def make_all(run_dir, cfg):
    run_dir = Path(run_dir)
    protocol = load_protocol(run_dir)
    summary = pd.read_csv(run_dir / "summary.csv")
    effects = pd.read_csv(run_dir / "effects.csv")
    steps = pd.read_csv(run_dir / "alignment_steps.csv")
    figure_main(run_dir, protocol, summary, effects)
    figure_steps(run_dir, protocol, steps)
    figure_fit(run_dir, protocol)
    figure_forest(run_dir, protocol, summary)
    figure_motivation(run_dir, cfg)
