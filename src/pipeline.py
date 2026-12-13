import copy
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import analysis, data as datamod, neighbours
from .common import (
    CONDITIONS,
    ROOT,
    all_pair_seeds,
    config_hash,
    code_hash,
    load_config,
    network_dir,
    new_run_dir,
    now,
    plan_pairs,
    primary_width,
    read_frame,
    save_config,
    update_manifest,
    versions,
    write_frame,
)
from .measure import load_params, measure_params
from .model import label_permutation
from .train import load_run_data, pair_identity_check, train_network


def validate_config(cfg):
    start = cfg["pair_seed_start"]
    top = start + max(e["pairs"] for e in cfg["plan"]) - 1
    if cfg["stage"] == "pilot" and not (start >= 0 and top <= 99):
        raise ValueError("pilot pair seeds must lie in 0-99")
    if cfg["stage"] == "confirm" and start < 1000:
        raise ValueError("confirmatory pair seeds must start at 1000 or above")
    t = cfg["train"]
    if t["L_star"] is None:
        raise ValueError("train.L_star must be set (the pilot sets it from candidate_targets)")
    if t["U_c"] is not None and (t["U_c"] % t["check_every"] or t["U_c"] > t["U_max"]):
        raise ValueError("U_c must be a multiple of check_every and at most U_max")


def stage_data(cfg, run_dir):
    run_dir = Path(run_dir)
    out = run_dir / "data"
    out.mkdir(parents=True, exist_ok=True)
    args = cfg["data"]
    gen = datamod.generate(args)
    anchor_index, shear_coeff = datamod.select_anchors(gen, args, cfg["anchors"])
    steps = cfg["steps"]
    nbrs = neighbours.build_neighbours(gen, args, anchor_index, steps, cfg["controls"]["seed"])
    pd.DataFrame(
        {
            "anchor_id": np.arange(len(anchor_index)),
            "train_index": anchor_index,
            "class": gen["y_train"][anchor_index],
            "shear_coeff": shear_coeff,
        }
    ).to_csv(out / "anchors.csv", index=False)
    pd.DataFrame(
        [
            {"direction": d, "step_id": i, "step_value": v}
            for d in steps
            for i, v in enumerate(steps[d])
        ]
    ).to_csv(out / "steps.csv", index=False)
    np.savez(
        out / "inputs.npz",
        x_train=gen["x_train"],
        y_train=gen["y_train"],
        x_test=gen["x_test"],
        y_test=gen["y_test"],
        mean=gen["mean"],
        std=gen["std"],
    )
    np.savez(out / "neighbours.npz", **nbrs)
    np.savez(out / "recipes.npz", y=gen["y"], **gen["recipes"])
    labels = {"clean": gen["y_train"]}
    for seed in all_pair_seeds(cfg):
        perm = label_permutation(seed, gen["n_train"])
        labels[f"perm_{seed}"] = perm
        labels[f"shuffled_{seed}"] = gen["y_train"][perm]
    np.savez(out / "labels.npz", **labels)
    return out


def stage_train(cfg, run_dir, verbose=True):
    data = load_run_data(run_dir)
    pairs = plan_pairs(cfg)
    for i, (width, seed) in enumerate(pairs, 1):
        t0 = time.time()
        recs = [train_network(cfg, data, width, seed, c, run_dir) for c in CONDITIONS]
        if not pair_identity_check(run_dir, width, seed):
            raise RuntimeError(f"pair identity failed for width {width}, pair {seed}")
        if verbose:
            print(
                f"[{i}/{len(pairs)}] width {width} pair {seed}: "
                + ", ".join(f"{r['condition']} reached={r['reached_target']} at {r['updates_to_target']}" for r in recs)
                + f" ({time.time() - t0:.0f}s)"
            )


def read_record(run_dir, width, seed, cond):
    return json.loads((network_dir(run_dir, width, seed, cond) / "record.json").read_text())


def stage_measure(cfg, run_dir, verbose=True):
    run_dir = Path(run_dir)
    d = run_dir / "data"
    nbrs = dict(np.load(d / "neighbours.npz"))
    anchors = pd.read_csv(d / "anchors.csv")
    steps = cfg["steps"]
    for width, seed in plan_pairs(cfg):
        for cond in CONDITIONS:
            out = network_dir(run_dir, width, seed, cond)
            part = out / "measure_part"
            if part.with_suffix(".parquet").exists() or part.with_suffix(".csv.gz").exists():
                continue
            frames = []
            for ck in ("init", "common", "final"):
                path = out / f"{ck}.pt"
                if not path.exists():
                    continue
                meta = {"width": width, "pair_seed": seed, "condition": cond, "checkpoint": ck}
                frames.append(measure_params(load_params(path), nbrs, anchors, steps, meta))
            write_frame(pd.concat(frames, ignore_index=True), part)
        if verbose:
            print(f"measured width {width} pair {seed}")


def stage_assemble(cfg, run_dir):
    run_dir = Path(run_dir)
    rows, parts = [], []
    for width, seed in plan_pairs(cfg):
        for cond in CONDITIONS:
            rec = read_record(run_dir, width, seed, cond)
            rows.append(rec)
            parts.append(read_frame(network_dir(run_dir, width, seed, cond) / "measure_part"))
    cols = [
        "width", "pair_seed", "condition", "perm_seed", "reached_target", "updates_to_target",
        "final_update", "final_train_loss", "final_train_err", "final_test_err", "U_c", "code_hash", "config_hash",
    ]
    pd.DataFrame(rows)[cols].to_csv(run_dir / "runs.csv", index=False)
    write_frame(pd.concat(parts, ignore_index=True), run_dir / "measure", both=True)


def write_protocol(run_dir, cfg, **extra):
    run_dir = Path(run_dir)
    path = run_dir / "protocol.json"
    protocol = json.loads(path.read_text()) if path.exists() else {}
    protocol.update(
        {
            "L_star": cfg["train"]["L_star"],
            "U_c": cfg["train"]["U_c"],
            "U_max": cfg["train"]["U_max"],
            "delta_min": cfg["analysis"]["delta_min"],
            "primary_width": primary_width(cfg),
            "core_abs_shear": cfg["anchors"]["core_abs_shear"],
        }
    )
    protocol.update(extra)
    path.write_text(json.dumps(protocol, indent=2))
    return protocol


def prepare_run_dir(cfg, run_dir=None):
    run_dir = Path(run_dir) if run_dir else new_run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    update_manifest(
        run_dir,
        code_hash=code_hash(),
        config_hash=config_hash(cfg),
        package_versions=versions(),
        device="cpu",
        deterministic_algorithms=True,
        start=now(),
    )
    return run_dir


def run_experiment(cfg, run_dir=None, verbose=True):
    validate_config(cfg)
    run_dir = prepare_run_dir(cfg, run_dir)
    write_protocol(run_dir, cfg)
    stage_data(cfg, run_dir)
    stage_train(cfg, run_dir, verbose)
    stage_measure(cfg, run_dir, verbose)
    stage_assemble(cfg, run_dir)
    update_manifest(run_dir, end=now())
    return run_dir


def choose_protocol(cfg, run_dir):
    width = primary_width(cfg)
    seeds = [s for w, s in plan_pairs(cfg) if w == width]
    targets = list(cfg["train"]["candidate_targets"])
    shuffled = [read_record(run_dir, width, s, "shuffled") for s in seeds]
    viable = [t for t in targets if all(r["target_hits"][str(t)] is not None for r in shuffled)]
    if not viable:
        raise RuntimeError("no candidate target was reached by every shuffled pilot network; raise U_max or loosen targets")
    target = min(viable)
    k = targets.index(target)
    hits = [r["target_hits"][str(target)] for r in shuffled]
    every = cfg["train"]["check_every"]
    u_c = int(math.ceil(float(np.median(hits)) / every) * every)
    u_max = int(math.ceil(cfg["analysis"]["u_max_factor"] * max(hits) / 1000) * 1000)
    return {"L_star": target, "target_index": k, "U_c": u_c, "U_max": u_max, "shuffled_hits": hits}


def relabel_pilot_final(cfg, run_dir, choice):
    k, target = choice["target_index"], choice["L_star"]
    for width, seed in plan_pairs(cfg):
        for cond in CONDITIONS:
            out = network_dir(run_dir, width, seed, cond)
            path = out / "record.json"
            rec = json.loads(path.read_text())
            hit = rec["target_hits"][str(target)]
            if hit is None:
                rec["reached_target"] = False
                rec["updates_to_target"] = None
            else:
                if not (out / "final_lowest.pt").exists():
                    shutil.copy(out / "final.pt", out / "final_lowest.pt")
                shutil.copy(out / f"target_{k}.pt", out / "final.pt")
                meta = json.loads((out / f"target_{k}.json").read_text())
                meta.update({"checkpoint": "final", "reached_target": True})
                (out / "final.json").write_text(json.dumps(meta, indent=2))
                log = pd.read_csv(Path(run_dir) / "train_log" / f"{width}_{seed}_{cond}.csv")
                row = log[log["update"] == hit].iloc[0]
                rec.update(
                    reached_target=True,
                    updates_to_target=hit,
                    final_update=int(hit),
                    final_train_loss=float(row["train_loss"]),
                    final_train_err=float(row["train_err"]),
                    final_test_err=float(row["test_err"]),
                )
            path.write_text(json.dumps(rec, indent=2))


def required_pairs(sd, delta_min, acfg):
    target = acfg["half_width_fraction"] * delta_min
    for n in range(max(acfg["n_pairs_min"], 2), acfg["n_pairs_max"] + 1):
        if stats.t.ppf(0.5 + acfg["ci_level"] / 2, n - 1) * sd / math.sqrt(n) <= target:
            return n
    return acfg["n_pairs_max"]


def pilot_summary(cfg, run_dir, choice):
    run_dir = Path(run_dir)
    width = primary_width(cfg)
    acfg = cfg["analysis"]
    measure = read_frame(run_dir / "measure")
    init = measure[(measure["checkpoint"] == "init") & (measure["direction"] == "shear") & (measure["condition"] == "clean")]
    delta_min = acfg["delta_min_fraction"] * float((1.0 - init["S_smooth"]).mean())
    runs = pd.read_csv(run_dir / "runs.csv")
    anchors = pd.read_csv(run_dir / "data" / "anchors.csv")
    alignment, steps = analysis.alignment_tables(measure, anchors, cfg["anchors"]["core_abs_shear"])
    effects, _ = analysis.effects_tables(alignment, steps, runs)
    e = effects[(effects["width"] == width) & (effects["direction"] == "shear") & (effects["comparison"] == "final") & effects["both_reached"]]
    sd = float(e["d"].std(ddof=1))
    n = required_pairs(sd, delta_min, acfg)
    summary = {
        "width": width,
        "L_star": choice["L_star"],
        "U_c": choice["U_c"],
        "U_max": choice["U_max"],
        "delta_min": delta_min,
        "pilot_pairs": int(len(e)),
        "pilot_mean_d": float(e["d"].mean()),
        "pilot_sd_d": sd,
        "required_pairs": n,
    }
    (run_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2))
    write_protocol(run_dir, cfg, delta_min=delta_min)
    return summary


def write_confirm_config(summary, pilot_cfg, pilot_run, confirm_path=None, force=False):
    confirm_path = Path(confirm_path) if confirm_path else ROOT / "configs" / "confirm.yaml"
    cfg = load_config(confirm_path)
    if cfg.get("frozen") and not force:
        raise RuntimeError("confirm.yaml is already frozen; pass force=True to overwrite")
    cfg = copy.deepcopy(cfg)
    cfg["train"].update(L_star=summary["L_star"], U_max=summary["U_max"], U_c=summary["U_c"])
    cfg["analysis"]["delta_min"] = summary["delta_min"]
    acfg = pilot_cfg["analysis"]
    cfg["plan"] = [{"width": summary["width"], "pairs": summary["required_pairs"]}] + [
        {"width": w, "pairs": min(acfg["secondary_pairs"], summary["required_pairs"])} for w in acfg["secondary_widths"]
    ]
    cfg["frozen"] = True
    cfg["freeze"] = {"values_hash": values_hash(cfg), "code_hash": code_hash()}
    try:
        cfg["pilot_run"] = Path(pilot_run).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        cfg["pilot_run"] = str(pilot_run)
    save_config(cfg, confirm_path)
    return cfg


def run_pilot(config_path=None, verbose=True, write_confirm=True, confirm_path=None, force_confirm=False):
    target = Path(confirm_path) if confirm_path else ROOT / "configs" / "confirm.yaml"
    if write_confirm and not force_confirm and load_config(target).get("frozen"):
        raise RuntimeError(f"{target.name} is already frozen: pass force_confirm=True to replace it, or write_confirm=False to leave it alone")
    cfg = load_config(config_path or ROOT / "configs" / "pilot.yaml")
    cfg["train"]["L_star"] = min(cfg["train"]["candidate_targets"])
    validate_config(cfg)
    run_dir = prepare_run_dir(cfg)
    write_protocol(run_dir, cfg)
    stage_data(cfg, run_dir)
    stage_train(cfg, run_dir, verbose)
    choice = choose_protocol(cfg, run_dir)
    relabel_pilot_final(cfg, run_dir, choice)
    cfg["train"].update(L_star=choice["L_star"], U_c=choice["U_c"], U_max=choice["U_max"])
    save_config(cfg, run_dir / "config.yaml")
    write_protocol(run_dir, cfg)
    stage_measure(cfg, run_dir, verbose)
    stage_assemble(cfg, run_dir)
    summary = pilot_summary(cfg, run_dir, choice)
    if write_confirm:
        write_confirm_config(summary, cfg, run_dir, confirm_path, force=force_confirm)
    update_manifest(run_dir, end=now())
    return run_dir, summary


def values_hash(cfg):
    return config_hash(
        {
            "train": {k: cfg["train"][k] for k in ("L_star", "U_max", "U_c")},
            "delta_min": cfg["analysis"]["delta_min"],
            "plan": cfg["plan"],
        }
    )


def frozen_status(cfg):
    freeze = cfg.get("freeze")
    if not cfg.get("frozen") or not freeze:
        return False, "confirm.yaml has not been written by a pilot"
    if freeze["values_hash"] != values_hash(cfg):
        return False, "frozen values in confirm.yaml were edited after the pilot"
    if freeze["code_hash"] != code_hash():
        return False, "src/ changed after the pilot"
    return True, "ok"


def run_validation():
    return subprocess.run([sys.executable, "-m", "pytest", "-q", str(ROOT / "tests")], cwd=ROOT).returncode == 0


def run_confirm(config_path=None, allow_unfrozen=False, skip_tests=False, verbose=True):
    cfg = load_config(config_path or ROOT / "configs" / "confirm.yaml")
    if not cfg.get("frozen"):
        raise RuntimeError("confirm.yaml is not frozen: run the pilot and write its values first")
    ok, msg = frozen_status(cfg)
    if not ok and not allow_unfrozen:
        raise RuntimeError(f"protocol not frozen: {msg}")
    if not skip_tests and not run_validation():
        raise RuntimeError("validation tests failed: confirmatory run refused")
    run_dir = run_experiment(cfg, verbose=verbose)
    update_manifest(run_dir, frozen_status=msg, tests_run=not skip_tests)
    return run_dir


def analyse(run_dir, make_figures=True):
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "config.yaml")
    outputs = analysis.run_analysis(run_dir, cfg["analysis"])
    if make_figures:
        from . import figures

        figures.make_all(run_dir, cfg)
    return outputs
