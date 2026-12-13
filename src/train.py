import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .common import code_hash, config_hash, network_dir
from .model import batch_stream, build_model, perm_seed_value, state_hash


def configure_determinism():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def load_run_data(run_dir):
    d = Path(run_dir) / "data"
    inputs = np.load(d / "inputs.npz")
    labels = np.load(d / "labels.npz")
    return {
        "x_train": torch.from_numpy(inputs["x_train"].astype(np.float32)),
        "x_test": torch.from_numpy(inputs["x_test"].astype(np.float32)),
        "y_test": torch.from_numpy(inputs["y_test"]),
        "y_clean": torch.from_numpy(labels["clean"]),
        "labels": labels,
    }


def labels_for(data, pair_seed, condition):
    if condition == "clean":
        return data["y_clean"]
    return torch.from_numpy(data["labels"][f"shuffled_{pair_seed}"])


def save_checkpoint(model, path, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, path)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))


def evaluate(model, data, y_train):
    model.eval()
    with torch.no_grad():
        logits = model(data["x_train"])
        loss = F.cross_entropy(logits, y_train).item()
        train_err = (logits.argmax(1) != y_train).float().mean().item()
        test_err = (model(data["x_test"]).argmax(1) != data["y_test"]).float().mean().item()
    model.train()
    return loss, train_err, test_err


def train_network(cfg, data, width, pair_seed, condition, run_dir, force=False):
    configure_determinism()
    out = network_dir(run_dir, width, pair_seed, condition)
    record_path = out / "record.json"
    if record_path.exists() and not force:
        return json.loads(record_path.read_text())
    tcfg = cfg["train"]
    target = tcfg["L_star"]
    u_max, u_c = tcfg["U_max"], tcfg["U_c"]
    every = tcfg["check_every"]
    extras = list(tcfg.get("candidate_targets") or [])
    y_train = labels_for(data, pair_seed, condition)
    model = build_model(width, pair_seed)
    optimiser = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    stream = batch_stream(pair_seed, len(y_train), tcfg["batch_size"])
    base_meta = {
        "width": width,
        "pair_seed": pair_seed,
        "condition": condition,
        "code_hash": code_hash(),
        "config_hash": config_hash(cfg),
    }
    init_hash = state_hash(model.state_dict())
    save_checkpoint(model, out / "init.pt", {**base_meta, "checkpoint": "init", "update": 0, "state_hash": init_hash})
    loss, tr_err, te_err = evaluate(model, data, y_train)
    log = [(0, loss, tr_err, te_err)]
    hits = {str(t): None for t in extras}
    reached, updates_to_target, final_stats = False, None, None
    update = 0
    while True:
        idx = torch.from_numpy(next(stream))
        batch_loss = F.cross_entropy(model(data["x_train"][idx]), y_train[idx])
        optimiser.zero_grad()
        batch_loss.backward()
        optimiser.step()
        update += 1
        if u_c is not None and update == u_c:
            save_checkpoint(model, out / "common.pt", {**base_meta, "checkpoint": "common", "update": update})
        if update % every == 0:
            loss, tr_err, te_err = evaluate(model, data, y_train)
            log.append((update, loss, tr_err, te_err))
            for k, t in enumerate(extras):
                if hits[str(t)] is None and loss <= t:
                    hits[str(t)] = update
                    save_checkpoint(
                        model,
                        out / f"target_{k}.pt",
                        {**base_meta, "checkpoint": f"target_{k}", "update": update, "target": t, "train_loss": loss},
                    )
            if not reached and loss <= target:
                reached, updates_to_target = True, update
                final_stats = (update, loss, tr_err, te_err)
                save_checkpoint(
                    model,
                    out / "final.pt",
                    {**base_meta, "checkpoint": "final", "update": update, "train_loss": loss, "reached_target": True},
                )
            if reached and (u_c is None or update >= u_c):
                break
        if update >= u_max:
            if not reached:
                loss, tr_err, te_err = evaluate(model, data, y_train)
                final_stats = (update, loss, tr_err, te_err)
                save_checkpoint(
                    model,
                    out / "final.pt",
                    {**base_meta, "checkpoint": "final", "update": update, "train_loss": loss, "reached_target": False},
                )
            break
    log_dir = Path(run_dir) / "train_log"
    log_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log, columns=["update", "train_loss", "train_err", "test_err"]).to_csv(
        log_dir / f"{width}_{pair_seed}_{condition}.csv", index=False
    )
    record = {
        "width": width,
        "pair_seed": pair_seed,
        "condition": condition,
        "perm_seed": perm_seed_value(pair_seed) if condition == "shuffled" else None,
        "reached_target": reached,
        "updates_to_target": updates_to_target,
        "final_update": final_stats[0],
        "final_train_loss": final_stats[1],
        "final_train_err": final_stats[2],
        "final_test_err": final_stats[3],
        "U_c": u_c,
        "init_hash": init_hash,
        "target_hits": hits,
        "code_hash": base_meta["code_hash"],
        "config_hash": base_meta["config_hash"],
    }
    record_path.write_text(json.dumps(record, indent=2))
    return record


def pair_identity_check(run_dir, width, pair_seed):
    recs = [
        json.loads((network_dir(run_dir, width, pair_seed, c) / "record.json").read_text())
        for c in ("clean", "shuffled")
    ]
    return recs[0]["init_hash"] == recs[1]["init_hash"]
