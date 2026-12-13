import datetime
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("clean", "shuffled")
DIRECTIONS = ("shear", "scale", "shift")


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def config_hash(cfg):
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def code_hash():
    h = hashlib.sha256()
    for path in sorted((ROOT / "src").glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:12]


def new_run_dir(base=None):
    base = Path(base or os.environ.get("SMOOTHNESS_RESULTS_DIR") or ROOT / "results")
    base.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.date.today().isoformat()}_{code_hash()}"
    path = base / stem
    k = 2
    while path.exists():
        path = base / f"{stem}_{k}"
        k += 1
    path.mkdir()
    return path


def versions():
    import matplotlib
    import scipy
    import torch

    out = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "matplotlib": matplotlib.__version__,
    }
    try:
        import pyarrow

        out["pyarrow"] = pyarrow.__version__
    except ImportError:
        out["pyarrow"] = None
    return out


def update_manifest(run_dir, **fields):
    path = Path(run_dir) / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest.update(fields)
    path.write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def have_parquet():
    try:
        import pyarrow  # noqa: F401

        return True
    except ImportError:
        return False


def write_frame(df, path_without_suffix, both=False):
    base = Path(path_without_suffix)
    if have_parquet():
        path = base.with_suffix(".parquet")
        df.to_parquet(path, index=False)
        if both:
            df.to_csv(base.with_suffix(".csv.gz"), index=False)
    else:
        path = base.with_suffix(".csv.gz")
        df.to_csv(path, index=False)
    return path


def read_frame(path_without_suffix):
    base = Path(path_without_suffix)
    parquet = base.with_suffix(".parquet")
    gz = base.with_suffix(".csv.gz")
    if parquet.exists() and have_parquet():
        return pd.read_parquet(parquet)
    if gz.exists():
        return pd.read_csv(gz)
    if parquet.exists():
        raise ImportError(f"{parquet.name} needs pyarrow, which this Python does not have, and there is no {gz.name} beside it. Run scripts/add_csv_copies.py with a Python that has pyarrow, or install pyarrow.")
    raise FileNotFoundError(f"no {base.name}.parquet or {base.name}.csv.gz")


def plan_pairs(cfg):
    start = cfg["pair_seed_start"]
    out = []
    for entry in cfg["plan"]:
        for k in range(entry["pairs"]):
            out.append((int(entry["width"]), start + k))
    return out


def all_pair_seeds(cfg):
    return sorted({s for _, s in plan_pairs(cfg)})


def primary_width(cfg):
    return int(cfg["plan"][0]["width"])


def network_dir(run_dir, width, pair_seed, condition):
    return Path(run_dir) / "runs" / str(width) / str(pair_seed) / condition
