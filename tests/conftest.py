import copy
import sys
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import data as datamod
from src import pipeline
from src.common import ROOT, load_config


@pytest.fixture(scope="session")
def base_cfg():
    return load_config(ROOT / "configs" / "pilot.yaml")


@pytest.fixture(scope="session")
def gen(base_cfg):
    return datamod.generate(base_cfg["data"])


@pytest.fixture(scope="session")
def tiny_cfg(base_cfg):
    cfg = copy.deepcopy(base_cfg)
    cfg["plan"] = [{"width": 16, "pairs": 3}]
    cfg["anchors"]["per_class"] = 3
    cfg["train"].update(L_star=1.5, U_max=600, U_c=300, candidate_targets=[])
    cfg["analysis"].update(delta_min=0.003, bootstrap_resamples=200)
    return cfg


@pytest.fixture(scope="session")
def tiny_run(tiny_cfg, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("results") / "tiny"
    pipeline.run_experiment(tiny_cfg, run_dir, verbose=False)
    return run_dir
