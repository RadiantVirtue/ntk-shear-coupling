import json

import numpy as np
import torch

from src.common import network_dir
from src.model import batch_stream, label_permutation
from src.train import load_run_data, pair_identity_check, train_network


def test_pair_identity(tiny_run, tiny_cfg):
    for seed in (0, 1, 2):
        assert pair_identity_check(tiny_run, 16, seed)
    a = torch.load(tiny_run / "runs/16/0/clean/init.pt", weights_only=True)
    b = torch.load(tiny_run / "runs/16/0/shuffled/init.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    s1, s2 = batch_stream(0, 4000, 128), batch_stream(0, 4000, 128)
    assert all((next(s1) == next(s2)).all() for _ in range(70))


def test_labels_differ_only_by_permutation(tiny_run):
    labels = np.load(tiny_run / "data" / "labels.npz")
    perm = label_permutation(0, 4000)
    assert (labels["shuffled_0"] == labels["clean"][perm]).all()
    assert (labels["perm_0"] == perm).all()
    assert (labels["shuffled_0"] != labels["clean"]).any()


def test_permutation_preserves_class_counts(tiny_run):
    labels = np.load(tiny_run / "data" / "labels.npz")
    for seed in (0, 1, 2):
        assert (np.bincount(labels[f"shuffled_{seed}"], minlength=10) == np.bincount(labels["clean"], minlength=10)).all()


def test_determinism(tiny_run, tiny_cfg, tmp_path):
    data = load_run_data(tiny_run)
    train_network(tiny_cfg, data, 16, 0, "shuffled", tmp_path)
    a = torch.load(tiny_run / "runs/16/0/shuffled/final.pt", weights_only=True)
    b = torch.load(network_dir(tmp_path, 16, 0, "shuffled") / "final.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    ra = json.loads((tiny_run / "runs/16/0/shuffled/record.json").read_text())
    rb = json.loads((network_dir(tmp_path, 16, 0, "shuffled") / "record.json").read_text())
    assert ra["final_train_loss"] == rb["final_train_loss"]


def test_common_checkpoint_exists_for_both_conditions(tiny_run):
    for cond in ("clean", "shuffled"):
        meta = json.loads((tiny_run / f"runs/16/0/{cond}/common.json").read_text())
        assert meta["update"] == 300
