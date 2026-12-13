import hashlib

import numpy as np
import torch
from torch import nn

N_IN = 40
N_OUT = 10


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(N_IN, width)
        self.fc2 = nn.Linear(width, N_OUT)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def pair_streams(pair_seed):
    return dict(zip(("init", "order", "perm"), np.random.SeedSequence(pair_seed).spawn(3)))


def perm_seed_value(pair_seed):
    return int(pair_streams(pair_seed)["perm"].generate_state(1)[0])


def label_permutation(pair_seed, n):
    return np.random.default_rng(pair_streams(pair_seed)["perm"]).permutation(n)


def batch_stream(pair_seed, n, batch_size):
    rng = np.random.default_rng(pair_streams(pair_seed)["order"])
    while True:
        order = rng.permutation(n)
        for i in range(0, n, batch_size):
            yield order[i : i + batch_size]


def build_model(width, pair_seed):
    rng = np.random.default_rng(pair_streams(pair_seed)["init"])
    w1 = rng.standard_normal((width, N_IN)) * np.sqrt(2.0 / N_IN)
    w2 = rng.standard_normal((N_OUT, width)) * np.sqrt(2.0 / width)
    model = MLP(width)
    with torch.no_grad():
        model.fc1.weight.copy_(torch.from_numpy(w1.astype(np.float32)))
        model.fc1.bias.zero_()
        model.fc2.weight.copy_(torch.from_numpy(w2.astype(np.float32)))
        model.fc2.bias.zero_()
    return model


def state_hash(state):
    h = hashlib.sha256()
    for key in sorted(state):
        h.update(key.encode())
        h.update(state[key].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def params_float64(state):
    return {
        "W1": state["fc1.weight"].double().numpy(),
        "b1": state["fc1.bias"].double().numpy(),
        "W2": state["fc2.weight"].double().numpy(),
        "b2": state["fc2.bias"].double().numpy(),
    }
