import numpy as np
import torch
from torch.func import functional_call, jacrev

from .model import MLP


def features(params, x):
    z = x @ params["W1"].T + params["b1"]
    return np.maximum(z, 0.0), (z > 0).astype(np.float64)


def scalar_kernel(params, xa, xb):
    ha, ma = features(params, xa)
    hb, mb = features(params, xb)
    c = (params["W2"] ** 2).sum(axis=0)
    first = 10.0 * ((ha * hb).sum(axis=1) + 1.0)
    second = ((xa * xb).sum(axis=1) + 1.0) * (c * ma * mb).sum(axis=1)
    return first + second


def coupling(params, xa, xb):
    kab = scalar_kernel(params, xa, xb)
    kaa = scalar_kernel(params, xa, xa)
    kbb = scalar_kernel(params, xb, xb)
    return kab / np.sqrt(kaa * kbb)


def cross_kernel(params, xa, xb):
    ha, ma = features(params, xa[None])
    hb, mb = features(params, xb[None])
    n_out = params["W2"].shape[0]
    first = (ha[0] @ hb[0] + 1.0) * np.eye(n_out)
    inner = (xa @ xb + 1.0) * (params["W2"] * (ma[0] * mb[0])) @ params["W2"].T
    return first + inner


def jacobian_autodiff(params, x):
    width = params["W1"].shape[0]
    model = MLP(width).double()
    names = {"fc1.weight": "W1", "fc1.bias": "b1", "fc2.weight": "W2", "fc2.bias": "b2"}
    tensors = {k: torch.from_numpy(params[v].copy()) for k, v in names.items()}

    def f(p):
        return functional_call(model, p, (torch.from_numpy(np.asarray(x, dtype=np.float64))[None],))[0]

    jac = jacrev(f)(tensors)
    return torch.cat([jac[k].reshape(jac[k].shape[0], -1) for k in names], dim=1).numpy()


def cross_kernel_autodiff(params, xa, xb):
    ja = jacobian_autodiff(params, xa)
    jb = jacobian_autodiff(params, xb)
    return ja @ jb.T


def logits(params, x):
    h, _ = features(params, x)
    return h @ params["W2"].T + params["b2"]
