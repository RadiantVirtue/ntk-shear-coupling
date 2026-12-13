import numpy as np
import torch

from src import kernel
from src.measure import load_params
from src.model import build_model, params_float64


def random_pairs(n, seed=0):
    rs = np.random.RandomState(seed)
    return rs.randn(n, 40), rs.randn(n, 40)


def check_closed_form(params):
    xa, xb = random_pairs(8)
    for a, b in zip(xa, xb):
        closed = kernel.cross_kernel(params, a, b)
        auto = kernel.cross_kernel_autodiff(params, a, b)
        assert np.abs(closed - auto).max() < 1e-10
        assert abs(closed.trace() - kernel.scalar_kernel(params, a[None], b[None])[0]) < 1e-10


def test_closed_form_at_init(tiny_run):
    check_closed_form(load_params(tiny_run / "runs/16/0/clean/init.pt"))


def test_closed_form_after_training(tiny_run):
    for cond in ("clean", "shuffled"):
        check_closed_form(load_params(tiny_run / f"runs/16/0/{cond}/final.pt"))


def test_self_similarity(tiny_run):
    params = load_params(tiny_run / "runs/16/0/clean/final.pt")
    x, _ = random_pairs(30, 1)
    assert np.abs(kernel.coupling(params, x, x) - 1).max() < 1e-12


def test_one_step_prediction():
    eta = 1e-4
    rs = np.random.RandomState(3)
    base = build_model(32, 5)
    pred, true = [], []
    for _ in range(40):
        xa, xb = rs.randn(40), rs.randn(40)
        y = int(rs.randint(10))
        model = build_model(32, 5).double()
        params = params_float64(model.state_dict())
        fa = kernel.logits(params, xa[None])[0]
        before = kernel.logits(params, xb[None])[0]
        g = np.exp(fa - fa.max())
        g /= g.sum()
        g[y] -= 1
        pred.append(-eta * kernel.cross_kernel(params, xb, xa) @ g)
        loss = torch.nn.functional.cross_entropy(model(torch.from_numpy(xa)[None]), torch.tensor([y]))
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= eta * p.grad
        after = kernel.logits(params_float64(model.state_dict()), xb[None])[0]
        true.append(after - before)
    pred, true = np.concatenate(pred), np.concatenate(true)
    r2 = 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()
    assert r2 > 0.9999
