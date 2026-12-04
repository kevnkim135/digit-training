"""Numerical gradient check for the from-scratch MLP's manual backpropagation."""

import random

import pytest

from latex_recognizer.mlp import NeuralNetwork


def loss_at(model, x, y):
    return model.compute_loss(model.forward(x), y)


@pytest.mark.parametrize("param", ["W1", "W2", "W3", "b1", "b2", "b3"])
def test_backprop_matches_finite_differences(param):
    model = NeuralNetwork(in_dim=6, hid1_dim=5, hid2_dim=4, out_dim=3, seed=7)
    rng = random.Random(0)
    # biases start at 0; perturb them so ReLUs aren't sitting on the kink
    for b in (model.b1, model.b2, model.b3):
        for i in range(len(b)):
            b[i] = rng.uniform(0.05, 0.3)
    x = [rng.uniform(0.1, 1.0) for _ in range(6)]
    y = 2

    model.zero_grad()
    model.forward(x)
    model.backward(y)
    analytic = getattr(model, "d" + param)

    tensor = getattr(model, param)
    eps = 1e-6
    entries = (
        [(i, j) for i in range(len(tensor)) for j in range(len(tensor[0]))]
        if isinstance(tensor[0], list)
        else [(i, None) for i in range(len(tensor))]
    )
    for i, j in entries:
        row, idx = (tensor[i], j) if j is not None else (tensor, i)
        orig = row[idx]
        row[idx] = orig + eps
        plus = loss_at(model, x, y)
        row[idx] = orig - eps
        minus = loss_at(model, x, y)
        row[idx] = orig
        numeric = (plus - minus) / (2 * eps)
        got = analytic[i][j] if j is not None else analytic[i]
        assert got == pytest.approx(numeric, rel=1e-4, abs=1e-6), (param, i, j)


def test_training_step_reduces_loss():
    model = NeuralNetwork(in_dim=6, hid1_dim=8, hid2_dim=8, out_dim=3, seed=1)
    x, y = [0.2, 0.9, 0.0, 0.5, 1.0, 0.3], 1
    before = loss_at(model, x, y)
    for _ in range(20):
        model.zero_grad()
        model.forward(x)
        model.backward(y)
        model.step(lr=0.1, batch_size=1)
    assert loss_at(model, x, y) < before
