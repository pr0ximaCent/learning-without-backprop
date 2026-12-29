import json

import pytest
import torch
import torch.nn.functional as F

from learning_rules import plot
from learning_rules.data import fake_mnist
from learning_rules.model import RULES, Network, alignment_angles
from learning_rules.train import train_one

SIZES = (784, 32, 32, 10)


@pytest.fixture(scope="module")
def data():
    return fake_mnist()


def grads(net, x, y, rule):
    net.compute_grads(x, y, rule=rule)
    return [None if w.grad is None else w.grad.clone() for w in net.weights]


def test_all_rules_start_from_the_same_weights():
    nets = [Network(rule, SIZES, seed=3) for rule in RULES]
    for net in nets[1:]:
        assert all(torch.equal(a, b) for a, b in zip(nets[0].weights, net.weights))


def test_feedback_alignment_equals_backprop_when_feedback_is_the_forward_weights(data):
    net = Network("fa", SIZES)
    for i, w in enumerate(net.weights):
        getattr(net, f"fa_{i}").copy_(w.detach())
    x, y = data["train"]
    for a, b in zip(grads(net, x, y, "fa"), grads(net, x, y, "bp")):
        assert torch.allclose(a, b, atol=1e-6)


def test_feedback_alignment_differs_from_backprop_with_random_feedback(data):
    net = Network("fa", SIZES)
    fa, bp = (grads(net, *data["train"], rule) for rule in ("fa", "bp"))
    assert not torch.allclose(fa[0], bp[0], atol=1e-6)
    assert torch.allclose(fa[-1], bp[-1], atol=1e-6)  # the output layer always gets the true gradient


def test_direct_feedback_alignment_matches_the_formula(data):
    net = Network("dfa", SIZES)
    x, y = data["train"]
    got = grads(net, x, y, "dfa")[0]
    with torch.no_grad():
        h = torch.tanh(F.linear(x, net.weights[0], net.biases[0]))
        error = (net(x).softmax(1) - F.one_hot(y, 10)) / len(y)
        want = ((error @ net.dfa_0) * (1 - h**2)).t() @ x
    assert torch.allclose(got, want, atol=1e-6)


def test_frozen_rule_changes_only_the_output_layer(data):
    net = Network("frozen", SIZES)
    g = grads(net, *data["train"], "frozen")
    assert g[0] is None and g[1] is None and g[2] is not None


@pytest.mark.parametrize("rule", RULES)
def test_every_rule_learns_an_easy_problem(data, rule):
    rows, test_acc = train_one(rule, data, epochs=5, seed=0, lr=0.02, sizes=SIZES)
    assert len(rows) == 6
    assert test_acc > 0.5  # chance is 0.1


def test_backprop_is_perfectly_aligned_with_itself(data):
    assert max(alignment_angles(Network("bp", SIZES), *data["val"])) < 0.1


def test_figures_and_table_are_written(data, tmp_path):
    import pandas as pd

    history, runs = [], []
    for rule in RULES:
        rows, acc = train_one(rule, data, epochs=1, seed=0, sizes=SIZES)
        history += rows
        runs.append({"rule": rule, "seed": 0, "test_accuracy": acc})
    pd.DataFrame(history).to_csv(tmp_path / "history.csv", index=False)
    (tmp_path / "final.json").write_text(json.dumps({"runs": runs}))
    figures = plot.make_all(tmp_path)
    assert (figures / "accuracy.png").exists() and (figures / "alignment.png").exists()
    assert "Backprop" in (tmp_path / "table.md").read_text()
