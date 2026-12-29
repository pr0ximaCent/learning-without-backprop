"""One small network, four ways to train it.

The forward pass is identical for every rule. Only the signal that tells the
hidden layers how to change is different:

bp      the exact gradient, sent back through the transposed forward weights
fa      feedback alignment: sent back layer by layer through fixed random weights
dfa     direct feedback alignment: the output error goes straight to every hidden
        layer through its own fixed random matrix
frozen  the hidden layers never learn; only the output layer does (control)
"""

import torch
import torch.nn.functional as F
from torch import nn

RULES = ("bp", "fa", "dfa", "frozen")


class _LinearWithFeedback(torch.autograd.Function):
    """A linear layer whose backward pass uses `feedback` instead of `weight`."""

    @staticmethod
    def forward(ctx, x, weight, bias, feedback):
        ctx.save_for_backward(x, feedback)
        return x @ weight.t() + bias

    @staticmethod
    def backward(ctx, grad_out):
        x, feedback = ctx.saved_tensors
        # The weight and bias updates are the usual ones. Only the error passed
        # to the layer below changes: `feedback` replaces `weight`.
        return grad_out @ feedback, grad_out.t() @ x, grad_out.sum(0), None


class Network(nn.Module):
    """A fully connected classifier with tanh hidden layers."""

    def __init__(self, rule="bp", sizes=(784, 256, 256, 10), seed=0):
        super().__init__()
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}, choose from {RULES}")
        self.rule = rule
        # The same seed gives every rule the same starting weights.
        gen = torch.Generator().manual_seed(seed)
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            self.weights.append(nn.Parameter(torch.randn(n_out, n_in, generator=gen) / n_in**0.5))
            self.biases.append(nn.Parameter(torch.zeros(n_out)))
        # Fixed random feedback. Buffers are saved with the model, never trained.
        n_classes = sizes[-1]
        for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.register_buffer(f"fa_{i}", torch.randn(n_out, n_in, generator=gen) / n_in**0.5)
            self.register_buffer(f"dfa_{i}", torch.randn(n_classes, n_out, generator=gen) / n_out**0.5)

    @property
    def n_hidden(self):
        return len(self.weights) - 1

    def forward(self, x):
        for i in range(self.n_hidden):
            x = torch.tanh(F.linear(x, self.weights[i], self.biases[i]))
        return F.linear(x, self.weights[-1], self.biases[-1])

    def compute_grads(self, x, y, rule=None):
        """Fill `.grad` on every parameter using the chosen rule. Returns the loss."""
        rule = rule or self.rule
        self.zero_grad(set_to_none=True)
        if rule == "bp":
            loss = F.cross_entropy(self(x), y)
            loss.backward()
            return loss.detach()
        if rule == "fa":
            h = x
            for i in range(self.n_hidden):
                h = torch.tanh(self._feedback_linear(h, i))
            loss = F.cross_entropy(self._feedback_linear(h, self.n_hidden), y)
            loss.backward()
            return loss.detach()
        return self._local_grads(x, y, send_error=rule == "dfa")

    def _feedback_linear(self, x, i):
        return _LinearWithFeedback.apply(x, self.weights[i], self.biases[i], getattr(self, f"fa_{i}"))

    def _local_grads(self, x, y, send_error):
        # detach() cuts the path between layers, so no error can travel backwards.
        hidden, h = [], x
        for i in range(self.n_hidden):
            h = torch.tanh(F.linear(h.detach(), self.weights[i], self.biases[i]))
            hidden.append(h)
        logits = F.linear(h.detach(), self.weights[-1], self.biases[-1])
        loss = F.cross_entropy(logits, y)
        loss.backward()
        if send_error:
            error = (logits.softmax(1) - F.one_hot(y, logits.shape[1])).detach() / len(y)
            for i, h in enumerate(hidden):
                h.backward(gradient=error @ getattr(self, f"dfa_{i}"))
        return loss.detach()


def alignment_angles(net, x, y):
    """Angle in degrees between the rule's update and the true gradient, per hidden layer.

    0 means identical, 90 means unrelated. Anything below 90 still goes downhill.
    """
    if net.rule == "frozen":
        return [float("nan")] * net.n_hidden
    net.compute_grads(x, y)
    used = [net.weights[i].grad.clone().flatten() for i in range(net.n_hidden)]
    net.compute_grads(x, y, rule="bp")
    true = [net.weights[i].grad.clone().flatten() for i in range(net.n_hidden)]
    net.zero_grad(set_to_none=True)
    return [
        torch.rad2deg(torch.acos(F.cosine_similarity(a, b, dim=0).clamp(-1, 1))).item()
        for a, b in zip(used, true)
    ]
