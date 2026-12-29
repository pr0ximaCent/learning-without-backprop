"""Train every rule with several seeds and save the numbers.

    python -m learning_rules.train              # full experiment
    python -m learning_rules.train --quick      # one short pass, to check the setup
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from .data import load_mnist
from .model import RULES, Network, alignment_angles


@torch.no_grad()
def accuracy(net, x, y):
    return (net(x).argmax(1) == y).float().mean().item()


def train_one(rule, data, epochs, seed, lr=0.05, momentum=0.9, batch_size=128, sizes=(784, 256, 256, 10)):
    """Train one network. Returns (per-epoch rows, final test accuracy)."""
    x, y = data["train"]
    net = Network(rule, sizes, seed).to(x.device)
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    order = torch.Generator().manual_seed(seed)
    probe = (data["val"][0][:512], data["val"][1][:512])
    rows = []
    for epoch in range(epochs + 1):  # epoch 0 is the untrained network
        if epoch:
            for idx in torch.randperm(len(x), generator=order).to(x.device).split(batch_size):
                net.compute_grads(x[idx], y[idx])
                opt.step()  # frozen layers have no gradient, so SGD skips them
        angles = alignment_angles(net, *probe)
        rows.append(
            {"rule": rule, "seed": seed, "epoch": epoch, "val_accuracy": accuracy(net, *data["val"])}
            | {f"angle_{i + 1}": a for i, a in enumerate(angles)}
        )
    return rows, accuracy(net, *data["test"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--data", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--quick", action="store_true", help="1 seed, 1 epoch, 5,000 images")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_mnist(args.data, device)
    if args.quick:
        args.seeds, args.epochs = 1, 1
        data["train"] = tuple(t[:5000] for t in data["train"])

    history, final = [], []
    for rule in args.rules:
        for seed in range(args.seeds):
            rows, test_acc = train_one(rule, data, args.epochs, seed, args.lr)
            history += rows
            final.append({"rule": rule, "seed": seed, "test_accuracy": test_acc})
            print(f"{rule:7s} seed {seed}  test accuracy {test_acc:.4f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    config = {"epochs": args.epochs, "lr": args.lr, "seeds": args.seeds, "quick": args.quick}
    (out / "final.json").write_text(json.dumps({"config": config, "runs": final}, indent=2))
    print(f"saved {out / 'history.csv'} and {out / 'final.json'}")


if __name__ == "__main__":
    main()
