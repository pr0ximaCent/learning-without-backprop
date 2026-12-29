# Learning Without Backprop

**Can a network learn when its error signal travels through random connections instead of the exact ones?**

![Three learning rules side by side](assets/cover.png)

> **Status:** code complete and tested. The full experiment has not been run yet, so there are no results below.

## The question

Neural networks are trained with backprop. To tell each connection how to change, backprop sends the error backwards through *exactly the same weights* that carried the signal forward. Real neurons have no known way to do that: a synapse works in one direction, and nothing tells the return path what the forward weights are.

This project trains the same network with more brain-like rules and measures how much accuracy is lost.

## The four rules

| Rule | How the hidden layers learn | Why it is here |
|---|---|---|
| **Backprop** | The error returns through the exact forward weights | The standard to compare with |
| **Feedback alignment** | The error returns layer by layer through fixed random weights | Drops the need for matching weights |
| **Direct feedback alignment** | The output error jumps straight to every hidden layer through fixed random weights | Also drops the layer-by-layer return trip |
| **Frozen** | They do not learn; only the output layer does | Control: shows how much hidden learning matters |

Random feedback sounds hopeless, but the forward weights can adapt until the random signal becomes useful. The **alignment angle** tracks this. It is the angle between a rule's update and the true gradient:

- **0°** means identical to backprop
- **below 90°** still reduces the error
- **90°** means unrelated

## Method

![Method](assets/method.png)

- **Network:** 784 inputs, two hidden layers of 256 tanh units, 10 outputs
- **Training:** SGD with momentum, learning rate 0.05, batches of 128, 20 epochs
- **Fairness:** every rule starts from the same weights and sees the images in the same order
- **Repeats:** 3 seeds per rule
- **Test set:** used once, after training; the curves use the validation set

## Results

Not run yet. After running the steps below, these files appear in `results/`:

| File | What it shows | What to look for |
|---|---|---|
| `table.md` | Test accuracy of each rule, ready to paste here | The gap between backprop and the two random rules |
| `figures/accuracy.png` | Validation accuracy over training | Whether the random rules end lower or are only slower |
| `figures/alignment.png` | Angle to the true gradient, per hidden layer | Whether the angle falls below 90° as training goes on |
| `history.csv`, `final.json` | The raw numbers | |

If **Frozen** scores close to the others, the task is too easy to say much about hidden learning.

## How to run

### 1. Set up

Needs Python 3.10 or newer. Tested with Python 3.12.

```bash
git clone https://github.com/pr0ximaCent/learning-without-backprop.git
cd learning-without-backprop
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
```

On Windows, `pip` installs the CPU version of PyTorch. For an NVIDIA GPU, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first. The code picks the GPU by itself when there is one.

### 2. Check that it works

```bash
pytest                                  # tests on small made-up data
python -m learning_rules.train --quick  # one short pass on real MNIST
```

### 3. Run the experiment

```bash
python -m learning_rules.train          # downloads MNIST (about 10 MB) the first time
python -m learning_rules.plot           # writes the figures and the table
```

| Option | Default | Meaning |
|---|---|---|
| `--rules` | all four | Any of `bp fa dfa frozen` |
| `--epochs` | 20 | Passes over the training images |
| `--seeds` | 3 | Repeats per rule |
| `--lr` | 0.05 | Learning rate, shared by all rules |

## Files

```
learning_rules/
  model.py     the network and the four rules (start here)
  data.py      MNIST, split into training, validation and test
  train.py     runs every rule and seed, saves the numbers
  plot.py      figures and table
tests/         checks each rule against its formula
assets/        README images and the script that draws them
results/       created by the experiment
```

## Ideas for changing it

| Idea | Where |
|---|---|
| Add your own learning rule | `RULES` and `compute_grads` in `model.py`, then a name and color in `plot.py` |
| Make the network deeper or wider | `sizes` in `train_one`, `train.py` |
| Try a harder dataset, such as Fashion-MNIST | `load_mnist` in `data.py` |
| Tune the learning rate separately for each rule | `main` in `train.py` |
| Make the feedback weights sparse or positive only | The `fa_` and `dfa_` buffers in `model.py` |

## Limitations

- MNIST is easy. Rules that do well here can fall behind on harder images and in convolutional networks.
- One learning rate is shared by all rules, which may favor one of them.
- Random feedback removes one unrealistic part of backprop. The network still uses separate forward and learning steps, and signed, continuous activity.

## Data

MNIST: 70,000 handwritten digits, 28×28 pixels, downloaded by torchvision. It is not stored in this repo.
