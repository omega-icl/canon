# Ackley-2D KAN surrogates (`*.pt`)

Each `.pt` file contains one trained piecewise-linear Kolmogorov–Arnold
network (KAN) of the 2-D Ackley function on `[0, 1]²`. It also contains the
input/output scaling and pre-computed variable bounds. You only need PyTorch
and NumPy to read it.

File names follow `ackley2d_KAN-<family>-h<hidden widths>-g<intervals per layer>-s<seed>.pt`.
For example, `ackley2d_KAN-TITO-h10x10-g15x15x15-s42.pt` has two hidden
layers of width 10 (structure [2, 10, 10, 1]), 15 intervals on every edge of
its 3 layers, and training seed 42.

## Load a file

```python
import numpy as np
import torch

payload = torch.load("ackley2d_KAN-TITO-h10x10-g15x15x15-s42.pt", map_location="cpu", weights_only=True)
config = payload["config"]         # {"widths": [2, 10, 10, 1], "intervals": [15, 15, 15], ...}
state = payload["state_dict"]      # network parameters
norm = payload["normalization"]    # input/output scaling
bounds = payload["bounds"]         # named bound sets
```

## Scaling

The network works in min-max scaled ("model") coordinates:

```
x_model = (x_raw − x_lower) / (x_upper − x_lower)
z_raw   = z_lower + (z_upper − z_lower) · z_model
```

The lower and upper values are in `norm["x"]["lower"]`, `norm["x"]["upper"]`,
`norm["z"]["lower"]` and `norm["z"]["upper"]`: `x1`, `x2` in [0, 1] and
`z1` in [0, 5].

## Parameters

Each layer maps `n_in` inputs to `n_out` outputs. Every pair (output `j`,
input `i`) has an edge function, and each output is the sum of its edges:

```
f_ji(x) = c_ji + v_ji · x + Σ_r a_jir · ReLU(w_jir · x + b_jir),    r = 1 … R
y_j     = Σ_i f_ji(x_i)
```

`R` = number of intervals − 1. Layer `l` (counting from 0) is stored as:

| Symbol | `state_dict` key | Shape |
|---|---|---|
| `c` | `layers.l.edge_bias` | `(n_out, n_in)` |
| `v` | `layers.l.linear_weight` | `(n_out, n_in, 1)` |
| `a` | `layers.l.relu_output_weight` | `(n_out, n_in, R)` |
| `w` | `layers.l.relu_weight` | `(n_out, n_in, R)` |
| `b` | `layers.l.relu_bias` | `(n_out, n_in, R)` |

The three families differ only in which ReLU weights are trained:

| Family | Trained | Fixed |
|---|---|---|
| TITO | `w` and `a` | – |
| FITO | `a` | `w = 1` (`config["fix_inside"]`) |
| TIFO | `w` | `a = 1` (`config["fix_outside"]`); every edge is convex |

Fixed weights are stored as ones, so the same code reads all three families.

```python
layers = [
    {
        "c": state[f"layers.{l}.edge_bias"].double().numpy(),
        "v": state[f"layers.{l}.linear_weight"][..., 0].double().numpy(),
        "a": state[f"layers.{l}.relu_output_weight"].double().numpy(),
        "w": state[f"layers.{l}.relu_weight"].double().numpy(),
        "b": state[f"layers.{l}.relu_bias"].double().numpy(),
    }
    for l in range(len(config["widths"]) - 1)
]

def kan_forward(layers, x):
    """x: (n_samples, n_inputs) in model coordinates -> (n_samples, n_outputs)."""
    for L in layers:
        pre = L["w"] * x[:, None, :, None] + L["b"]
        x = (L["c"] + L["v"] * x[:, None, :] + (np.maximum(pre, 0.0) * L["a"]).sum(-1)).sum(-1)
    return x
```

The parameters are stored unpruned: every edge keeps all `R` ReLU terms.
Pruning is done when the MILP is built.

## Piecewise-linear form of an edge

Each edge is continuous and piecewise linear. Its breakpoints are
`−b_r / w_r` for every term with `w_r ≠ 0` and `a_r ≠ 0`. On an input
interval `[lo, hi]`, the vertices are `lo`, `hi` and the breakpoints
inside the interval:

```python
def edge_vertices(L, j, i, lo, hi):
    w, b, a = L["w"][j, i], L["b"][j, i], L["a"][j, i]
    valid = (w != 0) & (a != 0)
    knots = -b[valid] / w[valid]
    knots = knots[(knots > lo) & (knots < hi)]
    x = np.unique(np.concatenate(([lo, hi], knots)))
    y = L["c"][j, i] + L["v"][j, i] * x + (np.maximum(np.outer(x, w) + b, 0.0) * a).sum(1)
    return x, y          # slopes: np.diff(y) / np.diff(x)
```

Use the model-coordinate input range for the first layer. For later
layers, use the node bounds of the previous layer (see below).

## Bounds

`bounds` maps a name to one bound set:

| Name | Method |
|---|---|
| `IA` | Interval arithmetic |
| `CPWL` | Exact range of every edge, evaluated at its vertices |
| `<start>_<formulation>_<prune\|noprune>_obbt` | LP-based tightening (OBBT) that starts from `IA` or `CPWL` and uses the LP relaxation of `<formulation>`, e.g. `CPWL_cpwl_convex_prune_obbt` |

Not every file has every OBBT set; use `bounds.keys()` to list them.

```python
entry = bounds["CPWL"]
entry["input_box"]      # raw input domain: [[0.0, 1.0], [0.0, 1.0]]
arrays = entry["bounds"]
x_bounds = arrays["input"].numpy()                                   # (n_inputs, 2)
node_bounds = [L["node"].numpy() for L in arrays["layers"]]          # (n_out, 2) per layer
```

All arrays use model coordinates. Their last dimension is `[lower, upper]`.
Only the node bounds `y_j` of each layer are stored. Layer `l` reads its
inputs from `x_bounds` (`l = 0`) or `node_bounds[l − 1]`, and the other
bounds follow from that input interval `[lo, hi]`:

- ReLU argument `w·x + b`: between `w·lo + b` and `w·hi + b`.
- Edge value `f_ji(x_i)`: the min and max of `y` from `edge_vertices`.

The last layer's node bounds bound the network output; convert them with
the `z` scaling to get raw values.

The bounds hold only for inputs inside `input_box`, and only for this
file's parameters. They are invalid for any retrained or modified network.
