# KAN surrogate files (`*.pt`)

Each `.pt` file contains one trained piecewise-linear Kolmogorov–Arnold
network (KAN). It also contains the input/output scaling and pre-computed
variable bounds. You only need PyTorch and NumPy to read it.

File names follow `<case>_KAN-<family>-h<hidden widths>-g<intervals per layer>.pt`.
For example, `ackley2d_KAN-TITO-h10-g8x8.pt` has one hidden layer of
width 10 and 8 initial intervals in each of its 2 layers.

## Load a file

```python
import numpy as np
import torch

payload = torch.load("ackley2d_KAN-TITO-h10-g8x8.pt", map_location="cpu", weights_only=True)
config = payload["config"]         # {"widths": [2, 10, 1], "intervals": [8, 8], ...}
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
`norm["z"]["lower"]` and `norm["z"]["upper"]`. If `norm["x"]` or `norm["z"]`
is `None`, that side is not scaled (model and raw values are equal).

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
The pruning is done during building the MIPs right now.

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
| `<source>_<formulation>_<prune\|noprune>_obbt` | LP-based tightening (OBBT) that starts from `<source>`, e.g. `CPWL_cpwl_convex_prune_obbt` |

```python
entry = bounds["CPWL"]
entry["input_box"]      # raw input domain, e.g. [[0.0, 1.0], [0.0, 1.0]]
entry["constraints"]    # extra constraints the bounds assume (None = none)
arrays = entry["bounds"]
x_bounds = arrays["input"].numpy()                                   # (n_inputs, 2)
layer_bounds = [{k: t.numpy() for k, t in L.items()} for L in arrays["layers"]]
```

All arrays use model coordinates. Their last dimension is `[lower, upper]`.

| Field (per layer) | Shape | Bounds on |
|---|---|---|
| `edge` | `(n_out, n_in, 2)` | edge value `f_ji(x_i)` |
| `node` | `(n_out, 2)` | node value `y_j`; this is also the input interval of the next layer |
| `relu_pre` | `(n_out, n_in, R, 2)` | `w_jir · x_i + b_jir` |
| `relu_post` | `(n_out, n_in, R, 2)` | `ReLU(w_jir · x_i + b_jir)` |

The last layer's `node` bounds the network output.

The bounds have these limits:

- They hold only for inputs inside `input_box`.
- If `constraints` is not `None`, they hold only when those constraints
  are also imposed.
- They belong to this file's parameters. They are invalid for any
  retrained or modified network.
