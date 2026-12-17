# HDA process KAN surrogates (`*.pt`)

Each `.pt` file contains one trained piecewise-linear Kolmogorov–Arnold
network (KAN) of the toluene hydrodealkylation (HDA) flowsheet. It also
contains the input/output scaling and pre-computed variable bounds. You only
need PyTorch and NumPy to read it.

File names follow `hda_KAN-<family>-h<hidden widths>-g<intervals per layer>-s<seed>.pt`.
For example, `hda_KAN-TITO-h10x10-g15x15x15-s42.pt` has two hidden layers of
width 10 (structure [7, 10, 10, 4]), 15 intervals on every edge of its
3 layers, and training seed 42.

## Problem

The flowsheet is the IDAES HDA example (toluene + H₂ → benzene + CH₄) with
fixed feeds. The surrogate maps 7 operating variables to 4 outputs:

| Input | Variable | Unit | Range |
|---|---|---|---|
| `x1` | H101 outlet temperature | K | 560 – 600 |
| `x2` | R101 toluene conversion | – | 0.75 – 0.96 |
| `x3` | F101 vapour outlet temperature | K | 298 – 315 |
| `x4` | H102 outlet temperature | K | 365 – 385 |
| `x5` | D101 condenser pressure | bar | 1.01325 – 1.5 |
| `x6` | D101 reflux ratio | – | 0.2 – 1.0 |
| `x7` | D101 boil-up ratio | – | 0.2 – 1.3 |

| Output | Quantity | Unit |
|---|---|---|
| `z1` | Total annualized cost: reactor capital cost plus yearly heating and cooling costs | million $/year |
| `z2` | Distillate (benzene product) flow | mol/s |
| `z3` | Benzene mole fraction in the distillate | – |
| `z4` | Fraction of the reactor's benzene lost in the F101 vapour | – |

The process optimization problem is:

```
min  z1
s.t. z2 ≥ flow_min,   z3 ≥ purity_min,   z4 ≤ loss_max,   x in the ranges above
```

The nominal problem uses `flow_min = 0.15`, `purity_min = 0.90` and
`loss_max = 0.30`.

## Load a file

```python
import numpy as np
import torch

payload = torch.load("hda_KAN-TITO-h10x10-g15x15x15-s42.pt", map_location="cpu", weights_only=True)
config = payload["config"]         # {"widths": [7, 10, 10, 4], "intervals": [15, 15, 15], ...}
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
`norm["z"]["lower"]` and `norm["z"]["upper"]`. The input scaling uses the
input ranges above. The output scaling uses `z1` [0.38, 0.50],
`z2` [0, 0.30], `z3` [0.75, 1.0] and `z4` [0.15, 0.35]. Raw values are in
the units of the tables above.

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
| `<start>_<formulation>_prune_obbt` | LP-based tightening (OBBT) that starts from `IA` or `CPWL` and uses the LP relaxation of `<formulation>`, e.g. `CPWL_cpwl_convex_prune_obbt` |

```python
entry = bounds["CPWL_cpwl_convex_prune_obbt"]
entry["input_box"]      # raw input domain: the input ranges above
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

The last layer's node bounds bound the 4 network outputs; convert them with
the `z` scaling to get original units.

The bounds hold only for inputs inside `input_box`, and only for this
file's parameters. They are invalid for any retrained or modified network.
