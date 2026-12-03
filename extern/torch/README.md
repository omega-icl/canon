# The optimizers of PyTorch, as CANON uses them

`mc::NLPSLV_TORCH` (`src/nlpslv_torch.hpp`) minimises a function of bounded variables with the optimizers of the C++
frontend of PyTorch (`torch::optim`).  It uses nothing else of PyTorch: one parameter vector, with the objective and
its gradient computed on the MC++ DAG -- no tensor algebra, no automatic differentiation of Torch, no GPU.  These
optimizers are ported here, so that CANON runs them without LibTorch, in every build and every wheel.

## What is here

| file | origin |
|---|---|
| `torch_optim.hpp` | ported from PyTorch v2.15.0 (commit `31a77fc`): `torch/csrc/api/src/optim/{sgd,adam,adamw,adagrad,rmsprop,lbfgs}.cpp` and the option defaults of `torch/csrc/api/include/torch/optim/*.h` |
| `LICENSE` | the licence of PyTorch (BSD-3-Clause) |

The algorithms are unchanged between PyTorch v2.7.1 and v2.15.0.

## Changes from PyTorch

* One parameter group holding one dense vector of doubles (`std::vector<double>`) in place of tensors; the gradient
  is passed to `step()` (SGD, Adam, AdamW, Adagrad, RMSprop), or returned by the closure (LBFGS), rather than read
  from the parameter.  Adam and AdamW are one class (`Adam`, with `decoupled` weight decay for AdamW).
* No sparse gradients, no serialization of the state, no learning-rate schedulers.
* Each update is written element by element as the tensor operations of PyTorch compute it (`add_(x, alpha)` is
  `fma(alpha, x, self)`, fused as ATen's CPU kernel, `addcmul_` is `self + value * t1 * t2`, `addcdiv_` is
  `self + value * t1 / t2`); the reductions of LBFGS (dot products, sums, maxima) are taken in index order, where
  LibTorch's BLAS sums in another.  On the CPU in double precision, the iterates of SGD, Adam, AdamW, Adagrad and
  RMSprop agree with those of LibTorch 2.15.0 to 1e-12 over 300 steps (most of them bitwise), and those of LBFGS to
  1e-6 with the same number of evaluations (`test/NLPSLV/check_TORCH_OPTIM.cpp`, built when LibTorch is found).
* As in PyTorch, the strong-Wolfe line search of LBFGS makes up to 25 evaluations, whatever `max_eval`: `max_eval`
  is checked between iterations only.

To update: compare the files above between the PyTorch release given here and a newer one, and carry any change of
the algorithms over to `torch_optim.hpp`.
