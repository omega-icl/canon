To run a Python script with uv:
```bash
uv run python ann_peaks.py
```
To launch Jupyter Lab:
```bash
uv run --with jupyter jupyter lab
```

The notebooks import `pymcpp` and `canon`, and those on dynamic optimization `cronos` too: the modules must be on
the Python path, or linked in this folder.

`Colab_installation_check` installs `canon-mcpp` from PyPI on Google Colab
([open it in Colab](https://colab.research.google.com/github/omega-icl/canon/blob/5.x/notebook/Colab_installation_check.ipynb))
and shows how to use it with Gurobi and CPLEX (from `gurobipy` and `cplex`), with GAMS and AMPL models (from
`gamspy_base` and `amplpy`), and with Ipopt and the HSL linear solvers (from a Coin-HSL library of your own).

The tutorials introduce one class each:

| notebook | what it shows |
|---|---|
| `NLPSLV_tutorial` | a nonlinear program on a DAG, solved to local optimality with `NLPSLV`: solver selection, options, multistart, initial point, a model read from a file |
| `MINLPSLV_tutorial` | a mixed-integer nonlinear program solved with `MINLPSLV`, by outer approximation and by branch-and-bound, built on a DAG or read from a GAMS file |
| `MINLPBND_tutorial` | rigorous bounds on the global solution of a nonconvex program with `MINLPBND`: relaxation, reformulation of the model (`MINLPREF`), bound tightening, refinement |
| `MINLGO_tutorial` | a nonconvex program solved to global optimality with `MINLGO`: search strategies, options, mixed-integer models, a model read from a file |
| `MINLGO_elimination_tutorial` | variables eliminated through the equality constraints of a model with `MINLPREF` (safe eliminations, variables to keep), and the global search of `MINLGO` in the reduced space (strategy `RSBB`) |
| `MINLCP_tutorial` | all the solutions of a system of nonlinear equations, and the enclosure of a set defined by inequalities, with `MINLCP` |
| `MINLCP_integer_tutorial` | sets with integer and continuous variables enclosed with `MINLCP`: the design space of a number of parallel units (an integer variable in a nonlinear constraint), and the operating windows of two modes selected by a binary variable in big-M constraints |
| `Reader_tutorial` | `ModelReader` on its own: a model read from an AMPL `.nl` or `.mod` file, its objective and constraints evaluated, bounded and differentiated on the DAG |

The applications combine several classes:

| notebook | what it shows |
|---|---|
| `Semibatch_optimization` | optimal feed rate profile of a semi-batch reactor with terminal constraints: the model integrated by `cronos.ODESLV`, embedded in a DAG as `FFODESLV`, optimized with `NLPSLV` |
| `Semibatch2_optimization` | the same reactor with a free final time and 40 control stages |
| `Batch_optimization` | optimal temperature profile of a batch reactor with consecutive reactions, by the same approach (sequential), then with the model discretized by `cronos.OCFESLV` and its collocation equations as constraints of the program (`FFOCFERES`, simultaneous approach) |
| `NeuralNet_optimization` | a ReLU network or a piecewise-linear Kolmogorov-Arnold network read from a `.pt` file and optimized to global optimality with `MINLGO` |
| `HDA_optimization` | the same for a constrained problem: the cost of the HDA process (toluene hydrodealkylation) minimized subject to flow, purity and loss constraints, through a ReLU or Kolmogorov-Arnold surrogate with 7 inputs and 4 outputs; the optimum checked with the other surrogates; the encodings of the network, exact or relaxed |
| `Peaks_ANN_analysis` | a network trained with `NLPSLV`, its global maximum found with `MINLGO`, and the region where it is close to that maximum enclosed with `MINLCP`; `ann_peaks.py` is the same as a script |
| `Roots_identification` | all the roots of a system of eight nonlinear equations, enclosed with `MINLCP` |
| `Robust_optimization` | a min-max problem whose three constraints must hold for the worst case of a perturbation within a ball (Houska, 2011): each worst case is a nonlinear program solved by `NLPSLV` and embedded in the upper-level problem as an `FFNLPSLV` operation, with its derivatives from a sensitivity analysis, and the upper-level problem solved by `NLPSLV` too; compared with a discretized semi-infinite program |
| `Bifurcation_analysis` | the bifurcation points of dynamic systems enclosed with `MINLCP`: the equilibrium branches of a food chain in a chemostat and of an anaerobic digester (AM2), their steady-state bifurcations from the determinant of the Jacobian as one `FFDet` operation, a Hopf bifurcation from the Routh-Hurwitz condition, and the determinant written as `FFDet` |

The solvers are selected at run time among those that the build of `canon` holds (`canon.build_info()`), by
default the first ones available.

`Semibatch_optimization`, `Semibatch2_optimization` and `Batch_optimization` need `cronos` 5.3.0 or later
(`pip install cronos-mcpp`): the interface of `FFModel`, `ODESLV` and `FFODESLV`, the adjoint sensitivities, and, for
the last section of `Batch_optimization`, `OCFESLV`, `FFOCFERES` and `set_model` in Python with the derivatives of
the `FFOCFERES` outputs, all as corrected on 1 December 2026.  With `OCP.options.GRADMETH = OCP.options.BAD`, they need
`cronos` 5.3.2 or later, where `FFODESLV` is evaluated in the reverse mode of numerical AD.

`NeuralNet_optimization`, `HDA_optimization`, `Peaks_ANN_analysis` and `Roots_identification` need a MIP solver in
`canon` (HiGHS, Gurobi or CPLEX). The first three need pymcpp 5.2.0 or later; `NeuralNet_optimization` reads a
network file `ackley2d_*.pt` (in `test/MINLGO` and `test/MINLGO/ackley2d`), and `HDA_optimization` a file
`hda_*.pt` (in `test/MINLGO/hda`). Their dense networks (`*_ANN-*.pt`, of type `"ANN"`) need pymcpp 5.2.2 or later.
`Roots_identification` needs modules built with a verified interval library (Boost, PROFIL or FILIB++).

`MINLPBND_tutorial`, `MINLGO_tutorial`, `MINLGO_elimination_tutorial`, `MINLCP_tutorial` and
`MINLCP_integer_tutorial` need a MIP solver in `canon` too; the last two need modules built with a verified interval
library, and the strategy `NCVX` of `MINLGO` needs Gurobi. `MINLCP_integer_tutorial` needs the outer boxes of
`MINLCP` with integer variables as corrected on 9 December 2026, for the volumes of the inner, open and outer boxes
to add up to that of the declared box.

`Bifurcation_analysis` needs a MIP solver in `canon` and modules built with a verified interval library, and
`FFDet` in `pymcpp` (5.2.0 or later; its comparison of the formulations of the determinant is that of 5.2.1, where
`FFDet` leaves out the zero entries of the matrix). With HiGHS, it needs the treatment of the small coefficients of
a cut as corrected on 10 December 2026: before, HiGHS discarded them and a bifurcation point of the digester was
lost.

`Robust_optimization` needs an NLP solver for general constraints in `canon` (IPOPT, SNOPT or SLSQP), and `matplotlib`.

`MINLPSLV_tutorial` needs a MIP solver for the outer approximation, and the GAMS reader for its last cell.
`Reader_tutorial` needs the reader of `.nl` files (AMPL MP), and the AMPL executable for a `.mod` file.

`Colab_installation_check` installs everything else it needs, except a Gurobi licence (the `gurobi.lic` of a WLS
licence, in the Colab secret `GUROBI_LICENSE`) and the Coin-HSL library, without which their sections are skipped.
GAMS runs there with the demo licence of `gamspy_base`, or with a GAMS licence whose access code is in the Colab
secret `GAMS_ACCESS_CODE` (not a GAMSPy licence, which GAMS refuses outside GAMSPy). Its `.mod` file is read only
with an AMPL licence other than the Community Edition, which refuses the command `write`: the UUID of such a licence
goes in the Colab secret `AMPL_LICENSE_UUID`.
