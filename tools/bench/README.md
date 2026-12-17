# Benchmark of MINLGO

Comparisons of the strategies of `mc::MINLGO` (FSBB, RSBB, PWREF, NCVX) and of their options -- reformulations,
relaxation methods, cuts, bound tightening -- on a set of models, with the Python module `canon`.  Nothing here is
part of the build or of the checks: the scripts only need a `canon` that can be imported (and `pymcpp`), Python 3.11
or later, and no other package.

| file | what it does |
|---|---|
| `select_models.py` | picks models from [MINLPLib](https://minlplib.org) by class and size, downloads them, writes `models.csv` |
| `configs.toml` | the configurations: a strategy and the options changed |
| `bench.py` | runs the configurations on the models, one process per run, into `results.csv` |
| `bench_worker.py` | one run (started by `bench.py`; also by hand, to reproduce a row) |
| `report.py` | checks and tables from `results.csv` |

## In short

```bash
# 1. models: a draw of MINLPLib instances with a known optimum (needs the network, once)
python tools/bench/select_models.py --fetch --list          # what the filters leave, by class and size
python tools/bench/select_models.py --fetch --per-cell 3    # tools/bench/models.csv, files in tools/bench/minlplib/gms

# 2. stage 1: the four strategies as they are, 60 s each -- read the checks before anything else
python tools/bench/bench.py --models tools/bench/models.csv --stage 1 --time-limit 60 --out bench-out/stage1
python tools/bench/report.py bench-out/stage1 --detail

# 3. stage 2: one option changed at a time, against a baseline
python tools/bench/bench.py --models tools/bench/models.csv --stage 1,2 --out bench-out/stage2
python tools/bench/report.py bench-out/stage2

# and the root bounds of the same configurations: each run stopped after its first node or relaxation
python tools/bench/bench.py --models tools/bench/models.csv --stage 1,2 --key MAXITER=1 --out bench-out/root
python tools/bench/report.py bench-out/root --detail
```

A module that is not installed is found through `CANON_PYPATH`, as for the check scripts:
`CANON_PYPATH=build:../mcpp/build python tools/bench/bench.py ...` (the directories holding `canon` and `pymcpp`).
The list `pypath` of `[defaults]` in `configs.toml` adds directories after those of `CANON_PYPATH`, relative to the
root of the repository: by default the builds of MC++ and CRONOS beside it, `../mcpp/build` and `../cronos/build`
(a directory that does not exist is left out with a warning; `pypath = []` for the installed modules only).  The
start of a campaign prints the files of `canon` and `pymcpp` that the runs use, and `meta.json` keeps them.

Models of your own are given on the command line (`bench.py model1.gms model2.nl --config FSBB,PWREF`), or listed
with `select_models.py --names ex1221,ex7_2_2 --local-dir test/MINLGO -o tools/bench/models_local.csv`, which
takes the reference values of the instances that MINLPLib knows by that name.  A line can also be added by hand to a
models file: `name,file,class,band,sense,primal,dual` -- the last three may be empty.

## What a run is

`bench.py` starts `bench_worker.py` for each model and configuration, in a directory of its own, and waits for the
time limit plus a grace period.  The worker builds a `MINLGO`, sets the options, reads the model, and calls `setup`,
`presolve` and `optimize` as the command-line solver `canon` does.  It writes what it holds after each phase, so that
a run killed in the search still tells what the presolve gave.

The options of a run are set in this order: the key `STRATEGY`, which resets every option to the defaults of the
strategy; the solvers and the time limit; the keys of `[defaults.keys]`, of the configuration, and of `--key` on the
command line; then the attribute paths of `[defaults.set]` and of the configuration.  The first line of each log
lists them.

The defaults of `configs.toml` put one thread everywhere (search, MIP solver, multistart of the local solver), and
`bench.py` runs one process at a time unless `--jobs` says otherwise: times measured with several runs at once, or
on a machine that is doing something else, do not compare.

Outcome of a run (`status`): that of MINLGO -- `SUCCESSFUL`, `INFEASIBLE`, `UNBOUNDED`, `INTERRUPTED` (time or
iteration limit), `FAILED`, `ABORTED` -- or `ERROR` (an exception: a solver that is not available, an option that
does not exist, a model that cannot be read; the message is in the column `error`), `KILLED` (still running after
the time limit and the grace period), `CRASHED` (the process ended without a result; see its log).

## Output

`OUT/results.csv`, one line per run:

| columns | |
|---|---|
| `model`, `class`, `band` | the model and where `select_models.py` put it |
| `config`, `strategy`, `stage`, `baseline` | the configuration |
| `status`, `phase`, `error` | outcome; the phase reached (`done` at the end) |
| `incumbent`, `best_bound` | at the end; empty without one |
| `presolve_status`, `presolve_incumbent`, `presolve_bound` | after `presolve`; a bound only where the presolve solves a relaxation (`PRESOLVE = 2`) or settles the model |
| `iterations`, `nodes`, `probes`, `unresolved_nodes` | relaxations solved (NCVX, PWREF: `MINLGO.iterations`); nodes explored, children bounded for strong branching and nodes left unresolved (FSBB, RSBB: `MINLGO.nodes`, `MINLGO.probes`, `MINLGO.unresolved_nodes`) |
| `t_total`, `t_setup`, `t_presolve`, `t_local`, `t_mip` | wall-clock times of `MINLGO.stats`, in seconds |
| `t_wall`, `maxrss_mb` | time and peak memory of the worker process |
| `time_limit`, `mip_solver`, `nlp_solver`, `threads` | |
| `sense`, `ref_sense`, `ref_primal`, `ref_dual` | objective sense as read; reference values of the models file |
| `canon`, `pymcpp`, `log` | versions; the log of the run, under `OUT/logs` |

Beside it: `meta.json` (date, machine, versions, `canon.build_info()`, commit of this repository), copies of the
configurations and of the models file, and `jobs/` (the job of each run: `bench_worker.py --job J --result R`
runs it again).  `--resume --out OUT` continues a campaign that was interrupted, or adds configurations to it;
with `--retry`, it also runs again the runs recorded as `ERROR`, `CRASHED` or `KILLED`, and the report keeps the last
row of a model and configuration.

## Reading the report

`report.py` puts correctness before speed.  Its first section lists the runs whose results contradict the
reference values or one another: a bound above the best known solution (`BOUND_ABOVE_REF`) is how an invalid
relaxation shows, and a search that ends `SUCCESSFUL` away from the known optimum (`WRONG_OPTIMUM`,
`INC_BELOW_REFDUAL`) how a point wrongly taken as feasible, or with a wrong value, does; `BOUND_ABOVE_INC` is the
first finding without a reference, from the incumbent of another configuration on the same model.  `SENSE_DIFFERS`
says that the model was not read with the objective sense of the reference.  The script exits 1 when such a check
is raised.  The tolerances are options (`--ref-rtol`, `--ref-atol`, `--opt-rtol`, `--opt-atol`).

The summary counts a run as solved with status `SUCCESSFUL`, and takes the time limit as the time of a run that is
not solved; times are shifted geometric means over the models that every configuration of the table ran, so that a
configuration restricted to some classes of models shortens that set -- use `--config` or `--stage` to compare like
with like.  The third table sets each configuration against its `baseline`: models solved by one of the two only,
runs faster or slower, and for the runs that neither solved, gaps and final bounds.

In a campaign run with `--key MAXITER=1`, a run ends after its first node (FSBB, RSBB) or its first relaxation
(PWREF; NCVX has a single one anyway), unless the presolve settles the model: its bound is the root bound, and the
columns to read are the bounds of the third table and of `--detail`, not the times.

## The configurations

`configs.toml` starts with the four strategies (stage 1), then variants that change one option against a baseline
(stage 2): the reformulation level, the reduction constraints, the presolve, bound tightening, the cuts of the
necessary conditions of optimality, the relaxation methods (DRL with SCDRL, with SCQ, DRLQ) and the options of the
polynomial relaxations (products as chains or multilinear terms, bases, decomposition into squares, positive
semi-definite conditions), the elimination of the reduced-space search, and the breakpoints of PWREF.  Stage 3 is
left for the combinations of what stage 2 shows to pay.

Two choices in it are not the defaults of MINLGO: one thread everywhere, and `MAXITER = 1000` for PWREF, whose
default of 10 refinements would end most runs before the time limit.  NCVX runs with Gurobi; `bench.py` leaves out
the configurations whose MIP solver cannot be used, and says so.

An option is set by its key in the option file when it has one (`[config.NAME.keys]`, the names of
`test/MINLGO/canon.opt`), and by its path under `MINLGO.options` otherwise (`[config.NAME.set]`), e.g.
`"MINLPBND.SCMODPROP" = 3` or `"MINLPBND.SCPOLY.PRODUCT" = "MULTILINEAR"`.

## The models

`select_models.py` reads the instance table of MINLPLib (`instancedata.csv`), keeps the nonconvex instances with a
known optimum within size limits, without the operators that the readers do not take, and draws a few in each class
(`quadratic`, `polynomial`, `general`, and the same with the prefix `mi-` for mixed-integer models) and size band,
with a fixed seed.  `--list` shows what the filters leave before anything is drawn; `--names` takes instances by
name instead.  The classes come from the counts of functions of each kind in the table; the list of operators
left out (`--exclude-ops`) is a guess to adjust: a model that a reader refuses shows as `ERROR` in the results.

The reference values are those of the table on the day it was downloaded.

The downloads verify the certificate of minlplib.org, always.  Where Python cannot
(`CERTIFICATE_VERIFY_FAILED`: a Python that does not look where the system keeps the certificates of the authorities,
a server that does not send those of its intermediate authorities), `select_models.py` tries again with the
certificate bundles of the system and of `certifi`, then with the intermediate certificates fetched from the address
that the server's certificate names, then with `curl` or `wget`, and says which one worked.  If none does, it stops
at the first file, tells what each answered, and writes the addresses of the files to `urls.txt` beside them, to be
fetched by other means; behind a proxy that inspects the connections, name the bundle that holds its authority in
`SSL_CERT_FILE`.  The table itself can be saved by hand as `tools/bench/minlplib/instancedata.csv`.
