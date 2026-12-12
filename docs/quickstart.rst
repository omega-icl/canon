Quickstart
==========

Two small models: a nonconvex program solved to global optimality, then the feasible set of two inequalities
enclosed by complete search. The values in the comments are those of a run with HiGHS, the MIP solver of the wheels.

Declaring a model
-----------------

The variables of a model are variables of a pymcpp graph (``FFGraph``), and its functions are written with them as
ordinary Python expressions. A solver is itself a model: the decisions, objective and constraints are declared on it.
The example is problem 71 of Hock and Schittkowski:

.. code-block:: python

   import pymcpp, canon

   DAG = pymcpp.FFGraph()
   X = DAG.add_vars(4, "X")

   GO = canon.MINLGO()
   GO.set_dag(DAG)
   GO.add_decision(X, 1, 5)                                          # bounds of the four variables
   GO.set_objective(GO.MIN, X[0]*X[3]*(X[0] + X[1] + X[2]) + X[2])
   GO.add_constraint(GO.GE, X[0]*X[1]*X[2]*X[3] - 25)                # >= 0
   GO.add_constraint(GO.EQ, X[0]**2 + X[1]**2 + X[2]**2 + X[3]**2 - 40)

A constraint is a function compared with zero (``EQ``, ``LE``, ``GE``). Integer and binary variables are declared by
the type argument of ``add_decision``.

Global optimisation
-------------------

``setup`` analyses and reformulates the model, ``presolve`` tightens the bounds of the variables and looks for a
first local solution, and ``optimize`` runs the global search -- spatial branch-and-bound by default (strategy
``FSBB``):

.. code-block:: python

   GO.setup()
   GO.presolve()
   GO.optimize()
   print(GO.status.name, GO.incumbent_value, GO.best_bound)
   # SUCCESSFUL 17.014017276810996 16.998603648330533
   print(GO.incumbent.x)
   # [1.0, 4.742999638769006, 3.8211499817093317, 1.3794083033214428]

The search stops when the incumbent and the best bound are within the tolerances ``options.CVATOL`` and
``options.CVRTOL`` (1e-5 and 1e-3 by default). The solvers print their progress; their displays and every other
option are under ``GO.options``, with their documentation (``help(canon.MINLGO.Options)``), and the other strategies
are chosen with ``GO.options.STRATEGY``.

Enclosing a feasible set
------------------------

``MINLCP`` takes a model declared in the same way, without an objective, and partitions the declared box into boxes
proven to lie in the feasible set (inner boxes), boxes proven to lie outside it, and open boxes, smaller than a
tolerance, that hold its boundary. Here the set where :math:`u^2 + v^2 \le 1` and :math:`v \ge u^2 - 0.5`, whose
area is 1.9300:

.. code-block:: python

   DAG = pymcpp.FFGraph()
   U, V = DAG.add_vars(2, "U")

   CP = canon.MINLCP()
   CP.set_dag(DAG)
   CP.add_decision([U, V], -2, 2)
   CP.add_constraint(CP.LE, U**2 + V**2 - 1)
   CP.add_constraint(CP.GE, V - U**2 + 0.5)

   CP.options.CVTOL = 0.05                 # size of the open boxes, relative to the declared box
   CP.setup()
   CP.presolve()
   CP.solve()
   print(CP.status.name, len(CP.inner_boxes), len(CP.open_boxes))
   # SUCCESSFUL 58 72
   area = lambda boxes: sum((B[0].u - B[0].l) * (B[1].u - B[1].l) for B in boxes)
   print(CP.inner_volume, CP.inner_volume + area(CP.open_boxes))
   # 1.6857410096116283 2.0009344605372297

The inner boxes cover 1.6857 of the area, and the inner and open boxes together 2.0009: the set is enclosed between
the two. A smaller tolerance tightens the enclosure, with more boxes; ``clusters()`` returns the hulls of the groups
of adjacent open boxes -- with a system of equations, one per solution.

Where to go next
----------------

The notebooks in :doc:`tutorials` introduce one class each -- the local solvers, the bounds, the global and complete
searches, the model readers -- then combine them on applications. The classes and their options are listed in the
:doc:`api`.
