Tutorials
=========

The notebooks are rendered with their stored outputs; to run them yourself, grab them from the `notebook/
<https://github.com/omega-icl/canon/tree/5.x/notebook>`_ folder of the repository, whose README tells how to run
them and what each of them needs -- a MIP solver, Gurobi for the strategy ``NCVX``, a verified interval library,
``cronos`` for the dynamic systems.

One class each
--------------

.. toctree::
   :maxdepth: 1

   notebooks/NLPSLV_tutorial
   notebooks/MINLPSLV_tutorial
   notebooks/MINLPBND_tutorial
   notebooks/MINLGO_tutorial
   notebooks/MINLGO_elimination_tutorial
   notebooks/MINLCP_tutorial
   notebooks/MINLCP_integer_tutorial
   notebooks/Reader_tutorial

Dynamic systems
---------------

Optimal control of reactors simulated by `CRONOS <https://cronos.readthedocs.io>`_: the model integrated as an
operation of the graph, or discretised and its collocation equations made constraints of the program.

.. toctree::
   :maxdepth: 1

   notebooks/Semibatch_optimization
   notebooks/Semibatch2_optimization
   notebooks/Batch_optimization

Several classes together
------------------------

Neural networks optimised to global optimality, alone or as the surrogate of a process flowsheet under constraints,
a robust optimisation problem whose worst cases are nonlinear programs embedded in the upper-level one, all the roots
of a system of equations, the region where a function is close to its maximum, and the bifurcation
points of dynamic systems.

.. toctree::
   :maxdepth: 1

   notebooks/NeuralNet_optimization
   notebooks/HDA_optimization
   notebooks/Robust_optimization
   notebooks/Peaks_ANN_analysis
   notebooks/Roots_identification
   notebooks/Bifurcation_analysis
