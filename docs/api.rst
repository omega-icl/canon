API reference
=============

Generated from the docstrings of the compiled ``canon`` module. The graphs on which models are declared --
:class:`~pymcpp.FFGraph`, :class:`~pymcpp.FFVar` -- and the arithmetics are those of `pymcpp
<https://pymcpp.readthedocs.io>`_. Every class below holds its options in ``options``, whose members carry their
documentation and default.

Global optimisation and complete search
---------------------------------------

.. currentmodule:: canon

.. autosummary::
   :toctree: generated
   :nosignatures:

   MINLGO
   MINLCP

Local optimisation
------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   NLPSLV
   MINLPSLV
   MIPSLV

Reformulation and bounding
--------------------------

``SQuadOpt`` and ``SRed`` work on the sparse polynomials of pymcpp (``SPoly``), ``FFQuadOpt`` and ``FFRed`` on
those whose variables are those of a graph (``FFPoly``).

.. autosummary::
   :toctree: generated
   :nosignatures:

   MINLPREF
   MINLPBND
   SElim
   SQuadOpt
   FFQuadOpt
   SRed
   FFRed

A local solution as an operation of a DAG
-----------------------------------------

.. autosummary::
   :toctree: generated
   :nosignatures:

   FFNLPSLV

Models and solutions
--------------------

A model is declared with the calls of ``BASE``, which the solvers and the reader derive from.

.. autosummary::
   :toctree: generated
   :nosignatures:

   BASE
   BASEOPT
   Solution
   ModelReader
   AMPLIO
   GAMSIO

Functions
---------

.. autosummary::
   :toctree: generated
   :nosignatures:

   build_info
