// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Python module canon: the model reader mc::ModelReader, on its own, and the options of the AMPL and GAMS readers.

#include <iostream>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/iostream.h>

#include "reader.hpp"
typedef mc::BASE_NLP     BASE;
typedef mc::ModelReader  READER;

namespace py = pybind11;

void mc_reader( py::module_ &m )
{

// Reading a model of a kind that this build cannot read (GAMS without CANON__WITH_GAMS, AMPL .nl
// without CANON__WITH_MP, AMPL .mod without CANON__WITH_AMPL) raises RuntimeError, in ModelReader
// and in every class that reads a model
py::register_exception_translator(
  []( std::exception_ptr p ){
    try{ if( p ) std::rethrow_exception( p ); }
    catch( READER::Exceptions const& e ){ PyErr_SetString( PyExc_RuntimeError, READER::Exceptions( e ).what().c_str() ); }
  }
);

// Options of the AMPL reader, shared by all the classes that read a model:
// canon.AMPLIO.options.PRESOLVE = True, canon.AMPLIO.options.FORM = canon.AMPLIO.ASIS, before the call to read
py::class_<mc::AMPLIO> pyAMPLIO( m, "AMPLIO",
  "The reader of AMPL files: its options (AMPLIO.options), shared by all the objects that read a model." );

py::enum_<mc::AMPLIO::FORM_TYPE>( pyAMPLIO, "FORM", "Form in which the expressions of a .nl file are built in the DAG" )
 .value( "ASIS",   mc::AMPLIO::FORM_TYPE::ASIS,   "as the file has them" )
 .value( "QUAD",   mc::AMPLIO::FORM_TYPE::QUAD,   "constant factors of the products gathered; quadratic functions from their monomials" )
 .value( "QUADSQ", mc::AMPLIO::FORM_TYPE::QUADSQ, "as QUAD, with the squares of sums kept in the quadratic functions" )
 .export_values()
;

py::class_<mc::AMPLIO::Options>( pyAMPLIO, "Options", "Options of the AMPL reader" )
 .def_readwrite( "FORM", &mc::AMPLIO::Options::FORM, "Form in which the expressions of a .nl file -- also the one that GAMS writes, route GAMSIO.NL -- are built in the DAG, on which the relaxations depend. AMPLIO.ASIS: as the file has them. AMPLIO.QUAD: the constant factors of a product are gathered in one coefficient, so that 3*x*y and x*(5*y) share the operation x*y, and a quadratic objective or constraint is built from its monomials, with its products of sums expanded -- the form in which the GAMS libraries hand over a quadratic function (route GAMSIO.API). AMPLIO.QUADSQ: as QUAD, with the square of a sum kept as it is in a quadratic function. On the route GAMSIO.API, the constant factors in the functions that are not quadratic are gathered as well, unless the form is AMPLIO.ASIS [AMPLIO.QUAD]" )
 .def_readwrite( "PRESOLVE", &mc::AMPLIO::Options::PRESOLVE, "Whether AMPL presolves the model of a .mod file before it writes the .nl file that is read; a model file that sets option presolve itself keeps its setting; no effect on a .nl file [False]" )
;

pyAMPLIO
 .def_property_readonly_static(
   "options",
   []( py::object const& ) -> mc::AMPLIO::Options& { return mc::AMPLIO::options; },
   py::return_value_policy::reference,
   "options of the AMPL reader, shared by all the objects that read a model"
 )
;

// Options of the GAMS reader, shared by all the classes that read a model:
// canon.GAMSIO.options.ROUTE = canon.GAMSIO.API, before the call to read
py::class_<mc::GAMSIO> pyGAMSIO( m, "GAMSIO",
  "The reader of GAMS files: its options (GAMSIO.options), shared by all the objects that read a model." );

py::enum_<mc::GAMSIO::ROUTE_TYPE>( pyGAMSIO, "ROUTE", "Route by which the model that GAMS compiles is read" )
 .value( "NL",  mc::GAMSIO::ROUTE_TYPE::NL,  "GAMS writes the model as an AMPL .nl file, read with the AMPL MP library; nothing of GAMS is loaded into Python" )
 .value( "API", mc::GAMSIO::ROUTE_TYPE::API, "GAMS writes its model instance, read through the GAMS libraries, loaded from the directory of the gams executable" )
 .export_values()
;

py::class_<mc::GAMSIO::Options>( pyGAMSIO, "Options", "Options of the GAMS reader" )
 .def_readwrite( "ROUTE", &mc::GAMSIO::Options::ROUTE, "Route by which the model that GAMS compiles is read: GAMSIO.NL, through an AMPL .nl file that GAMS writes (needs the reader of .nl files, canon.build_info()[\"readers\"][\"MP\"]; GAMS does not write every model as a .nl file: not one with errorf, sigmoid, entropy, signpower or arctan2), or GAMSIO.API, through the GAMS libraries (on Linux, they need a C++ runtime library as recent as their own) [NL with the reader of .nl files, API without]" )
;

pyGAMSIO
 .def_property_readonly_static(
   "options",
   []( py::object const& ) -> mc::GAMSIO::Options& { return mc::GAMSIO::options; },
   py::return_value_policy::reference,
   "options of the GAMS reader, shared by all the objects that read a model"
 )
;

// The reader on its own: the model read is held by the base class BASE
py::class_<READER,BASE> pyREADER( m, "ModelReader", py::multiple_inheritance(), R"doc(
Reader of an optimization model from a file, into a DAG of MC++: GAMS model (.gms), AMPL .nl file or AMPL model
(.mod). ``canon.build_info()["readers"]`` tells which of these this build reads. A GAMS model is compiled by the gams
executable, then read through an AMPL .nl file that GAMS writes or through the GAMS libraries
(``GAMSIO.options.ROUTE``).

After ``read`` has returned True, the model is held as in every model class of canon (base class ``BASE``):

* ``dag()``: the DAG (``pymcpp.FFGraph``) that holds the expressions of the model;
* ``var_decision``: the variables (list of ``pymcpp.FFVar``, named as in the file), with ``lb_decision``,
  ``ub_decision`` (bounds; ``-BASEOPT.INF`` and ``BASEOPT.INF`` where there is none) and ``typ_decision`` (0:
  continuous, 1: integer);
* ``var_objective``: the tuple (senses, expressions, multipliers) of the objective, with one entry in each list, or
  none for a model without objective; the sense is ``BASEOPT.MIN`` or ``BASEOPT.MAX``;
* ``var_constraint``: the tuple (types, expressions, multipliers, redundancy flags) of the constraints, with one
  entry in each list for each constraint; the constraint is expression = 0 (``BASEOPT.EQ``), <= 0 (``BASEOPT.LE``)
  or >= 0 (``BASEOPT.GE``), the right-hand side of the file being moved into the expression, and a constraint of
  the file with both a lower and an upper bound giving two constraints;
* ``ini_decision``: the initial point of the file.

The expressions are evaluated with the DAG, e.g. ``R.dag().eval( R.var_constraint[1], R.var_decision, x )``, in
any arithmetic of pymcpp, and differentiated with ``R.dag().fdiff`` or ``R.dag().bdiff``; ``set( R )`` copies the
model into a solver (``NLPSLV``, ``MINLGO``, ...).

The DAG belongs to the reader: keep the reader for as long as the DAG and its variables are used. A second call to
``read`` replaces the model, and the DAG, variables and expressions obtained before are no longer valid.
)doc" );

pyREADER
 .def(
   py::init<>()
 )
 .def(
   "read",
   []( READER& self, std::string const& filename, bool const init, int const verb )
     { // The display of the model, and the messages for a file that cannot be read, go to sys.stdout and
       // sys.stderr, so that they show in a notebook
       py::scoped_ostream_redirect out( std::cout, py::module_::import( "sys" ).attr( "stdout" ) );
       py::scoped_ostream_redirect err( std::cerr, py::module_::import( "sys" ).attr( "stderr" ) );
       return self.read( filename, init, verb ); },
   py::arg("file"),
   py::arg("init")=true,
   py::arg("verb")=0,
   "Read optimization model from file: GAMS model (.gms) with CANON__WITH_GAMS, AMPL .nl file with CANON__WITH_MP, AMPL .mod file with CANON__WITH_AMPL (the AMPL executable; environment variable AMPL_EXE to override it); init: whether to take the initial point of the file; verb: whether to display the model read; returns False if the file cannot be read or has another extension, raises RuntimeError for a kind of model this build cannot read or a model that cannot be translated"
 )
 .def_property_readonly(
   "ini_decision",
   []( READER const& self ){ return self.varini(); },
   "initial point of the variables read with the model (empty if the file gives none, or read with init False)"
 )
;

}
