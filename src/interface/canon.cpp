// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

// Python module canon: entry point.

#include <string>
#include <pybind11/pybind11.h>
#include "extcall.hpp"

namespace py = pybind11;

void mc_base  ( py::module_ & );
void mc_reader( py::module_ & );
void mc_mipslv( py::module_ & );
void mc_nlpslv( py::module_ & );
void mc_ffnlpslv( py::module_ & );
void mc_minlpslv( py::module_ & );
void mc_squadopt( py::module_ & );
void mc_selim( py::module_ & );
void mc_sred( py::module_ & );
void mc_minlpref( py::module_ & );
void mc_minlpbnd( py::module_ & );
void mc_minlgo( py::module_ & );
void mc_minlcp( py::module_ & );

// What this binary was compiled with: the macros that the build sets on every source of the module (CMake:
// CANON_WITH_<NAME>; Make: src/makeoptions.mk). The names MC__USE_<NAME> and MC__WITH_GAMS are the earlier ones,
// which the headers still take. CANON_VERSION is set by CMake from the version of the project; the Make build
// uses the value written here.
#if defined(CANON_VERSION)
static constexpr char const* kVersion = CANON_VERSION;
#else
static constexpr char const* kVersion = "5.0.0";
#endif
#if defined(CANON__USE_GUROBI) || defined(MC__USE_GUROBI)
#include "grbapi.hpp"
static constexpr bool kGUROBI = true;
#else
static constexpr bool kGUROBI = false;
#endif
#if defined(CANON__USE_CPLEX) || defined(MC__USE_CPLEX)
#include "cpxapi.hpp"
static constexpr bool kCPLEX = true;
#else
static constexpr bool kCPLEX = false;
#endif
#if defined(CANON__USE_HIGHS) || defined(MC__USE_HIGHS)
static constexpr bool kHIGHS = true;
#else
static constexpr bool kHIGHS = false;
#endif
#if defined(CANON__USE_SNOPT) || defined(MC__USE_SNOPT)
static constexpr bool kSNOPT = true;
#else
static constexpr bool kSNOPT = false;
#endif
#if defined(CANON__USE_IPOPT) || defined(MC__USE_IPOPT)
static constexpr bool kIPOPT = true;
#else
static constexpr bool kIPOPT = false;
#endif
#if defined(CANON__USE_SLSQP) || defined(MC__USE_SLSQP)
static constexpr bool kSLSQP = true;
#else
static constexpr bool kSLSQP = false;
#endif
static constexpr bool kTORCH = true;      // the optimizers of PyTorch, ported (extern/torch): in every build
#if defined(CANON__WITH_GAMS) || defined(MC__WITH_GAMS)
static constexpr bool kGAMS = true;
#else
static constexpr bool kGAMS = false;
#endif
// CANON__WITH_AMPL (.mod files, through the AMPL executable) implies CANON__WITH_MP (.nl files)
#if defined(CANON__WITH_AMPL)
static constexpr bool kAMPL = true;
#else
static constexpr bool kAMPL = false;
#endif
#if defined(CANON__WITH_MP) || defined(CANON__WITH_AMPL)
static constexpr bool kMP = true;
#else
static constexpr bool kMP = false;
#endif
#if defined(CANON__USE_SOBOL) || defined(MC__USE_SOBOL)
static constexpr bool kSOBOL = true;
#else
static constexpr bool kSOBOL = false;
#endif
#if defined(CRONOS__WITH_HSL)
static constexpr bool kHSL = true;
#else
static constexpr bool kHSL = false;
#endif
#if defined(MC__USE_PROFIL)
static constexpr char const* kInterval = "PROFIL";
#elif defined(MC__USE_BOOST)
static constexpr char const* kInterval = "BOOST";
#elif defined(MC__USE_FILIB)
static constexpr char const* kInterval = "FILIB";
#else
static constexpr char const* kInterval = "NONVERIFIED";
#endif

PYBIND11_MODULE( canon, m )
{
  m.doc() = R"doc(
Python interface of CANON: global optimization and constraint programming on the DAG of MC++ -- local and
mixed-integer solvers selected at run time (``NLPSLV``, ``MIPSLV``, ``MINLPSLV``), sensitivities of nonlinear
programs (``FFNLPSLV``), symbolic reformulations of polynomial models (``SQuadOpt``, ``SElim``, ``SRed``), relaxation
and bounding (``MINLPREF``, ``MINLPBND``), complete search (``MINLGO``) and set enclosure (``MINLCP``). Models are
built on a DAG, or read from a GAMS or AMPL file by these classes or by ``ModelReader`` on its own.

The DAG types (``FFGraph``, ``FFVar``, ``FFOp``) come from ``pymcpp``, which this module imports.
``canon.build_info()`` tells which solvers and model readers this build holds.
)doc";

  // pymcpp registers FFBase/FFGraph/FFVar/FFOp: canon must share, not re-register them. The MC++ module already
  // loaded is taken, whether named pymcpp or pymc (the name in earlier builds); otherwise pymcpp is imported, or
  // pymc where there is no pymcpp.
  py::object pm;
  {
    py::object mods = py::module_::import( "sys" ).attr( "modules" );
    if(      mods.contains( "pymcpp" ) ) pm = mods["pymcpp"];
    else if( mods.contains( "pymc" ) )   pm = mods["pymc"];
    else{
      try{ pm = py::module_::import( "pymcpp" ); }
      catch( py::error_already_set& e ){
        if( !e.matches( PyExc_ImportError ) ) throw;
        try{ pm = py::module_::import( "pymc" ); }
        catch( py::error_already_set& e2 ){
          if( !e2.matches( PyExc_ImportError ) ) throw;
          throw py::import_error( "canon needs the Python module of MC++, pymcpp, which cannot be imported: install "
                                  "pymcpp, or add the directory holding it to the Python path" );
        }
      }
    }
  }
#if defined(CANON_MCPP_VERSION)
  // canon shares C++ objects with pymcpp (FFVar, FFGraph, the operations), compiled from the MC++ headers: a pymcpp
  // of another major.minor may give them another layout. Patch releases keep it.
  {
    std::string const have = py::hasattr( pm, "__version__" )? py::str( pm.attr( "__version__" ) ).cast<std::string>(): "";
    std::string const want = CANON_MCPP_VERSION;
    auto major_minor = []( std::string const& v ){
      auto const p = v.find( '.' );  if( p == std::string::npos ) return v;
      auto const q = v.find( '.', p+1 );  return v.substr( 0, q ); };
    if( have.empty() || major_minor( have ) != major_minor( want ) )
      throw py::import_error( "canon was compiled against MC++ " + want + ", but pymcpp " + ( have.empty()? "(version unknown)": have )
        + " is installed: install pymcpp~=" + want + " (same major.minor), or rebuild canon against your MC++" );
  }
#endif

#if defined(CANON__USE_GUROBI) || defined(MC__USE_GUROBI)
  // Gurobi is loaded at run time (grbapi.hpp), when the first model is built: the Python package gurobipy, whose
  // wheels carry the library, is one of the places looked at -- its directory found without importing it
  try{
    py::object spec = py::module_::import( "importlib.util" ).attr( "find_spec" )( "gurobipy" );
    if( !spec.is_none() && !spec.attr( "submodule_search_locations" ).is_none() )
      for( auto const& d : spec.attr( "submodule_search_locations" ) )
        mc::grb::add_search_path( py::str( d ).cast<std::string>() );
  }
  catch( py::error_already_set& ){}
#endif

#if defined(CANON__USE_CPLEX) || defined(MC__USE_CPLEX)
  // CPLEX is loaded at run time (cpxapi.hpp), when the first model is built: the Python package cplex, whose wheels
  // carry the library of the Community Edition (in cplex/_internal), is one of the places looked at, after
  // CANON_CPLEX_LIBRARY, CPLEX_HOME and CPLEX_STUDIO_DIR<release> -- its directory found without importing it
  try{
    py::object spec = py::module_::import( "importlib.util" ).attr( "find_spec" )( "cplex" );
    if( !spec.is_none() && !spec.attr( "submodule_search_locations" ).is_none() )
      for( auto const& d : spec.attr( "submodule_search_locations" ) )
        mc::cpx::add_search_path( py::str( d ).cast<std::string>() );
  }
  catch( py::error_already_set& ){}
#endif

  // The executables of the readers of GAMS and AMPL files are looked for, after GAMS_EXE and AMPL_EXE and the value
  // compiled in, in the Python packages that carry them -- gamspy_base (the GAMS system of GAMSPy) and
  // ampl_module_base (the AMPL of amplpy) -- before the PATH; their directories found without importing them
  auto const hint = []( char const* pkg, char const* exe ){
    try{
      py::object spec = py::module_::import( "importlib.util" ).attr( "find_spec" )( pkg );
      if( !spec.is_none() && !spec.attr( "submodule_search_locations" ).is_none() )
        for( auto const& d : spec.attr( "submodule_search_locations" ) )
          mc::extcall::add_search_path( exe, py::str( d ).cast<std::string>() );
    }
    catch( py::error_already_set& ){}
  };
#if defined(CANON__WITH_GAMS)
  hint( "gamspy_base", "gams" );
#endif
#if defined(CANON__WITH_AMPL)
  hint( "ampl_module_base", "ampl" );
#endif

  mc_base( m );
  mc_reader( m );     // after mc_base: ModelReader derives from BASE
  mc_mipslv( m );
  mc_nlpslv( m );
  mc_ffnlpslv( m );   // after mc_nlpslv: FFNLPSLV refers to NLPSLV
  mc_minlpslv( m );
  mc_squadopt( m );   // after mc_mipslv: the options of SQuadOpt, SElim and SRed hold MIPSLV options; subclasses of pymcpp.SQuad
  mc_selim( m );
  mc_sred( m );
  mc_minlpref( m );   // after mc_squadopt, mc_selim and mc_sred: its options hold theirs
  mc_minlpbnd( m );   // after mc_minlpref: MINLPBND derives from MINLPREF
  mc_minlgo( m );     // after mc_minlpslv and mc_minlpbnd: its options hold theirs
  mc_minlcp( m );     // after mc_minlpbnd: its options hold MINLPBND options

  m.attr( "__version__" ) = kVersion;

  // build_info: which build this binary is, read from the same macros as the headers, so that it cannot disagree
  // with the binary.
  m.def( "build_info", [](){
    py::dict mip;
    mip["GUROBI"] = kGUROBI;
    mip["CPLEX"]  = kCPLEX;
    mip["HIGHS"]  = kHIGHS;
    py::dict nlp;
    nlp["SNOPT"]  = kSNOPT;
    nlp["IPOPT"]  = kIPOPT;
    nlp["SLSQP"]  = kSLSQP;
    nlp["TORCH"]  = kTORCH;
    py::dict rd;
    rd["GAMS"]    = kGAMS;
    rd["MP"]      = kMP;
    rd["AMPL"]    = kAMPL;
    bool const commercial = kSNOPT || kHSL;   // Gurobi and CPLEX are not linked: they are loaded at run time
    py::dict d;
    d["version"]      = kVersion;
    d["license"]      = "EPL-2.0";
    std::string note = commercial
      ? "CANON is distributed under the Eclipse Public License 2.0; this binary also links commercial or licensed "
        "solver libraries (SNOPT or HSL), which are subject to their own licences"
      : "links no GPL component and no solver that needs a licence: this binary is distributed under the Eclipse "
        "Public License 2.0, and the third-party libraries that a wheel bundles under their own licences "
        "(THIRD_PARTY_NOTICES.txt)";
    if( kGUROBI || kCPLEX )
      note += std::string( "; " ) + ( kGUROBI && kCPLEX? "Gurobi and CPLEX": kGUROBI? "Gurobi": "CPLEX" )
            + ", if used, " + ( kGUROBI && kCPLEX? "are": "is" )
            + " loaded at run time from the user's own installation, under " + ( kGUROBI && kCPLEX? "their": "its" )
            + " own licence";
    d["license_note"] = note;
    d["mip_solvers"]  = mip;
    d["nlp_solvers"]  = nlp;
    d["readers"]      = rd;
    d["sobol"]        = kSOBOL;
    d["hsl"]          = kHSL;
    d["interval"]     = kInterval;
    py::object pv = py::none();                   // not a ?: -- that would convert the version string to None
    for( char const* name : { "pymcpp", "pymc" } ){
      py::object mods = py::module_::import( "sys" ).attr( "modules" );
      if( !mods.contains( name ) ) continue;
      py::object pmod = mods[name];
      if( py::hasattr( pmod, "__version__" ) ) pv = pmod.attr( "__version__" );
      break;
    }
    d["pymcpp"] = pv;
#if defined(CANON__USE_GUROBI) || defined(MC__USE_GUROBI)
    {
      // The Gurobi library loaded at run time: found, and usable (an environment starts: a licence is found)
      py::dict g;
      std::string why;
      bool const loaded = mc::grb::loadable( &why );
      g["library"] = loaded? py::object( py::str( mc::grb::library().path ) ): py::object( py::none() );
      g["release"] = loaded? py::object( py::str( mc::grb::library().release() ) ): py::object( py::none() );
      bool const usable = loaded && mc::grb::usable( &why );
      g["usable"]  = usable;
      g["message"] = usable? std::string(): why;
      d["gurobi"]  = g;
    }
#endif
#if defined(CANON__USE_CPLEX) || defined(MC__USE_CPLEX)
    {
      // The CPLEX library loaded at run time: found, usable (it solves a small linear program), and its edition
      py::dict c;
      std::string why;
      bool const loaded = mc::cpx::loadable( &why );
      c["library"]   = loaded? py::object( py::str( mc::cpx::library().path ) ): py::object( py::none() );
      c["release"]   = loaded? py::object( py::str( mc::cpx::library().release() ) ): py::object( py::none() );
      bool const usable = loaded && mc::cpx::usable( &why );
      c["usable"]    = usable;
      c["community"] = usable && mc::cpx::community();
      c["message"]   = usable? std::string(): why;
      d["cplex"]     = c;
    }
#endif
#if defined(CANON_MCPP_VERSION)
    d["mcpp_compiled"] = CANON_MCPP_VERSION;      // the MC++ headers this module was compiled against
#endif
#if defined(CANON_CRONOS_VERSION)
    d["cronos_compiled"] = CANON_CRONOS_VERSION;  // the CRONOS headers (ffblock.hpp) this module was compiled against
#endif
    // The executables of the readers: the one a read would call, where it was found, and whether it exists
    auto const exe = []( mc::extcall::Located const& l ){
      py::dict e;
      e["executable"] = l.exe;
      e["from"]       = l.from;
      e["found"]      = !mc::extcall::which( l.exe ).empty();
      return e;
    };
#if defined(CANON__WITH_GAMS)
    d["gams"] = exe( mc::extcall::locate( std::getenv( "GAMS_EXE" ), "GAMS_EXE", mc::extcall::flag_value( CANON__WITH_GAMS ), "gams", "CANON__WITH_GAMS" ) );
#endif
#if defined(CANON__WITH_AMPL)
    d["ampl"] = exe( mc::extcall::locate( std::getenv( "AMPL_EXE" ), "AMPL_EXE", mc::extcall::flag_value( CANON__WITH_AMPL ), "ampl", "CANON__WITH_AMPL" ) );
#endif
    return d;
  }, R"doc(
Describe this build of CANON: ``version``, ``license`` and ``license_note``; ``mip_solvers`` (GUROBI, CPLEX, HIGHS),
``nlp_solvers`` (SNOPT, IPOPT, SLSQP, TORCH) and ``readers`` (GAMS: .gms files; MP: .nl files; AMPL: .mod files),
each a dictionary telling what is compiled in; ``sobol`` (Sobol' sequences in the multistart searches), ``hsl`` (HSL
rather than SuiteSparse BTF for the block decompositions), ``interval`` (the interval library); ``pymcpp`` (the
version of the pymcpp module loaded alongside), and ``mcpp_compiled`` and ``cronos_compiled`` (the MC++ and CRONOS
releases whose headers this module was compiled against) in a CMake build.

A solver compiled in may still be unusable at run time, e.g. without a licence: ``MIPSLV.available`` and
``NLPSLV.available`` tell which can be used. Gurobi is not linked but loaded at run time, from CANON_GUROBI_LIBRARY,
GUROBI_HOME, the package gurobipy or the library search path: ``gurobi`` tells the ``library`` and ``release``
found, whether it is ``usable`` (it starts an environment, i.e. finds a licence) and, if not, the ``message`` why --
asking starts an environment once. CPLEX is loaded at run time likewise, from CANON_CPLEX_LIBRARY, CPLEX_HOME,
CPLEX_STUDIO_DIR<release>, the package cplex or the library search path: ``cplex`` tells the same, and whether the
library is the ``community`` edition, limited to 1000 variables and 1000 constraints, as in the package cplex.

The readers of GAMS and AMPL files call the executables gams and ampl at run time: ``gams`` and ``ampl`` tell the
``executable`` a read would call, ``from`` where (GAMS_EXE or AMPL_EXE, the value compiled in, the Python package
gamspy_base or ampl_module_base, or the PATH), and whether it is ``found``.
)doc" );
}
