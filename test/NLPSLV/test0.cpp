// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

////////////////////////////////////////////////////////////////////////
// test0.cpp
//
// Compares mc::NLPSLV_SNOPT, mc::NLPSLV_IPOPT, mc::NLPSLV_SLSQP and mc::NLPSLV_TORCH
// on two classical benchmark problems:
//
//   1. Rosenbrock (unimodal, narrow curved valley):
//        f(x1,x2) = 100*(x2-x1^2)^2 + (1-x1)^2
//        Domain:  x1,x2 in [-2, 2]
//        Optimum: f* = 0  at  (1, 1)
//
//   2. Six-hump camelback (6 local minima, 2 global):
//        f(x1,x2) = (4 - 2.1*x1^2 + x1^4/3)*x1^2
//                 + x1*x2 + (-4 + 4*x2^2)*x2^2
//        Domain:  x1 in [-3, 3], x2 in [-2, 2]
//        Optimum: f* ≈ -1.031628  at  (+/-0.0898, -/+0.7126)
//
// All the solvers share the same FFGraph DAG and the same FFVar
// variable/objective nodes per problem.  This is safe because each
// solver's setup() copies the problem description into its own internal
// vectors (_Pvar, _Xvar, _Fvar) before doing any further work:
//
//   SNOPT/TORCH setup():  _Xvar = _var;  _Fvar = ...; etc.
//   IPOPT/SLSQP setup():  local Xvar = _var; ...; std::swap(Xvar,_Xvar);
//
// In all cases BASE_NLP's _par, _var, _obj, _ctr are only read and
// are left unchanged, so subsequent solver objects see a clean model.
//
// Build flags (define before including / pass to compiler):
//   -DCANON__USE_SNOPT   enable SNOPT tests   (requires snoptProblem.hpp)
//   -DCANON__USE_IPOPT   enable IPOPT tests   (requires IPOPT headers)
//   -DCANON__USE_SLSQP   enable SLSQP tests   (requires libslsqp with slsqp_c.f90)
//   -DMC__USE_TORCH      enable LibTorch tests (requires torch/torch.h)
//   -DMC__USE_SOBOL      enable multistart tests (requires Boost.Random)
//   -DIPOPT_LINMETH=MUMPS  IPOPT linear solver (default: the class default, MA57)
//
// Example build (all solvers + multistart):
//   g++ -O2 -std=c++17 \
//       -DCANON__USE_SNOPT -DCANON__USE_IPOPT -DCANON__USE_SLSQP -DMC__USE_TORCH -DMC__USE_SOBOL \
//       -I<mcpp>/include -I<ipopt>/include \
//       test0.cpp -o test0 \
//       -lsnopt7 -lipopt -lslsqp -lgfortran $(pkg-config --libs libtorch)
////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <cmath>
#include <cassert>
#include <functional>

// The solvers declare their multistart solve under CANON__USE_SOBOL
#if defined(MC__USE_SOBOL) && !defined(CANON__USE_SOBOL)
  #define CANON__USE_SOBOL
#endif

#include "mctime.hpp"
#include "base_nlp.hpp"   // FFGraph, FFVar, BASE_OPT, sqr()

#ifdef CANON__USE_SNOPT
  #include "nlpslv_snopt.hpp"
#endif
#ifdef CANON__USE_IPOPT
  #include "nlpslv_ipopt.hpp"   // adjust filename if needed
#endif
#ifdef CANON__USE_SLSQP
  #include "nlpslv_slsqp.hpp"
#endif
#ifdef MC__USE_TORCH
  #include "nlpslv_torch.hpp"
#endif

#if !defined(CANON__USE_SNOPT) && !defined(CANON__USE_IPOPT) && !defined(CANON__USE_SLSQP) && !defined(MC__USE_TORCH)
  #error "Define at least one of CANON__USE_SNOPT / CANON__USE_IPOPT / CANON__USE_SLSQP / MC__USE_TORCH"
#endif

using namespace mc;

////////////////////////////////////////////////////////////////////////
// Pass/fail bookkeeping
////////////////////////////////////////////////////////////////////////

static unsigned g_pass = 0;
static unsigned g_fail = 0;

static void report( std::string const& label, bool ok )
{
  std::cout << ( ok ? "  PASS" : "  FAIL" ) << "  " << label << "\n";
  if( ok ) ++g_pass; else ++g_fail;
}

////////////////////////////////////////////////////////////////////////
// Result record and table printer
////////////////////////////////////////////////////////////////////////

struct RunResult
{
  std::string solver;     // e.g. "SNOPT", "IPOPT", "TORCH/LBFGS"
  std::string gradmeth;   // e.g. "FSYM", "BSYM/EXACT", "FD"
  int         stat;
  std::string statstr;
  double      fopt;
  double      x1, x2;
  double      cpu;
};

static void print_table( std::vector<RunResult> const& rows )
{
  std::cout
    << "\n"
    << std::left
    << std::setw(18) << "Solver"
    << std::setw(11) << "GradMeth"
    << std::setw(15) << "f*"
    << std::setw(12) << "x1*"
    << std::setw(12) << "x2*"
    << std::setw(8)  << "Status"
    << "CPU (s)\n"
    << std::string(84, '-') << "\n";

  for( auto const& r : rows ){
    std::cout
      << std::left
      << std::setw(18) << r.solver
      << std::setw(11) << r.gradmeth
      << std::setw(15) << std::scientific << std::setprecision(5) << r.fopt
      << std::setw(12) << std::fixed      << std::setprecision(6) << r.x1
      << std::setw(12) << std::fixed      << std::setprecision(6) << r.x2
      << std::setw(8)  << r.statstr
      << std::fixed    << std::setprecision(4) << r.cpu << "\n";
  }
  std::cout << "\n";
}

////////////////////////////////////////////////////////////////////////
// Known optima and tolerances
////////////////////////////////////////////////////////////////////////

static const double ROSEN_FSTAR  = 0.0;
static const double ROSEN_X1STAR = 1.0;
static const double ROSEN_X2STAR = 1.0;

static const double CAMEL_FSTAR  = -1.031628;
static const double CAMEL_X1STAR =  0.089842;
static const double CAMEL_X2STAR = -0.712656;

static const double TOL_F = 1e-3;   // |f* - f_known| tolerance
static const double TOL_X = 1e-2;   // |x* - x_known| tolerance (each component)

// Six-hump camelback: two symmetric global minima
static bool camel_near_opt( double x1, double x2 )
{
  const bool near_a = std::fabs(x1 - CAMEL_X1STAR) < TOL_X
                   && std::fabs(x2 - CAMEL_X2STAR) < TOL_X;
  const bool near_b = std::fabs(x1 + CAMEL_X1STAR) < TOL_X
                   && std::fabs(x2 + CAMEL_X2STAR) < TOL_X;
  return near_a || near_b;
}


////////////////////////////////////////////////////////////////////////
// SNOPT: loop over gradient methods
////////////////////////////////////////////////////////////////////////
#ifdef CANON__USE_SNOPT

static void run_snopt(
  FFGraph&                dag,
  FFVar const             X[2],
  FFVar const&            obj,
  double const            xl[2],
  double const            xu[2],
  double const            x0[2],
  std::vector<RunResult>& results )
{
  using GM = NLPSLV_SNOPT::Options::GRADIENT_STRATEGY;
  const struct { GM gm; const char* name; } cfgs[] = {
    { GM::FSYM, "FSYM" },
    { GM::BSYM, "BSYM" },
    { GM::BAD,  "BAD"  },
  };

  for( auto const& c : cfgs ){
    NLPSLV_SNOPT nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], xl[0], xu[0] );
    nlp.add_var( X[1], xl[1], xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL = 0;
    nlp.options.FEASTOL   = 1e-8;
    nlp.options.OPTIMTOL  = 1e-8;
    nlp.options.MAXITER   = 500;
    nlp.options.GRADMETH  = c.gm;
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( x0, xl, xu );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    bool ok = NLPSLV_SNOPT::get_status(stat) == NLPSLV_SNOPT::SUCCESSFUL;
    results.push_back({ "SNOPT", c.name, stat, ok?"OK":"FAIL", fv, x1, x2, cpu });
  }
}

#endif // CANON__USE_SNOPT


////////////////////////////////////////////////////////////////////////
// IPOPT: loop over gradient-method / Hessian-method combinations
////////////////////////////////////////////////////////////////////////
#ifdef CANON__USE_IPOPT

static void run_ipopt(
  FFGraph&                dag,
  FFVar const             X[2],
  FFVar const&            obj,
  double const            xl[2],
  double const            xu[2],
  double const            x0[2],
  std::vector<RunResult>& results )
{
  using GM = NLPSLV_IPOPT::Options::GRADIENT_STRATEGY;
  using HM = NLPSLV_IPOPT::Options::HESSIAN_STRATEGY;
  const struct { GM gm; HM hm; const char* name; } cfgs[] = {
    { GM::FSYM, HM::LBFGS, "FSYM/LBFGS" },
    { GM::BSYM, HM::LBFGS, "BSYM/LBFGS" },
    { GM::BSYM, HM::EXACT, "BSYM/EXACT" },
    { GM::BAD,  HM::LBFGS, "BAD/LBFGS"  },
  };

  for( auto const& c : cfgs ){
    NLPSLV_IPOPT nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], xl[0], xu[0] );
    nlp.add_var( X[1], xl[1], xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL = 0;
    nlp.options.FEASTOL   = 1e-8;
    nlp.options.OPTIMTOL  = 1e-8;
    nlp.options.MAXITER   = 500;
    nlp.options.GRADMETH  = c.gm;
    nlp.options.HESSMETH  = c.hm;
#ifdef IPOPT_LINMETH
    nlp.options.LINMETH   = NLPSLV_IPOPT::Options::IPOPT_LINMETH;
#endif
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( x0, xl, xu );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    bool ok = NLPSLV_IPOPT::get_status(stat) == NLPSLV_IPOPT::SUCCESSFUL;
    results.push_back({ "IPOPT", c.name, stat, ok?"OK":"FAIL", fv, x1, x2, cpu });
  }
}

#endif // CANON__USE_IPOPT


////////////////////////////////////////////////////////////////////////
// SLSQP: loop over gradient methods
////////////////////////////////////////////////////////////////////////
#ifdef CANON__USE_SLSQP

static void run_slsqp(
  FFGraph&                dag,
  FFVar const             X[2],
  FFVar const&            obj,
  double const            xl[2],
  double const            xu[2],
  double const            x0[2],
  std::vector<RunResult>& results )
{
  using GM = NLPSLV_SLSQP::Options::GRADIENT_STRATEGY;
  const struct { GM gm; const char* name; } cfgs[] = {
    { GM::FSYM, "FSYM" },
    { GM::BSYM, "BSYM" },
    { GM::BAD,  "BAD"  },
    { GM::FD,   "FD"   },
  };

  for( auto const& c : cfgs ){
    NLPSLV_SLSQP nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], xl[0], xu[0] );
    nlp.add_var( X[1], xl[1], xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL = 0;
    nlp.options.FEASTOL   = 1e-8;
    nlp.options.OPTIMTOL  = 1e-8;
    nlp.options.MAXITER   = 500;
    nlp.options.GRADMETH  = c.gm;
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( x0, xl, xu );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    bool ok = NLPSLV_SLSQP::get_status(stat) == NLPSLV_SLSQP::SUCCESSFUL;
    results.push_back({ "SLSQP", c.name, stat, ok?"OK":"FAIL", fv, x1, x2, cpu });
  }
}

#endif // CANON__USE_SLSQP


////////////////////////////////////////////////////////////////////////
// TORCH: loop over solver / gradient-method combinations
////////////////////////////////////////////////////////////////////////
#ifdef MC__USE_TORCH

static void run_torch(
  FFGraph&                dag,
  FFVar const             X[2],
  FFVar const&            obj,
  double const            xl[2],
  double const            xu[2],
  double const            x0[2],
  std::vector<RunResult>& results )
{
  using SL = NLPSLV_TORCH::Options::SOLVER_TYPE;
  using GM = NLPSLV_TORCH::Options::GRADIENT_STRATEGY;
  const struct {
    SL          sl;  const char* sname;
    GM          gm;  const char* gname;
    double      lr;
    int         maxiter;
  } cfgs[] = {
    { SL::LBFGS,   "LBFGS",   GM::FSYM, "FSYM",  1.0,   200  },
    { SL::LBFGS,   "LBFGS",   GM::BSYM, "BSYM",  1.0,   200  },
    { SL::LBFGS,   "LBFGS",   GM::BAD,  "BAD",   1.0,   200  },
    { SL::LBFGS,   "LBFGS",   GM::FD,   "FD",    1.0,   200  },
    { SL::ADAM,    "Adam",     GM::BSYM, "BSYM",  1e-2,  5000 },
    { SL::ADAMW,   "AdamW",   GM::BSYM, "BSYM",  1e-2,  5000 },
    { SL::RMSPROP, "RMSprop", GM::BSYM, "BSYM",  1e-3,  5000 },
    { SL::ADAGRAD, "Adagrad", GM::BSYM, "BSYM",  1e-1,  5000 },
    { SL::SGD,     "SGD",     GM::BSYM, "BSYM",  1e-3, 10000 },
  };

  for( auto const& c : cfgs ){
    NLPSLV_TORCH nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], xl[0], xu[0] );
    nlp.add_var( X[1], xl[1], xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL     = 0;
    nlp.options.FEASTOL       = 1e-8;
    nlp.options.OPTIMTOL      = 1e-8;
    nlp.options.SOLVER        = c.sl;
    nlp.options.GRADMETH      = c.gm;
    nlp.options.LR            = c.lr;
    nlp.options.MAXITER       = c.maxiter;
    nlp.options.LBFGS_HIST    = 10;
    nlp.options.LBFGS_LSRCH   = "strong_wolfe";
    nlp.options.LBFGS_MAXEVAL = 25;
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( x0, xl, xu );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    std::string slabel = std::string("TORCH/") + c.sname;
    bool ok = NLPSLV_TORCH::get_status(stat) == NLPSLV_TORCH::SUCCESSFUL;
    results.push_back({ slabel, c.gname, stat, ok?"OK":"INTR", fv, x1, x2, cpu });
  }
}

#endif // MC__USE_TORCH


////////////////////////////////////////////////////////////////////////
// Problem setup helper
//
// The objective FFVar is built once and stored in the DAG.  All three
// solvers then call set_obj(..., obj_expr) with the same node.  Each
// solver's setup() independently copies the problem description into
// its own internal vectors, so they do not interfere with one another.
////////////////////////////////////////////////////////////////////////

struct Problem
{
  std::string name;
  std::string formula;
  double      xl[2], xu[2], x0[2];
  double      fstar;
  double      xstar[2];
  bool        two_global_minima;   // camelback has a symmetric twin
};

static void run_problem( Problem const& pb )
{
  std::cout
    << "\n" << std::string(80,'=') << "\n"
    << "Problem : " << pb.name << "\n"
    << "  f     = " << pb.formula << "\n"
    << "  bounds: x1 in [" << pb.xl[0] << ", " << pb.xu[0] << "]"
    << "  x2 in [" << pb.xl[1] << ", " << pb.xu[1] << "]\n"
    << "  f*    = " << pb.fstar
    << "  at (x1*,x2*) = (" << pb.xstar[0] << ", " << pb.xstar[1] << ")"
    << ( pb.two_global_minima ? " (and symmetric twin)" : "" ) << "\n"
    << "  start : (x1_0,x2_0) = (" << pb.x0[0] << ", " << pb.x0[1] << ")\n"
    << std::string(80,'=') << "\n";

  // ---- Build the DAG and objective once; share across all solvers ----
  FFGraph dag;
  FFVar   X[2];
  X[0].set( &dag );
  X[1].set( &dag );

  FFVar obj;
  if( pb.name.find("Rosenbrock") != std::string::npos )
    obj = 100.*sqr( X[1] - sqr(X[0]) ) + sqr( 1. - X[0] );
  else   // six-hump camelback
    obj = (4. - 2.1*sqr(X[0]) + sqr(sqr(X[0]))/3.) * sqr(X[0])
        + X[0]*X[1]
        + (-4. + 4.*sqr(X[1])) * sqr(X[1]);

  // ---- Run every enabled solver on this DAG -------------------------
  std::vector<RunResult> results;

#ifdef CANON__USE_SNOPT
  run_snopt( dag, X, obj, pb.xl, pb.xu, pb.x0, results );
#endif
#ifdef CANON__USE_IPOPT
  run_ipopt( dag, X, obj, pb.xl, pb.xu, pb.x0, results );
#endif
#ifdef CANON__USE_SLSQP
  run_slsqp( dag, X, obj, pb.xl, pb.xu, pb.x0, results );
#endif
#ifdef MC__USE_TORCH
  run_torch( dag, X, obj, pb.xl, pb.xu, pb.x0, results );
#endif

  print_table( results );

  // ---- PASS / FAIL --------------------------------------------------
  for( auto const& r : results ){
    std::string lbl = r.solver + "/" + r.gradmeth + "  " + pb.name;

    // Objective value
    bool fok = std::fabs(r.fopt - pb.fstar) < TOL_F;
    report( lbl + ":  |f* - f_known| < " + std::to_string(TOL_F), fok );

    // Point quality
    bool xok;
    if( pb.two_global_minima ){
      xok = camel_near_opt( r.x1, r.x2 );
    } else {
      xok = std::fabs(r.x1 - pb.xstar[0]) < TOL_X
         && std::fabs(r.x2 - pb.xstar[1]) < TOL_X;
    }
    report( lbl + ":  x* near known optimum", xok );
  }
}


////////////////////////////////////////////////////////////////////////
// Multistart (requires Boost.Random Sobol)
////////////////////////////////////////////////////////////////////////
#ifdef MC__USE_SOBOL

static void run_multistart( Problem const& pb )
{
  const unsigned NSAM = 32;

  std::cout
    << "\n--- Multistart (" << pb.name << ", " << NSAM << " Sobol samples) ---\n";

  // One fresh DAG shared by all multistart solvers for this problem
  FFGraph dag;
  FFVar   X[2];
  X[0].set( &dag );
  X[1].set( &dag );

  FFVar obj;
  if( pb.name.find("Rosenbrock") != std::string::npos )
    obj = 100.*sqr( X[1] - sqr(X[0]) ) + sqr( 1. - X[0] );
  else
    obj = (4. - 2.1*sqr(X[0]) + sqr(sqr(X[0]))/3.) * sqr(X[0])
        + X[0]*X[1]
        + (-4. + 4.*sqr(X[1])) * sqr(X[1]);

  auto print_ms = [&]( std::string const& label,
                       double fv, double x1, double x2,
                       int stat, double cpu )
  {
    std::cout
      << "  " << std::left << std::setw(20) << label
      << "f* = " << std::scientific << std::setprecision(6) << fv
      << "  x = (" << std::fixed << std::setprecision(5) << x1
      << ", " << x2 << ")"
      << "  stat=" << stat
      << "  cpu=" << std::setprecision(3) << cpu << "s\n";
  };

#ifdef CANON__USE_SNOPT
  {
    NLPSLV_SNOPT nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], pb.xl[0], pb.xu[0] );
    nlp.add_var( X[1], pb.xl[1], pb.xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL = 0;
    nlp.options.FEASTOL   = 1e-8;
    nlp.options.OPTIMTOL  = 1e-8;
    nlp.options.GRADMETH  = NLPSLV_SNOPT::Options::BSYM;
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( NSAM, pb.xl, pb.xu, nullptr, nullptr, false );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    print_ms( "SNOPT/BSYM", fv, x1, x2, stat, cpu );
    report( "SNOPT/BSYM multistart " + pb.name + ": f* near global min",
            std::fabs(fv - pb.fstar) < TOL_F );
    report( "SNOPT/BSYM multistart " + pb.name + ": x* near global min",
            pb.two_global_minima ? camel_near_opt(x1,x2)
                                 : (std::fabs(x1-pb.xstar[0])<TOL_X
                                 && std::fabs(x2-pb.xstar[1])<TOL_X) );
  }
#endif

#ifdef CANON__USE_SLSQP
  {
    NLPSLV_SLSQP nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], pb.xl[0], pb.xu[0] );
    nlp.add_var( X[1], pb.xl[1], pb.xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL = 0;
    nlp.options.FEASTOL   = 1e-8;
    nlp.options.OPTIMTOL  = 1e-8;
    nlp.options.GRADMETH  = NLPSLV_SLSQP::Options::BSYM;
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( NSAM, pb.xl, pb.xu, nullptr, nullptr, false );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    print_ms( "SLSQP/BSYM", fv, x1, x2, stat, cpu );
    report( "SLSQP/BSYM multistart " + pb.name + ": f* near global min",
            std::fabs(fv - pb.fstar) < TOL_F );
    report( "SLSQP/BSYM multistart " + pb.name + ": x* near global min",
            pb.two_global_minima ? camel_near_opt(x1,x2)
                                 : (std::fabs(x1-pb.xstar[0])<TOL_X
                                 && std::fabs(x2-pb.xstar[1])<TOL_X) );
  }
#endif

#ifdef MC__USE_TORCH
  {
    NLPSLV_TORCH nlp;
    nlp.set_dag( &dag );
    nlp.add_var( X[0], pb.xl[0], pb.xu[0] );
    nlp.add_var( X[1], pb.xl[1], pb.xu[1] );
    nlp.set_obj( BASE_OPT::MIN, obj );
    nlp.options.DISPLEVEL  = 0;
    nlp.options.SOLVER     = NLPSLV_TORCH::Options::LBFGS;
    nlp.options.GRADMETH   = NLPSLV_TORCH::Options::BSYM;
    nlp.options.OPTIMTOL   = 1e-9;
    nlp.options.MAXITER    = 200;
    nlp.setup();

    double t0 = userclock();
    int stat = nlp.solve( NSAM, pb.xl, pb.xu, nullptr, nullptr, false );
    double cpu = userclock() - t0;

    auto const& sol = nlp.solution();
    double x1 = sol.x.size()>0 ? sol.x[0] : 0.;
    double x2 = sol.x.size()>1 ? sol.x[1] : 0.;
    double fv = sol.f.size()>0 ? sol.f[0]  : 1e30;

    print_ms( "TORCH/LBFGS/BSYM", fv, x1, x2, stat, cpu );
    report( "TORCH/LBFGS/BSYM multistart " + pb.name + ": f* near global min",
            std::fabs(fv - pb.fstar) < TOL_F );
    report( "TORCH/LBFGS/BSYM multistart " + pb.name + ": x* near global min",
            pb.two_global_minima ? camel_near_opt(x1,x2)
                                 : (std::fabs(x1-pb.xstar[0])<TOL_X
                                 && std::fabs(x2-pb.xstar[1])<TOL_X) );
  }
#endif

  std::cout << "\n";
}

#endif // MC__USE_SOBOL


////////////////////////////////////////////////////////////////////////
// main
////////////////////////////////////////////////////////////////////////

int main()
{
  std::cout
    << std::string(80,'=') << "\n"
    << "  NLP Solver Comparison\n"
    << "  SNOPT"
#ifdef CANON__USE_SNOPT
       " [on]"
#else
       " [off]"
#endif
    << "  IPOPT"
#ifdef CANON__USE_IPOPT
       " [on]"
#else
       " [off]"
#endif
    << "  SLSQP"
#ifdef CANON__USE_SLSQP
       " [on]"
#else
       " [off]"
#endif
    << "  TORCH"
#ifdef MC__USE_TORCH
       " [on]"
#else
       " [off]"
#endif
    << "  Multistart"
#ifdef MC__USE_SOBOL
       " [on]\n"
#else
       " [off]\n"
#endif
    << std::string(80,'=') << "\n";

  // ------------------------------------------------------------------
  // Problem 1: Rosenbrock
  // ------------------------------------------------------------------
  Problem rosenbrock{
    "Rosenbrock",
    "100*(x2-x1^2)^2 + (1-x1)^2",
    { -2., -2. }, { 2., 2. },     // xl, xu
    { -1.,  0. },                  // x0  (off-valley start)
    ROSEN_FSTAR,
    { ROSEN_X1STAR, ROSEN_X2STAR },
    false
  };

  run_problem( rosenbrock );

#ifdef MC__USE_SOBOL
  run_multistart( rosenbrock );
#endif

  // ------------------------------------------------------------------
  // Problem 2: Six-hump camelback
  // ------------------------------------------------------------------
  Problem camelback{
    "Six-hump camelback",
    "(4-2.1*x1^2+x1^4/3)*x1^2 + x1*x2 + (-4+4*x2^2)*x2^2",
    { -3., -2. }, { 3., 2. },     // xl, xu
    {  0.5, 0.5 },                 // x0  (not near any minimum)
    CAMEL_FSTAR,
    { CAMEL_X1STAR, CAMEL_X2STAR },
    true
  };

  run_problem( camelback );

#ifdef MC__USE_SOBOL
  run_multistart( camelback );
#endif

  // ------------------------------------------------------------------
  // Summary
  // ------------------------------------------------------------------
  std::cout
    << "\n" << std::string(80,'=') << "\n"
    << "  Result:  " << g_pass << " PASSED,  " << g_fail << " FAILED\n"
    << std::string(80,'=') << "\n";

  return ( g_fail > 0 ) ? 1 : 0;
}
