// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_NLPSLV_IPOPT Local (Continuous) Nonlinear Optimization interfacing IPOPT with MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

Consider a nonlinear optimization problem in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,,
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, potentially nonlinear, real-valued functions; and \f$x_1, \ldots, x_n\f$ are continuous decision variables. The class mc::NLPSLV_IPOPT solves such NLP problems using the software package <A href="https://projects.coin-or.org/Ipopt">IPOPT</A>, which implements a local solution method (interior point). IPOPT requires the first and second derivatives as well as the sparsity pattern of the objective and constraint functions in the NLP model. This information is generated using direct acyclic graphs (DAG) in <A href="https://projects.coin-or.org/MCpp">MC++</A>.

\section sec_NLPSLV_IPOPT_solve How to Solve an NLP Model using mc::NLPSLV_IPOPT?

Consider the following NLP:
\f{align*}
  \max_{\bf p}\ & p_1+p_2 \\
  \text{s.t.} \ & p_1\,p_2 \leq 4 \\
  & 0 \leq p_1 \leq 6\\
  & 0 \leq p_2 \leq 4\,.
\f}

We start by defining an mc::NLPSLV_IPOPT class as below, whereby the class <A href="http://www.coin-or.org/Doxygen/Ipopt/class_ipopt_1_1_smart_ptr.html">Ipopt::SmartPtr</A> is used here to comply with the IPOPT C++ interface:

\code
  #include "nlpslv_ipopt.hpp"
  
  Ipopt::SmartPtr<mc::NLPSLV_IPOPT> NLP = new mc::NLPSLV_IPOPT;
\endcode

Next, we set the variables and objective/constraint functions by creating a DAG of the problem: 

\code
  mc::FFGraph DAG;
  const unsigned NP = 2; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );
  NLP->set_dag( &DAG );                       // DAG
  NLP->set_var( NP, P );                      // decision variables
  NLP->set_obj( BASE_NLP::MAX, P[0]+P[1] );   // objective
  NLP->add_ctr( BASE_NLP::LE, P[0]*P[1]-4. ); // constraints
  NLP->setup();
\endcode

Given initial bounds \f$P\f$ and initial guesses \f$p_0\f$ on the decision variables, the NLP model is solved as:

\code
  #include "interval.hpp"

  typedef mc::interval I;
  I P[NP] = { I(0.,6.), I(0.,4.) };
  double p0[NP] = { 5., 1. };

  Ipopt::ApplicationReturnStatus status = NLP->solve( p0, P );
\endcode

The return value is of the enumeration type <A href="http://www.coin-or.org/Doxygen/Ipopt/namespace_ipopt.html#efa0497854479cde8b0994cdf132c982">Ipopt::ApplicationReturnStatus</A>. Moreover, the optimization results can be retrieved as an instance of mc::SOLUTION_OPT using the method <a>solution</a> or simply displayed as follows:

\code
  std::cout << "NLP LOCAL SOLUTION:\n" << NLP->solution();
\endcode

The following result is displayed here:

\verbatim
  STATUS: 1
  X[0]:  LEVEL =  6.000000e+00  MARGINAL =  8.888889e-01
  X[1]:  LEVEL =  6.666667e-01  MARGINAL =  0.000000e+00
  F[0]:  LEVEL =  6.666667e+00  MARGINAL =  0.000000e+00
  F[1]:  LEVEL =  8.881784e-16  MARGINAL =  1.666667e-01
\endverbatim

Regarding options, the output level, maximum number of iterations, tolerance, maximum CPU time, etc can all be modified through the public member mc::NLPSLV_IPOPT::options. 

\section sec_NLPSLV_IPOPT_linear Which Linear Solver does IPOPT use?

The linear solver of IPOPT is set by the option mc::NLPSLV_IPOPT::Options::LINMETH. Its default, <a>AUTO</a>, takes the first solver that can be used among MA57, MA27 and MUMPS, in that order: the HSL solvers are preferred, and MUMPS, which every open-source build of IPOPT holds, is the fallback. Whether a solver can be used is tested once per process by solving a two-variable problem with it (mc::NLPSLV_IPOPT::linear_solver_available); mc::NLPSLV_IPOPT::default_linear_solver returns the solver that <a>AUTO</a> stands for, and mc::NLPSLV_IPOPT::linear_solver the one an object uses with its current options.

An IPOPT built without the HSL routines (version 3.14 or later) can load them at run time from a shared library -- the HSL codes may not be redistributed, so a packaged IPOPT comes without them. The library is the one named by the option mc::NLPSLV_IPOPT::Options::HSLLIB, otherwise by the environment variable <tt>CANON_HSLLIB</tt>, otherwise the default of IPOPT (<tt>libhsl.so</tt>, <tt>libhsl.dylib</tt> or <tt>libhsl.dll</tt> on the library search path):

\code
  NLP.options.HSLLIB = "/opt/hsl/lib/libhsl.so";   // or: export CANON_HSLLIB=/opt/hsl/lib/libhsl.so
  std::cout << NLP.linear_solver() << std::endl;    // 1 (MA57) if the library holds MA57
\endcode

IPOPT calls MUMPS under a mutex since version 3.14, so that solves on several threads are safe with it but their factorizations run one at a time; with an older IPOPT, the multistart runs on a single thread with MUMPS.
*/

#ifndef CANON__NLPSLV_IPOPT_HPP
#define CANON__NLPSLV_IPOPT_HPP

#include <stdexcept>
#include <cassert>
#include <thread>
#include <array>
#include <cmath>
#include <limits>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include "coin-or/IpTNLP.hpp"
#include "coin-or/IpIpoptApplication.hpp"
#if IPOPT_VERSION_MAJOR > 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR >= 14 )
  #include "coin-or/IpLinearSolvers.h"
  #include "coin-or/IpLibraryLoader.hpp"
#endif

#include "ffdep.hpp"
#include "base_nlp.hpp"
#include "reader.hpp"

#if defined( CANON__USE_SOBOL )
  #include <boost/random/sobol.hpp>
  #include <boost/random/uniform_01.hpp>
  #include <boost/random/variate_generator.hpp>
#endif

//#define CANON__NLPSLV_IPOPT_DEBUG
//#define CANON__NLPSLV_IPOPT_TRACE

namespace mc
{

class NLPSLV_IPOPT;

//! @brief C++ class for calling IPOPT on local threads
////////////////////////////////////////////////////////////////////////
//! mc::WORKER_IPOPT is a C++ class for calling IPOPT on local threads
////////////////////////////////////////////////////////////////////////
struct WORKER_IPOPT:
  public Ipopt::TNLP
{
  //! @brief local copy of DAG
  FFGraph  dag;

  //! @brief size of parameters in DAG
  size_t nP;
  //! @brief vector of parameters in DAG
  std::vector<FFVar>  Pvar;
  //! @brief vector of parameter values
  std::vector<double> Pval;
  //!@brief vector of parameter values in FADType<double> arithmetic
  std::vector<FADType<double>> FPval;
  //!@brief vector of parameter values in BADType<double> arithmetic
  std::vector<BADType<double>> BPval;
  //!@brief vector of parameter values in BADType<FADType<double>> arithmetic
  std::vector<BADType<FADType<double>>> BFPval;

  //! @brief vector of decision variables in DAG
  std::vector<FFVar>  Xvar;
  //! @brief vector of decision variable values
  std::vector<double> Xval;
  //! @brief vector of decision variable lower bounds
  std::vector<double> Xlow;
  //! @brief vector of decision variable upper bounds
  std::vector<double> Xupp;
  //!@brief vector of variable values in FADType<double> arithmetic
  std::vector<FADType<double>> FXval;
  //!@brief vector of variable values in BADType<double> arithmetic
  std::vector<BADType<double>> BXval;
  //!@brief vector of variable values in BADType<FADType<double>> arithmetic
  std::vector<BADType<FADType<double>>> BFXval;

  //! @brief vector of functions in DAG
  std::vector<FFVar>  Fvar;
  //! @brief vector of function multipliers in DAG
  std::vector<FFVar>  Fmul;
  //! @brief vector of function values
  std::vector<double> Fval;
  //! @brief vector of function lower bounds
  std::vector<double> Flow;
  //! @brief vector of function upper bounds
  std::vector<double> Fupp;
  //!@brief vector of function values in FADType<double> arithmetic
  std::vector<FADType<double>> FFval;
  //!@brief vector of function values in BADType<double> arithmetic
  std::vector<BADType<double>> BFval;
  //!@brief vector of multiplier values in FADType<double> arithmetic
  std::vector<FADType<double>> FFmul;
  //!@brief vector of multiplier values in BADType<FADType<double>> arithmetic
  std::vector<BADType<FADType<double>>> BFFmul;

  //! @brief vector of cost gradient in DAG
  std::vector<FFVar>  Cvar;
  //! @brief vector of cost gradient values
  std::vector<double> Cval;
  //! @brief cost multiplier in FADType<double> arithmetic
  FADType<double>   FCmul;
  //! @brief cost multiplier in BADType<FADType<double>> arithmetic
  BADType<FADType<double>> BFCmul;
  //! @brief cost gradient in FADType<double> arithmetic
  FADType<double>   FCval;
  //! @brief cost gradient in BADType<double> arithmetic
  BADType<double>   BCval;

  //! @brief vector of contraint gradients in DAG
  std::vector<FFVar>  Gvar;
  //! @brief vector of constraint gradient values
  std::vector<double> Gval;
  //!@brief row coordinates of nonzero elements in constraint gradients
  std::vector<int>    iGfun;
  //!@brief column coordinates of nonzero elements in constraint gradients
  std::vector<int>    jGvar;

  //! @brief vector of Lagrangian Hessian in DAG
  std::vector<FFVar>  Lvar;
  //! @brief Lagrangian value in BADType<FADType<double>> arithmetic
  BADType<FADType<double>> BFLval;
  //!@brief row coordinates of nonzero elements in Lagrangian Hessian
  std::vector<int>    iLvar;
  //!@brief column coordinates of nonzero elements in Lagrangian Hessian
  std::vector<int>    jLvar;

  //! @brief list of operations for objective evaluation
  FFSubgraph          op_f;
  //! @brief list of operations for objective gradient evaluation
  FFSubgraph          op_df;
  //! @brief list of operations for constraint evaluation
  FFSubgraph          op_g;
  //! @brief list of operations for constraint gradient evaluation
  FFSubgraph          op_dg;
  //! @brief list of operations for Lagrangian Hessian evaluation
  FFSubgraph          op_L;
  //! @brief Storage vector for DAG evaluation in double arithmetic
  std::vector<double> dwk;
  //! @brief Storage vector for DAG evaluation in FADType<double> arithmetic
  std::vector<FADType<double>> Fwk;
  //! @brief Storage vector for DAG evaluation in BADType<double> arithmetic
  std::vector<BADType<double>> Bwk;
  //! @brief Storage vector for DAG evaluation in BADType<FADType<double>> arithmetic
  std::vector<BADType<FADType<double>>> BFwk;

  //! @brief Gradient option
  int                 Gmeth;

  //! @brief Time limit
  double              tMAX;
  //! @brief Equality constraints given to IPOPT as ranges of half-width EQRELAX (see
  //! NLPSLV_IPOPT::_dependent_equalities)
  std::vector<char>   EQRANGE;
  //! @brief Half-width of the ranges of the equality constraints flagged in EQRANGE
  double              EQRELAX = 0.;
  //! @brief Structure holding solution information
  SOLUTION_OPT        solution;
  //! @brief Evaluations of the model that threw in the callbacks of the solver
  NLPEVALERR          evalerr;

  //! @brief Function updating NLP bounds and parameters
  void update
    ( int const nX, double const* Xl, double const* Xu, int const nP,
      double const* P0 );

  //! @brief Function initializing NLP solution
  void initialize
    ( int const nX, double const* Xini );

  //! @brief Method to return some info about the NLP
  virtual bool get_nlp_info
    ( Ipopt::Index& n, Ipopt::Index& m, Ipopt::Index& nnz_jac_g,
      Ipopt::Index& nnz_h_lag, IndexStyleEnum& index_style );

  //! @brief Method to return the variable and constraint bounds
  virtual bool get_bounds_info
    ( Ipopt::Index n, Ipopt::Number* x_l, Ipopt::Number* x_u,
      Ipopt::Index m, Ipopt::Number* g_l, Ipopt::Number* g_u );

  //! @brief Method to return the initial point for the NLP solver
  virtual bool get_starting_point
    ( Ipopt::Index n, bool init_x, Ipopt::Number* x, bool init_z,
      Ipopt::Number* z_L, Ipopt::Number* z_U, Ipopt::Index m,
      bool init_lambda, Ipopt::Number* lambda );

  //! @brief Method to return the objective function value
  virtual bool eval_f
    ( Ipopt::Index n, const Ipopt::Number* x, bool new_x,
      Ipopt::Number& obj_value );

  //! @brief Method to return the objective function gradient
  virtual bool eval_grad_f
    ( Ipopt::Index n, const Ipopt::Number* x, bool new_x,
      Ipopt::Number* grad_f );

  //! @brief Method to return the constraint residuals
  virtual bool eval_g
    ( Ipopt::Index n, const Ipopt::Number* x, bool new_x,
      Ipopt::Index m, Ipopt::Number* g );

  //! @brief Method to return the structure of the jacobian (if "values" is NULL) and the values of the jacobian (otherwise)
  virtual bool eval_jac_g
    ( Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m,
      Ipopt::Index nele_jac, Ipopt::Index* iRow, Ipopt::Index *jCol,
      Ipopt::Number* values );

  //! @brief Method to return the structure of the hessian of the lagrangian (if "values" is NULL) and the values of the hessian of the lagrangian (otherwise)
  virtual bool eval_h
    ( Ipopt::Index n, const Ipopt::Number* x, bool new_x,
      Ipopt::Number obj_factor, Ipopt::Index m, const Ipopt::Number* lambda,
      bool new_lambda, Ipopt::Index nele_hess, Ipopt::Index* iRow,
      Ipopt::Index* jCol, Ipopt::Number* values );

  //! @brief Method called when the algorithm is complete
  virtual void finalize_solution
    ( Ipopt::SolverReturn status, Ipopt::Index n, const Ipopt::Number* x,
      const Ipopt::Number* z_L, const Ipopt::Number* z_U, Ipopt::Index m,
      const Ipopt::Number* g, const Ipopt::Number* lambda,
      Ipopt::Number obj_value, const Ipopt::IpoptData* ip_data,
      Ipopt::IpoptCalculatedQuantities* ip_cq );

  //! @brief Method called at the end of each iteration
  virtual bool intermediate_callback
    ( Ipopt::AlgorithmMode mode, Ipopt::Index iter, Ipopt::Number obj_value,
      Ipopt::Number inf_pr, Ipopt::Number inf_du, Ipopt::Number mu,
      Ipopt::Number d_norm, Ipopt::Number regularization_size,
      Ipopt::Number alpha_du, Ipopt::Number alpha_pr,
      Ipopt::Index ls_trials, const Ipopt::IpoptData* ip_data,
      Ipopt::IpoptCalculatedQuantities* ip_cq );

  //! @brief Function testing NLP solution feasibility
  bool feasible
    ( double const& CTRTOL, int const nP, int const nX, int const nF );

  //! @brief Function testing NLP solution stationarity
  bool stationary
    ( double const& GRADTOL, int const nP, int const nX, int const nF, int const nG );

  //! @brief Function computing NLP cost correction to compensate for infeasibility
  double correction
    ( int const nP, int const nX, int const nF );

  //! @brief Finite-difference derivatives (GRADMETH=FD) of the nF functions evaluated by F(x,Fx)
  //!        with respect to every variable i with active[i] (all when active is null): store(i,dF)
  //!        receives the nF derivatives.  Central differences with step eps^(1/3)(1+|x_i|), or
  //!        one-sided differences inwards with step eps^(1/2)(1+|x_i|) when a central step would
  //!        leave the bounds [xl,xu], so that the functions are only evaluated within the bounds.
  template <typename EVAL, typename STORE>
  static bool fd_derivatives
    ( EVAL const& F, int const nF, int const n, double const* x, double const* xl,
      double const* xu, char const* active, STORE const& store );

  //! @brief Finite-difference Lagrangian Hessian (GRADMETH=FD, HESSMETH=EXACT) at the
  //!        lower-triangular entries (iLvar,jLvar), from Lagrangian values: central second
  //!        differences with step eps^(1/4)(1+|x_i|), one-sided inwards next to a bound
  bool fd_hessian
    ( Ipopt::Index n, const Ipopt::Number* x, Ipopt::Number obj_factor, Ipopt::Index m,
      const Ipopt::Number* lambda, Ipopt::Index nele_hess, Ipopt::Number* d2L );

  //! @brief Constraint Jacobian by finite differences (GRADMETH=FD) at x, in the sparsity
  //!        pattern (iGfun,jGvar)
  bool fd_jacobian
    ( Ipopt::Index n, const Ipopt::Number* x, Ipopt::Index m, Ipopt::Index nele_jac,
      Ipopt::Number* dg );
};


//! @brief C++ class for NLP solution using IPOPT and MC++
////////////////////////////////////////////////////////////////////////
//! mc::PROBE_IPOPT is the problem min (x1-1)^2 + (x2-1)^2 for x in
//! [-10,10]^2, which mc::NLPSLV_IPOPT::linear_solver_available solves to
//! find out whether a linear solver of IPOPT can be used. Two variables:
//! HSL_MA77 rejects the 1x1 linear system of a one-variable problem (error
//! -32 of MA77_input_reals, Coin-HSL 2024.05.15), though it solves larger
//! ones
////////////////////////////////////////////////////////////////////////
struct PROBE_IPOPT:
  public Ipopt::TNLP
{
  //! @brief Solution point
  double x[2] = { 0., 0. };
  //! @brief Whether IPOPT returned a point
  bool solved = false;

  virtual bool get_nlp_info
    ( Ipopt::Index& n, Ipopt::Index& m, Ipopt::Index& nnz_jac_g, Ipopt::Index& nnz_h_lag,
      Ipopt::TNLP::IndexStyleEnum& index_style )
    { n = 2; m = 0; nnz_jac_g = 0; nnz_h_lag = 2; index_style = Ipopt::TNLP::C_STYLE; return true; }
  virtual bool get_bounds_info
    ( Ipopt::Index n, Ipopt::Number* x_l, Ipopt::Number* x_u, Ipopt::Index m, Ipopt::Number* g_l,
      Ipopt::Number* g_u )
    { x_l[0] = x_l[1] = -10.; x_u[0] = x_u[1] = 10.; return true; }
  virtual bool get_starting_point
    ( Ipopt::Index n, bool init_x, Ipopt::Number* x, bool init_z, Ipopt::Number* z_L,
      Ipopt::Number* z_U, Ipopt::Index m, bool init_lambda, Ipopt::Number* lambda )
    { if( init_x ) x[0] = x[1] = 0.; return !init_z && !init_lambda; }
  virtual bool eval_f
    ( Ipopt::Index n, Ipopt::Number const* x, bool new_x, Ipopt::Number& obj_value )
    { obj_value = (x[0]-1.)*(x[0]-1.) + (x[1]-1.)*(x[1]-1.); return true; }
  virtual bool eval_grad_f
    ( Ipopt::Index n, Ipopt::Number const* x, bool new_x, Ipopt::Number* grad_f )
    { grad_f[0] = 2.*(x[0]-1.); grad_f[1] = 2.*(x[1]-1.); return true; }
  virtual bool eval_g
    ( Ipopt::Index n, Ipopt::Number const* x, bool new_x, Ipopt::Index m, Ipopt::Number* g )
    { return true; }
  virtual bool eval_jac_g
    ( Ipopt::Index n, Ipopt::Number const* x, bool new_x, Ipopt::Index m, Ipopt::Index nele_jac,
      Ipopt::Index* iRow, Ipopt::Index* jCol, Ipopt::Number* values )
    { return true; }
  virtual bool eval_h
    ( Ipopt::Index n, Ipopt::Number const* x, bool new_x, Ipopt::Number obj_factor, Ipopt::Index m,
      Ipopt::Number const* lambda, bool new_lambda, Ipopt::Index nele_hess, Ipopt::Index* iRow,
      Ipopt::Index* jCol, Ipopt::Number* values )
    { if( !values ){ iRow[0] = jCol[0] = 0; iRow[1] = jCol[1] = 1; } else values[0] = values[1] = 2.*obj_factor;
      return true; }
  virtual void finalize_solution
    ( Ipopt::SolverReturn status, Ipopt::Index n, Ipopt::Number const* x, Ipopt::Number const* z_L,
      Ipopt::Number const* z_U, Ipopt::Index m, Ipopt::Number const* g, Ipopt::Number const* lambda,
      Ipopt::Number obj_value, Ipopt::IpoptData const* ip_data,
      Ipopt::IpoptCalculatedQuantities* ip_cq )
    { this->x[0] = x[0]; this->x[1] = x[1]; solved = true; }
};

////////////////////////////////////////////////////////////////////////
//! mc::NLPSLV_IPOPT is a C++ class for solving NLP problems
//! using IPOPT and MC++
////////////////////////////////////////////////////////////////////////
class NLPSLV_IPOPT
: protected virtual ModelReader,
  public virtual BASE_NLP
{
public:

  using BASE_NLP::dag;
  using BASE_NLP::set_dag;

  using BASE_NLP::par;
  using BASE_NLP::set_par;
  using BASE_NLP::add_par;
  using BASE_NLP::reset_par;

  using BASE_NLP::var;
  using BASE_NLP::set_var;
  using BASE_NLP::add_var;
  using BASE_NLP::reset_var;
  using BASE_NLP::update_vartyp;

  using BASE_NLP::set;
  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;

  using ModelReader::read;

protected:

  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varlm;
  using BASE_NLP::_varub;
  using BASE_NLP::_varum;
  using BASE_NLP::_par;
  using BASE_NLP::_obj;
  using BASE_NLP::_ctr;

public:

  //! @brief NLP solution status
  enum STATUS{
     SUCCESSFUL=0,      //!< Optimal solution found (possibly not within required accuracy)
     INFEASIBLE,        //!< The problem appears to be infeasible
     UNBOUNDED,	        //!< The problem appears to be unbounded
     INTERRUPTED,       //!< Resource limit reached
     FAILURE,           //!< Terminated after numerical difficulties
     ABORTED            //!< Critical error encountered
  };

private:

  //! @brief vector of IPOPT workers
  std::vector<Ipopt::SmartPtr<WORKER_IPOPT>> _worker;

  //! @brief current DAG (overides BASE_NLP::_dag)
  FFGraph*            _dag;

  //! @brief number of parameters in problem
  int                 _nP;
  //! @brief vector of parameters in DAG
  std::vector<FFVar>  _Pvar;
  //! @brief vector of parameter dependencies
  std::vector<FFDep>  _Pdep;

  //! @brief number of decision variables (independent and dependent) in problem
  int                 _nX;
  //! @brief vector of decision variables in DAG
  std::vector<FFVar>  _Xvar;
  //! @brief vector of decision variable dependencies
  std::vector<FFDep>  _Xdep;
  //! @brief vector of decision variable lower bounds
  std::vector<double> _Xlow;
  //! @brief vector of decision variable upper bounds
  std::vector<double> _Xupp;
  //! @brief vector of decision variable levels
  std::vector<double> _Xini;

  //! @brief number of functions (objective and constraints) in problem
  int                 _nF;
  //! @brief vector of functions in DAG
  std::vector<FFVar>  _Fvar;
  //! @brief vector of functions dependencies
  std::vector<FFDep>  _Fdep;
  //! @brief Whether each function (objective first) is linear in the decision variables, the
  //! parameters taken as constants
  std::vector<char>   _Flin;
  //! @brief vector of function lower bounds
  std::vector<double> _Flow;
  //! @brief vector of function upper bounds
  std::vector<double> _Fupp;
  //! @brief vector of function multipliers in DAG
  std::vector<FFVar>  _Fmul;
  //! @brief vector of multiplier dependencies
  std::vector<FFDep>  _Mdep;

  //! @brief vector of cost gradient
  std::vector<FFVar>  _Cvar;

  //!@brief number of nonzero elements in constraint gradients
  int                 _nG;
  //!@brief row coordinates of nonzero elements in constraint gradients
  std::vector<int>    _iGfun;
  //!@brief column coordinates of nonzero elements in constraint gradients
  std::vector<int>    _jGvar;
  //! @brief vector of constraint gradients
  std::vector<FFVar>  _Gvar;

  //!@brief number of nonzero elements in Lagrangian Hessian
  int                 _nL;
  //!@brief row coordinates of nonzero elements in Lagrangian Hessian
  std::vector<int>    _iLvar;
  //!@brief column coordinates of nonzero elements in Lagrangian Hessian
  std::vector<int>    _jLvar;
  //! @brief vector of Lagrangian Hessian
  std::vector<FFVar>  _Lvar;
  //! @brief Lagrangian dependencies
  FFDep               _Ldep;

  //! @brief Lagrangian functions
  FFVar               _lagr;
  //! @brief constraint gradient (sparse format)
  std::tuple< unsigned, const unsigned*, const unsigned*, const FFVar* > _ctr_grad;
  //! @brief Lagrangian Hessian (sparse format)
  std::tuple< unsigned, const unsigned*, const unsigned*, const FFVar* > _lagr_hess;

  //! @brief direction of objective function (-1:minmize; 0:feasibility; 1:maximize)
  int                 _obj_dir;

  //! @brief whether a record of the original model is available
  bool                _rec_model;
  //! @brief direction of objective function (-1:minmize; 0:feasibility; 1:maximize)
  int                 _rec_obj_dir;

  //! @brief number of functions (objective and constraints) in problem
  int                 _rec_nF;
  //! @brief vector of functions in DAG
  std::vector<FFVar>  _rec_Fvar;
  //! @brief vector of function lower bounds
  std::vector<double> _rec_Flow;
  //! @brief vector of function upper bounds
  std::vector<double> _rec_Fupp;
  //! @brief vector of function multipliers in DAG
  std::vector<FFVar>  _rec_Fmul;
  
  //! @brief vector of cost gradient in DAG
  std::vector<FFVar>  _rec_Cvar;
  
  //!@brief number of nonzero elements in constraint gradients
  int                 _rec_nG;
  //!@brief row coordinates of nonzero elements in constraint gradients
  std::vector<int>    _rec_iGfun;
  //!@brief column coordinates of nonzero elements in constraint gradients
  std::vector<int>    _rec_jGvar;
  //! @brief vector of constraint gradients
  std::vector<FFVar>  _rec_Gvar;

  //!@brief number of nonzero elements in Lagrangian Hessian
  int                 _rec_nL;
  //!@brief row coordinates of nonzero elements in Lagrangian Hessian
  std::vector<int>    _rec_iLvar;
  //!@brief column coordinates of nonzero elements in Lagrangian Hessian
  std::vector<int>    _rec_jLvar;
  //! @brief vector of Lagrangian Hessian
  std::vector<FFVar>  _rec_Lvar;

  //! @brief Structure holding solution information
  SOLUTION_OPT        _solution;

  //! @brief Flag for setup function
  bool                _issetup;

public:
  /** @defgroup NLPSLV_IPOPT Local (Continuous) Optimization using IPOPT and MC++
   *  @{
   */
  //! @brief Constructor
  NLPSLV_IPOPT()
    : _dag( nullptr ),
      _nP( 0 ),
      _nX( 0 ),
      _nF( 0 ),
      _nG( 0 ),
      _nL( 0 ),
      _ctr_grad( 0, nullptr, nullptr, nullptr ),
      _lagr_hess( 0, nullptr, nullptr, nullptr ),
      _obj_dir( 0 ),
      _rec_model( false ),
      _solution( FAILURE ),
      _issetup( false )
    {}

  //! @brief Destructor
  virtual ~NLPSLV_IPOPT()
    {
      _cleanup_grad();
      _worker.clear();
    }

  //! @brief NLP solver options
  struct Options
  {
    //! @brief Constructor
    Options
      ()
      {
        reset();
      }
    //! @brief Reset to default options
    void reset
      ()
      {
        FEASTOL     = 1e-7;
        OPTIMTOL    = 1e-5;
        MAXITER     = 200;
        GRADMETH    = FSYM;
        GRADBATCH   = true;
        HESSMETH    = LBFGS;
        LINMETH     = AUTO;
        HSLLIB      = "";
        GRADCHECK   = false;
        DISPLEVEL   = 1;
        TIMELIMIT   = 72e2;
        MAXTHREAD   = 1;
      }
    //! @brief Assignment operator
    Options& operator= ( Options const& options ){
        FEASTOL     = options.FEASTOL;
        OPTIMTOL    = options.OPTIMTOL;
        MAXITER     = options.MAXITER;
        GRADMETH    = options.GRADMETH;
        GRADBATCH   = options.GRADBATCH;
        HESSMETH    = options.HESSMETH;
        LINMETH     = options.LINMETH;
        HSLLIB      = options.HSLLIB;
        GRADCHECK   = options.GRADCHECK;
        DISPLEVEL   = options.DISPLEVEL;
        TIMELIMIT   = options.TIMELIMIT;
        MAXTHREAD   = options.MAXTHREAD;
        return *this;
      }
    //! @brief Enumeration type for Hessian strategy
    enum HESSIAN_STRATEGY{
      EXACT=0, 	//!< Exact second derivatives from AD
      LBFGS,	//!< Limited-memory quasi-Newton approximation
    };
    //! @brief Enumeration type for gradient strategy
    enum GRADIENT_STRATEGY{
      FSYM=0,	//!< Forward symbolic AD
      BSYM,	//!< Backward symbolic AD
      FAD,	//!< Forward numeric AD
      BAD,	//!< Backward numeric AD
      FD        //!< Finite differences
    };
    //! @brief Enumeration type for the linear solver
    enum LINEAR_SOLVER{
      MA27=0,       //!< Harwell routine MA27
      MA57,         //!< Harwell routine MA57
      MA77,         //!< Harwell routine HSL_MA77
      MA86,         //!< Harwell routine HSL_MA86
      MA97,         //!< Harwell routine HSL_MA97
      PARDISO,      //!< Pardiso package from pardiso-project.org (Ipopt "pardiso")
      WSMP,         //!< WSMP package
      MUMPS,        //!< MUMPS package
      PARDISOMKL,   //!< Pardiso package from Intel MKL (Ipopt "pardisomkl", Ipopt 3.14 or later)
      SPRAL,        //!< SPRAL SSIDS package (Ipopt "spral", Ipopt 3.14 or later)
      AUTO          //!< First solver that can be used among MA57, MA27 and MUMPS (mc::NLPSLV_IPOPT::default_linear_solver)
    };
    //! @brief Corresponds to "constr_viol_tol" in Ipopt, which specifies the final accuracy on the constraints
    double FEASTOL;
    //! @brief Corresponds to "tol", "dual_inf_tol" and "compl_inf_tol" in Ipopt, which specific the final accuracy on the dual and complementarity slackness conditions
    double OPTIMTOL;
   //! @brief Corresponds to "max_iter" in Ipopt, which is the maximum number of iterations.
    int MAXITER;
    //! @brief Specifies the method for computing derivatives, either analytically (FSYM, BSYM), computed using automatic differentiation (FAD, BAD), or estimated using finite differences (FD). With FD, the functions are only evaluated within the variable bounds (one-sided differences next to a bound), and the exact Hessian (HESSMETH=EXACT) is estimated by second differences of the Lagrangian.
    GRADIENT_STRATEGY GRADMETH;
    //! @brief Whether to setup constraint gradients row-by-row (false) or batch-wise (true, default).
    bool GRADBATCH;
    //! @brief Corresponds to "hessian_approximation" in  Ipopt, which specifies the method for computing the Hessian, either exactly via symbolic or automatic differentiation (EXACT) or using a limited-memory BFGS update (LBFGS).
    HESSIAN_STRATEGY HESSMETH;
    //! @brief Corresponds to "linear_solver" in Ipopt, which specifies the linear solver. AUTO (default) takes the first solver that can be used among MA57, MA27 and MUMPS. A solver named explicitly that is not available in the Ipopt build, or cannot be loaded, makes solve return Ipopt::Invalid_Option (-12) with an empty solution.
    LINEAR_SOLVER LINMETH;
    //! @brief Corresponds to "hsllib" in Ipopt 3.14 or later: the shared library from which an Ipopt built without the HSL routines loads MA27, MA57, HSL_MA77, HSL_MA86 and HSL_MA97 at run time, with or without a path. Empty (default): the library named by the environment variable CANON_HSLLIB if set, otherwise the default of Ipopt (libhsl.so, libhsl.dylib or libhsl.dll on the library search path). Ignored by an Ipopt that holds the HSL routines, and by one older than 3.14.
    std::string HSLLIB;
    //! @brief Corresponds to "derivative_test" in Ipopt, which enables finite-difference checks on the derivatives computed by the user-provided routines: first-order derivatives, and second-order derivatives with HESSMETH=EXACT. Ipopt's check uses forward differences (perturbation "derivative_test_perturbation", 1e-8 by default), which can flag small entries of badly scaled functions wrongly.
    bool GRADCHECK;
    //! @brief Corresponds to  "print_level" in Ipopt, which specifies the verbosity level of the solver between 0 (no output) and 12 (maximum verbosity)
    int DISPLEVEL;
    //! @brief Maximum run-time (in seconds) - this is checked both internally (option "max_cpu_time" in Ipopt) and externally based on the wall clock.
    double TIMELIMIT;
    //! @brief Maximum number of threads for multistart solve (0: hardware concurrency). With MUMPS as linear solver (LINMETH=MUMPS, or AUTO without the HSL routines) and Ipopt older than 3.14, multistart runs on a single thread, since concurrent MUMPS solves are not thread-safe in those versions.
    unsigned MAXTHREAD;

    //! @brief Whether all the options are the same
    bool operator==
      ( Options const& ) const = default;
  } options;

  //! @brief NLPSLV exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for NLPSLV exception handling
    enum TYPE{
      SETUP,		//!< Incomplete setup before a solve
      PARAM,	        //!< Undefined parameter values
      INTERN=-33	//!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>
    Exceptions( TYPE ierr ) : _ierr( ierr ){}
    //! @brief Inline function returning the error flag
    int ierr(){ return _ierr; }
    //! @brief Inline function returning the error description
    std::string what(){
      switch( _ierr ){
        case SETUP:
          return "NLPSLV_IPOPT::Exceptions  Incomplete setup before a solve";
        case PARAM:
          return "NLPSLV_IPOPT::Exceptions  Undefined parameter values";
        case INTERN:
        default:
          return "NLPSLV_IPOPT::Exceptions  Internal error";
      }
    }
  private:
    TYPE _ierr;
  };

  //! @brief Setup NLP model before solution
  bool setup
    ( FFGraph* dag=nullptr );

  //! @brief Deep-copy prepared NLP local state from a setup source
  bool deep_copy_from
    ( NLPSLV_IPOPT const& src, FFGraph& dag );

  //! @brief Change objective function of NLP model
  bool set_obj_lazy
    ( BASE_OPT::t_OBJ const& type, FFVar const& obj );

  //! @brief Append general constraint to NLP model
  bool add_ctr_lazy
    ( BASE_OPT::t_CTR const type, FFVar const& ctr );

  //! @brief Restore original NLP model
  bool restore_model
    ();

  //! @brief Solve NLP model -- return value is IPOPT status
  template <typename T>
  int solve
    ( double const* Xini, T const* Xbnd, double const* Pval=nullptr );

  //! @brief Solve NLP model -- return value is IPOPT status
  int solve
    ( double const* Xini=nullptr, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr );

#ifdef CANON__USE_SOBOL
  //! @brief Solve NLP model using multistart search -- return value is IPOPT status
  template <typename T>
  int solve
    ( unsigned const NSAM, T const* Xbnd, double const* Pval=nullptr,
      bool const* logscal=nullptr, bool const disp=false );

  //! @brief Solve NLP model using multistart search -- return value is IPOPT status
  int solve
    ( unsigned const NSAM, double const* Xlow=nullptr, double const* Xupp=nullptr,
      double const* Pval=nullptr, bool const* logscal=nullptr, bool const disp=false );
#endif

  //! @brief Test primal feasibility
  bool is_feasible
    ( double const& CTRTOL, double const* x, double const* p=nullptr  );

  //! @brief Test primal feasibility of current solution point
  bool is_feasible
    ( const double& CTRTOL );

  //! @brief Test dual feasibility
  bool is_stationary
    ( double const& GRADTOL, double const* x, double const* ux, double const* uf, double const* p=nullptr );

  //! @brief Test dual feasibility of current solution point
  bool is_stationary
    ( double const& GRADTOL );//, const double NUMTOL=1e-8 );

  //! @brief Compute cost value
  double cost_value
    ( double const* x, double const* p=nullptr );

  //! @brief Compute cost correction to compensate for infeasibility of current solution
  double cost_correction
    ();

  //! @brief Compute cost correction to compensate for infeasibility
  double cost_correction
    ( double const* x, double const* ux, double const* uf, double const* p=nullptr );

  //! @brief Evaluations of the model that threw in the callbacks of the last solve, over its workers: their number
  //!        and the message of the first one (see mc::NLPEVALERR)
  NLPEVALERR evaluation_errors() const
    {
      NLPEVALERR err;
      for( auto const& th : _worker ) err.merge( th->evalerr );
      return err;
    }

  //! @brief Get solution info
  SOLUTION_OPT const& solution() const
    {
      return _solution;
    }

  //! @brief Status after last NLP call
  STATUS get_status
    ()
    const
    {
      return get_status( _solution.stat );
    }

  //! @brief Status
  static STATUS get_status
    ( int const stat )
    {
      if( stat == Ipopt::Solve_Succeeded
       || stat == Ipopt::Solved_To_Acceptable_Level
       || stat == Ipopt::Feasible_Point_Found )
        return SUCCESSFUL;
      if( stat == Ipopt::Infeasible_Problem_Detected )
        return INFEASIBLE;
      if( stat == Ipopt::Diverging_Iterates )
        return UNBOUNDED;
      if( stat == Ipopt::Search_Direction_Becomes_Too_Small
       || stat == Ipopt::Restoration_Failed
       || stat == Ipopt::Error_In_Step_Computation )
        return FAILURE;
      if( stat == Ipopt::User_Requested_Stop
       || stat == Ipopt::Maximum_Iterations_Exceeded
       || stat == Ipopt::Maximum_CpuTime_Exceeded )
        return INTERRUPTED;
      if( stat == Ipopt::Invalid_Option
       || stat == Ipopt::Not_Enough_Degrees_Of_Freedom
       || stat == Ipopt::Invalid_Problem_Definition
       || stat == Ipopt::Unrecoverable_Exception
       || stat == Ipopt::NonIpopt_Exception_Thrown
       || stat == Ipopt::Insufficient_Memory
       || stat == Ipopt::Internal_Error )
        return ABORTED;
      return ABORTED;
    }

  //! @brief Name of a linear solver in Ipopt (option "linear_solver"); empty for AUTO
  static char const* linear_solver_name
    ( Options::LINEAR_SOLVER const solver )
    {
      switch( solver ){
       case Options::MA27:       return "ma27";
       case Options::MA57:       return "ma57";
       case Options::MA77:       return "ma77";
       case Options::MA86:       return "ma86";
       case Options::MA97:       return "ma97";
       case Options::PARDISO:    return "pardiso";
       case Options::WSMP:       return "wsmp";
       case Options::MUMPS:      return "mumps";
       case Options::PARDISOMKL: return "pardisomkl";
       case Options::SPRAL:      return "spral";
       case Options::AUTO:       break;
      }
      return "";
    }

  //! @brief Library that the HSL routines are loaded from at run time: <a>HSLLIB</a> (the option of that name) if not empty, otherwise the environment variable CANON_HSLLIB, otherwise empty -- the default of Ipopt
  static std::string hsl_library
    ( std::string const& HSLLIB="" )
    {
      if( !HSLLIB.empty() ) return HSLLIB;
      if( char const* env = std::getenv( "CANON_HSLLIB" ); env && *env ) return env;
      return "";
    }

  //! @brief Whether Ipopt can use the linear solver <a>solver</a> -- compiled in, or loaded from the library of HSL routines (see hsl_library). Tested by solving a two-variable problem with it, once per process for each solver and library; AUTO is always available. HSL_MA97 is first looked up in the library, as Ipopt crashes on it when it cannot load it (Ipopt 3.14 or later). With Ipopt 3.11, testing MA97 without the HSL routines aborts the program
  static bool linear_solver_available
    ( Options::LINEAR_SOLVER const solver, std::string const& HSLLIB="" );

  //! @brief Linear solver that AUTO stands for: the first that can be used among MA57, MA27 and MUMPS (MUMPS if none can)
  static Options::LINEAR_SOLVER default_linear_solver
    ( std::string const& HSLLIB="" )
    {
      for( auto solver : { Options::MA57, Options::MA27, Options::MUMPS } )
        if( linear_solver_available( solver, HSLLIB ) ) return solver;
      return Options::MUMPS;
    }

  //! @brief Linear solver used with the options <a>opt</a>: LINMETH, or the solver that AUTO stands for
  static Options::LINEAR_SOLVER linear_solver
    ( Options const& opt )
    {
      return opt.LINMETH == Options::AUTO? default_linear_solver( opt.HSLLIB ): opt.LINMETH;
    }

  //! @brief Linear solver used with the current options
  Options::LINEAR_SOLVER linear_solver
    ()
    const
    {
      return linear_solver( options );
    }
  /** @} */

protected:

  //! @brief Cleanup gradient/hessian storage
  void _cleanup_grad
    ()
    {
      delete[] std::get<1>(_ctr_grad);  std::get<1>(_ctr_grad) = nullptr;
      delete[] std::get<2>(_ctr_grad);  std::get<2>(_ctr_grad) = nullptr;
      delete[] std::get<3>(_ctr_grad);  std::get<3>(_ctr_grad) = nullptr;
      std::get<0>(_ctr_grad) = 0;

      delete[] std::get<1>(_lagr_hess); std::get<1>(_lagr_hess) = nullptr;
      delete[] std::get<2>(_lagr_hess); std::get<2>(_lagr_hess) = nullptr;
      delete[] std::get<3>(_lagr_hess); std::get<3>(_lagr_hess) = nullptr;
      std::get<0>(_lagr_hess) = 0;
    }

  //! @brief Make a local copy of the original NLP model
  bool _record_model
    ();

  //! @brief Set function gradient storage
  bool _set_gradient
    ();

  //! @brief Set function gradient storage row-by-row
  bool _set_gradient_rowwise
    ();

  //! @brief Set function gradient storage batch-wise
  bool _set_gradient_batchwise
    ();

  //! @brief Set Lagrangian Hessian storage
  void _set_hessian
    ();

  //! @brief Add function gradient to storage
  bool _add_gradient
    ( unsigned const ndx );

  //! @brief Whether nothing keeps Ipopt from loading the routines of the linear solver <a>solver</a> from the library <a>lib</a> (empty: the default of Ipopt): false only for HSL_MA97, when Ipopt 3.14 or later would load it at run time and the library cannot be opened or lacks one of its routines -- looked up by Ipopt's own loader, under the names Ipopt uses. Ipopt (to 3.14.20 at least) calls ma97_finalise in the destructor of its interface to HSL_MA97 whether it could load it or not, and the program crashes when it could not; the other HSL solvers fail cleanly
  static bool _hsl_loadable
    ( Options::LINEAR_SOLVER const solver, std::string const& lib );

  //! @brief Set IPOPT options -- returns false if Ipopt rejects one (e.g. a linear solver missing from the build)
  bool _set_options
    ( Ipopt::SmartPtr<Ipopt::IpoptApplication> & IpoptApp );

  //! @brief set the worker internal variables
  void _set_worker
    ( Ipopt::SmartPtr<WORKER_IPOPT> & th );

  //! @brief resize the number of workers
  void _resize_workers
    ( int const noth );

  //! @brief Flag in the worker <a>th</a>, whose bounds are set, the linear equality constraints to
  //!        give to IPOPT as ranges: where the equality constraints outnumber the free variables
  void _dependent_equalities
    ( Ipopt::SmartPtr<WORKER_IPOPT> & th );
    
#ifdef CANON__USE_SOBOL
  //! @brief call multistart NLP solver on worker th
  void _mssolve
    ( int const th, unsigned const NOTHREADS, unsigned const NSAM,
      bool const* logscal, bool const DISP, int& feasible, SOLUTION_OPT& stat );
#endif

private:

  //! @brief Private methods to block default compiler methods
  NLPSLV_IPOPT(const NLPSLV_IPOPT&) = delete;
  NLPSLV_IPOPT& operator=(const NLPSLV_IPOPT&) = delete;
};

inline
void
WORKER_IPOPT::update
( int const nX, double const* Xl, double const* Xu, int const nP, double const* P0 )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::update  " << warm << std::endl;
#endif

  // variable bounds
  if( Xl ) Xlow.assign( Xl, Xl+nX );
  if( Xu ) Xupp.assign( Xu, Xu+nX );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
  for( int i=0; i<nX; i++ )
    std::cout << "  Xlow[" << i << "] = " << Xlow[i]
              << "  Xupp[" << i << "] = " << Xupp[i] << std::endl;
#endif

  // parameter values
  this->nP = nP;
  if( !Pvar.empty() && !P0 ) throw NLPSLV_IPOPT::Exceptions( NLPSLV_IPOPT::Exceptions::PARAM );
  if( P0 ) Pval.assign( P0, P0+nP );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
  for( int i=0; !Pvar.empty() && P0 && i<nP; i++ )
    std::cout << "  Pval[" << i << "] = " << Pval[i] << std::endl;
#endif
}

inline
void
WORKER_IPOPT::initialize
( int const nX, double const* Xini )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::initialize  " << std::endl;
#endif

  // initial starting point
  if( Xini ) Xval.assign( Xini, Xini+nX );
  else       Xval.assign( nX, 0. );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
  for( int i=0; i<nX; i++ )
    std::cout << "  Xval[" << i << "] = " << Xval[i] << std::endl;
#endif
}

inline
bool
WORKER_IPOPT::get_nlp_info
( Ipopt::Index& n, Ipopt::Index& m, Ipopt::Index& nnz_jac_g,
  Ipopt::Index& nnz_h_lag, IndexStyleEnum& index_style )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::get_nlp_info\n";
#endif

  // set size
  n = Xvar.size();
  m = Fvar.size()-1;
  nnz_jac_g = iGfun.size(); //Gvar.size();
  nnz_h_lag = iLvar.size(); //Lvar.size();

  // use the C style indexing (0-based)
  index_style = Ipopt::TNLP::C_STYLE;

#ifdef CANON__NLPSLV_IPOPT_DEBUG
  std::cout << "n:" << n << std::endl;
  std::cout << "m:" << m << std::endl;
  std::cout << "nnz_jac_g:" << nnz_jac_g << std::endl;
  std::cout << "nnz_h_lag:" << nnz_h_lag << std::endl;
#endif

  return true;
}

inline
bool
WORKER_IPOPT::get_bounds_info
( Ipopt::Index n, Ipopt::Number* x_l, Ipopt::Number* x_u,
  Ipopt::Index m, Ipopt::Number* g_l, Ipopt::Number* g_u )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::get_bounds_info\n";
#endif

  // set variable bounds
  for( Ipopt::Index i=0; i<n; i++ ){   
    x_l[i] = Xlow[i];
    x_u[i] = Xupp[i];
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "  x_l[" << i << "] = " << x_l[i]
              << "  x_u[" << i << "] = " << x_u[i] << std::endl;
#endif
  }

  // set constraint bounds; the linear equality constraints that depend on the others are given as
  // ranges (see NLPSLV_IPOPT::_dependent_equalities)
  for( Ipopt::Index j=0; j<m; j++ ){   
    g_l[j] = Flow[1+j]; // index 0 is objective
    g_u[j] = Fupp[1+j];
    if( j < (Ipopt::Index)EQRANGE.size() && EQRANGE[j] ){
      g_l[j] -= EQRELAX;
      g_u[j] += EQRELAX;
    }
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "  g_l[" << j << "] = " << g_l[j]
              << "  g_u[" << j << "] = " << g_u[j] << std::endl;
#endif
  }
  return true;
}

inline
bool
WORKER_IPOPT::get_starting_point
( Ipopt::Index n, bool init_x, Ipopt::Number* x, bool init_z,
  Ipopt::Number* z_L, Ipopt::Number* z_U, Ipopt::Index m,
  bool init_lambda, Ipopt::Number* lambda )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::get_starting_point  "
              << init_x << init_z << init_lambda << std::endl;
#endif

  // Here, we assume we only have starting values for x, if you code
  // your own NLP, you can provide starting values for the dual variables
  // if you wish
  if( !init_x || init_z || init_lambda ) return false;

  // initialize to the given starting point
  for( Ipopt::Index i=0; i<n; i++ ){   
    x[i] = Xval[i];
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "  x_0[" << i << "] = " << x[i] << std::endl;
#endif
  }
  return true;
}

inline
bool
WORKER_IPOPT::eval_f
( Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Number& f )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "  WORKER_IPOPT::eval_f  " << new_x << std::endl;
  for( Ipopt::Index i=0; i<n; i++ )
    std::cout << "  x[" << i << "] = " << x[i] << std::endl;
#endif

  // evaluate objective
  try{
    if( nP ) dag.eval( op_f, dwk, 1, Fvar.data(), &f, n, Xvar.data(), x, nP, Pvar.data(), Pval.data() );
    else     dag.eval( op_f, dwk, 1, Fvar.data(), &f, n, Xvar.data(), x );
  }
  catch(...){
    evalerr.record();
    return false;
  }
#ifdef CANON__NLPSLV_IPOPT_DEBUG
  std::cout << "  f = " << f << std::endl;
#endif

  return true;
}

inline
bool
WORKER_IPOPT::eval_grad_f
( Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Number* df )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "  WORKER_IPOPT::eval_grad_f  " << new_x << std::endl;
  for( Ipopt::Index i=0; i<n; i++ )
    std::cout << "  x[" << i << "] = " << x[i] << std::endl;
#endif

  // evaluate objective gradient
  try{
    switch( Gmeth ){
      // Compute symbolic derivative
      case NLPSLV_IPOPT::Options::FSYM:
      case NLPSLV_IPOPT::Options::BSYM:
        if( nP ) dag.eval( op_df, dwk, n, Cvar.data(), df, n, Xvar.data(), x, nP, Pvar.data(), Pval.data() );
        else     dag.eval( op_df, dwk, n, Cvar.data(), df, n, Xvar.data(), x );
        break;

      // Compute forward numeric derivative
      case NLPSLV_IPOPT::Options::FAD:
        FXval.resize( n );
        // Initialize participating variables in FADType<double>
        for( Ipopt::Index i=0; i<n; i++ ){
          FXval[i] = x[i];
          FXval[i].diff( i, n );
        }
        if( nP ){
          FPval.resize( nP );
          // Initialize parameters in FADType<double>
          for( size_t iP=0; iP<nP; ++iP ) FPval[iP] = Pval[iP];
          dag.eval( op_f, Fwk, 1, Fvar.data(), &FCval, n, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
        }
        else{
          dag.eval( op_f, Fwk, 1, Fvar.data(), &FCval, n, Xvar.data(), FXval.data() );
        }
        // Gather derivatives
        for( Ipopt::Index i=0; i<n; i++ )
          df[i] = FCval.d(i);
        break;

      // Compute backward numeric derivative
      case NLPSLV_IPOPT::Options::BAD:
        BXval.resize( n );
        // Initialize participating variables in BADType<double>
        for( Ipopt::Index i=0; i<n; i++ )
          BXval[i] = x[i];
        if( nP ){
          BPval.resize( nP );
          // Initialize parameters in BADType<double>
          for( size_t iP=0; iP<nP; ++iP ) BPval[iP] = Pval[iP];
          dag.eval( op_f, Bwk, 1, Fvar.data(), &BCval, n, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
        }
        else{
          dag.eval( op_f, Bwk, 1, Fvar.data(), &BCval, n, Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        BCval.diff( 0, 1 );
        // Gather derivatives
        for( Ipopt::Index i=0; i<n; i++ )
          df[i] = BXval[i].d(0);
        break;

      // Compute finite-difference derivative
      case NLPSLV_IPOPT::Options::FD:
        if( !fd_derivatives( [&]( double const* xp, double* fx ){ return eval_f( n, xp, true, *fx ); },
                             1, n, x, Xlow.data(), Xupp.data(), nullptr,
                             [&]( int i, std::vector<double> const& d ){ df[i] = d[0]; } ) )
          return false;
        break;

      // Other derivative method - error
      default:
        throw typename NLPSLV_IPOPT::Exceptions( NLPSLV_IPOPT::Exceptions::INTERN );
    }

#ifdef CANON__NLPSLV_IPOPT_DEBUG
    for( Ipopt::Index i=0; i<n; i++ )
      std::cout << "  df[" << i << "] = " << df[i] << std::endl;
    { int dum; std::cout << "Press 1"; std::cin >> dum; }
#endif
  }

  catch(...){
    evalerr.record();
    return false;
  }
  return true;
}

inline
bool
WORKER_IPOPT::eval_g
( Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m,
  Ipopt::Number* g )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "  WORKER_IPOPT::eval_g  " << new_x << std::endl;
  for( Ipopt::Index i=0; i<n; i++ )
    std::cout << "  x[" << i << "] = " << x[i] << std::endl;
#endif

  // evaluate constraints
  try{
    if( nP ) dag.eval( op_g, dwk, m, Fvar.data()+1, g, n, Xvar.data(), x, nP, Pvar.data(), Pval.data() );
    else     dag.eval( op_g, dwk, m, Fvar.data()+1, g, n, Xvar.data(), x );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    for( Ipopt::Index j=0; j<m; j++ )
      std::cout << "  g[" << j << "] = " << g[j] << std::endl;
#endif
  }
  catch(...){
    evalerr.record();
    return false;
  }
  return true;
}

inline
bool
WORKER_IPOPT::eval_jac_g
( Ipopt::Index n, const Ipopt::Number* x, bool new_x, Ipopt::Index m,
  Ipopt::Index nele_jac, Ipopt::Index* iRow, Ipopt::Index *jCol,
  Ipopt::Number* dg )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "  WORKER_IPOPT::eval_jac_g  " << new_x << std::endl;
#endif
 
  // return the constraint Jacobian structure
  if( !dg ){
    for( Ipopt::Index ie=0; ie<nele_jac; ++ie ){
      iRow[ie] = iGfun[ie];
      jCol[ie] = jGvar[ie];
#ifdef CANON__NLPSLV_IPOPT_DEBUG
      std::cout << "  dg[" << iRow[ie] << ", " << jCol[ie] << "]" << std::endl;
#endif
    }
    return true;
  }

  // evaluate constraint gradient
  try{
    switch( Gmeth ){
      // Compute symbolic derivative
      case NLPSLV_IPOPT::Options::FSYM:
      case NLPSLV_IPOPT::Options::BSYM:
        if( nP ) dag.eval( op_dg, dwk, nele_jac, Gvar.data(), dg, n, Xvar.data(), x, nP, Pvar.data(), Pval.data() );
        else     dag.eval( op_dg, dwk, nele_jac, Gvar.data(), dg, n, Xvar.data(), x );
        break;

      // Compute forward numeric derivative
      case NLPSLV_IPOPT::Options::FAD:
        FXval.resize( n );
        // Initialize participating variables in FADType<double>
        for( Ipopt::Index i=0; i<n; i++ ){
          FXval[i] = x[i];
          FXval[i].diff( i, n );
        }
        FFval.resize( m );
        if( nP ){
          FPval.resize( nP );
          // Initialize parameters in FADType<double>
          for( size_t iP=0; iP<nP; ++iP ) FPval[iP] = Pval[iP];
          dag.eval( op_g, Fwk, m, Fvar.data()+1, FFval.data(), n, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
        }
        else{
          dag.eval( op_g, Fwk, m, Fvar.data()+1, FFval.data(), n, Xvar.data(), FXval.data() );
        }

        // Gather derivatives
        for( Ipopt::Index ie=0; ie<nele_jac; ++ie )
          dg[ie] = FFval[ iGfun[ie] ].d( jGvar[ie] );
        break;

      // Compute backward numeric derivative
      case NLPSLV_IPOPT::Options::BAD:
        BXval.resize( n );
        // Initialize participating variables in BADType<double>
        for( Ipopt::Index i=0; i<n; i++ )
          BXval[i] = x[i];
        BFval.resize( m );
        if( nP ){
          BPval.resize( nP );
          // Initialize parameters in BADType<double>
          for( size_t iP=0; iP<nP; ++iP ) BPval[iP] = Pval[iP];
          dag.eval( op_g, Bwk, m, Fvar.data()+1, BFval.data(), n, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
        }
        else{
          dag.eval( op_g, Bwk, m, Fvar.data()+1, BFval.data(), n, Xvar.data(), BXval.data() );
        }

        Bwk.clear();
        for( Ipopt::Index j=0; j<m; j++ )
          BFval[j].diff( j, m );
        // Gather derivatives
        for( Ipopt::Index ie=0; ie<nele_jac; ++ie )
          dg[ie] = BXval[ jGvar[ie] ].d( iGfun[ie] );
        break;

      // Compute finite-difference derivative
      case NLPSLV_IPOPT::Options::FD:
        if( !fd_jacobian( n, x, m, nele_jac, dg ) ) return false;
        break;

      // Other derivative method - error
      default:
        throw typename NLPSLV_IPOPT::Exceptions( NLPSLV_IPOPT::Exceptions::INTERN );
    }

#ifdef CANON__NLPSLV_IPOPT_DEBUG
    for( Ipopt::Index ie=0; ie<nele_jac; ++ie )
       std::cout << "  dg[" << iGfun[ie] << ", " << jGvar[ie] << "] = " << dg[ie] << std::endl;
#endif
  }
  
  catch(...){
    evalerr.record();
    return false;
  }
  return true;
}

inline
bool
WORKER_IPOPT::eval_h
( Ipopt::Index n, const Ipopt::Number* x, bool new_x,
  Ipopt::Number obj_factor, Ipopt::Index m, const Ipopt::Number* lambda,
  bool new_lambda, Ipopt::Index nele_hess, Ipopt::Index* iRow,
  Ipopt::Index* jCol, Ipopt::Number* d2L )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "  WORKER_IPOPT::eval_h  " << new_x  << new_lambda << std::endl;
#endif

  // return the Lagrangian Hessian structure
  if( !d2L ){
    for( Ipopt::Index ie=0; ie<nele_hess; ++ie ){
      iRow[ie] = iLvar[ie];
      jCol[ie] = jLvar[ie];
#ifdef CANON__NLPSLV_IPOPT_DEBUG
      std::cout << "  d2L[" << iRow[ie] << ", " << jCol[ie] << "]" << std::endl;
#endif
    }
    return true;
  }

  // evaluate Lagrangian Hessian
  try{
    switch( Gmeth ){
      // Compute symbolic derivative
      case NLPSLV_IPOPT::Options::FSYM:
      case NLPSLV_IPOPT::Options::BSYM:
        if( nP ) dag.eval( op_L, dwk, nele_hess, Lvar.data(), d2L, n, Xvar.data(), x, 1, Fmul.data(), &obj_factor, m, Fmul.data()+1, lambda, nP, Pvar.data(), Pval.data() );
        else     dag.eval( op_L, dwk, nele_hess, Lvar.data(), d2L, n, Xvar.data(), x, 1, Fmul.data(), &obj_factor, m, Fmul.data()+1, lambda );
        break;

      // Compute backward/forward numeric derivative
      case NLPSLV_IPOPT::Options::FAD:
      case NLPSLV_IPOPT::Options::BAD:
        if( Lvar.empty() ) break;
        // Initialize participating variables in FADType<double>
        FXval.resize( n );
        FFmul.resize( m );
        for( Ipopt::Index i=0; i<n; i++ ){
          FXval[i] = x[i];
          FXval[i].diff( i, n );
        }
        FCmul = obj_factor;
        for( Ipopt::Index j=0; j<m; j++ )
          FFmul[j] = lambda[j];
        // Initialize participating variables in BADType<FADType<double>>
        BFXval.resize( n );
        BFFmul.resize( m );
        for( Ipopt::Index i=0; i<n; i++ )
          BFXval[i] = FXval[i];
        BFCmul = FCmul;
        for( Ipopt::Index j=0; j<m; j++ )
          BFFmul[j] = FFmul[j];
        if( nP ){
          FPval.resize( nP );
          BFPval.resize( nP );
          // Initialize parameters in BADType<double>
          for( size_t iP=0; iP<nP; ++iP ){
            FPval[iP]  = Pval[iP];
            BFPval[iP] = FPval[iP];
          }
          dag.eval( op_L, BFwk, 1, Lvar.data(), &BFLval, n, Xvar.data(), BFXval.data(), 1, Fmul.data(), &BFCmul, m, Fmul.data()+1, BFFmul.data(), nP, Pvar.data(), BFPval.data() );
        }
        else{
          dag.eval( op_L, BFwk, 1, Lvar.data(), &BFLval, n, Xvar.data(), BFXval.data(), 1, Fmul.data(), &BFCmul, m, Fmul.data()+1, BFFmul.data() );
        }
        BFwk.clear();
        BFLval.diff( 0, 1 );
        // Gather derivatives
        for( Ipopt::Index ie=0; ie<nele_hess; ++ie )
          d2L[ie] = BFXval[ jLvar[ie] ].d( 0 ).d( iLvar[ie] );
        break;

      // Compute finite-difference derivative
      case NLPSLV_IPOPT::Options::FD:
        if( !fd_hessian( n, x, obj_factor, m, lambda, nele_hess, d2L ) ) return false;
        break;

      // Other derivative method - error
      default:
        throw typename NLPSLV_IPOPT::Exceptions( NLPSLV_IPOPT::Exceptions::INTERN );
    }

#ifdef CANON__NLPSLV_IPOPT_DEBUG
    for( Ipopt::Index ie=0; ie<nele_hess; ++ie )
       std::cout << "  d2L[" << iLvar[ie] << ", " << jLvar[ie] << "] = " << d2L[ie] << std::endl;
#endif
  }

  catch(...){
    evalerr.record();
    return false;
  }
  return true;
}

template <typename EVAL, typename STORE>
inline
bool
WORKER_IPOPT::fd_derivatives
( EVAL const& F, int const nF, int const n, double const* x, double const* xl,
  double const* xu, char const* active, STORE const& store )
{
  double const eps = std::numeric_limits<double>::epsilon();
  std::vector<double> xp( x, x+n ), Fa( nF ), Fb( nF ), F0, dF( nF );
  // Function values at x_i = xi, the other variables at x (values at x itself computed once)
  auto eval = [&]( int const i, double const xi, std::vector<double>& Fx ){
    if( xi == x[i] ){
      if( F0.empty() ){ F0.resize( nF ); if( !F( x, F0.data() ) ) return false; }
      Fx = F0;
      return true;
    }
    xp[i] = xi;
    bool const ok = F( xp.data(), Fx.data() );
    xp[i] = x[i];
    return ok;
  };
  for( int i=0; i<n; ++i ){
    if( active && !active[i] ) continue;
    double const hc = std::cbrt( eps ) * ( 1. + std::fabs( x[i] ) );
    double const hs = std::sqrt( eps ) * ( 1. + std::fabs( x[i] ) );
    double xa = x[i] + hc, xb = x[i] - hc;                         // central
    if( ( xu && xa > xu[i] ) || ( xl && xb < xl[i] ) ){
      if     ( !xu || x[i] + hs <= xu[i] ){ xa = x[i] + hs; xb = x[i]; }      // forward
      else if( !xl || x[i] - hs >= xl[i] ){ xa = x[i];      xb = x[i] - hs; } // backward
    }
    if( !eval( i, xa, Fa ) || !eval( i, xb, Fb ) ) return false;
    double const h = xa - xb; // step actually taken
    for( int k=0; k<nF; ++k ) dF[k] = ( Fa[k] - Fb[k] ) / h;
    store( i, dF );
  }
  return true;
}

inline
bool
WORKER_IPOPT::fd_jacobian
( Ipopt::Index n, const Ipopt::Number* x, Ipopt::Index m, Ipopt::Index nele_jac,
  Ipopt::Number* dg )
{
  if( !m || !nele_jac ) return true;
  // Jacobian entries of each variable (column)
  std::vector<std::vector<Ipopt::Index>> col( n );
  std::vector<char> active( n, 0 );
  for( Ipopt::Index ie=0; ie<nele_jac; ++ie ){
    col[ jGvar[ie] ].push_back( ie );
    active[ jGvar[ie] ] = 1;
  }
  return fd_derivatives( [&]( double const* xp, double* gx ){ return eval_g( n, xp, true, m, gx ); },
                         m, n, x, Xlow.data(), Xupp.data(), active.data(),
                         [&]( int i, std::vector<double> const& d ){ for( auto ie : col[i] ) dg[ie] = d[ iGfun[ie] ]; } );
}

inline
bool
WORKER_IPOPT::fd_hessian
( Ipopt::Index n, const Ipopt::Number* x, Ipopt::Number obj_factor, Ipopt::Index m,
  const Ipopt::Number* lambda, Ipopt::Index nele_hess, Ipopt::Number* d2L )
{
  if( !nele_hess ) return true;
  double const eps = std::numeric_limits<double>::epsilon();
  std::vector<double> xp( x, x+n ), gx( m );

  // Lagrangian value at xp
  auto lagr = [&]( double& L ){
    double f = 0.;
    if( obj_factor != 0. && !eval_f( n, xp.data(), true, f ) ) return false;
    L = obj_factor * f;
    if( m && !eval_g( n, xp.data(), true, m, gx.data() ) ) return false;
    for( Ipopt::Index j=0; j<m; ++j ) L += lambda[j] * gx[j];
    return true;
  };
  double L0 = 0.;
  if( !lagr( L0 ) ) return false;

  // Three equally spaced abscissae for each variable: x-h, x, x+h (central), or
  // x, x+h, x+2h (forward) / x, x-h, x-2h (backward) next to a bound
  std::vector<std::array<double,3>> pts( n );
  for( Ipopt::Index i=0; i<n; ++i ){
    double const h = std::pow( eps, 0.25 ) * ( 1. + std::fabs( x[i] ) );
    if( x[i] - h >= Xlow[i] && x[i] + h <= Xupp[i] ) pts[i] = { x[i] - h, x[i], x[i] + h };
    else if( x[i] + 2.*h <= Xupp[i] )               pts[i] = { x[i], x[i] + h, x[i] + 2.*h };
    else if( x[i] - 2.*h >= Xlow[i] )               pts[i] = { x[i], x[i] - h, x[i] - 2.*h };
    else                                            pts[i] = { x[i] - h, x[i], x[i] + h };
  }

  for( Ipopt::Index ie=0; ie<nele_hess; ++ie ){
    int const i = iLvar[ie], j = jLvar[ie];
    auto const& pi = pts[i];
    double const hi = ( pi[2] - pi[0] ) / 2.;
    double val = 0.;
    if( i == j ){
      // second difference (p0 - 2 p1 + p2) / h^2
      double const w[3] = { 1., -2., 1. };
      for( int a=0; a<3; ++a ){
        double La = L0;
        if( pi[a] != x[i] ){ xp[i] = pi[a]; if( !lagr( La ) ) return false; xp[i] = x[i]; }
        val += w[a] * La;
      }
      d2L[ie] = val / ( hi * hi );
      continue;
    }
    // mixed difference: first differences (p2 - p0) / (2h) in both variables
    auto const& pj = pts[j];
    double const hj = ( pj[2] - pj[0] ) / 2.;
    double const w[2] = { -1., 1. };
    for( int a=0; a<2; ++a ){
      for( int b=0; b<2; ++b ){
        xp[i] = pi[2*a]; xp[j] = pj[2*b];
        double Lab = 0.;
        bool const ok = lagr( Lab );
        xp[i] = x[i]; xp[j] = x[j];
        if( !ok ) return false;
        val += w[a] * w[b] * Lab;
      }
    }
    d2L[ie] = val / ( 4. * hi * hj );
  }
  return true;
}

inline
void
WORKER_IPOPT::finalize_solution
( Ipopt::SolverReturn status, Ipopt::Index n, const Ipopt::Number* p,
  const Ipopt::Number* upL, const Ipopt::Number* upU, Ipopt::Index m,
  const Ipopt::Number* g, const Ipopt::Number* ug, Ipopt::Number f,
  const Ipopt::IpoptData* ip_data, Ipopt::IpoptCalculatedQuantities* ip_cq )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::finalize_solution\n";
#endif
  solution.stat    = status;
  solution.p       = Pval;
  solution.x.assign( p, p+n );
  solution.ux.resize( n );
  for( int i=0; i<n; i++ ) solution.ux[i] = upL[i] - upU[i];  
  solution.f.assign( 1, f );
  solution.f.insert( solution.f.end(), g, g+m );
  solution.uf.assign( 1, -1. );
  solution.uf.resize( m+1 );
  for( int j=0; j<m; j++ ) solution.uf[1+j] = - ug[j];

  // A run that is stopped before Ipopt has evaluated the model -- a time limit reached at the
  // starting point -- passes zero for the objective and the constraints: unless the run ended
  // at a solution, they are evaluated at the point returned, and no solution is left where
  // they cannot be
  if( status != Ipopt::SUCCESS && status != Ipopt::STOP_AT_ACCEPTABLE_POINT
   && status != Ipopt::FEASIBLE_POINT_FOUND
   && ( !eval_f( n, p, true, solution.f[0] )
     || ( m && !eval_g( n, p, true, m, solution.f.data()+1 ) ) ) )
    solution.reset();
}

inline
bool
WORKER_IPOPT::intermediate_callback
( Ipopt::AlgorithmMode mode, Ipopt::Index iter, Ipopt::Number obj_value,
  Ipopt::Number inf_pr, Ipopt::Number inf_du, Ipopt::Number mu,
  Ipopt::Number d_norm, Ipopt::Number regularization_size,
  Ipopt::Number alpha_du, Ipopt::Number alpha_pr, Ipopt::Index ls_trials,
  const Ipopt::IpoptData* ip_data, Ipopt::IpoptCalculatedQuantities* ip_cq )
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
    std::cout << "  WORKER_IPOPT::intermediate_callback\n";
#endif
  return true;
}

inline
bool
WORKER_IPOPT::feasible
( double const& CTRTOL, int const nP, int const nX, int const nF )
{
  // No point: Ipopt stopped before finalize_solution
  if( solution.x.size() < (size_t)nX || ( nP && solution.p.size() < (size_t)nP ) ) return false;
  double maxinfeas = 0.;
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "X[" << i << "]: " << Xlow[i] << " <= " << solution.x[i] << " <= " << Xupp[i] << std::endl;
#endif
    maxinfeas = Xlow[i] - solution.x[i];
    if( maxinfeas > CTRTOL ) return false;
    maxinfeas = solution.x[i] - Xupp[i];
    if( maxinfeas > CTRTOL ) return false;
  }

  try{
    solution.f.assign( nF, 0. );
    if( nP ){
      dag.eval( op_f, dwk, 1, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(), nP, Pvar.data(), solution.p.data() );
      dag.eval( op_g, dwk, nF-1, Fvar.data()+1, solution.f.data()+1, nX, Xvar.data(), solution.x.data(), nP, Pvar.data(), solution.p.data() );
    }
    else{
      dag.eval( op_f, dwk, 1, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );
      dag.eval( op_g, dwk, nF-1, Fvar.data()+1, solution.f.data()+1, nX, Xvar.data(), solution.x.data() );
    }
  }
  catch(...){
    return false;
  }
  for( int i=1; i<nF; i++ ){
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "F[" << i << "]: " << Flow[i] << " <= " << solution.f[i] << " <= " << Fupp[i] << std::endl;
#endif
    maxinfeas = Flow[i] - solution.f[i];
    if( maxinfeas > CTRTOL ) return false;
    maxinfeas = solution.f[i] - Fupp[i];
    if( maxinfeas > CTRTOL ) return false;
  }
  return true;
}

inline
bool
WORKER_IPOPT::stationary
( double const& GRADTOL, int const nP, int const nX, int const nF, int const nG )
{
  // No point or multipliers: Ipopt stopped before finalize_solution
  if( solution.x.size() < (size_t)nX || solution.ux.size() < (size_t)nX || solution.uf.size() < (size_t)nF
   || ( nP && solution.p.size() < (size_t)nP ) ) return false;
  Cval.resize( nX );
  Gval.resize( nG );
  try{
    switch( Gmeth ){
      // Compute symbolic derivative
      case NLPSLV_IPOPT::Options::FSYM:
      case NLPSLV_IPOPT::Options::BSYM:
        if( nP ){
          dag.eval( op_df, dwk, nX, Cvar.data(), Cval.data(), nX, Xvar.data(), solution.x.data(), nP, Pvar.data(), solution.p.data() );
          dag.eval( op_dg, dwk, nG, Gvar.data(), Gval.data(), nX, Xvar.data(), solution.x.data(), nP, Pvar.data(), solution.p.data() );
        }
        else{
          dag.eval( op_df, dwk, nX, Cvar.data(), Cval.data(), nX, Xvar.data(), solution.x.data() );
          dag.eval( op_dg, dwk, nG, Gvar.data(), Gval.data(), nX, Xvar.data(), solution.x.data() );
        }
        break;

      // Compute forward numeric derivative
      case NLPSLV_IPOPT::Options::FAD:
        FXval.resize( nX );
        // Initialize participating variables in FADType<double>
        for( int i=0; i<nX; i++ ){
          FXval[i] = solution.x.data()[i];
          FXval[i].diff( i, nX );
        }

        if( nP ){
          FPval.resize( nP );
          // Initialize parameters in FADType<double>
          for( int iP=0; iP<nP; ++iP ) FPval[iP] = solution.p[iP];
          dag.eval( op_f, Fwk, 1, Fvar.data(), &FCval, nX, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
        }
        else{
          dag.eval( op_f, Fwk, 1, Fvar.data(), &FCval, nX, Xvar.data(), FXval.data() );
        }
        // Gather derivatives
        for( int i=0; i<nX; i++ ) Cval[i] = FCval.d(i);

        FFval.resize( nF-1 );
        if( nP ){
          dag.eval( op_g, Fwk, nF-1, Fvar.data()+1, FFval.data(), nX, Xvar.data(), FXval.data(), nP, Pvar.data(), FPval.data() );
        }
        else{
          dag.eval( op_g, Fwk, nF-1, Fvar.data()+1, FFval.data(), nX, Xvar.data(), FXval.data() );
        }
        // Gather derivatives
        for( int i=0; i<nG; ++i )
          Gval[i] = FFval[ iGfun[i] ].d( jGvar[i] );
        break;

      // Compute backward numeric derivative
      case NLPSLV_IPOPT::Options::BAD:
        BXval.resize( nX );
        // Initialize participating variables in BADType<double>
        for( int i=0; i<nX; i++ ) BXval[i] = solution.x.data()[i];
        if( nP ){
          BPval.resize( nP );
          // Initialize parameters in BADType<double>
          for( int iP=0; iP<nP; ++iP ) BPval[iP] = solution.p[iP];
          dag.eval( op_f, Bwk, 1, Fvar.data(), &BCval, nX, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
        }
        else{
          dag.eval( op_f, Bwk, 1, Fvar.data(), &BCval, nX, Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        BCval.diff( 0, 1 );
        // Gather derivatives
        for( int i=0; i<nX; i++ ) Cval[i] = BXval[i].d(0);

        for( int i=0; i<nX; i++ ) BXval[i] = solution.x.data()[i];
        BFval.resize( nF-1 );
        if( nP ){
          BPval.resize( nP );
          // Initialize parameters in BADType<double>
          for( int iP=0; iP<nP; ++iP ) BPval[iP] = solution.p[iP];
          dag.eval( op_g, Bwk, nF-1, Fvar.data()+1, BFval.data(), nX, Xvar.data(), BXval.data(), nP, Pvar.data(), BPval.data() );
        }
        else{
          dag.eval( op_g, Bwk, nF-1, Fvar.data()+1, BFval.data(), nX, Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        for( int j=0; j<nF-1; j++ )
          BFval[j].diff( j, nF-1 );
        // Gather derivatives
        for( int i=0; i<nG; ++i )
          Gval[i] = BXval[ jGvar[i] ].d( iGfun[i] );
        break;

      // Compute finite-difference derivative
      case NLPSLV_IPOPT::Options::FD:
        if( !fd_derivatives( [&]( double const* xp, double* fx ){ return eval_f( nX, xp, true, *fx ); },
                             1, nX, solution.x.data(), Xlow.data(), Xupp.data(), nullptr,
                             [&]( int i, std::vector<double> const& d ){ Cval[i] = d[0]; } )
         || !fd_jacobian( nX, solution.x.data(), nF-1, nG, Gval.data() ) )
          return false;
        break;

      // Other derivative method - error
      default:
        throw typename NLPSLV_IPOPT::Exceptions( NLPSLV_IPOPT::Exceptions::INTERN );
    }
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    for( int i=0; i<nX; ++i )
      std::cout << "  Cval[" << i << "] = " << Cval[i] << std::endl;
    for( int ie=0; ie<nG; ++ie )
      std::cout << "  Gval[" << iGfun[ie] << ", " << jGvar[ie] << "] = " << Gval[ie] << std::endl;
#endif
  }
  catch(...){
    return false;
  }

  std::vector<double> gradL = solution.ux;
  for( int i=0; i<nX; i++ )
    gradL[i] += Cval[i] * solution.uf[0];
  for( int ie=0; ie<nG; ie++ )
    gradL[jGvar[ie]] += Gval[ie] * solution.uf[1+iGfun[ie]];
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "  gradL[" << i << "] : " << gradL[i] << " = 0" << std::endl;
#endif
    if( std::fabs( gradL[i] ) > GRADTOL ) return false;
  }
  return true;
}

inline
double
WORKER_IPOPT::correction
( int const nP, int const nX, int const nF )
{
  double costcorr = 0.;
  for( int i=0; i<nX; i++ ){
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "X[" << i << "]: " << Xlow[i] << " <= " << solution.x[i] << " <= " << Xupp[i] << std::endl;
#endif
    costcorr += std::max( Xlow[i] - solution.x[i], 0. ) * solution.ux[i];
    costcorr -= std::max( solution.x[i] - Xupp[i], 0. ) * solution.ux[i];
  }

  try{
    solution.f.assign( nF, 0. );
    if( nP ){
      dag.eval( op_f, dwk, 1, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data(), nP, Pvar.data(), solution.p.data() );
      dag.eval( op_g, dwk, nF-1, Fvar.data()+1, solution.f.data()+1, nX, Xvar.data(), solution.x.data(), nP, Pvar.data(), solution.p.data() );
    }
    else{
      dag.eval( op_f, dwk, 1, Fvar.data(), solution.f.data(), nX, Xvar.data(), solution.x.data() );
      dag.eval( op_g, dwk, nF-1, Fvar.data()+1, solution.f.data()+1, nX, Xvar.data(), solution.x.data() );
    }
  }
  catch(...){
    return costcorr;
  }
  for( int i=1; i<nF; i++ ){
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "F[" << i << "]: " << Flow[i] << " <= " << solution.f[i] << " <= " << Fupp[i] << std::endl;
#endif
    costcorr += std::max( Flow[i] - solution.f[i], 0. ) * solution.uf[i];
    costcorr -= std::max( solution.f[i] - Fupp[i], 0. ) * solution.uf[i];
  }

  return costcorr;
}

inline
bool
NLPSLV_IPOPT::linear_solver_available
( Options::LINEAR_SOLVER const solver, std::string const& HSLLIB )
{
  if( solver == Options::AUTO ) return true;

  // One test per process for each solver and library, under a mutex: the outcome cannot change
  // while the program runs, and the test itself is a solve by Ipopt
  static std::mutex mtx;
  static std::map<std::pair<int,std::string>,bool> known;
  std::string const lib = hsl_library( HSLLIB );
  std::lock_guard<std::mutex> lock( mtx );
  auto const key = std::make_pair( (int)solver, lib );
  if( auto it = known.find( key ); it != known.end() ) return it->second;

  // HSL_MA97 is not handed to Ipopt if its routines cannot be loaded: Ipopt would crash (see _hsl_loadable)
  if( !_hsl_loadable( solver, lib ) ) return known[key] = false;

  bool ok = false;
  try{
    // no console output; no option file (ipopt.opt could name another linear solver)
    Ipopt::SmartPtr<Ipopt::IpoptApplication> IpoptApp = new Ipopt::IpoptApplication( false );
    IpoptApp->RethrowNonIpoptException( false );
    ok = IpoptApp->Options()->SetStringValue( "linear_solver", linear_solver_name( solver ) );
    if( !lib.empty() ) IpoptApp->Options()->SetStringValue( "hsllib", lib );
    IpoptApp->Options()->SetStringValue( "sb", "yes" );
    IpoptApp->Options()->SetIntegerValue( "print_level", 0 );
    IpoptApp->Options()->SetIntegerValue( "max_iter", 50 );
    if( ok && IpoptApp->Initialize( "" ) == Ipopt::Solve_Succeeded ){
      Ipopt::SmartPtr<PROBE_IPOPT> probe = new PROBE_IPOPT;
      int const stat = IpoptApp->OptimizeTNLP( probe );
      ok = probe->solved && std::fabs( probe->x[0] - 1. ) < 1e-3 && std::fabs( probe->x[1] - 1. ) < 1e-3
        && ( stat == Ipopt::Solve_Succeeded || stat == Ipopt::Solved_To_Acceptable_Level );
    }
    else
      ok = false;
  }
  catch(...){
    ok = false;
  }
  known[key] = ok;
  return ok;
}

inline
bool
NLPSLV_IPOPT::_hsl_loadable
( Options::LINEAR_SOLVER const solver, std::string const& lib )
{
#if IPOPT_VERSION_MAJOR > 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR >= 14 )
  if( solver != Options::MA97 ) return true;
  // compiled in, or not loadable by this build at all (Ipopt then rejects the option value): nothing to look up
  if( IpoptGetAvailableLinearSolvers( 1 ) & IPOPTLINEARSOLVER_MA97 ) return true;
  if( !( IpoptGetAvailableLinearSolvers( 0 ) & IPOPTLINEARSOLVER_MA97 ) ) return true;
  try{
    // the routines that Ipopt's interface to HSL_MA97 loads (double precision), from the library it would open
    Ipopt::SmartPtr<Ipopt::LibraryLoader> loader
      = new Ipopt::LibraryLoader( !lib.empty()? lib: std::string( "libhsl." IPOPT_SHAREDLIBEXT ) );
    for( char const* routine : { "ma97_default_control_d", "ma97_analyse_d", "ma97_factor_d", "ma97_factor_solve_d",
                                 "ma97_solve_d", "ma97_finalise_d", "ma97_free_akeep_d" } )
      if( !loader->loadSymbol( routine ) ) return false;
    return true;
  }
  catch(...){
    return false;
  }
#else
  (void)solver; (void)lib;
  return true;
#endif
}

inline
bool
NLPSLV_IPOPT::_set_options
( Ipopt::SmartPtr<Ipopt::IpoptApplication> & IpoptApp )
{
  IpoptApp->Options()->SetNumericValue( "constr_viol_tol",      options.FEASTOL<0.?  0.: options.FEASTOL );
  IpoptApp->Options()->SetNumericValue( "tol",                  options.OPTIMTOL<0.? 0.: options.OPTIMTOL );
  IpoptApp->Options()->SetNumericValue( "dual_inf_tol",         options.OPTIMTOL<0.? 0.: options.OPTIMTOL );
  IpoptApp->Options()->SetNumericValue( "compl_inf_tol",        options.OPTIMTOL<0.? 0.: options.OPTIMTOL );
  IpoptApp->Options()->SetIntegerValue( "max_iter",             options.MAXITER );
  IpoptApp->Options()->SetNumericValue( "max_cpu_time",         options.TIMELIMIT );
  IpoptApp->Options()->SetNumericValue( "nlp_upper_bound_inf",  BASE_OPT::INF );
  IpoptApp->Options()->SetNumericValue( "obj_scaling_factor",   _obj_dir > 0? -1.: 1. );
  switch( options.HESSMETH ){
   case Options::EXACT:
    IpoptApp->Options()->SetStringValue( "hessian_approximation", "exact" );
    break;
   case Options::LBFGS:
    IpoptApp->Options()->SetStringValue( "hessian_approximation", "limited-memory" );
    break;
  }
  // The linear solver must be available in the Ipopt build: an unknown value is
  // rejected by Ipopt (which would otherwise keep its default linear solver). AUTO is replaced
  // by the first solver that can be used among MA57, MA27 and MUMPS. HSL_MA97 is refused here
  // when its routines cannot be loaded, as Ipopt would crash on it (see _hsl_loadable)
  Options::LINEAR_SOLVER const linmeth = linear_solver( options );
  std::string const lib = hsl_library( options.HSLLIB );
  bool const ok = _hsl_loadable( linmeth, lib )
    && IpoptApp->Options()->SetStringValue( "linear_solver", linear_solver_name( linmeth ) );
  // The library of HSL routines to load at run time, if one is named: the option "hsllib" exists
  // from Ipopt 3.14 only, and only in a build with the linear solver loader -- not an error
  // otherwise, where the HSL routines are compiled in or cannot be had
  if( !lib.empty() )
    IpoptApp->Options()->SetStringValue( "hsllib", lib );
  // No banner of Ipopt: its output is the iteration log alone, at the display level asked
  IpoptApp->Options()->SetStringValue( "sb", "yes" );
  // Second-order test only when the Hessian is provided (EXACT): with LBFGS, eval_h is not
  // implemented (empty structure) and every second derivative would be reported as wrong
  IpoptApp->Options()->SetStringValue( "derivative_test", !options.GRADCHECK? "none":
                                       options.HESSMETH == Options::EXACT? "second-order": "first-order" );
  IpoptApp->Options()->SetIntegerValue( "print_level",    options.DISPLEVEL<0? 0: (options.DISPLEVEL>12? 12: options.DISPLEVEL ) );
  return ok;
}


inline
bool
NLPSLV_IPOPT::deep_copy_from
( NLPSLV_IPOPT const& src, FFGraph& dag )
{
  if( this == &src || !src._issetup ) return false;

  _cleanup_grad();
  _worker.clear();

  BASE_NLP::set( src );
  //this->ModelReader::_varini = src.ModelReader::_varini;
  options    = src.options;

  _dag = &dag;

  _nP        = src._nP;
  _Pdep      = src._Pdep;
  _Pvar.resize( _nP );
  if( _nP ) _dag->insert( src._dag, _nP, src._Pvar.data(), _Pvar.data() );

  _nX        = src._nX;
  _Xdep      = src._Xdep;
  _Xlow      = src._Xlow;
  _Xupp      = src._Xupp;
  _Xini      = src._Xini;
  _Xvar.resize( _nX );
  if( _nX ) _dag->insert( src._dag, _nX, src._Xvar.data(), _Xvar.data() );

  _nF        = src._nF;
  _Fdep      = src._Fdep;
  _Flow      = src._Flow;
  _Fupp      = src._Fupp;
  _Mdep      = src._Mdep;
  _Fvar.resize( _nF );
  _Fmul.resize( _nF );
  if( _nF ){
    _dag->insert( src._dag, _nF, src._Fvar.data(), _Fvar.data() );
    _dag->insert( src._dag, _nF, src._Fmul.data(), _Fmul.data() );
  }
  
  _Cvar.resize( src._Cvar.size() );
   if( src._Cvar.size() ) _dag->insert( src._dag, src._Cvar.size(), src._Cvar.data(), _Cvar.data() );

  _Flin      = src._Flin;
  _nG        = src._nG;
  _iGfun     = src._iGfun;
  _jGvar     = src._jGvar;
  _Gvar.resize( src._Gvar.size() );
  if( src._Gvar.size() ) _dag->insert( src._dag, src._Gvar.size(), src._Gvar.data(), _Gvar.data() );

  _nL        = src._nL;
  _iLvar     = src._iLvar;
  _jLvar     = src._jLvar;
  _Ldep      = src._Ldep;
  _Lvar.resize( _nL );
  if( src._Lvar.size() ) _dag->insert( src._dag, _nL, src._Lvar.data(), _Lvar.data() );

  _obj_dir   = src._obj_dir;
  _ctr_grad  = {0, nullptr, nullptr, nullptr};
  _lagr_hess = {0, nullptr, nullptr, nullptr};

  _rec_model   = src._rec_model;
  if( _rec_model ){
    _rec_obj_dir = src._rec_obj_dir;
    _rec_Cvar.resize( src._rec_Cvar.size() );
    if( src._rec_Cvar.size() )
      _dag->insert( src._dag, src._rec_Cvar.size(), src._rec_Cvar.data(), _rec_Cvar.data() );

    _rec_nF      = src._rec_nF;
    _rec_Flow    = src._rec_Flow;
    _rec_Fupp    = src._rec_Fupp;
    _rec_Fvar.resize( _rec_nF );
    _rec_Fmul.resize( _rec_nF );
    if( _rec_nF ){
      _dag->insert( src._dag, _rec_nF, src._rec_Fvar.data(), _rec_Fvar.data() );
      _dag->insert( src._dag, _rec_nF, src._rec_Fmul.data(), _rec_Fmul.data() );
    }

    _rec_nG      = src._rec_nG;
    _rec_iGfun   = src._rec_iGfun;
    _rec_jGvar   = src._rec_jGvar;
    _rec_Gvar.resize( src._rec_Gvar.size() );
    if( src._rec_Gvar.size() )
      _dag->insert( src._dag, src._rec_Gvar.size(), src._rec_Gvar.data(), _rec_Gvar.data() );

    _rec_nL      = src._rec_nL;
    _rec_iLvar   = src._rec_iLvar;
    _rec_jLvar   = src._rec_jLvar;
    _rec_Lvar.resize( src._rec_Lvar.size() );
    if( src._rec_Lvar.size() )
      _dag->insert( src._dag, src._rec_Lvar.size(), src._rec_Lvar.data(), _rec_Lvar.data() );
  }
  
  _solution.reset();

  _issetup = true;

  //std::cout << "NLPSLV_IPOPT::deep_copy_from::_dag = " << _dag << std::endl;
  return true;
}

inline
bool
NLPSLV_IPOPT::setup
( FFGraph* dag )
{
  // parameters
  std::vector<FFVar> Pvar = _par;
  _nP = Pvar.size();

  // decision variables
  _Xlow = _varlb;
  _Xupp = _varub;
  _Xini = ModelReader::_varini;
  std::vector<FFVar> Xvar = _var;
  _nX = Xvar.size();

  // full set of nonlinear functions (cost, constraints & equations)
  std::vector<FFVar> Fvar; Fvar.reserve( std::get<0>(_ctr).size()+1 );
  std::vector<FFVar> Fmul; Fmul.reserve( std::get<0>(_ctr).size()+1 );
  _Flow.clear(); _Flow.reserve( std::get<0>(_ctr).size()+1 );
  _Fupp.clear(); _Fupp.reserve( std::get<0>(_ctr).size()+1 );

  // first, cost function
  if( std::get<0>(_obj).size() ){
    Fvar.push_back( std::get<1>(_obj)[0] );
    Fmul.push_back( std::get<2>(_obj)[0] );
    _obj_dir = (std::get<0>(_obj)[0]==BASE_OPT::MIN? -1: 1 );
  }
  else{
    Fvar.push_back( 0 );
    // A multiplier variable rather than the constant 0, so that an objective set later by
    // set_obj_lazy enters the Lagrangian Hessian (_set_hessian forms Fvar[0]*Fmul[0])
    Fmul.push_back( FFVar( BASE_NLP::_dag ) );
    _obj_dir = 0;
  }
  _Flow.push_back( -BASE_OPT::INF );
  _Fupp.push_back(  BASE_OPT::INF );

  // then, regular constraints
  for( unsigned i=0; i<std::get<0>(_ctr).size(); i++ ){
    if( std::get<3>(_ctr)[i] ) continue; // ignore if redundant
    Fvar.push_back( std::get<1>(_ctr)[i] );
    Fmul.push_back( std::get<2>(_ctr)[i] );
    switch( std::get<0>(_ctr)[i] ){
      case BASE_OPT::EQ: _Flow.push_back( 0. );             _Fupp.push_back( 0. );             break;
      case BASE_OPT::LE: _Flow.push_back( -BASE_OPT::INF ); _Fupp.push_back( 0. );             break;
      case BASE_OPT::GE: _Flow.push_back( 0. );             _Fupp.push_back(  BASE_OPT::INF ); break;
    }
  }
  _nF = Fvar.size();

  // set local DAG
  if( dag ){
    _dag = dag;
    _Pvar.resize( _nP );
    _dag->insert( BASE_NLP::_dag, _nP, Pvar.data(), _Pvar.data() );
    _Xvar.resize( _nX );
    _dag->insert( BASE_NLP::_dag, _nX, Xvar.data(), _Xvar.data() );
    _Fvar.resize( _nF );
    _dag->insert( BASE_NLP::_dag, _nF, Fvar.data(), _Fvar.data() );
    _Fmul.resize( _nF );
    _dag->insert( BASE_NLP::_dag, _nF, Fmul.data(), _Fmul.data() );
  }
  else{
    _dag = BASE_NLP::_dag;
    std::swap( Pvar, _Pvar );
    std::swap( Xvar, _Xvar );
    std::swap( Fvar, _Fvar );
    std::swap( Fmul, _Fmul );
  }

  // set dependencies
  _Pdep.assign( _nP, 0. );

  _Xdep.resize( _nX );
  for( int i=0; i<_nX; ++i )
    _Xdep[i].indep( _Xvar[i].id().second );

  // set derivatives
  if( !_set_gradient() ) return false;
  _set_hessian();

  // linear functions
  {
    std::vector<FFDep> Fdep( _nF );
    _dag->eval( _nF, _Fvar.data(), Fdep.data(), _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(),
                _Pdep.data() );
    _Flin.assign( _nF, 0 );
    for( int j=0; j<_nF; ++j ) _Flin[j] = ( Fdep[j].worst() == FFDep::TYPE::L );
  }
  
  _rec_model = false;
  _issetup = true;

  //std::cout << "NLPSLV_IPOPT::setup::_dag = " << _dag << std::endl;
  return true;
}

inline
bool
NLPSLV_IPOPT::_set_gradient
()
{
  return options.GRADBATCH? _set_gradient_batchwise(): _set_gradient_rowwise();
}

inline
bool
NLPSLV_IPOPT::_set_gradient_rowwise
()
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "entering: _set_gradient_rowwise" << std::endl;
#endif

  // Setup objective gradient evaluation.
  _cleanup_grad();
  try{
    switch( options.GRADMETH ){
      case Options::FSYM: // Forward symbolic
        _Cvar = _dag->FAD( { _Fvar[0] }, _Xvar );
        break;
      case Options::BSYM: // Backward symbolic
        _Cvar = _dag->BAD( { _Fvar[0] }, _Xvar );
        break;
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        _Cvar.clear();
        break;
      default:
        return false;
    }
  }
  catch(...){
    return false;
  }

  // Setup constraint Jacobian storage row by row.  IPOPT rows are numbered
  // after removing the objective, hence the stored row index is ndxF-1.
  _iGfun.clear(); _jGvar.clear(); _Gvar.clear();

  switch( options.GRADMETH ){
    case Options::FAD:
    case Options::BAD:
    case Options::FD:
      _Fdep.assign( _nF>0? _nF-1: 0, 0. );
      break;
    default:
      break;
  }

  for( int ndxF=1; ndxF<_nF; ++ndxF ){
    _cleanup_grad();
    try{
      switch( options.GRADMETH ){
        case Options::FSYM:
          _ctr_grad = _dag->SFAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() );
          break;
        case Options::BSYM:
          _ctr_grad = _dag->SBAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() );
          break;
        case Options::FAD:
        case Options::BAD:
        case Options::FD:
          _dag->eval( 1, &_Fvar[ndxF], &_Fdep[ndxF-1],
                      _nX, _Xvar.data(), _Xdep.data(),
                      _nP, _Pvar.data(), _Pdep.data() );
          break;
        default:
          return false;
      }
    }
    catch(...){
      return false;
    }

    switch( options.GRADMETH ){
      case Options::FSYM:
      case Options::BSYM:
        for( unsigned k=0; k<std::get<0>(_ctr_grad); ++k ){
          _iGfun.push_back( ndxF-1 );
          _jGvar.push_back( std::get<2>(_ctr_grad)[k] );
          _Gvar.push_back( std::get<3>(_ctr_grad)[k] );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
          std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "] = "
                    << _Gvar.back() << std::endl;
#endif
        }
        break;

      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        for( int iX=0; iX<_nX; ++iX ){
          if( !_Fdep[ndxF-1].dep( _Xvar[iX].id().second ).first ) continue;
          _iGfun.push_back( ndxF-1 );
          _jGvar.push_back( iX );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
          std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "]" << std::endl;
#endif
        }
        break;

      default:
        return false;
    }
  }

  _nG = _jGvar.size();
  _cleanup_grad();

#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "exiting: _set_gradient_rowwise" << std::endl;
#endif
  return true;
}

inline
bool
NLPSLV_IPOPT::_set_gradient_batchwise
()
{
#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "entering: _set_gradient_batchwise" << std::endl;
#endif

  // Setup objective gradient and constraint Jacobian evaluation.
  _cleanup_grad();
  try{
    switch( options.GRADMETH ){
      case Options::FSYM: // Forward symbolic
        _Cvar = _dag->FAD( { _Fvar[0] }, _Xvar );
        if( _nF > 1 )
          _ctr_grad = _dag->SFAD( _nF-1, _Fvar.data()+1, _nX, _Xvar.data() );
        break;
      case Options::BSYM: // Backward symbolic
        _Cvar = _dag->BAD( { _Fvar[0] }, _Xvar );
        if( _nF > 1 )
          _ctr_grad = _dag->SBAD( _nF-1, _Fvar.data()+1, _nX, _Xvar.data() );
        break;
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        _Cvar.clear();
        break;
      default:
        return false;
    }
  }
  catch(...){
    return false;
  }

  _iGfun.clear(); _jGvar.clear(); _Gvar.clear();

  // Gather symbolic derivative expressions.
  switch( options.GRADMETH ){
    case Options::FSYM:
    case Options::BSYM:
      for( unsigned k=0; k<std::get<0>(_ctr_grad); ++k ){
        _iGfun.push_back( std::get<1>(_ctr_grad)[k] );
        _jGvar.push_back( std::get<2>(_ctr_grad)[k] );
        _Gvar.push_back( std::get<3>(_ctr_grad)[k] );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
        std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "] = "
                  << _Gvar.back() << std::endl;
#endif
      }
      break;
    default:
      break;
  }

  // Gather sparsity entries for numerical-gradient modes.
  try{
    switch( options.GRADMETH ){
      case Options::FAD:
      case Options::BAD:
      case Options::FD:
        _Fdep.assign( _nF>0? _nF-1: 0, 0. );
        if( _nF > 1 )
          _dag->eval( _nF-1, _Fvar.data()+1, _Fdep.data(),
                      _nX, _Xvar.data(), _Xdep.data(),
                      _nP, _Pvar.data(), _Pdep.data() );
        for( int iF=0; iF<_nF-1; ++iF ){
          for( int iX=0; iX<_nX; ++iX ){
            if( !_Fdep[iF].dep( _Xvar[iX].id().second ).first ) continue;
            _iGfun.push_back( iF );
            _jGvar.push_back( iX );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
            std::cout << "  _Gvar[" << iF << "," << iX << "]" << std::endl;
#endif
          }
        }
        break;

      case Options::FSYM:
      case Options::BSYM:
        break;

      default:
        return false;
    }
  }
  catch(...){
    return false;
  }

  _nG = _jGvar.size();
  _cleanup_grad();

#ifdef CANON__NLPSLV_IPOPT_TRACE
  std::cout << "exiting: _set_gradient_batchwise" << std::endl;
#endif
  return true;
}

inline
void
NLPSLV_IPOPT::_set_hessian
()
{
  switch( options.HESSMETH ){
    // No beed to setup Lagrangian Hessian
    default:
    case Options::LBFGS:
      break;
    
    // setup Lagrangian Hessian evaluation
    case Options::EXACT:
      _cleanup_grad();
      for( int i=0; i<_nF; i++ ){
        if( !i ) _lagr  = _Fvar[0] * _Fmul[0];
        else     _lagr += _Fvar[i] * _Fmul[i];
      }
#ifdef CANON__NLPSLV_IPOPT_DEBUG
      _dag->output( _dag->subgraph( 1, &_lagr ) );
#endif

      switch( options.GRADMETH ){
        case Options::FSYM: // Forward symbolic
        case Options::BSYM: // Backward symbolic
          _ctr_grad  = _dag->SBAD( 1, &_lagr, _nX, _Xvar.data() ); 
          // All second derivatives: SFAD's lower-triangular option compares the column
          // with the index of the gradient entry, which is the variable index only when
          // every variable appears in the Lagrangian; the lower triangle is selected
          // below, in variable indices
          _lagr_hess = _dag->SFAD( std::get<0>(_ctr_grad), std::get<3>(_ctr_grad), _nX, _Xvar.data() );
          break;
        default:
          break;
      }
#ifdef CANON__NLPSLV_IPOPT_DEBUG
      for( unsigned ie=0; ie<std::get<0>(_ctr_grad); ++ie )
        std::cout << "  _ctr_grad[" << std::get<1>(_ctr_grad)[ie] << "," << std::get<2>(_ctr_grad)[ie] << "] = "
                  << std::get<3>(_ctr_grad)[ie] << std::endl;
      _dag->output( _dag->subgraph( std::get<0>(_ctr_grad), std::get<3>(_ctr_grad) ) );
#endif

      _iLvar.clear(); _jLvar.clear(); _Lvar.clear(); 
      for( unsigned k=0; k<std::get<0>(_lagr_hess); ++k ){
        unsigned const iX = std::get<2>(_ctr_grad)[std::get<1>(_lagr_hess)[k]];
        unsigned const jX = std::get<2>(_lagr_hess)[k];
        if( iX < jX ) continue; // keep lower-triangular elements only
        _iLvar.push_back( iX );
        _jLvar.push_back( jX );
        _Lvar.push_back( std::get<3>(_lagr_hess)[k] );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
         std::cout << "  _Lvar[" << _iLvar.back() << "," << _jLvar.back() << "] =\n";
         _dag->output( _dag->subgraph( 1, &_Lvar.back() ) );
#endif
      }

      // Gather derivative entries
      switch( options.GRADMETH ){
        case Options::FAD:
        case Options::BAD:
        case Options::FD:
          _Lvar.push_back( _lagr );
          _Mdep.assign( _nF, 0 );
          _dag->eval( 1, _Lvar.data(), &_Ldep, _nX, _Xvar.data(), _Xdep.data(), _nF, _Fmul.data(), _Mdep.data(), _nP, _Pvar.data(), _Pdep.data() ); 
          for( int iX=0; iX<_nX; ++iX ){
            if( _Ldep.dep( _Xvar[iX].id().second ).second == FFDep::TYPE::L ) continue;
            for( int jX=0; jX<=iX; ++jX ){ // gather lower-triangular elements
              if( _Ldep.dep( _Xvar[jX].id().second ).second == FFDep::TYPE::L ) continue;
              _iLvar.push_back( iX );
              _jLvar.push_back( jX );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
              std::cout << "  _Lvar[" << iX << "," << jX << "]" << std::endl;
#endif
            }
          }
          break;
        default:
          break;
      }
      _nL = _Lvar.size();
  }  
}

inline
bool
NLPSLV_IPOPT::_add_gradient
( unsigned const ndxF )
{
  // setup objective and constraint gradient evaluation
  _cleanup_grad();
  switch( options.GRADMETH ){
    case Options::FSYM: // Forward symbolic
      _ctr_grad = _dag->SFAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() ); 
      break;
    case Options::BSYM: // Backward symbolic
      _ctr_grad = _dag->SBAD( 1, &_Fvar[ndxF], _nX, _Xvar.data() ); 
      break;
    default:
      break;
  }

  // Do *not* reinitialize _iGfun / _jGvar / _Gvar 
  for( unsigned k=0; k<std::get<0>(_ctr_grad); ++k ){
    _iGfun.push_back( ndxF-1 ); // subtracting cost function
    _jGvar.push_back( std::get<2>(_ctr_grad)[k] );
    _Gvar.push_back( std::get<3>(_ctr_grad)[k] );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
     std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "] = "
               << std::get<3>(_ctr_grad)[k] << std::endl;
#endif
  }

  // Gather derivative entries
  switch( options.GRADMETH ){
    case Options::FAD:
    case Options::BAD:
    case Options::FD:
      if( _Fdep.empty() ) _Fdep.resize( 1 );
      _dag->eval( 1, &_Fvar[ndxF], _Fdep.data(), _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(), _Pdep.data() ); 
      for( int iX=0; iX<_nX; ++iX ){
        if( !_Fdep[0].dep( _Xvar[iX].id().second ).first ) continue;
        _iGfun.push_back( ndxF-1 ); // subtracting cost function
        _jGvar.push_back( iX );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
        std::cout << "  _Gvar[" << _iGfun.back() << "," << _jGvar.back() << "]" << std::endl;
#endif
      }
      break;
    default:
      break;
  }
  _nG = _jGvar.size();
  _cleanup_grad();
  
  return true;
}

inline
bool
NLPSLV_IPOPT::_record_model
()
{
  if( _rec_model ) return false;

  _rec_obj_dir = _obj_dir;
  _rec_Fvar    = _Fvar;
  _rec_Fmul    = _Fmul;
  _rec_Flow    = _Flow;
  _rec_Fupp    = _Fupp;
  _rec_nF      = _nF;
  _rec_Cvar    = _Cvar;
  _rec_iGfun   = _iGfun;
  _rec_jGvar   = _jGvar;
  _rec_Gvar    = _Gvar;
  _rec_nG      = _nG;
  _rec_iLvar   = _iLvar;
  _rec_jLvar   = _jLvar;
  _rec_Lvar    = _Lvar; 
  _rec_nL      = _nL;

  _rec_model   = true;
  return true;
}

inline
bool
NLPSLV_IPOPT::restore_model
()
{
  if( !_rec_model ) return false;

  _obj_dir = _rec_obj_dir;
  _Fvar.swap( _rec_Fvar );
  _Fmul.swap( _rec_Fmul );
  _Flow.swap( _rec_Flow );
  _Fupp.swap( _rec_Fupp );
  _nF = _rec_nF;
  _Cvar.swap( _rec_Cvar );
  _iGfun.swap( _rec_iGfun );
  _jGvar.swap( _rec_jGvar );
  _Gvar.swap( _rec_Gvar );
  _nG = _rec_nG;
  _iLvar.swap( _rec_iLvar );
  _jLvar.swap( _rec_jLvar );
  _Lvar.swap( _rec_Lvar ); 
  _nL = _rec_nL;

  _rec_model = false;
  return true;
}

inline
bool
NLPSLV_IPOPT::set_obj_lazy
( BASE_OPT::t_OBJ const& type, FFVar const& obj )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

    // Keep track of original model 
  //if( _rec_model && _Fvar[0] == obj
  // && (type == BASE_OPT::MIN? _obj_dir == -1: _obj_dir == 1) ) return false;
  _record_model();
  
  // Change to new objective
  _obj_dir = (type==BASE_OPT::MIN? -1: 1 );
  _Fvar[0] = obj;
  
  // Update objective derivatives
  switch( options.GRADMETH ){
    case Options::FSYM: // Forward symbolic
      _Cvar = _dag->FAD( { _Fvar[0] }, _Xvar ); 
      break;
    case Options::BSYM: // Backward symbolic
      _Cvar = _dag->BAD( { _Fvar[0] }, _Xvar ); 
      break;
    default:
      break;
  }

  // Update Lagrangian Hessian
  _set_hessian();

  return true;
}

inline
bool
NLPSLV_IPOPT::add_ctr_lazy
( BASE_OPT::t_CTR const type, FFVar const& ctr )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Keep track of original model 
  _record_model();

  // Append new constraint
  unsigned pos = _Fvar.size();
  _Fvar.push_back( ctr );
  _Fmul.push_back( FFVar(_dag) );
  switch( type ){
    case BASE_OPT::EQ: _Flow.push_back( 0. );             _Fupp.push_back( 0. );             break;
    case BASE_OPT::LE: _Flow.push_back( -BASE_OPT::INF ); _Fupp.push_back( 0. );             break;
    case BASE_OPT::GE: _Flow.push_back( 0. );             _Fupp.push_back(  BASE_OPT::INF ); break;
  }
  _nF = _Fvar.size();
#ifdef CANON__NLPSLV_IPOPT_DEBUG
  _dag->output( _dag->subgraph( _nX, _Xvar.data() ) );
  _dag->output( _dag->subgraph( 1, &_Fvar.back() ) );
#endif
  
  // Append new constraint derivatives
  if( !_add_gradient( pos ) ) return false;

  // Update Lagrangian Hessian
  _set_hessian();

  return true;
}

inline
void
NLPSLV_IPOPT::_set_worker
( Ipopt::SmartPtr<WORKER_IPOPT>& th )
{
  th->Pvar.resize( _nP );
  th->Xvar.resize( _nX );
  th->Fvar.resize( _nF );
  th->Fmul.resize( _nF );
  th->Cvar.resize( _nX );
  th->Gvar.resize( _nG );
  th->Lvar.resize( _nL );
  th->dag.insert( _dag, _nP, _Pvar.data(), th->Pvar.data() );
  th->dag.insert( _dag, _nX, _Xvar.data(), th->Xvar.data() );
  th->dag.insert( _dag, _nF, _Fvar.data(), th->Fvar.data() );
  th->dag.insert( _dag, _nF, _Fmul.data(), th->Fmul.data() );
  th->dag.insert( _dag, _Cvar.size(), _Cvar.data(), th->Cvar.data() );
  th->dag.insert( _dag, _Gvar.size(), _Gvar.data(), th->Gvar.data() );
  th->dag.insert( _dag, _Lvar.size(), _Lvar.data(), th->Lvar.data() );
  th->op_f.clear();
  th->op_df.clear();
  th->op_g.clear();
  th->op_dg.clear();
  th->op_L.clear();
  th->Gmeth = options.GRADMETH;
  th->iGfun = _iGfun;
  th->jGvar = _jGvar;
  th->iLvar = _iLvar;
  th->jLvar = _jLvar;
  th->Xlow  = _Xlow;
  th->Xupp  = _Xupp;
  th->Flow  = _Flow;
  th->Fupp  = _Fupp;
  th->tMAX  = wallclock() + options.TIMELIMIT;
  th->EQRANGE.clear();
  th->EQRELAX = 0.;
}

inline
void
NLPSLV_IPOPT::_dependent_equalities
( Ipopt::SmartPtr<WORKER_IPOPT>& th )
{
  // IPOPT refuses a problem with more equality constraints than free variables (too few degrees
  // of freedom). Redundant linear equality constraints make such a problem without making it
  // overdetermined: those that depend linearly on the others, over the free variables, are given to
  // IPOPT as ranges of half-width FEASTOL/2, which it treats as inequality constraints. Where the
  // independent linear equality constraints and the nonlinear ones still outnumber the free
  // variables, nothing is changed and IPOPT reports too few degrees of freedom.
  int const m = _nF - 1;
  th->EQRANGE.assign( m > 0? m: 0, 0 );
  th->EQRELAX = options.FEASTOL > 0.? 0.5 * options.FEASTOL: 0.;
  if( m <= 0 || th->EQRELAX <= 0. ) return;

  std::vector<int> col( _nX, -1 );
  int nfree = 0;
  for( int i=0; i<_nX; ++i )
    if( th->Xlow[i] < th->Xupp[i] ) col[i] = nfree++;
  std::vector<int> lineq;
  int nnleq = 0;
  for( int j=0; j<m; ++j ){
    if( th->Flow[1+j] != th->Fupp[1+j] ) continue;
    if( j+1 < (int)_Flin.size() && _Flin[j+1] ) lineq.push_back( j );
    else ++nnleq;
  }
  if( (int)lineq.size() + nnleq <= nfree || nnleq > nfree ) return;
  if( (double)lineq.size() * (double)nfree > 1e7 ) return; // too large for a dense elimination

  // Coefficients of the linear rows, from the Jacobian at a point within the bounds
  std::vector<double> x0( _nX ), dg( _iGfun.size() );
  for( int i=0; i<_nX; ++i ) x0[i] = std::min( std::max( 0., th->Xlow[i] ), th->Xupp[i] );
  if( !th->eval_jac_g( _nX, x0.data(), true, m, (Ipopt::Index)dg.size(), nullptr, nullptr, dg.data() ) )
    return;
  std::vector<int> row( m, -1 );
  for( size_t k=0; k<lineq.size(); ++k ) row[lineq[k]] = k;
  std::vector<std::vector<double>> A( lineq.size(), std::vector<double>( nfree, 0. ) );
  for( size_t e=0; e<dg.size(); ++e ){
    int const r = row[_iGfun[e]], c = col[_jGvar[e]];
    if( r >= 0 && c >= 0 && std::isfinite( dg[e] ) ) A[r][c] += dg[e];
  }

  // Gaussian elimination row by row: a row reduced to zero by the independent rows before it, to
  // a relative tolerance, depends on them
  std::vector<size_t> basis;
  std::vector<int> pivot;
  for( size_t r=0; r<A.size(); ++r ){
    std::vector<double>& a = A[r];
    double amax = 0.;
    for( double const v : a ) amax = std::max( amax, std::fabs( v ) );
    for( size_t b=0; b<basis.size(); ++b ){
      double const f = a[pivot[b]];
      if( f == 0. ) continue;
      std::vector<double> const& p = A[basis[b]];
      for( int c=0; c<nfree; ++c ) a[c] -= f * p[c];
    }
    int cmax = -1;
    double vmax = 0.;
    for( int c=0; c<nfree; ++c )
      if( std::fabs( a[c] ) > vmax ){ vmax = std::fabs( a[c] ); cmax = c; }
    if( vmax <= 1e-9 * amax ){
      th->EQRANGE[lineq[r]] = 1;
      continue;
    }
    double const piv = a[cmax];
    for( double& v : a ) v /= piv;
    basis.push_back( r );
    pivot.push_back( cmax );
  }

  // Overdetermined still: refused
  if( (int)basis.size() + nnleq > nfree )
    th->EQRANGE.assign( m, 0 );
}

inline
void
NLPSLV_IPOPT::_resize_workers
( int const noth )
{
  while( (int)_worker.size() < noth ){
    _worker.push_back( new WORKER_IPOPT );
  }
  // a new solve: the record of the evaluations that threw starts again
  for( auto && th : _worker ) th->evalerr.reset();
}

template <typename T>
inline
int
NLPSLV_IPOPT::solve
( double const* Xini, T const* Xbnd, double const* Pval )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  std::vector<double> Xlow(_nX), Xupp(_nX);
  for( int i=0; i<_nX; i++ ){
    Xlow[i] = Op<T>::l( Xbnd[i] );
    Xupp[i] = Op<T>::u( Xbnd[i] );
  }
  return solve( Xini, Xlow.data(), Xupp.data(), Pval );
}

inline
int
NLPSLV_IPOPT::solve
( double const* Xini, double const* Xlow, double const* Xupp, double const* Pval )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Set worker
  const int th = 0, noth = 1;
  _resize_workers( noth );
  _set_worker( _worker[th] );
  _worker[th]->update( _nX, Xlow, Xupp, _nP, Pval );
  
  // Run NLP solver
  Ipopt::SmartPtr<Ipopt::IpoptApplication> IpoptApp = new Ipopt::IpoptApplication();
  if( !_set_options( IpoptApp ) ){
    _solution.reset( Ipopt::Invalid_Option );
    return Ipopt::Invalid_Option;
  }
  _worker[th]->initialize( _nX, !Xini && !_Xini.empty()? _Xini.data(): Xini );
  _dependent_equalities( _worker[th] );

  int stat = IpoptApp->Initialize();
  if( stat != Ipopt::Solve_Succeeded ){
    _solution.reset( stat );
    return stat;
  }

  // Ipopt fills the worker's solution in finalize_solution, which it does not call when
  // it stops early (e.g. a linear solver that cannot be loaded): no solution is then left
  _worker[th]->solution.reset();
  stat = IpoptApp->OptimizeTNLP( _worker[th] );
  _solution = _worker[th]->solution;
  // finalize_solution records an Ipopt::SolverReturn, whose values differ from the
  // Ipopt::ApplicationReturnStatus that get_status interprets and solve returns
  _solution.stat = stat;

  return stat;
}

#ifdef CANON__USE_SOBOL
template <typename T>
inline
int
NLPSLV_IPOPT::solve
( unsigned const NSAM, T const* Xbnd, double const* Pval, bool const* logscal,
  bool const DISP )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  std::vector<double> Xlow(_nX), Xupp(_nX);
  for( int i=0; i<_nX; i++ ){
    Xlow[i] = Op<T>::l( Xbnd[i] );
    Xupp[i] = Op<T>::u( Xbnd[i] );
  }
  return solve( NSAM, Xlow.data(), Xupp.data(), Pval, logscal, DISP );
}

inline
int
NLPSLV_IPOPT::solve
( unsigned const NSAM, double const* Xlow, double const* Xupp, double const* Pval,
  bool const* logscal, bool const DISP )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Set all workers
  // Concurrent MUMPS solves are only safe from Ipopt 3.14, whose calls into MUMPS are
  // protected by a mutex (C++11 builds): one thread with MUMPS in earlier versions
  unsigned NOTHREADS = ( options.MAXTHREAD>0? options.MAXTHREAD: std::thread::hardware_concurrency() );
  if( !NOTHREADS ) NOTHREADS = 1;
#if !defined(IPOPT_VERSION_MAJOR) || !defined(IPOPT_VERSION_MINOR) || IPOPT_VERSION_MAJOR < 3 || ( IPOPT_VERSION_MAJOR == 3 && IPOPT_VERSION_MINOR < 14 )
  if( linear_solver( options ) == Options::MUMPS ) NOTHREADS = 1;
#endif
  _resize_workers( NOTHREADS );
  for( unsigned th=0; th<NOTHREADS; th++ ){
    _set_worker( _worker[th] );
    _worker[th]->update( _nX, Xlow, Xupp, _nP, Pval );
    if( !th ) _dependent_equalities( _worker[th] );
    else{
      _worker[th]->EQRANGE = _worker[0]->EQRANGE;
      _worker[th]->EQRELAX = _worker[0]->EQRELAX;
    }
  }
  std::vector<std::thread> vth( NOTHREADS-1 ); // Main threads also solves some NLPs

  // Initialize multistart
  if( DISP ) std::cout << "\nMULTISTART: ";
  std::vector<int> feasible( NOTHREADS, false );
  std::vector<SOLUTION_OPT> solution( NOTHREADS );

  // Run NLP solver on auxiliary threads
  for( unsigned th=1; th<NOTHREADS; th++ )
    vth[th-1] = std::thread( &NLPSLV_IPOPT::_mssolve, this, th, NOTHREADS, NSAM, logscal, DISP,
                             std::ref(feasible[th]), std::ref(solution[th]) );

  // Run NLP solver on main thread
  _mssolve( 0, NOTHREADS, NSAM, logscal, DISP, feasible[0], solution[0] ); 

  // Join all the threads to the main one -- all of them, before returning: destroying
  // a joinable std::thread calls std::terminate
  for( unsigned th=1; th<NOTHREADS; th++ )
    vth[th-1].join();

  // Select the best feasible solution, or the first feasible one for a feasibility problem
  bool found = false;
  for( unsigned th=0; th<NOTHREADS; th++ ){
    if( !feasible[th] ) continue;
    if( !found ){
      _solution = solution[th];
      found = true;
      if( !_obj_dir ) break;
    }
    else if( _obj_dir == -1 && solution[th].f[0] < _solution.f[0] ){
      _solution = solution[th];
    }
    else if( _obj_dir == 1  && solution[th].f[0] > _solution.f[0] ){
      _solution = solution[th];
    }
  }

  if( DISP ) std::cout << std::endl;

  return _solution.stat;
}

inline
void
NLPSLV_IPOPT::_mssolve
( int const th, unsigned const NOTHREADS, unsigned const NSAM,
  bool const* logscal, bool const DISP, int& feasible, SOLUTION_OPT& solution )
{
  // Initialize multistart and seed at position th
  std::vector<double> vSAM(_nX), Xini(_nX);
  typedef boost::random::sobol_engine< boost::uint_least64_t, 64u > sobol64;
  typedef boost::variate_generator< sobol64, boost::uniform_01< double > > qrgen;
  sobol64 eng( _nX );
  qrgen gen( eng, boost::uniform_01<double>() );
  gen.engine().seed( th );
  
  // Run multistart
#ifdef CANON__NLPSLV_IPOPT_DEBUG
  std::cout << "Thread #" << th << std::endl;
#endif
  Ipopt::SmartPtr<Ipopt::IpoptApplication> IpoptApp = new Ipopt::IpoptApplication();
  if( !_set_options( IpoptApp ) ){
    solution.reset( Ipopt::Invalid_Option );
    return;
  }
  int stat = IpoptApp->Initialize();
  if( stat != Ipopt::Solve_Succeeded ){
    solution.reset( stat );
    return;
  }
  
  for( unsigned k=th; k<NSAM && wallclock()<_worker[th]->tMAX; k+=NOTHREADS ){
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << "**** k = " << k << std::endl;
#endif

    // Sample variable domain
    for( int i=0; i<_nX; i++ ){
      vSAM[i] = gen();
      if( !logscal || !logscal[i] || _worker[th]->Xlow[i] <= 0. )
        Xini[i] = _worker[th]->Xlow[i] + ( _worker[th]->Xupp[i] - _worker[th]->Xlow[i] ) * vSAM[i];
      else
        Xini[i] = std::exp( std::log(_worker[th]->Xlow[i]) + ( std::log(_worker[th]->Xupp[i]) - std::log(_worker[th]->Xlow[i]) ) * vSAM[i] );
        //Xini[i] = std::exp( Op<T>::l(Op<T>::log(Xbnd[i])) + Op<T>::diam(Op<T>::log(Xbnd[i])) * vSAM[i] );
#ifdef CANON__NLPSLV_IPOPT_DEBUG
      std::cout << "  " << Xini[i];
#endif
    }
#ifdef CANON__NLPSLV_IPOPT_DEBUG
    std::cout << std::endl;
#endif

    // Set initial point and run NLP solver
    _worker[th]->initialize( _nX, Xini.data() );
    _worker[th]->solution.reset(); // left empty if Ipopt stops before finalize_solution
    stat = IpoptApp->OptimizeTNLP( _worker[th] );
    _worker[th]->solution.stat = stat; // Ipopt::ApplicationReturnStatus, as in solve

    // Test for feasibility and improvement
    if( !_worker[th]->feasible( options.FEASTOL, _nP, _nX, _nF ) ){
      if( DISP ) std::cout << "·";
    }
    // Solution point is feasible
    else{
      if( DISP ) std::cout << "*";
      if( !_obj_dir ){
        solution = _worker[th]->solution;
        feasible = true;
        return;
      }
      else if( !feasible ){
        solution = _worker[th]->solution;
        feasible = true;
      }
      else if( _obj_dir == -1 && _worker[th]->solution.f[0] < solution.f[0] ){
        solution = _worker[th]->solution;
      }
      else if( _obj_dir == 1  && _worker[th]->solution.f[0] > solution.f[0] ){
        solution = _worker[th]->solution;
      }
    }

    // Advance quasi-random counter
    gen.engine().discard( (NOTHREADS-1) * _nX );
  }
}
#endif

inline
bool
NLPSLV_IPOPT::is_feasible
( double const& CTRTOL, double const* x, double const* p )
{
  if( !x ) return false;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Variable bound check
  for( int i=0; i<_nX; i++ ){
    if( _Xlow[i] - x[i] > CTRTOL ) return false;
    if( x[i] - _Xupp[i] > CTRTOL ) return false;
  }

  // Evaluate objective and constraints directly — no worker needed
  std::vector<double> Fval( _nF );
  try{
    if( _nP && p )
      _dag->eval( _nF,  _Fvar.data(), Fval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
    else
      _dag->eval( _nF,  _Fvar.data(), Fval.data(), _nX, _Xvar.data(), x );
  }
  catch(...){ return false; }

  // Constraint bound check (skip objective at index 0)
  for( int i=1; i<_nF; i++ ){
    if( _Flow[i] - Fval[i] > CTRTOL ) return false;
    if( Fval[i] - _Fupp[i] > CTRTOL ) return false;
  }
  return true;
}

inline
bool
NLPSLV_IPOPT::is_feasible
( double const& CTRTOL )
{
  if( _solution.x.empty() ) return false;
  return is_feasible( CTRTOL, _solution.x.data(),
                      _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

inline
bool
NLPSLV_IPOPT::is_stationary
( double const& GRADTOL, double const* x, double const* ux, double const* uf, double const* p )
{
  if( !x || !ux || !uf ) return false;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Evaluate cost gradient and constraint gradient directly — no worker needed
  std::vector<double> Cval( _nX ), Gval( _nG );
  try{
    switch( options.GRADMETH ){
      case Options::FSYM:
      case Options::BSYM:
        if( _nP && p ){
          _dag->eval( _nX, _Cvar.data(), Cval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
          _dag->eval( _nG, _Gvar.data(), Gval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
        }
        else{
          _dag->eval( _nX, _Cvar.data(), Cval.data(), _nX, _Xvar.data(), x );
          _dag->eval( _nG, _Gvar.data(), Gval.data(), _nX, _Xvar.data(), x );
        }
        break;

      case Options::FAD:{
        std::vector<FADType<double>> FXval( _nX ), FPval;
        for( int i=0; i<_nX; i++ ){ FXval[i] = x[i]; FXval[i].diff( i, _nX ); }
        FADType<double> FCval;
        std::vector<FADType<double>> FFval( _nF-1 );
        if( _nP && p ){
          FPval.resize( _nP );
          for( int i=0; i<_nP; i++ ) FPval[i] = p[i];
          _dag->eval( 1,     _Fvar.data(),   &FCval,        _nX, _Xvar.data(), FXval.data(), _nP, _Pvar.data(), FPval.data() );
          _dag->eval( _nF-1, _Fvar.data()+1, FFval.data(),  _nX, _Xvar.data(), FXval.data(), _nP, _Pvar.data(), FPval.data() );
        }
        else{
          _dag->eval( 1,     _Fvar.data(),   &FCval,        _nX, _Xvar.data(), FXval.data() );
          _dag->eval( _nF-1, _Fvar.data()+1, FFval.data(),  _nX, _Xvar.data(), FXval.data() );
        }
        for( int i=0;  i<_nX;  i++ )  Cval[i]   = FCval.d(i);
        for( int ie=0; ie<_nG; ie++ ) Gval[ie] = FFval[ _iGfun[ie] ].d( _jGvar[ie] );
        break;
      }

      case Options::BAD:{
        std::vector<BADType<double>> BXval( _nX ), BPval, BFval( _nF-1 );
        for( int i=0; i<_nX; i++ ) BXval[i] = x[i];
        std::vector<BADType<double>> Bwk;
        BADType<double> BCval;
        if( _nP && p ){
          BPval.resize( _nP );
          for( int i=0; i<_nP; i++ ) BPval[i] = p[i];
          _dag->eval( Bwk, 1, _Fvar.data(), &BCval, _nX, _Xvar.data(), BXval.data(), _nP, _Pvar.data(), BPval.data() );
        }
        else{
          _dag->eval( Bwk, 1, _Fvar.data(), &BCval, _nX, _Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        BCval.diff( 0, 1 );
        for( int i=0; i<_nX; i++ ) Cval[i] = BXval[i].d(0);

        for( int i=0; i<_nX; i++ ) BXval[i] = x[i];
        if( _nP && p ){
          _dag->eval( Bwk, _nF-1, _Fvar.data()+1, BFval.data(), _nX, _Xvar.data(), BXval.data(), _nP, _Pvar.data(), BPval.data() );
        }
        else{
          _dag->eval( Bwk, _nF-1, _Fvar.data()+1, BFval.data(), _nX, _Xvar.data(), BXval.data() );
        }
        Bwk.clear();
        for( int j=0;  j<_nF-1; j++ )  BFval[j].diff( j, _nF-1 );
        for( int ie=0; ie<_nG;  ie++ ) Gval[ie] = BXval[ _jGvar[ie] ].d( _iGfun[ie] );
        break;
      }

      case Options::FD:{
        std::vector<std::vector<int>> col( _nX );
        for( int ie=0; ie<_nG; ie++ ) col[ _jGvar[ie] ].push_back( ie );
        auto F = [&]( double const* xp, double* fx ){
          if( _nP && p ) _dag->eval( _nF, _Fvar.data(), fx, _nX, _Xvar.data(), xp, _nP, _Pvar.data(), p );
          else           _dag->eval( _nF, _Fvar.data(), fx, _nX, _Xvar.data(), xp );
          return true;
        };
        WORKER_IPOPT::fd_derivatives( F, _nF, _nX, x, _Xlow.data(), _Xupp.data(), nullptr,
          [&]( int i, std::vector<double> const& d ){
            Cval[i] = d[0];
            for( auto ie : col[i] ) Gval[ie] = d[ 1+_iGfun[ie] ];
          } );
        break;
      }

      default:
        throw Exceptions( Exceptions::INTERN );
    }
  }
  catch(...){ return false; }

  // Lagrangian gradient: ux + Cval * uf[0] + Jg^T * uf[1+iGfun]
  std::vector<double> gradL( ux, ux+_nX );
  for( int i=0; i<_nX; i++ )
    gradL[i] += Cval[i] * uf[0];
  for( int ie=0; ie<_nG; ie++ )
    gradL[_jGvar[ie]] += Gval[ie] * uf[1+_iGfun[ie]];

  for( int i=0; i<_nX; i++ )
    if( std::fabs( gradL[i] ) > GRADTOL ) return false;
  return true;
}

inline
bool
NLPSLV_IPOPT::is_stationary
( double const& GRADTOL )
{
  if( _solution.x.empty() || _solution.ux.empty() || _solution.uf.empty() ) return false;
  return is_stationary( GRADTOL, _solution.x.data(), _solution.ux.data(), _solution.uf.data(),
                        _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

inline
double
NLPSLV_IPOPT::cost_value
( double const* x, double const* p )
{
  if( !x ) return std::numeric_limits<double>::quiet_NaN();;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Evaluate cost function
  try{
    double obj;
    if( _nP && p )
      _dag->eval( 1, _Fvar.data(), &obj, _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
    else
      _dag->eval( 1, _Fvar.data(), &obj, _nX, _Xvar.data(), x );
    return obj;
  }
  catch(...){
    return std::numeric_limits<double>::quiet_NaN();
  }
}

inline
double
NLPSLV_IPOPT::cost_correction
( double const* x, double const* ux, double const* uf, double const* p )
{
  if( !x || !ux || !uf ) return 0.;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Variable bound correction terms
  double costcorr = 0.;
  for( int i=0; i<_nX; i++ ){
    costcorr += std::max( _Xlow[i] - x[i], 0. ) * ux[i];
    costcorr -= std::max( x[i] - _Xupp[i], 0. ) * ux[i];
  }

  // Evaluate objective and constraints directly — no worker needed
  std::vector<double> Fval( _nF );
  try{
    if( _nP && p )
      _dag->eval( _nF, _Fvar.data(), Fval.data(), _nX, _Xvar.data(), x, _nP, _Pvar.data(), p );
    else
      _dag->eval( _nF, _Fvar.data(), Fval.data(), _nX, _Xvar.data(), x );
  }
  catch(...){ return costcorr; }

  // Constraint bound correction terms (skip objective at index 0)
  for( int i=1; i<_nF; i++ ){
    costcorr += std::max( _Flow[i] - Fval[i], 0. ) * uf[i];
    costcorr -= std::max( Fval[i] - _Fupp[i], 0. ) * uf[i];
  }
  return costcorr;
}

inline
double
NLPSLV_IPOPT::cost_correction
()
{
  if( _solution.x.empty() || _solution.ux.empty() || _solution.uf.empty() ) return 0.;
  return cost_correction( _solution.x.data(), _solution.ux.data(), _solution.uf.data(),
                          _nP && !_solution.p.empty()? _solution.p.data(): nullptr );
}

} // end namescape mc

#endif
