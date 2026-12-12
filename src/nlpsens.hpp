// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_NLPSENS First-Order Sensitivity Analysis of Nonlinear Programs
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 4.2
\date 2026

The class mc::NLPSENS computes the first-order derivatives, with respect to the parameters
\f$p\f$, of a local solution of the nonlinear program
\f{align*}
  \min_{x}\ \text{or}\ \max_{x}\ & f(x,p) \\
  \text{s.t.} \ & g_i(x,p)\ \{=,\leq,\geq\}\ 0,\quad i=1,\ldots,n_g \\
                & x^{\rm L} \leq x \leq x^{\rm U}
\f}
defined through mc::BASE_NLP: the solution point \f$x^\star(p)\f$, the optimal value
\f$f^\star(p)\f$, and the multipliers \f$u^g(p)\f$ of the constraints and \f$u^x(p)\f$ of the
variable bounds. The multipliers follow the convention of the solvers in CANON, as marginal
values: at a solution,
\f[ \nabla_x f = \sum_{i=1}^{n_g} u^g_i\, \nabla_x g_i + u^x . \f]

The approach is that of Andersson and Rawlings, <i>Sensitivity analysis for nonlinear
programming in CasADi</i>, IFAC-PapersOnLine 51(20):331-336, 2018, and does not depend on the
solver that computed the solution. With the active set held fixed, the solution satisfies the
square system \f$F(z,p)=0\f$ in \f$z=(x,u^g)\f$, with one equation per variable and per
constraint:
- variable \f$j\f$ at a bound: \f$x_j - b_j = 0\f$; otherwise \f$\partial L/\partial x_j = 0\f$,
  with \f$L = f - \sum_i u^g_i g_i\f$;
- constraint \f$i\f$ active: \f$g_i = 0\f$; otherwise \f$u^g_i = 0\f$.

The implicit function theorem then gives \f$\partial z/\partial p = -(\partial F/\partial z)^{-1}
\partial F/\partial p\f$, with exact first and second derivatives obtained by symbolic
differentiation of the model in a DAG of its own: the gradient of \f$L\f$ in backward mode, then
its derivatives and those of the constraints in forward or backward mode (Options::DIFFMETH; by
default, backward mode for the constraints where they are fewer than the variables and
parameters, forward mode otherwise). The derivative of the optimal value is
\f$\partial L/\partial p\f$, and that of the bound multipliers follows from
\f$u^x_j = \partial L/\partial x_j\f$.

These derivatives exist around a point where the active set is locally constant and the system
is nonsingular. mc::NLPSENS::analyze proceeds in three steps, all with the same matrix
\f$\partial F/\partial z\f$:
-# The active set is guessed from the point returned by the solver: a bound or an inequality
   constraint is taken as active if its slack is below Options::KKTTOL and smaller than its
   multiplier (relative to the largest multiplier). This rule separates the two cases for an
   active-set solver, where one of the two is zero, as well as for an interior-point solver,
   where their product is small.
-# The point is refined by Newton iterations on \f$F(z,p)=0\f$ for that active set (at most
   Options::MAXREFINE, none if 0). A solver returns a point accurate to its tolerances only,
   and the derivatives are no more accurate than the point they are computed at; the refined
   point, its multipliers and its value are those returned by mc::NLPSENS::x, mc::NLPSENS::uf,
   mc::NLPSENS::ux and mc::NLPSENS::f. No other solver is called.
-# The refined point is tested: it is a KKT point of the nonlinear program if the constraints
   left out are satisfied and the multipliers of the active ones have the sign of an optimum,
   which also validates the guess of step 1.

The point is refused (see mc::NLPSENS::STATUS), rather than a derivative returned, where:
- it is not an accurate KKT point (NOTKKT): the residual of \f$F\f$ at the solver's point is
  above Options::KKTTOL, a constraint is violated, or a multiplier has the wrong sign. A looser
  solver tolerance is the usual cause;
- a bound or an inequality constraint is active with a zero multiplier (DEGENERATE): strict
  complementarity fails and the solution is only directionally differentiable;
- the system is singular (SINGULAR): the gradients of the active constraints are linearly
  dependent, or the reduced Hessian is singular;
- the reduced Hessian is not positive definite, for a minimum, or negative definite, for a
  maximum (NOTSTRICT): the point is not a strict local optimizer. This test can be turned off
  (Options::SOSC).

The linear algebra is sparse and relies on Eigen, in its parts under the MPL2 license only: the
matrix \f$\partial F/\partial z\f$, of dimension \f$n_x+n_g\f$, is assembled from the nonzero
derivatives of the model and factorized by Eigen::SparseLU. The derivatives of the solution in
the parameters then take one solve per parameter (Options::SENSMETH = FORWARD), or one
transposed solve per variable and constraint (ADJOINT); by default (AUTO), whichever is fewer.


The second-order test does not form the reduced Hessian \f$Z^{\rm T}HZ\f$, which is dense
whatever the sparsity of the model. The basis \f$Z\f$ of the null space of the gradients of the
active constraints is kept as the sparse Householder reflections of their QR factorization
(Eigen::SparseQR), and the extreme eigenvalues are computed by Lanczos iterations (with full
reorthogonalization, at most Options::SOSCMAXIT) that only take products with \f$Z\f$ and
\f$H\f$. Where the null space has no more than Options::SOSCMAXIT dimensions, the iterations
span it and the test is exact. Beyond, a negative result is certain but a positive one is not:
the iterations are run both with the reduced Hessian, where curvature of the wrong sign and of
large magnitude is an extreme eigenvalue, and with its inverse -- one solve with the factors of
\f$\partial F/\partial z\f$ per iteration -- where that of small magnitude is.

Higher-order derivatives are not computed; they are the solutions of linear systems with the
same matrix, and right-hand sides made of higher derivatives of the model.

\code
  mc::NLPSLV NLP;                 // any model with parameters, set up and solved for p
  ...
  NLP.solve( x0, nullptr, nullptr, p );

  mc::NLPSENS SENS;
  SENS.setup( NLP );
  if( SENS.analyze( NLP.solution() ) == mc::NLPSENS::SUCCESSFUL )
    std::cout << SENS.dxdp() << SENS.dfdp();   // n_x-by-n_p matrix, n_p vector
  else
    std::cout << SENS.message() << std::endl;
\endcode
*/

#ifndef CANON__NLPSENS_HPP
#define CANON__NLPSENS_HPP

#include <string>
#include <sstream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <random>
#include <limits>
#include <algorithm>

#if !defined(__has_include) || __has_include(<Eigen/SparseLU>)
  #include <Eigen/Dense>
  #include <Eigen/SparseCore>
  #include <Eigen/OrderingMethods>
  #include <Eigen/SparseLU>
  #include <Eigen/SparseQR>
#else
  #error "nlpsens.hpp requires Eigen (sparse LU and QR factorizations): add its include directory, e.g. INC_EIGEN in the make options of CRONOS"
#endif

#include <memory>
#include <mutex>

#include "nlpslv.hpp"

namespace mc
{

////////////////////////////////////////////////////////////////////////
//! @brief C++ class for first-order sensitivity analysis of nonlinear programs
////////////////////////////////////////////////////////////////////////
//! mc::NLPSENS is a C++ class computing the first-order derivatives of
//! a local solution of a nonlinear program with respect to its
//! parameters. Further details can be found at: \ref page_NLPSENS
////////////////////////////////////////////////////////////////////////
class NLPSENS
{
public:

  //! @brief Sparse matrices, and the factorization of the sensitivity system
  typedef Eigen::SparseMatrix<double> t_SpMat;
  typedef Eigen::Triplet<double> t_Trip;
  typedef Eigen::SparseLU<t_SpMat, Eigen::COLAMDOrdering<int>> t_SpLU;

  //! @brief Linearization of the solution of a successful analysis in the parameters: the
  //!        factors of the sensitivity system and the derivatives of the KKT conditions that
  //!        give the derivatives of the solution -- optimal value, point, constraint and bound
  //!        multipliers -- in any direction of the parameters (one linear solve), their adjoint
  //!        for any weights of these results (one transposed linear solve), or all of them. It
  //!        is kept by whoever holds it, independently of later analyses, and its functions
  //!        may be called from several threads
  class Linearization
  {
  public:
    //! @brief Number of variables
    size_t nx() const { return _nX; }
    //! @brief Number of constraints
    size_t ng() const { return _nG; }
    //! @brief Number of parameters
    size_t np() const { return _nP; }
    //! @brief Number of results: optimal value, point, constraint and bound multipliers
    size_t nout() const { return 1 + 2*_nX + _nG; }
    //! @brief Whether the derivatives in all the parameters are computed by transposed solves
    bool adjoint() const { return _adjoint; }

    //! @brief Derivatives out (size nout) of the results -- optimal value, point (nx),
    //!        constraint multipliers (ng), bound multipliers (nx) -- in the direction d (size
    //!        np) of the parameters: one linear solve. False if the solve fails
    bool tangent
      ( double const* d, double* out )
      const;

    //! @brief Adjoint out (size np) of the parameters for the weights w (size nout) of the
    //!        results, i.e. the derivatives of their weighted sum: one transposed linear
    //!        solve. False if the solve fails
    bool adjoint
      ( double const* w, double* out )
      const;

    //! @brief Derivatives of the results in the parameters: that of result k in parameter i at
    //!        position k*np+i of jac (size nout*np), by one solve per parameter or one
    //!        transposed solve per variable and constraint (see adjoint()). False if the
    //!        solves fail
    bool jacobian
      ( double* jac )
      const;

    //! @brief The same, as matrices: optimal value (np), point (nx-by-np), constraint
    //!        multipliers (ng-by-np), bound multipliers (nx-by-np)
    bool jacobian
      ( Eigen::VectorXd& dfdp, Eigen::MatrixXd& dxdp, Eigen::MatrixXd& dufdp, Eigen::MatrixXd& duxdp )
      const;

    Linearization( size_t const nX, size_t const nG, size_t const nP )
      : _nX( nX ), _nG( nG ), _nP( nP )
#if !EIGEN_VERSION_AT_LEAST(3,4,0)
        , _hasKT( false )
#endif
        , _adjoint( false )   // after _hasKT: the members are initialised in the order they are declared
      {}
    Linearization( Linearization const& ) = delete;
    Linearization& operator=( Linearization const& ) = delete;

  private:
    friend class NLPSENS;
    //! @brief Sizes
    size_t _nX, _nG, _nP;
    //! @brief Sensitivity system K dz = -B dp in z = (x, uf), and the factors of K
    t_SpMat _K, _B;
    t_SpLU _lu;
#if !EIGEN_VERSION_AT_LEAST(3,4,0)
    mutable t_SpLU _luT;
    mutable bool _hasKT;
#endif
    //! @brief Derivatives of the optimal value in the parameters (envelope theorem)
    Eigen::VectorXd _Lp;
    //! @brief Bound multipliers: dux = Mx dx + Mp dp + Mu duf (rows of the variables at a bound)
    t_SpMat _Mx, _Mp, _Mu;
    //! @brief Whether the derivatives in all the parameters take transposed solves
    bool _adjoint;
    //! @brief Solves, one at a time
    mutable std::mutex _mtx;

    //! @brief Solution of K X = B, and of K^T X = B, without the lock
    Eigen::MatrixXd _solve
      ( Eigen::MatrixXd const& B )
      const
      { return const_cast<t_SpLU&>( _lu ).solve( B ); }
    Eigen::MatrixXd _solveT
      ( Eigen::MatrixXd const& B )
      const
      {
#if EIGEN_VERSION_AT_LEAST(3,4,0)
        return const_cast<t_SpLU&>( _lu ).transpose().solve( B );
#else
        // no transposed solve before Eigen 3.4: factors of the transpose
        if( !_hasKT ){
          _luT.compute( t_SpMat( _K.transpose() ) );
          _hasKT = true;
        }
        return _luT.solve( B );
#endif
      }
    //! @brief Derivatives of the bound multipliers from those of the point and the constraint
    //!        multipliers, and those of the parameters
    template <typename DX, typename DU, typename DP>
    Eigen::MatrixXd _dux
      ( DX const& dx, DU const& du, DP const& dp )
      const
      {
        Eigen::MatrixXd r = _Mx * dx + _Mp * dp;
        if( _nG ) r += _Mu * du;
        return r;
      }
  };

  //! @brief Outcome of the analysis
  enum STATUS{
    SUCCESSFUL=0,  //!< Derivatives computed
    NOTKKT,        //!< Not an accurate KKT point: residual too large, constraint violated, or multiplier of the wrong sign
    DEGENERATE,    //!< Bound or inequality constraint active with a zero multiplier
    SINGULAR,      //!< Singular system: dependent active constraints or singular reduced Hessian
    NOTSTRICT,     //!< Reduced Hessian not definite: not a strict local optimizer
    ABORTED        //!< No model, or no analysis yet
  };

  //! @brief Activity of a variable
  enum ACTIVITY{
    FREE=0,   //!< Strictly within its bounds
    LOWER,    //!< At its lower bound
    UPPER,    //!< At its upper bound
    FIXED     //!< Lower and upper bounds equal
  };

  //! @brief NLPSENS options (defined with mc::NLPSLV, whose options for an operation in a DAG include them)
  typedef NLPSENS_OPTIONS Options;
  Options options;

  //! @brief Default constructor
  NLPSENS
    ()
    : _nX( 0 ), _nP( 0 ), _nG( 0 ), _issetup( false ), _ismin( true ), _status( ABORTED ), _f( 0. ), _rcond( 0. ), _res( 0. ),
      _nref( 0 ), _adjoint( false )
    {}

  NLPSENS( NLPSENS const& ) = delete;
  NLPSENS& operator=( NLPSENS const& ) = delete;

  //! @brief Set up for the model nlp: variables, parameters, objective and constraints (those
  //!        flagged as redundant are ignored, as in the solvers). The derivatives of the model
  //!        are generated in a DAG owned by this object, so that nlp and its DAG are not needed
  //!        afterwards. Returns false for a model without variable or without objective
  bool setup
    ( BASE_NLP const& nlp );

  //! @brief Set up as a copy of src, with a DAG of its own
  bool setup
    ( NLPSENS const& src );

  //! @brief Analyse the point x with multipliers ux of the variable bounds (size nx) and uf of
  //!        the constraints (size ng), for the parameter values p (size np) and within the
  //!        variable bounds Xlow, Xupp (the bounds of the model if null)
  STATUS analyze
    ( double const* p, double const* x, double const* ux, double const* uf,
      double const* Xlow=nullptr, double const* Xupp=nullptr );

  //! @brief Analyse the solution sol returned by a solver of CANON for this model
  STATUS analyze
    ( SOLUTION_OPT const& sol, double const* Xlow=nullptr, double const* Xupp=nullptr );

  //! @brief Number of variables
  size_t nx() const { return _nX; }
  //! @brief Number of parameters
  size_t np() const { return _nP; }
  //! @brief Number of constraints
  size_t ng() const { return _nG; }
  //! @brief Whether a model is set
  bool issetup() const { return _issetup; }

  //! @brief Outcome of the last analysis
  STATUS status() const { return _status; }
  //! @brief Description of the outcome of the last analysis
  std::string const& message() const { return _msg; }

  //! @brief Activity of the variables at the last analysis
  std::vector<ACTIVITY> const& actvar() const { return _actX; }
  //! @brief Activity of the constraints at the last analysis
  std::vector<bool> const& actctr() const { return _actG; }

  //! @brief Solution point after refinement, nx (after a successful analysis)
  std::vector<double> const& x() const { return _x; }
  //! @brief Bound multipliers after refinement, nx (after a successful analysis)
  std::vector<double> const& ux() const { return _ux; }
  //! @brief Constraint multipliers after refinement, ng (after a successful analysis)
  std::vector<double> const& uf() const { return _uf; }
  //! @brief Constraint values after refinement, ng (after a successful analysis)
  std::vector<double> const& g() const { return _g; }
  //! @brief Optimal value after refinement (after a successful analysis)
  double f() const { return _f; }

  //! @brief Derivatives of the solution point, nx-by-np (after a successful analysis)
  Eigen::MatrixXd const& dxdp() const { return _dxdp; }
  //! @brief Derivatives of the optimal value, np (after a successful analysis)
  Eigen::VectorXd const& dfdp() const { return _dfdp; }
  //! @brief Derivatives of the constraint multipliers, ng-by-np (after a successful analysis)
  Eigen::MatrixXd const& dufdp() const { return _dufdp; }
  //! @brief Derivatives of the bound multipliers, nx-by-np (after a successful analysis)
  Eigen::MatrixXd const& duxdp() const { return _duxdp; }

  //! @brief Linearization of the solution at the last successful analysis (null otherwise): the
  //!        derivatives of the solution in any direction, their adjoint, or all of them, kept
  //!        by whoever holds it
  std::shared_ptr<Linearization const> linearization() const { return _status == SUCCESSFUL? _lin: nullptr; }

  //! @brief Estimate of the reciprocal condition number of the sensitivity system at the last analysis
  double rcond() const { return _rcond; }
  //! @brief Whether the derivatives of the last analysis were computed by transposed solves
  bool adjoint() const { return _adjoint; }
  //! @brief Residual of the KKT conditions at the last analysis, after refinement
  double residual() const { return _res; }
  //! @brief Number of Newton iterations in the last analysis
  unsigned nrefine() const { return _nref; }

private:

  //! @brief Sizes
  size_t _nX, _nP, _nG;
  //! @brief Whether a model is set
  bool _issetup;
  //! @brief Whether the objective is minimized
  bool _ismin;
  //! @brief Variable bounds and constraint types
  std::vector<double> _Xlow, _Xupp;
  std::vector<BASE_OPT::t_CTR> _Gtyp;

  //! @brief DAG of the model and its derivatives
  FFGraph _dag;
  //! @brief Variables of the DAG: x (nx), p (np), then constraint multipliers (ng)
  std::vector<FFVar> _V;
  //! @brief Dependents: objective, constraints (ng), then the nonzero derivatives
  std::vector<FFVar> _D;
  //! @brief Position in _D of dL/dv_j, for v=(x,p)
  std::vector<unsigned> _posL, _colL;
  //! @brief Position in _D, row (in x) and column (in (x,p)) of d2L/dx_j dv_k
  std::vector<unsigned> _posH, _rowH, _colH;
  //! @brief Position in _D, row (constraint) and column (in (x,p)) of dg_i/dv_k
  std::vector<unsigned> _posJ, _rowJ, _colJ;
  //! @brief Operations and work storage for the evaluation of _D
  FFSubgraph _sgD;
  std::vector<double> _wkD, _vD, _vV;

  //! @brief Outcome of the last analysis
  STATUS _status;
  std::string _msg;
  std::vector<ACTIVITY> _actX;
  std::vector<bool> _actG;
  std::vector<double> _x, _ux, _uf, _g, _xb;
  double _f;
  Eigen::MatrixXd _dxdp, _dufdp, _duxdp;
  Eigen::VectorXd _dfdp;
  double _rcond, _res;
  unsigned _nref;
  bool _adjoint;

  //! @brief Gradient of L at the current point; its second derivatives and those of g are in _vD
  std::vector<double> _Lx, _Lp;

  //! @brief Matrix dF/dz of the KKT conditions for the current active set and its factors, and
  //!        the linearization of the solution: a new one at each factorization, so that those
  //!        of earlier analyses are kept by whoever holds them
  std::shared_ptr<Linearization> _lin;

  //! @brief Evaluate the model and its derivatives at (_x,p,_uf): false if not finite
  bool _evaluate
    ( double const* p );

  //! @brief Residual vector F of the KKT conditions for the current active set, and its norm
  double _residual
    ( Eigen::VectorXd& F, double const umax )
    const;

  //! @brief Assemble and factorize dF/dz at the current point, and estimate its reciprocal
  //!        condition number: false if the factorization fails
  bool _factorize
    ();


  //! @brief Ritz values evmin and evmax of the symmetric operator apply, of dimension dim, after
  //!        at most maxit Lanczos iterations: evmin is no less than its smallest eigenvalue and
  //!        evmax no more than its largest, and both are these eigenvalues if exact is returned
  //!        true. Returns false if the operator cannot be evaluated
  template <typename OP>
  bool _lanczos
    ( OP const& apply, size_t const dim, unsigned const maxit, double& evmin, double& evmax, bool& exact )
    const;

  //! @brief Record the outcome of an analysis
  STATUS _finalize
    ( STATUS const status, std::string const& msg="" )
    { _status = status; _msg = msg; return status; }

  //! @brief Forget the model and the outcome of the last analysis
  void _reset
    ()
    {
      _V.clear(); _D.clear();
      _posL.clear(); _colL.clear();
      _posH.clear(); _rowH.clear(); _colH.clear();
      _posJ.clear(); _rowJ.clear(); _colJ.clear();
      _sgD.clear(); _wkD.clear();
      _dag.clear();
      _issetup = false;
      _status = ABORTED; _msg.clear();
    }
};

inline bool
NLPSENS::setup
( BASE_NLP const& nlp )
{
  _reset();
  if( nlp.var().empty() || !nlp.dag() || std::get<1>( nlp.obj() ).empty() ) return false;

  // Constraints: those flagged as redundant are ignored, as in the solvers
  auto const& [Gtyp,Gvar,Gmul,Gred] = nlp.ctr();
  std::vector<FFVar> Fsrc( 1, std::get<1>( nlp.obj() )[0] );
  _Gtyp.clear();
  for( size_t i=0; i<Gvar.size(); i++ ){
    if( Gred[i] ) continue;
    Fsrc.push_back( Gvar[i] );
    _Gtyp.push_back( Gtyp[i] );
  }

  _nX = nlp.var().size();
  _nP = nlp.par().size();
  _nG = _Gtyp.size();
  _ismin = ( std::get<0>( nlp.obj() )[0] == BASE_OPT::MIN );
  _Xlow  = nlp.varlb();
  _Xupp  = nlp.varub();
  _Xlow.resize( _nX, -BASE_OPT::INF );
  _Xupp.resize( _nX,  BASE_OPT::INF );

  // Copy of the model in the DAG of this object: parameters and variables, then functions
  std::vector<FFVar> P( _nP ), X( _nX ), F( 1+_nG );
  if( _nP ) _dag.insert( nlp.dag(), _nP, nlp.par().data(), P.data() );
  _dag.insert( nlp.dag(), _nX, nlp.var().data(), X.data() );
  _dag.insert( nlp.dag(), 1+_nG, Fsrc.data(), F.data() );

  // Constraint multipliers as DAG variables, and L = f - sum_i u_i g_i
  std::vector<FFVar> U( _nG );
  FFVar L = F[0];
  for( size_t i=0; i<_nG; i++ ){
    U[i].set( &_dag );
    L -= U[i] * F[1+i];
  }
  _V = X;
  _V.insert( _V.end(), P.begin(), P.end() );
  std::vector<FFVar> XP = _V;
  _V.insert( _V.end(), U.begin(), U.end() );

  // Dependents: values, then first derivatives of L and g and second derivatives of L in (x,p)
  _D = F;
  auto [rL,cL,vL] = _dag.SBAD( std::vector<FFVar>( 1, L ), XP );
  std::vector<FFVar> Lx;
  std::vector<unsigned> jLx;
  for( size_t k=0; k<vL.size(); k++ ){
    _posL.push_back( _D.size() );
    _colL.push_back( cL[k] );
    _D.push_back( vL[k] );
    if( cL[k] < _nX ){ Lx.push_back( vL[k] ); jLx.push_back( cL[k] ); }
  }
  // forward mode unless asked otherwise; for the constraints, backward mode where they are fewer
  // than the variables and parameters
  bool const backH = ( options.DIFFMETH == Options::BSYM );
  bool const backJ = ( options.DIFFMETH == Options::BSYM || ( options.DIFFMETH == Options::DAUTO && _nG < _nX+_nP ) );
  if( !Lx.empty() ){
    auto [rH,cH,vH] = ( backH? _dag.SBAD( Lx, XP ): _dag.SFAD( Lx, XP ) );
    for( size_t k=0; k<vH.size(); k++ ){
      _posH.push_back( _D.size() );
      _rowH.push_back( jLx[rH[k]] );
      _colH.push_back( cH[k] );
      _D.push_back( vH[k] );
    }
  }
  if( _nG ){
    std::vector<FFVar> const G( F.begin()+1, F.end() );
    auto [rJ,cJ,vJ] = ( backJ? _dag.SBAD( G, XP ): _dag.SFAD( G, XP ) );
    for( size_t k=0; k<vJ.size(); k++ ){
      _posJ.push_back( _D.size() );
      _rowJ.push_back( rJ[k] );
      _colJ.push_back( cJ[k] );
      _D.push_back( vJ[k] );
    }
  }

  _sgD = _dag.subgraph( _D );
  _issetup = true;
  return true;
}

inline bool
NLPSENS::setup
( NLPSENS const& src )
{
  if( this == &src ) return _issetup;
  _reset();
  if( !src._issetup ) return false;

  options = src.options;
  _nX = src._nX;  _nP = src._nP;  _nG = src._nG;
  _ismin = src._ismin;
  _Xlow = src._Xlow;  _Xupp = src._Xupp;  _Gtyp = src._Gtyp;
  _posL = src._posL;  _colL = src._colL;
  _posH = src._posH;  _rowH = src._rowH;  _colH = src._colH;
  _posJ = src._posJ;  _rowJ = src._rowJ;  _colJ = src._colJ;

  // Variables first, in the same order, then the dependents
  _V.resize( src._V.size() );
  _D.resize( src._D.size() );
  FFGraph* srcdag = const_cast<FFGraph*>( &src._dag );
  _dag.insert( srcdag, src._V.size(), src._V.data(), _V.data() );
  _dag.insert( srcdag, src._D.size(), src._D.data(), _D.data() );

  _sgD = _dag.subgraph( _D );
  _issetup = true;
  return true;
}

inline NLPSENS::STATUS
NLPSENS::analyze
( SOLUTION_OPT const& sol, double const* Xlow, double const* Xupp )
{
  if( !_issetup ) return _finalize( ABORTED, "no model: call setup first" );
  // multipliers of the functions: objective first, then constraints
  if( sol.x.size() != _nX || sol.ux.size() != _nX || sol.uf.size() != 1+_nG || sol.p.size() < _nP )
    return _finalize( ABORTED, "solution does not match the model, or has no multipliers" );
  return analyze( sol.p.data(), sol.x.data(), sol.ux.data(), sol.uf.data()+1, Xlow, Xupp );
}

inline bool
NLPSENS::_evaluate
( double const* p )
{
  _vV.assign( _x.begin(), _x.end() );
  if( _nP ) _vV.insert( _vV.end(), p, p+_nP );
  _vV.insert( _vV.end(), _uf.begin(), _uf.end() );
  _vD.resize( _D.size() );
  try{ _dag.eval( _sgD, _wkD, _D, _vD, _V, _vV ); }
  catch(...){ return false; }
  for( double const& d : _vD ) if( !std::isfinite( d ) ) return false;

  _f = _vD[0];
  _g.assign( _vD.begin()+1, _vD.begin()+1+_nG );
  _Lx.assign( _nX, 0. );
  _Lp.assign( _nP, 0. );
  for( size_t k=0; k<_posL.size(); k++ )
    ( _colL[k] < _nX? _Lx[_colL[k]]: _Lp[_colL[k]-_nX] ) = _vD[_posL[k]];
  return true;
}

inline double
NLPSENS::_residual
( Eigen::VectorXd& F, double const umax )
const
{
  // Variable j: dL/dx_j if free, x_j - b_j at a bound; constraint i: g_i if active, uf_i otherwise
  F.setZero( _nX+_nG );
  double res = 0.;
  for( size_t j=0; j<_nX; j++ ){
    if( _actX[j] == FREE ){ F( j ) = _Lx[j]; res = std::max( res, std::fabs( F( j ) ) / umax ); }
    else                    F( j ) = _x[j] - _xb[j];
  }
  for( size_t i=0; i<_nG; i++ ){
    if( _actG[i] ){ F( _nX+i ) = _g[i]; res = std::max( res, std::fabs( F( _nX+i ) ) ); }
    else            F( _nX+i ) = _uf[i];
  }
  return res;
}

inline bool
NLPSENS::_factorize
()
{
  // Row j of a free variable: [ d2L/dx_j dx, -dg/dx_j ]; row nx+i of an active constraint:
  // [ dg_i/dx, 0 ]; unit rows for the variables at a bound and the inactive constraints
  size_t const n = _nX + _nG;
  std::vector<t_Trip> trip;
  trip.reserve( _posH.size() + 2*_posJ.size() + n );
  for( size_t k=0; k<_posH.size(); k++ )
    if( _colH[k] < _nX && _actX[_rowH[k]] == FREE )
      trip.emplace_back( _rowH[k], _colH[k], _vD[_posH[k]] );
  for( size_t k=0; k<_posJ.size(); k++ ){
    if( _colJ[k] >= _nX ) continue;
    if( _actG[_rowJ[k]] )         trip.emplace_back( _nX+_rowJ[k], _colJ[k], _vD[_posJ[k]] );
    if( _actX[_colJ[k]] == FREE ) trip.emplace_back( _colJ[k], _nX+_rowJ[k], -_vD[_posJ[k]] );
  }
  for( size_t j=0; j<_nX; j++ ) if( _actX[j] != FREE ) trip.emplace_back( j, j, 1. );
  for( size_t i=0; i<_nG; i++ ) if( !_actG[i] )         trip.emplace_back( _nX+i, _nX+i, 1. );
  _lin = std::make_shared<Linearization>( _nX, _nG, _nP );
  t_SpMat& K = _lin->_K;
  t_SpLU& lu = _lin->_lu;
  K.resize( n, n );
  K.setFromTriplets( trip.begin(), trip.end() );
  K.makeCompressed();

  _rcond = 0.;
  lu.compute( K );
  if( lu.info() != Eigen::Success ) return false;

  // Reciprocal condition number in the 1-norm, with Hager's estimate of the norm of the inverse
  double anorm = 0.;
  for( int c=0; c<K.outerSize(); c++ ){
    double sum = 0.;
    for( t_SpMat::InnerIterator it( K, c ); it; ++it ) sum += std::fabs( it.value() );
    anorm = std::max( anorm, sum );
  }
  Eigen::VectorXd x = Eigen::VectorXd::Constant( n, 1./n ), y, z, sgn( n );
  double est = 0.;
  for( unsigned iter=0; iter<5; iter++ ){
    y = lu.solve( x );
    if( lu.info() != Eigen::Success || !y.allFinite() ) return false;
    double const estnew = y.lpNorm<1>();
    if( iter && estnew <= est ) break;
    est = estnew;
    for( size_t k=0; k<n; k++ ) sgn( k ) = ( y( k ) >= 0.? 1.: -1. );
    z = _lin->_solveT( sgn );
    if( !z.allFinite() ) return false;
    Eigen::Index kmax = 0;
    if( z.cwiseAbs().maxCoeff( &kmax ) <= z.dot( x ) ) break;
    x.setZero();
    x( kmax ) = 1.;
  }
  _rcond = ( anorm > 0. && est > 0.? 1. / ( anorm * est ): 0. );
  return std::isfinite( _rcond );
}

template <typename OP>
inline bool
NLPSENS::_lanczos
( OP const& apply, size_t const dim, unsigned const maxit, double& evmin, double& evmax, bool& exact )
const
{
  // Lanczos iterations with full reorthogonalization, from a start vector that is the same in
  // every call. The Ritz values lie between the extreme eigenvalues of the operator
  exact = false;
  evmin = evmax = 0.;
  size_t const kmax = std::min( dim, (size_t)std::max( maxit, 1u ) );
  std::mt19937 gen( 5489u );
  std::normal_distribution<double> dist;
  Eigen::VectorXd q( dim ), w;
  for( size_t i=0; i<dim; i++ ) q( i ) = dist( gen );
  q.normalize();

  Eigen::MatrixXd Q( dim, kmax );
  Eigen::VectorXd alpha( kmax ), beta( kmax );
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig;
  for( size_t k=0; k<kmax; k++ ){
    Q.col( k ) = q;
    w = apply( q );
    if( !w.allFinite() ) return false;
    alpha( k ) = q.dot( w );
    w -= alpha( k ) * q;
    if( k ) w -= beta( k-1 ) * Q.col( k-1 );
    for( unsigned pass=0; pass<2; pass++ )
      w -= Q.leftCols( k+1 ) * ( Q.leftCols( k+1 ).transpose() * w );
    beta( k ) = w.norm();

    // Ritz values: at every iteration to start with, then every tenth, and at the last
    bool const last = ( k+1 == kmax );
    if( k >= 20 && (k+1)%10 && !last && beta( k ) > 0. ){ q = w / beta( k ); continue; }
    eig.computeFromTridiagonal( alpha.head( k+1 ), beta.head( k ), Eigen::ComputeEigenvectors );
    if( eig.info() != Eigen::Success ) return false;
    evmin = eig.eigenvalues()( 0 );
    evmax = eig.eigenvalues()( k );
    double const scale = std::max( std::fabs( evmin ), std::fabs( evmax ) );
    // complete basis, or invariant subspace: the Ritz values are eigenvalues, and all of them
    // but for a start vector without component along an eigenvector
    if( k+1 == dim || beta( k ) <= 1e-12 * std::max( scale, std::numeric_limits<double>::min() ) ){ exact = true; break; }
    // both extreme Ritz pairs converged
    double const resmin = beta( k ) * std::fabs( eig.eigenvectors()( k, 0 ) ),
                 resmax = beta( k ) * std::fabs( eig.eigenvectors()( k, k ) );
    if( std::max( resmin, resmax ) <= 1e-10 * scale ) break;
    if( last ) break;
    q = w / beta( k );
  }
  return true;
}

inline NLPSENS::STATUS
NLPSENS::analyze
( double const* p, double const* x, double const* ux, double const* uf,
  double const* Xlow, double const* Xupp )
{
  _rcond = _res = 0.;
  _nref = 0;
  _adjoint = false;
  if( !_issetup ) return _finalize( ABORTED, "no model: call setup first" );
  if( !x || !ux || ( _nP && !p ) || ( _nG && !uf ) )
    return _finalize( ABORTED, "missing point, parameter values or multipliers" );
  if( !Xlow ) Xlow = _Xlow.data();
  if( !Xupp ) Xupp = _Xupp.data();

  auto const varname = [&]( size_t j ){ return "variable " + std::to_string( j ); };
  auto const ctrname = [&]( size_t i ){ return "constraint " + std::to_string( i ); };
  auto const sci     = []( double const& v ){ std::ostringstream os; os << std::scientific << std::setprecision(1) << v; return os.str(); };
  auto const notfinite = [&](){ return _finalize( NOTKKT, "the model or its derivatives cannot be evaluated at the point" ); };
  auto const singular  = [&](){ return _finalize( SINGULAR, "singular sensitivity system (reciprocal condition number " + sci( _rcond )
      + "): the gradients of the active constraints are linearly dependent, or the reduced Hessian is singular" ); };

  // Scale of the multipliers, and sign of the multiplier of a constraint g <= 0 or of an upper
  // bound that is active at a local optimum (the opposite for g >= 0 or a lower bound)
  double umax = 1.;
  for( size_t j=0; j<_nX; j++ ) umax = std::max( umax, std::fabs( ux[j] ) );
  for( size_t i=0; i<_nG; i++ ) umax = std::max( umax, std::fabs( uf[i] ) );
  double const sgnLE = ( _ismin? -1.: 1. );

  // Slack of variable j to its lower and upper bounds, relative to the bound value above 1
  auto const slacklb = [&]( size_t j ){ return Xlow[j] > -BASE_OPT::INF? ( _x[j] - Xlow[j] ) / std::max( 1., std::fabs( Xlow[j] ) ): BASE_OPT::INF; };
  auto const slackub = [&]( size_t j ){ return Xupp[j] <  BASE_OPT::INF? ( Xupp[j] - _x[j] ) / std::max( 1., std::fabs( Xupp[j] ) ): BASE_OPT::INF; };
  // Slack of inequality constraint i
  auto const slackg  = [&]( size_t i ){ return _Gtyp[i] == BASE_OPT::LE? -_g[i]: _g[i]; };

  // Step 1 -- guess of the active set at the solver's point: slack smaller than multiplier
  _x.assign( x, x+_nX );
  _uf.assign( uf, uf+_nG );
  _ux.assign( _nX, 0. );
  _xb.assign( _nX, 0. );
  _actX.assign( _nX, FREE );
  _actG.assign( _nG, false );
  if( !_evaluate( p ) ) return notfinite();

  bool moved = false;
  for( size_t j=0; j<_nX; j++ ){
    double const sl = slacklb( j ), su = slackub( j );
    if( sl < -options.KKTTOL || su < -options.KKTTOL )
      return _finalize( NOTKKT, varname( j ) + " violates its bounds by " + sci( -std::min( sl, su ) ) );
    if( Xlow[j] > -BASE_OPT::INF && Xupp[j] - Xlow[j] <= options.ACTTOL * std::max( 1., std::fabs( Xlow[j] ) ) ){
      _actX[j] = FIXED;
      _xb[j] = 0.5 * ( Xlow[j] + Xupp[j] );
    }
    else{
      double const s = std::min( sl, su );
      if( !( s <= options.KKTTOL && s < std::fabs( ux[j] ) / umax ) ) continue;
      _actX[j] = ( sl <= su? LOWER: UPPER );
      _xb[j] = ( sl <= su? Xlow[j]: Xupp[j] );
    }
    moved = moved || _x[j] != _xb[j];
    _x[j] = _xb[j];
  }
  for( size_t i=0; i<_nG; i++ ){
    if( _Gtyp[i] == BASE_OPT::EQ ){ _actG[i] = true; continue; }
    double const s = slackg( i );
    if( s < -options.KKTTOL )
      return _finalize( NOTKKT, ctrname( i ) + " is violated by " + sci( -s ) );
    if( s <= options.KKTTOL && s < std::fabs( uf[i] ) / umax ){ _actG[i] = true; continue; }
    moved = moved || _uf[i] != 0.;
    _uf[i] = 0.;
  }
  if( moved && !_evaluate( p ) ) return notfinite();

  // Step 2 -- Newton iterations on the KKT conditions for this active set
  size_t const n = _nX + _nG;
  Eigen::VectorXd F, Fnew, dz;
  _res = _residual( F, umax );
  if( !( _res <= options.KKTTOL ) )
    return _finalize( NOTKKT, "residual " + sci( _res ) + " of the KKT conditions above options.KKTTOL (" + sci( options.KKTTOL )
      + "): the solution is not accurate enough (tighten the tolerances of the solver), or it is close to a degenerate point" );
  bool factors = false; // whether the factors are those of the matrix at the current point
  while( _nref < options.MAXREFINE && _res > options.REFTOL ){
    if( !_factorize() || !( _rcond > options.RCONDTOL ) ) return singular();
    dz = _lin->_lu.solve( -F );
    if( _lin->_lu.info() != Eigen::Success || !dz.allFinite() ) return singular();
    std::vector<double> const x0 = _x, uf0 = _uf;
    for( size_t j=0; j<_nX; j++ ) _x[j]  = ( _actX[j] == FREE? x0[j] + dz( j ): _xb[j] );
    for( size_t i=0; i<_nG; i++ ) _uf[i] = ( _actG[i]? uf0[i] + dz( _nX+i ): 0. );
    double const resnew = ( _evaluate( p )? _residual( Fnew, umax ): BASE_OPT::INF );
    if( !( resnew < _res ) ){ // no progress: keep the previous point, and its factors
      _x = x0;  _uf = uf0;
      if( !_evaluate( p ) ) return notfinite();
      factors = true;
      break;
    }
    F = Fnew;  _res = resnew;  ++_nref;
  }

  // Step 3 -- the point is a KKT point of the NLP, with strict complementarity
  for( size_t j=0; j<_nX; j++ ) _ux[j] = ( _actX[j] == FREE? 0.: _Lx[j] );
  double const utol = options.MULTOL * umax;
  for( size_t j=0; j<_nX; j++ ){
    if( _actX[j] == FIXED ) continue;
    if( _actX[j] == FREE ){
      double const sl = slacklb( j ), su = slackub( j ), s = std::min( sl, su );
      if( s < -options.ACTTOL )
        return _finalize( NOTKKT, varname( j ) + " violates its " + ( sl <= su? "lower": "upper" ) + " bound by " + sci( -s ) );
      if( s <= options.ACTTOL )
        return _finalize( DEGENERATE, varname( j ) + " is at its " + ( sl <= su? "lower": "upper" ) + " bound with a zero multiplier" );
      continue;
    }
    bool const atlb = ( _actX[j] == LOWER );
    if( std::fabs( _ux[j] ) <= utol )
      return _finalize( DEGENERATE, varname( j ) + " is at its " + ( atlb? "lower": "upper" ) + " bound with a zero multiplier" );
    if( ( atlb? 1.: -1. ) * sgnLE * _ux[j] > 0. )
      return _finalize( NOTKKT, "the multiplier of the " + std::string( atlb? "lower": "upper" ) + " bound of " + varname( j )
                                + " has the wrong sign: not a local " + ( _ismin? "minimizer": "maximizer" ) );
  }
  for( size_t i=0; i<_nG; i++ ){
    if( _Gtyp[i] == BASE_OPT::EQ ) continue;
    if( !_actG[i] ){
      double const s = slackg( i );
      if( s < -options.ACTTOL ) return _finalize( NOTKKT, ctrname( i ) + " is violated by " + sci( -s ) );
      if( s <= options.ACTTOL ) return _finalize( DEGENERATE, ctrname( i ) + " is active with a zero multiplier" );
      continue;
    }
    if( std::fabs( _uf[i] ) <= utol )
      return _finalize( DEGENERATE, ctrname( i ) + " is active with a zero multiplier" );
    if( ( _Gtyp[i] == BASE_OPT::LE? 1.: -1. ) * sgnLE * _uf[i] < 0. )
      return _finalize( NOTKKT, "the multiplier of " + ctrname( i ) + " has the wrong sign: not a local "
                                + ( _ismin? "minimizer": "maximizer" ) );
  }

  // Sensitivity system K dz/dp = -dF/dp in z = (x, uf), at the refined point
  if( !factors && !_factorize() ) return singular();
  if( !( _rcond > options.RCONDTOL ) ) return singular();

  // Second-order condition: Hessian of L definite on the null space of the gradients of the
  // active constraints, in the free variables
  if( options.SOSC ){
    std::vector<int> posX( _nX, -1 ), posG( _nG, -1 );
    std::vector<size_t> ifree;
    int nfree = 0, nact = 0;
    for( size_t j=0; j<_nX; j++ ) if( _actX[j] == FREE ){ posX[j] = nfree++; ifree.push_back( j ); }
    for( size_t i=0; i<_nG; i++ ) if( _actG[i] )         posG[i] = nact++;
    if( nact > nfree )
      return _finalize( SINGULAR, "more active constraints than free variables: their gradients are linearly dependent" );
    int const ndof = nfree - nact;
    if( ndof ){
      std::vector<t_Trip> trip;
      for( size_t k=0; k<_posH.size(); k++ )
        if( _colH[k] < _nX && posX[_rowH[k]] >= 0 && posX[_colH[k]] >= 0 )
          trip.emplace_back( posX[_rowH[k]], posX[_colH[k]], _vD[_posH[k]] );
      t_SpMat H( nfree, nfree );
      H.setFromTriplets( trip.begin(), trip.end() );

      // Basis Z of the null space: last columns of Q in the factorization A^T = Q R, kept as
      // sparse Householder reflections
      Eigen::SparseQR<t_SpMat, Eigen::COLAMDOrdering<int>> qr;
      if( nact ){
        trip.clear();
        for( size_t k=0; k<_posJ.size(); k++ )
          if( _colJ[k] < _nX && posG[_rowJ[k]] >= 0 && posX[_colJ[k]] >= 0 )
            trip.emplace_back( posX[_colJ[k]], posG[_rowJ[k]], _vD[_posJ[k]] );
        t_SpMat At( nfree, nact );
        At.setFromTriplets( trip.begin(), trip.end() );
        At.makeCompressed();
        qr.compute( At );
        if( qr.info() != Eigen::Success || qr.rank() < nact )
          return _finalize( SINGULAR, "the gradients of the active constraints are linearly dependent" );
      }
      auto const Zmul  = [&]( Eigen::VectorXd const& v ) -> Eigen::VectorXd { // Z v
        if( !nact ) return v;
        Eigen::VectorXd e = Eigen::VectorXd::Zero( nfree );
        e.tail( ndof ) = v;
        return qr.matrixQ() * e;
      };
      auto const ZTmul = [&]( Eigen::VectorXd const& w ) -> Eigen::VectorXd { // Z^T w
        if( !nact ) return w;
        Eigen::VectorXd const t = qr.matrixQ().transpose() * w;
        return t.tail( ndof );
      };

      // Reduced Hessian R = Z^T H Z and its inverse as operators, with the sign that makes them
      // positive definite at a strict optimizer. The inverse takes a solve with the factors of
      // K: for free variables y with H y - A^T u = Z v and A y = 0, Z^T y = R^{-1} v
      double const sgn = ( _ismin? 1.: -1. );
      auto const Rmul = [&]( Eigen::VectorXd const& v ) -> Eigen::VectorXd {
        return sgn * ZTmul( H * Zmul( v ) );
      };
      auto const Rinv = [&]( Eigen::VectorXd const& v ) -> Eigen::VectorXd {
        Eigen::VectorXd const zv = Zmul( v );
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero( n ), yf( nfree );
        for( int k=0; k<nfree; k++ ) rhs( ifree[k] ) = zv( k );
        Eigen::VectorXd const y = _lin->_lu.solve( rhs );
        for( int k=0; k<nfree; k++ ) yf( k ) = y( ifree[k] );
        return sgn * ZTmul( yf );
      };
      auto const notstrict = [&]( double const& ev ){
        return _finalize( NOTSTRICT, std::string( "the reduced Hessian is not " ) + ( _ismin? "positive": "negative" )
          + " definite (eigenvalue " + sci( sgn * ev ) + "): not a strict local " + ( _ismin? "minimizer": "maximizer" ) );
      };

      // Extreme eigenvalues of R: exact if the Lanczos basis is complete. Otherwise, curvature
      // of the wrong sign and of large magnitude shows in R, that of small magnitude in R^{-1}
      double evmin = 0., evmax = 0.;
      bool exact = false;
      if( !_lanczos( Rmul, ndof, options.SOSCMAXIT, evmin, evmax, exact ) )
        return _finalize( NOTSTRICT, "the eigenvalues of the reduced Hessian could not be computed" );
      double const tol = options.SOSCTOL * std::max( 1., std::max( std::fabs( evmin ), std::fabs( evmax ) ) );
      if( !( evmin > tol ) ) return notstrict( evmin );
      if( !exact ){
        if( !_lanczos( Rinv, ndof, options.SOSCMAXIT, evmin, evmax, exact ) )
          return _finalize( NOTSTRICT, "the eigenvalues of the reduced Hessian could not be computed" );
        if( !( evmin > 0. ) )      return notstrict( 1./evmin );
        if( !( evmax < 1./tol ) )  return notstrict( 1./evmax );
      }
    }
  }

  // Linearization of the solution: dF/dp -- d2L/dx_j dp for a free variable, dg_i/dp for an
  // active constraint -- and the derivatives of the bound multipliers, ux_j = dL/dx_j for a
  // variable at a bound
  {
    Linearization& lin = *_lin;
    std::vector<t_Trip> tripB, tripMx, tripMp, tripMu;
    for( size_t k=0; k<_posH.size(); k++ ){
      size_t const j = _rowH[k], c = _colH[k];
      if( _actX[j] == FREE ){
        if( c >= _nX ) tripB.emplace_back( j, c-_nX, _vD[_posH[k]] );
        continue;
      }
      if( c < _nX ) tripMx.emplace_back( j, c, _vD[_posH[k]] );
      else          tripMp.emplace_back( j, c-_nX, _vD[_posH[k]] );
    }
    for( size_t k=0; k<_posJ.size(); k++ ){
      size_t const i = _rowJ[k], c = _colJ[k];
      if( c >= _nX ){ if( _actG[i] ) tripB.emplace_back( _nX+i, c-_nX, _vD[_posJ[k]] ); }
      else if( _actX[c] != FREE ) tripMu.emplace_back( c, i, -_vD[_posJ[k]] );
    }
    lin._B.resize( n, _nP );   lin._B.setFromTriplets( tripB.begin(), tripB.end() );
    lin._Mx.resize( _nX, _nX ); lin._Mx.setFromTriplets( tripMx.begin(), tripMx.end() );
    lin._Mp.resize( _nX, _nP ); lin._Mp.setFromTriplets( tripMp.begin(), tripMp.end() );
    lin._Mu.resize( _nX, _nG ); lin._Mu.setFromTriplets( tripMu.begin(), tripMu.end() );
    lin._Lp = Eigen::Map<Eigen::VectorXd const>( _Lp.data(), _nP );
    // One solve per parameter, or one transposed solve per variable and constraint
    lin._adjoint = _adjoint = ( options.SENSMETH == Options::ADJOINT || ( options.SENSMETH == Options::AUTO && n < _nP ) );
  }

  // Derivatives of the solution in the parameters, unless they are left to the linearization
  _dfdp.resize( 0 ); _dxdp.resize( 0, 0 ); _dufdp.resize( 0, 0 ); _duxdp.resize( 0, 0 );
  if( options.JACOBIAN && !_lin->jacobian( _dfdp, _dxdp, _dufdp, _duxdp ) )
    return _finalize( SINGULAR, "the sensitivity system could not be solved" );

  return _finalize( SUCCESSFUL );
}

inline bool
NLPSENS::Linearization::jacobian
( Eigen::VectorXd& dfdp, Eigen::MatrixXd& dxdp, Eigen::MatrixXd& dufdp, Eigen::MatrixXd& duxdp )
const
{
  std::lock_guard<std::mutex> lock( _mtx );
  size_t const n = _nX + _nG;
  dfdp = _Lp;
  dxdp.setZero( _nX, _nP );
  dufdp.setZero( _nG, _nP );
  duxdp.setZero( _nX, _nP );
  if( !_nP ) return true;
  Eigen::MatrixXd S;
  if( !_adjoint )
    S = _solve( -Eigen::MatrixXd( _B ) );
  else{
    Eigen::MatrixXd const W = _solveT( Eigen::MatrixXd::Identity( n, n ) );
    S = -( W.transpose() * _B );
  }
  if( !S.allFinite() ) return false;
  dxdp = S.topRows( _nX );
  if( _nG ) dufdp = S.bottomRows( _nG );
  duxdp = _dux( dxdp, dufdp, Eigen::MatrixXd::Identity( _nP, _nP ) );
  return true;
}

inline bool
NLPSENS::Linearization::jacobian
( double* jac )
const
{
  Eigen::VectorXd dfdp;
  Eigen::MatrixXd dxdp, dufdp, duxdp;
  if( !jacobian( dfdp, dxdp, dufdp, duxdp ) ) return false;
  for( size_t k=0; k<_nP; k++ ){ // adding 0 turns a negative zero into zero
    jac[k] = dfdp( k ) + 0.;
    for( size_t j=0; j<_nX; j++ ) jac[(1+j)*_nP+k]          = dxdp( j, k ) + 0.;
    for( size_t i=0; i<_nG; i++ ) jac[(1+_nX+i)*_nP+k]      = dufdp( i, k ) + 0.;
    for( size_t j=0; j<_nX; j++ ) jac[(1+_nX+_nG+j)*_nP+k]  = duxdp( j, k ) + 0.;
  }
  return true;
}

inline bool
NLPSENS::Linearization::tangent
( double const* d, double* out )
const
{
  Eigen::Map<Eigen::VectorXd const> dp( d, _nP );
  Eigen::VectorXd z;
  {
    std::lock_guard<std::mutex> lock( _mtx );
    z = _solve( -( _B * dp ) );
  }
  if( !z.allFinite() ) return false;
  Eigen::VectorXd const dx = z.head( _nX ), du = z.tail( _nG );
  Eigen::VectorXd const dux = _dux( dx, du, dp );
  out[0] = _Lp.dot( dp ) + 0.;
  for( size_t j=0; j<_nX; j++ ) out[1+j]          = dx( j ) + 0.;
  for( size_t i=0; i<_nG; i++ ) out[1+_nX+i]      = du( i ) + 0.;
  for( size_t j=0; j<_nX; j++ ) out[1+_nX+_nG+j]  = dux( j ) + 0.;
  return true;
}

inline bool
NLPSENS::Linearization::adjoint
( double const* w, double* out )
const
{
  // weights of the point and of the constraint multipliers, those of the bound multipliers
  // included: dux = Mx dx + Mp dp + Mu duf
  Eigen::Map<Eigen::VectorXd const> wx( w+1, _nX ), wu( w+1+_nX, _nG ), wb( w+1+_nX+_nG, _nX );
  Eigen::VectorXd a( _nX+_nG );
  a.head( _nX ) = wx + _Mx.transpose() * wb;
  if( _nG ) a.tail( _nG ) = wu + _Mu.transpose() * wb;
  // the point and the multipliers are S dp with S = -K^{-1} B: their weighted sum a^T S dp is
  // -(K^{-T} a)^T B dp
  Eigen::VectorXd v;
  {
    std::lock_guard<std::mutex> lock( _mtx );
    v = _solveT( a );
  }
  if( !v.allFinite() ) return false;
  Eigen::VectorXd const g = w[0] * _Lp - _B.transpose() * v + _Mp.transpose() * wb;
  for( size_t i=0; i<_nP; i++ ) out[i] = g( i ) + 0.;
  return true;
}

} // end namespace mc

#endif
