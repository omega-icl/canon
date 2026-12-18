// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MINLPREF Reformulating Factorable Mixed-Integer Nonlinear Programs using MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

Consider a nonlinear optimization problem in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,,
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, possibly nonlinear, real-valued functions; and \f$x_1, \ldots, x_n\f$ can be either continuous or integer decision variables. The class mc::MINLPREF enables reformulation of such (MI)NLP problems, both lifted and reduced-space formulations, using set arithmetics and optimization-based tools available in <A href="https://projects.coin-or.org/MCpp">MC++</A>.

\section sec_MINLPREF_bound How to Compute a Rigorous Bound on the Global Solution Value of my Optimization Model?

Consider the following MINLP model:
\f{align*}
  \min_{x,y}\ & -6x-y \\
  \text{s.t.} \ & 0.3(x-8)^2+0.04(y-6)^4+0.1\frac{{\rm e}^{2x}}{y^4} \leq 56 \\
                & \frac{1}{x}+\frac{1}{y}-\sqrt{x}\sqrt{y}+4 \leq 0 \\
                & 2x-5y+1 \leq 0 \\
  & 1 \leq x \leq 20\\
  & 1 \leq y \leq 20,\ y\in\mathbb{Z}
\f}

Start by instantiating an mc::MINLPBND class object, which is defined in the header file <tt>minlpbnd.hpp</tt>:

\code
  mc::MINLPBND MINLP;
\endcode

Next, set the variables and objective/constraint functions after creating a DAG of the problem: 

\code
  mc::FFGraph DAG;
  const unsigned NP = 2; mc::FFVar P[NP];
  for( unsigned i=0; i<NP; i++ ) P[i].set( &DAG );

  MINLP.set_dag( &DAG );
  MINLP.add_var( P[0], 1, 20, 0 );
  MINLP.add_var( P[1], 1, 20, 1 );
  MINLP.set_obj( mc::BASE_NLP::MIN, -6*P[0]-P[1] );
  MINLP.add_ctr( mc::BASE_NLP::LE, 0.3*pow(P[0]-8,2)+0.04*pow(P[1]-6,4)+0.1*exp(2*P[0])/pow(P[1],4)-56 );
  MINLP.add_ctr( mc::BASE_NLP::LE, 1/P[0]+1/P[1]-sqrt(P[0])*sqrt(P[1])+4 );
  MINLP.add_ctr( mc::BASE_NLP::LE, 2*P[0]-5*P[1]+1 );
\endcode

Finally, set up the MINLP model relaxation and solve it using:

\code
  MINLP.setup();
  switch( MINLP.relax() ){
    case mc::MIPSLV_GUROBI<I>::OPTIMAL:
      std::cout << std::endl
                <<"MINLP relaxation bound: " << MINLP.solver()->get_objective() << std::endl;
      for( unsigned i=0; i<NP; i++ ) 
        std::cout << "  " << P[i] << " = " << MINLP.solver()->get_variable( P[i] ) << std::endl;
      MINLP.stats.display();
      break;
    default:
      std::cout << "MINLP relaxation was unsuccessful" << std::endl;
      break;
  }
\endcode

The return value of mc::MINLPBND is per the enumeration mc::MIPSLV_GUROBI<I>::STATUS. The following result is displayed (with the option mc::MINLPBND::Options::MIPSLV::DISPLEVEL defaulting to 1):

\verbatim
#              |  VARIABLES      FUNCTIONS
# -------------+---------------------------
#  LINEAR      |         0              2
#  QUADRATIC   |         0              0
#  POLYNOMIAL  |         0              0
#  GENERAL     |         2              2

MINLP relaxation bound: -63.9709
  X0 = 8.82848
  X1 = 11

#  WALL-CLOCK TIMES
#  CTR PROPAG:       0.00 SEC
#  POL IMAGE:        0.00 SEC
#  MIP SETUP:        0.00 SEC
#  MIP SOLVE:        0.00 SEC, 1 PROBLEMS
\endverbatim

Other options can be modified to tailor the relaxations, tune the MIP solver, set a maximum CPU time, etc. These options can be modified through the public member mc::MINLPREF::options.
*/

//- Enable RLT cuts in addition to quadratization

#ifndef CANON__MINLPREF_HPP
#define CANON__MINLPREF_HPP

#include <stdexcept>
#include <chrono>
#include <functional>
#include <sstream>
#include <cmath>
#include <limits>

#include "ffdagext.hpp"
#include "squadopt.hpp"
#include "selim.hpp"
#include "sred.hpp"

#include "base_nlp.hpp"
#include "aebnd.hpp"
#include "gamswriter.hpp"
#include "reader.hpp"

//#undef CANON__MINLPREF_DEBUG
//#define CANON__MINLPREF_DEBUG_LIFT

namespace mc
{

//! @brief C++ base class for reformulation of factorable MINLP using MC++
////////////////////////////////////////////////////////////////////////
//! mc::MINLPREF is a C++ class for reformulation of factorable MINLP
//! using MC++
////////////////////////////////////////////////////////////////////////
template < typename T >
class MINLPREF
: protected virtual  ModelReader,
  public virtual     BASE_NLP
{
public:

  typedef SMon< unsigned, std::less<unsigned> > t_mon;
  typedef lt_SMon< std::less<unsigned> > lt_mon;
  typedef SPoly< unsigned, std::less<unsigned> > t_poly;
  typedef std::map< t_mon, double, lt_mon > map_poly;
  typedef std::pair< t_mon const*, t_mon const* > t_prodmon;

  typedef SQuadOpt< unsigned, std::less<unsigned> > t_quad;
  typedef lt_SQuad< std::less<unsigned> > lt_quad;

  typedef SMon< mc::FFVar const*, mc::lt_FFVar > t_ffmon;
  typedef lt_pSMon< mc::lt_FFVar > lt_ffmon;
  typedef SPoly< mc::FFVar const*, mc::lt_FFVar > t_ffpoly;
  typedef SRed< mc::FFVar const*, mc::lt_FFVar > t_red;

  typedef SLiftEnv    t_lift;
  typedef FFDAGEXT<T> t_dagext;
  typedef SElimEnv    t_elim;
  typedef AEBND<T>    t_aebnd;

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

  // Do not use BASE_NLP::_dag since redefined locally
  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varlm;
  using BASE_NLP::_varub;
  using BASE_NLP::_varum;
  using BASE_NLP::_par;
  using BASE_NLP::_obj;
  using BASE_NLP::_ctr;
  using BASE_NLP::_nco;

protected:

  //! @brief local copy of DAG (overides BASE_NLP::_dag)
  FFGraph*                    _dag;

  //! @brief environment for expression elimination
  t_elim                      _SEenv;
  //! @brief environment for expression lift
  t_lift                      _SLenv;
  //! @brief environment for sparse quadratic form
  t_quad                      _SQenv;
  //! @brief environment for redundant constraints
  t_red                       _SRenv;
  //! @brief environment for algebraic equation bounding
  t_aebnd                     _AEBND;

  //! @brief number of parameters in model
  unsigned                    _nP;
  //! @brief vector of parameters in DAG
  std::vector<FFVar>          _Pvar;
  //! @brief vector of parameter dependencies
  std::vector<FFDep>          _Pdep;
  //! @brief vector of parameter values
  std::vector<double>         _Pval;
  //! @brief vector of parameter bounds
  std::vector<T>              _Pbnd;

  //! @brief number of decision variables in model after reformulation
  unsigned                    _nX;
  //! @brief number of original decision variables in model (excl. multipliers)
  unsigned                    _nX0;
  //! @brief number of decision variables in model before reformulation
  unsigned                    _nX1;
  //! @brief vector of decision variables in DAG
  std::vector<FFVar>          _Xvar;
  //! @brief vector of decision variables dependencies
  std::vector<FFDep>          _Xdep;
  //! @brief vector of decision variable levels (size _nX0)
  std::vector<double>         _Xini;
  //! @brief vector of decision variable lower bounds
  std::vector<double>         _Xlow;
  //! @brief vector of decision variable upper bounds
  std::vector<double>         _Xupp;
  //! @brief vector of variable bounds
  std::vector<T>              _Xbnd;
  //! @brief vector of decision variable types
  std::vector<unsigned>       _Xtyp;
  //! @brief subset of variables in linear expressions
  std::set<unsigned>          _Xlin;
  //! @brief subset of variables in quadratic expressions
  std::set<unsigned>          _Xquad;
  //! @brief subset of variables in polynomial expressions
  std::set<unsigned>          _Xpol;
  //! @brief subset of variables in general expressions
  std::set<unsigned>          _Xgal;
  //! @brief objective variable
  //FFVar                     _Xobj;
  //! @brief Map of lifted variables and corresponding expressions in terms of original variables
  std::map< unsigned, FFVar > _Xlift;
  //! @brief Map of eliminated variables and corresponding expressions in terms of original variables
  std::map< unsigned, FFVar > _Xelim;
  //! @brief Set of reduced-space variables (complement to _Xelim)
  std::set< unsigned >        _Xred;

  //! @brief number of functions (objective and constraints) in model
  unsigned                    _nF;
  //! @brief vector of functions in DAG
  std::vector<FFVar>          _Fvar;  
  //! @brief vector of functions dependencies
  std::vector<FFDep>          _Fdep;
  //! @brief vector of function lower bounds
  std::vector<double>         _Flow;
  //! @brief vector of function upper bounds
  std::vector<double>         _Fupp;
  //! @brief vector of function bounds
  std::vector<T>              _Fbnd;
  //! @brief vector of function subgraphs
  std::vector<FFSubgraph>     _Fops;
  //! @brief all function subgraphs
  FFSubgraph                  _Fallops;
  //! @brief subset of linear functions
  std::set<unsigned>          _Flin;
  //! @brief subset of quadratic functions
  std::set<unsigned>          _Fquad;
  //! @brief subset of polynomial functions
  std::set<unsigned>          _Fpol;
  //! @brief subset of general functions
  std::set<unsigned>          _Fgal;
  //! @brief subset of nonlinear functions
  std::set<unsigned>          _Fnlin;
  //! @brief subset of equality-constrained functions
  std::set<unsigned>          _Fctreq;
  //! @brief functions whose quadratic forms are in _SQenv, in the order of _SQenv.MatFct()
  std::set<unsigned>          _Fsquad;
  
  //! @brief Interval representation of 'unbounded' variables
  T                           _IINF;
  //! @brief Storage vector for constraint propagation in interval arithmetic
  std::vector<T>              _CPbnd;
  //! @brief Storage vector for interval arithmetic
  std::vector<T>              _Iwk;
  //! @brief Storage vector for real arithmetic
  std::vector<double>         _dwk;

  //! @brief Worst dependence type in participating expressions
  FFDep::TYPE                 _pbclass;
  //! @brief Flag for setup function
  bool                        _issetup;
  //! @brief Flag for MIP problem
  bool                        _ismip;
  //! @brief Flag indicating subgraphs needing updating
  bool                        _sgupdt;
  //! @brief Direction of optimization (-1: MIN, 0: FEAS; 1: MAX)
  int                         _objsense;

  //! @brief independent indices in elimination
  std::vector<unsigned>       _ndxIndep;
  //! @brief dependent and constraint indices in elimination
  std::vector<std::pair<unsigned,unsigned>> _ndxDep;
  //! @brief Storage vector for independent variables in elimination
  std::vector<T>              _bndIndep;
  //! @brief Storage vector for dependent variables in elimination
  std::vector<T>              _bndDep;
  
  //! @brief Storage vector for polynomial variables in flattening
  std::vector<t_ffpoly>       _SPXvar;
  //! @brief Storage vector for polynomial functions in flattening
  std::vector<t_ffpoly>       _SPFvar;
  //! @brief Status of the triangular system in _AEBND after the last search for invertible constraints
  typename t_aebnd::STATUS    _AEstat;

public:

  //! @brief Constructor
  MINLPREF
    ()
    : _dag( nullptr ),
      _nP( 0 ),
      _nX( 0 ),
      _nX0( 0 ),
      _nX1( 0 ),
      _nF( 0 ),
      _issetup( false ),
      _AEstat( t_aebnd::FAILURE )
    {}

  //! @brief Destructor
  virtual ~MINLPREF
    ()
    {
      // Release the MIP solvers (e.g. their licence) of the reformulation environments first
      _SEenv.release_mip();
      _SQenv.release_mip();
      _SRenv.release_mip();
      delete _dag;
    }

  //! @brief Deep-copy current reformulated MINLP state from another MINLPREF
  void deep_copy_from
    ( MINLPREF<T> const& src, std::ostream& os=std::cout );

  //! @brief MINLPREF options
  struct Options
  {
    //! @brief Reset options
    void reset
      ()
      {
        CPMAX                  = 20;
        CPTHRES                = 1e-10;

        NCOCUTS                = false;
        NCOADIFF               = FSA;

        TIMELIMIT              = 6e2;
        DISPLEVEL              = 1;

        ELIMDISCR              = false;
        ELIMGSBND              = false;
        ELIMLINCTR             = false;
        ELIMLINPREF            = true;
        ELIMMAXDIAM            = 1e10;
        ELIMVARKEEP.clear();
        SELIM.reset();
        SELIM.MIPSLV.DISPLEVEL = 0;
        SELIM.MIPSLV.TIMELIMIT = TIMELIMIT;
        OPELIM.reset();

        SLIFT.reset();
        SLIFT.LIFTDIV          = 0;
        SLIFT.LIFTIPOW         = 0;
        SLIFT.KEEPFACT         = 1;
        AUXINT                 = false;

        POLY.reset();
        POLY.SQUAD.MIPSLV.TIMELIMIT = TIMELIMIT;

        REDELIM                = false;
        REDDIVCHK              = true;
        SRED.reset();
        SRED.ORDER             = 1;
        SRED.DISPLEVEL         = 0;
        SRED.MIPSLV.DISPLEVEL  = 0;
        SRED.MIPSLV.TIMELIMIT  = TIMELIMIT;
        SRED.TIMELIMIT         = TIMELIMIT;

        AEBND                  = typename t_aebnd::Options();
        AEBND.BOUNDER          = t_aebnd::Options::ALGORITHM::GS;
        AEBND.BLKDEC           = t_aebnd::Options::DECOMPOSITION::RECUR;
        AEBND.DISPLEVEL        = 0;
      }

    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Assignment operator
    Options& operator=
      ( Options const& opt )
      {
        CPMAX         = opt.CPMAX;
        CPTHRES       = opt.CPTHRES;
        ELIMDISCR     = opt.ELIMDISCR;
        ELIMLINCTR    = opt.ELIMLINCTR;
        ELIMLINPREF   = opt.ELIMLINPREF;
        ELIMGSBND     = opt.ELIMGSBND;
        ELIMMAXDIAM   = opt.ELIMMAXDIAM;
        ELIMVARKEEP   = opt.ELIMVARKEEP;
        REDELIM       = opt.REDELIM;
        REDDIVCHK     = opt.REDDIVCHK;
        NCOCUTS       = opt.NCOCUTS;
        NCOADIFF      = opt.NCOADIFF;
        TIMELIMIT     = opt.TIMELIMIT;
        DISPLEVEL     = opt.DISPLEVEL;
        SELIM         = opt.SELIM;
        OPELIM        = opt.OPELIM;
        SLIFT         = opt.SLIFT;
        AUXINT        = opt.AUXINT;
        POLY          = opt.POLY;
        SRED          = opt.SRED;
        AEBND         = opt.AEBND;
        return *this ;
      }

    //! @brief Sensitivity strategy
    enum SENS{
      FSA=0,      //!< Forward sensitivity analysis
      ASA         //!< Adjoint sensitivity analysis
    };

    //! @brief Options of a relaxation of polynomials as quadratic forms in a vector of monomials (mc::SQuad), with the names of mc::FFSPoly::Options: the part that the polynomial functions of the model (POLY) and the polynomial parts of the Chebyshev models (mc::MINLPBND::Options::SCPOLY) have in common
    struct POLYREL
    {
      //! @brief Reset options
      void reset
        ()
        {
          SQUAD.reset();
          DCCUTS     = 0;
          DCTOL      = 1e-12;
          DCMAXRATIO = 1e1;
          PSDCUTS    = 0;
        }

      //! @brief Constructor
      POLYREL()
        { reset(); }

      //! @brief Options of the decomposition into quadratic forms (mc::SQuadOpt::Options: BASIS, ORDER, PREPROC, REDUC, ...; MIPSLV for its optimization)
      typename t_quad::Options SQUAD;
      //! @brief Cuts of the quadratic forms. 0: the products of two monomials separately; 1: each separable part of a form with several terms decomposed, by the eigenvalues of its matrix, into a combination of squares of linear terms in the monomials (difference of convex terms), in place of its separate products; 2: both [Default: 0]
      unsigned DCCUTS;
      //! @brief Relative tolerance on the eigenvalues in the DC cuts: an eigen-term whose eigenvalue is smaller in magnitude than this tolerance times the largest eigenvalue magnitude of its quadratic form is not given an auxiliary variable and cuts for its square; the range of the term goes into the right-hand side of the DC cut instead, which remains valid. All the eigen-terms are kept with 0 [Default: 1e-12]
      double DCTOL;
      //! @brief Maximal width of the terms of the DC cuts relative to the quadratic form: a quadratic form gets no DC cuts if one of its retained eigen-terms, its eigenvalue times its square, varies over a range wider than this ratio times the range of the form. Such a decomposition cancels out widely varying terms: its cuts are hardly tighter than the bounds of the form, while their auxiliary variables, with ranges up to the square of those of the monomials, make the relaxation badly scaled. No limit with BASE_OPT::INF [Default: 10]
      double DCMAXRATIO;
      //! @brief Positive semi-definite conditions on the vector of monomials, as cuts. 0: none; 1: on pairs of monomials (2-by-2); >1: on triplets too (3-by-3) [Default: 0]
      unsigned PSDCUTS;
    };

    //! @brief Options for the polynomial functions of the model: their quadratisation (quadratize_polynomial_functions) and the cuts of their quadratic forms (relaxation DRLQ of mc::MINLPBND)
    struct POLY_OPTIONS
    : public POLYREL
    {
      //! @brief Reset options
      void reset
        ()
        {
          POLYREL::reset();
          this->SQUAD.BASIS            = t_quad::Options::MONOM;
          this->SQUAD.ORDER            = t_quad::Options::INC;
          this->SQUAD.REDUC            = 0;
          this->SQUAD.MIPSLV.DISPLEVEL = 0;
          SQUADOPTIM                   = false;
        }

      //! @brief Constructor
      POLY_OPTIONS()
        { reset(); }

      //! @brief Whether to minimize the number of auxiliary monomials of the quadratisation with a MIP (mc::SQuadOpt::optimize, solver in SQUAD.MIPSLV) [Default: false]
      bool SQUADOPTIM;
    };

    //! @brief Maximum rounds of constraint propagation
    unsigned CPMAX;
    //! @brief Threshold for repeating constraint propagation (minimum relative reduction in any variable)
    double CPTHRES;
    //! @brief Whether to include discrete (binary/integer) variables in elimination search
    bool ELIMDISCR;
    //! @brief Whether to include linear constraints in reduced-space subexpressions
    bool ELIMLINCTR;
    //! @brief Whether to prefer, among the eliminations of as many variables, the variables that participate linearly in all the functions of the model (objective and constraints), and their elimination through linear equality constraints. The eliminations are selected by a single MIP (see mc::SElimEnv) that maximizes the number of variables eliminated first; the preference only decides between selections of the same size, through a variable weight slightly below one for a variable that is nonlinear in some function and a small penalty for each nonlinear equality constraint used. A linear substitution leaves the nonlinear terms of the model as they are, whereas a variable that enters nonlinear terms is replaced there by an expression in several variables, and a variable eliminated through a nonlinear constraint brings nonlinear terms wherever it appears; both weaken the relaxations of a reduced-space search and add variables to branch on. Without this preference, the choice among selections of the same size is left to the MIP solver and may differ from one solver to another
    bool ELIMLINPREF;
    //! @brief Whether to bound eliminated variables and check invertibility using interval Gauss-Siedel method. A variable is eliminated only if its inverted constraint has a unique solution over the variable ranges; this refuses the inverses that are not unique, and those through a divider whose range contains zero (e.g. p = (3A+B)/(Px+Py) with Px, Py >= 0), which would lose the points where the divider vanishes and whose relaxation fails in every box that holds them. The expression of the eliminated variable must also be defined over the variable ranges: an inverse through an operation whose argument can leave its domain there -- the square root of an expression that can be negative -- is refused
    bool ELIMGSBND;
    //! @brief Widest range of a variable in the functions held by the reduced-space operation, for an elimination to be made. The operation is relaxed from the ranges of its variables -- with McCormick relaxations (OPELIM.RELAX), by cuts at the mid-point of the ranges -- whereas a variable in a linear term of the full-space model needs no range: with a range that is unbounded, or so wide that the mid-point takes up the digits of the cuts, the constants of the cuts are lost to rounding and the cuts are not valid. With a wider range, no variable is eliminated and the model is unchanged. No test where the operation is relaxed by interval bounds or through its expression tree only (INT, AUX)
    double ELIMMAXDIAM;
    //! @brief Set of DAG variable names to exclude from elimination
    std::set<std::string> ELIMVARKEEP;
    //! @brief Whether to eliminate monomials through exact linearization from reduction constraints
    bool REDELIM;
    //! @brief Whether to exclude the variables whose range contains zero from the dividers in the search for reduction constraints, when divisions are enabled with SRED.NODIV false. A reduction constraint obtained with a division is only implied by the constraints where the divider does not vanish; without this check, the solutions where a divider is zero may be lost. The range of a variable is given by its bounds, tightened by the last bound propagation if any
    bool REDDIVCHK;
    //! @brief Whether to add NCO cuts
    bool NCOCUTS;
    //! @brief NCO method
    unsigned NCOADIFF;
    //! @brief Maximum run time (seconds). The MIPs of the reformulations -- selection of the eliminations (SELIM), optimisation of the quadratic forms (POLY.SQUAD), search for reduction constraints (SRED) -- run in the time left, within their own limit <tt>MIPSLV.TIMELIMIT</tt>: such a MIP can find its selection long before proving it optimal, and returns the best one found at its limit
    double TIMELIMIT;
    //! @brief Display level for solver
    int DISPLEVEL;
    //! @brief SElimEnv options for variable elimination
    typename t_elim::Options SELIM;
    //! @brief FFDAGEXT options for reduced-space relaxation
    typename t_dagext::Options OPELIM;
    //! @brief SLiftEnv options for expression lifting
    typename t_lift::Options SLIFT;
    //! @brief Whether the auxiliary variables of the reformulations -- lifting (lift_polynomial_subexpressions), quadratisation (quadratize_polynomial_functions), monomials linearised from the reduction constraints (REDELIM) -- are integer when they stand for a polynomial with integer coefficients in integer variables, a product of binary or integer variables say: a MIP solver may then linearise their products exactly, as Gurobi does for the products of binary variables [Default: false]
    bool AUXINT;
    //! @brief Options for the polynomial functions of the model: quadratisation (POLY.SQUAD, incl. the basis of the forms POLY.SQUAD.BASIS, in the model variables; POLY.SQUADOPTIM) and cuts of the quadratic forms (POLY.DCCUTS, POLY.DCTOL, POLY.DCMAXRATIO, POLY.PSDCUTS)
    POLY_OPTIONS POLY;
    //! @brief RLTRed options for reduced RLT search
    typename t_red::Options  SRED;
    //! @brief AEBND options for implicit equation bounds
    typename t_aebnd::Options AEBND;

    //! @brief Display
    void display
      ( std::ostream&out=std::cout ) const;
  } options;

  //! @brief MINLPREF exceptions
  class Exceptions
  {
  public:
    //! @brief Enumeration type for exception handling
    enum TYPE{
      MULTOBJ=1,	//!< Optimization problem may not have more than one objective functions
      SETUP,		//!< Incomplete setup before a solve
      PARAM,	        //!< Undefined parameter values
      OPTION,		//!< Setting of the options that is refused
      INTERN=-33	//!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>, with an optional message
    Exceptions( TYPE ierr, std::string const& msg="" ) : _ierr( ierr ), _msg( msg ){}
    //! @brief Inline function returning the error flag
    int ierr(){ return _ierr; }
    //! @brief Inline function returning the error description
    std::string what(){
      switch( _ierr ){
      case MULTOBJ:
        return "MINLPREF::Exceptions  Model with multiple objectives not allowed";
      case SETUP:
        return "MINLPREF::Exceptions  Incomplete setup before a solve";
      case PARAM:
        return "MINLPREF::Exceptions  Undefined parameter values";
      case OPTION:
        return "MINLPREF::Exceptions  Setting of the options that is refused" + ( _msg.empty()? "": ": " + _msg );
      case INTERN: default:
        return "MINLPREF::Exceptions  Internal error";
      }
    }
  private:
    TYPE _ierr;
    std::string _msg;
  };

  //! @brief Setup optimization model before bounding
  void setup
    ( std::ostream& os=std::cout );

  //! @brief Get problem class - i.e. worst dependence type in relaxed subproblem
  FFDep::TYPE problem_class 
    ()
    const
    { return _pbclass; }

  //! @brief Whether the functions of the reformulated model hold an mc::FFDAGEXT operation: in the model as it was given, or after eliminate_invertible_constraints, which holds the functions of the reduced model in one. The relaxation of such an operation depends on the ranges of its operands only: breakpoints do not refine it
  bool contains_dagext
    ()
    const
    { if( !_issetup ) throw Exceptions( Exceptions::SETUP );
      for( auto const& Op : _dag->subgraph( _Fvar ).l_op )
        if( Op->type == FFOp::EXTERN && dynamic_cast<t_dagext const*>( Op ) ) return true;
      return false; }

  //! @brief Get pointer to DAG
  FFGraph* dag
    ()
    const
    { return _dag; }

  //! @brief Get vector of all variables
  std::vector<FFVar> const& variables
    ()
    const
    { return _Xvar; }

  //! @brief Get the types of all variables (0: continuous; 1: integer), in the order of variables()
  std::vector<unsigned> const& variable_types
    ()
    const
    { return _Xtyp; }

  //! @brief Get map of lifted variables
  std::map<unsigned,FFVar> const& lifted_variables
    ()
    const
    { return _Xlift; }

  //! @brief Get set of eliminated variables
  std::map<unsigned,FFVar> const& eliminated_variables
    ()
    const
    { return _Xelim; }

  //! @brief Get set of reduced-space variables: the variables that remain after eliminate_invertible_constraints (complement of the eliminated variables); empty before an elimination
  std::set<unsigned> const& reduced_variables
    ()
    const
    { return _Xred; }

  //! @brief Get set of the variables on which every function of the current model depends at most linearly -- in no nonlinear operation (indices in variables)
  std::set<unsigned> const& linear_variables
    ()
    const
    { return _Xlin; }

  //! @brief Get set of the variables in no nonlinear operation that no constraint ties to a variable in a nonlinear operation: they are in no constraint that depends on such a variable, the objective aside (indices in variables)
  std::set<unsigned> untied_linear_variables
    ()
    const;

  //! @brief Get the invertible constraints selected by the last call of eliminate_invertible_constraints: pairs of a variable and of the function through which it can be eliminated (indices in the variables and in the functions at that call), in the order of elimination. With options.ELIMGSBND, an elimination whose inverse is not proven unique is refused afterwards: the variables eliminated are those of eliminated_variables
  std::vector<std::pair<unsigned,unsigned>> const& invertible_constraints
    ()
    const
    { return _ndxDep; }

  //! @brief Get vector of all functions
  std::vector<FFVar> const& functions
    ()
    const
    { return _Fvar; }

  //! @brief Get vector of parameters in the DAG of the reformulated model, which the functions and the expressions of the lifted variables may depend on
  std::vector<FFVar> const& parameters
    ()
    const
    { return _Pvar; }

  //! @brief Get vector of initial variable values
  std::vector<double> const& variable_initials
    ()
    const
    { return _Xini; }

  //! @brief Update variable initial values
  //bool update_initials
  //  ( double const* Xini, std::ostream& os );

  //! @brief Update constant parameter values in model
  void update_parameters
    ( double const* Pval );

  //! @brief Get vector of variable bounds
  std::vector<T> const& variable_bounds
    ()
    const
    { return _Xbnd; }

  //! @brief Get vector of function bounds
  std::vector<T> const& function_bounds
    ()
    const
    { return _Fbnd; }

  //! @brief Get the lower end of the range each function is constrained to: -BASE_OPT::INF for the objective (function 0) and for a constraint without lower end
  std::vector<double> const& function_range_lower
    ()
    const
    { return _Flow; }

  //! @brief Get the upper end of the range each function is constrained to: BASE_OPT::INF for the objective (function 0) and for a constraint without upper end
  std::vector<double> const& function_range_upper
    ()
    const
    { return _Fupp; }

  //! @brief Widen the range each constraint function is held in by <a>tol</a> at each finite end (the objective, function 0, is left alone). An equality so widened is no longer used as one, e.g. for elimination or reduction constraints: widen after these
  void widen_function_ranges
    ( double const& tol )
    {
      for( unsigned j=1; j<_nF; j++ ){
        if( _Flow[j] > -0.999*BASE_OPT::INF ) _Flow[j] -= tol;
        if( _Fupp[j] <  0.999*BASE_OPT::INF ) _Fupp[j] += tol;
        if( j < _Fbnd.size() ) _Fbnd[j] = T( _Flow[j], _Fupp[j] );
      }
      _sgupdt = true;
    }

  //! @brief Update variable and function bounds
  bool update_bounds
    ( T const* X=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      bool const resetbnd=true, std::ostream& os=std::cout );

  //! @brief Propagate bounds, starting with variable subdomain <a>X</a>, for the incumbent value <a>Finc</a>, and using the options specified in <a>MINLPREF::Options::CPMAX</a> and <a>MINLPREF::Options::CPTHRES</a> -- returns updated variable bounds <a>X</a>
  bool propagate_bounds
    ( T const* X=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      const bool resetbnd=true, std::ostream& os=std::cout );

  //! @brief Lift polynomial subexpressions in cost and constraints
  bool lift_polynomial_subexpressions
    ( bool const add2dag, std::ostream& os=std::cout );

  //! @brief Flatten linear cost and constraint functions. In this and the next two methods, parameters are treated like coefficients: a function is expanded in the variables, with coefficients that are polynomials in the parameters. A function that is not polynomial in the parameters is left as it is. With <a>add2dag</a>, the flattened functions replace those of the model, in the bound propagation and the relaxations too. Returns false if no function was flattened
  bool flatten_linear_functions
    ( bool const add2dag );

  //! @brief Flatten quadratic cost and constraint functions
  bool flatten_quadratic_functions
    ( bool const add2dag );

  //! @brief Flatten polynomial cost and constraint functions
  bool flatten_polynomial_functions
    ( bool const add2dag );

  //! @brief Quadratize polynomial subexpressions in cost and constraints. Parameters are treated like coefficients (see mc::SQuad::set_parameter): they give rise to no auxiliary variable, and the quadratic reformulation holds for all their values. A function that is not polynomial in the parameters is left as it is
  bool quadratize_polynomial_functions
    ( bool const add2dag, std::ostream& os=std::cout );

  //! @brief Append reduction polynomial constraints. Parameters are treated like coefficients (see mc::SRed::set_parameter): the reduction constraints hold for all their values and may have coefficients that depend on them
  bool append_reduction_constraints
    ( bool const add2dag, std::ostream& os=std::cout );

  //! @brief Detect and eliminate variables from invertible equality constraints. Without <a>add2dag</a>, the eliminations are only searched for (see invertible_constraints) and the model is unchanged. Returns false if no invertible constraint is found or, with <a>add2dag</a>, if no variable is eliminated, in which case the model is unchanged too
  bool eliminate_invertible_constraints
    ( bool const add2dag, std::ostream& os=std::cout );

  //! @brief export reformulated optimization model to GAMS file
  bool export_model
    ( std::string const gmsfile, double const* Xinc=nullptr, std::ostream& os=std::cout );

protected:

  //! @brief Tighten bounds using constraint propagation
  int _propagate_bounds
    ();

  //! @brief MINLPBND computational statistics
  static struct Stats{
    //! @brief Get current time point
    static std::chrono::time_point<std::chrono::system_clock> start
      ()
      { return std::chrono::system_clock::now(); }
    //! @brief Get current time lapse with respect to start time point
    static std::chrono::microseconds walltime
      ( std::chrono::time_point<std::chrono::system_clock> const& start )
      { return std::chrono::duration_cast<std::chrono::microseconds>( std::chrono::system_clock::now() - start ); }    
    //! @brief Convert microsecond ticks to time
    static double to_time
      ( std::chrono::microseconds t )
      { return t.count() * 1e-6; }
  } stats;

  //! @brief Time point to enable TIMELIMIT option
  std::chrono::time_point<std::chrono::system_clock> _tstart;

  //! @brief Key of parameter <a>ip</a> in the polynomials in indexed variables passed to the quadratization, where the variables have their index in _Xvar: counted down from the largest index, so that it never collides with a variable added later
  static unsigned _parkey
    ( unsigned const ip )
    { return std::numeric_limits<unsigned>::max() - ip; }

  //! @brief DAG expression of the parameter monomial <a>parmon</a> of a quadratic form (see mc::SQuad::ParFct), in the keys of _parkey
  FFVar _parmon_expr
    ( t_mon const& parmon )
    const
    {
      FFVar expr( 1e0 );
      for( auto const& [key,ord] : parmon.expr )
        expr *= pow( _Pvar.at( std::numeric_limits<unsigned>::max() - key ), (int)ord );
      return expr;
    }

  //! @brief Value of the parameter monomial <a>parmon</a> of a quadratic form at the current parameter values
  double _parmon_value
    ( t_mon const& parmon )
    const
    {
      if( parmon.tord && _Pval.size() != _nP ) throw Exceptions( Exceptions::PARAM );
      double val = 1e0;
      for( auto const& [key,ord] : parmon.expr )
        val *= std::pow( _Pval.at( std::numeric_limits<unsigned>::max() - key ), (int)ord );
      return val;
    }

private:

  //! @brief Update MINLPREF options
  virtual void _update_options
    ()
    {};

  //! @brief Set linear/nonlinear participating variables in functions
  void _update_model
    ();

  //! @brief Display model information
  void _display_model
    ( std::ostream& os = std::cout );

  //! @brief Set optimality cuts in original DAG
  bool _set_optimality_cuts
    ( std::vector<FFVar>& Xvar, std::vector<FFVar>& Fvar, std::ostream& os = std::cout);

  //! @brief Set dependencies in functions
  void _set_dependencies
    ();

  //! @brief Set linear/nonlinear participating variables in functions
  void _set_variable_class
    ();

  //! @brief Set linear/polynomial/nonlinear participating functions
  void _set_function_class
    ();

  //! @brief Set subgraphs for participating functions
  void _set_subgraph
    ( std::ostream& os = std::cout );

  //! @brief Flatten subset of functions in DAG: the functions <a>Fndx</a> are expanded as sparse polynomials in the variables and the parameters (_SPFvar), where the parameters end up in the coefficients, and substituted in the DAG if <a>add2dag</a>. A function that is not polynomial, e.g. in the parameters, is left as it is. Returns false if no function could be flattened; the functions flattened are returned in <a>Fdone</a> if given
  bool _flatten_functions
    ( std::set<unsigned> const& Fndx, bool const add2dag, std::set<unsigned>* Fdone=nullptr );

  //! @brief Create DAG variable for given sparse polynomial
  FFVar _insert_ffpol
    ( t_ffpoly const& pol )
    const;
    
  //! @brief Create DAG variable and auxiliary for given high-order monomial 
  std::pair< FFVar const*, FFVar const* > _insert_ffmon
    ( t_ffmon const& mon, int const BASIS, bool const noaux=false )
    const;

  //! @brief Create DAG variable for given quadratic form
  FFVar _insert_quad
    ( t_quad::map_SQuad const& quad, std::map< t_mon, FFVar, lt_mon >& mapmon )
    const;

  //! @brief Create DAG variable for given Chebyshev basis function 
  FFVar _insert_cheb
    ( FFVar const& x, const unsigned n )
    const;
    
  //! @brief Create DAG variable and auxiliary for given high-order monomial 
  std::pair< FFVar const*, FFVar const* > _insert_mon
    ( t_mon const& mon, int const BASIS )
    const;

  //! @brief Whether the expression <a>expr</a> is a polynomial with integer coefficients in the
  //!        variables of _Xvar of integer type, which takes integer values only; <a>SPX</a> holds the
  //!        variables of _Xvar as sparse polynomials, extended to the size of _Xvar on each call
  bool _integer_valued
    ( FFVar const& expr, std::vector<t_ffpoly>& SPX ) const;

  //! @brief Create DAG expression of given high-order monomial
  FFVar const* _insert_monexpr
    ( t_mon const& mon, int const BASIS )
    const;

  //! @brief Terms of a quadratic form in DAG variables: coefficients by pair of variables (the second one void in a linear term)
  typedef std::map< std::pair<FFVar::pt_idVar,FFVar::pt_idVar>, double > t_quadterms;

  //! @brief Terms <a>terms</a> and constant <a>cst</a> of the quadratic form <a>quad</a> once its monomials are replaced by the DAG variables in <a>mapmon</a>, without the terms that cancel out -- returns false if a monomial is not in <a>mapmon</a>
  bool _terms_quad
    ( t_quad::map_SQuad const& quad, std::map< t_mon, FFVar, lt_mon > const& mapmon,
      t_quadterms& terms, double& cst )
    const;

  //! @brief Search for invertible equality constraints and form correspond triangular constraint subsystem
  void _search_invertible_constraints
    ( std::ostream& os );

  //! @brief Bound dependent variables of invertible equality constraints using Gauss-Siedel interval methods
  bool _bound_invertible_constraints
    ();

  //! @brief Search for reduction polynomial constraints and identify linearizable monomials
  unsigned _search_reduction_constraints
    ( std::set<unsigned> Ftpol, std::ostream& os );

  //! @brief Erase the functions with indices in <a>Fndx</a> (and their bounds), and update the
  //!        indices of quadratized functions accordingly
  void _erase_functions
    ( std::set<unsigned> const& Fndx );

protected:

  //! @brief Values of all variables (size _nX) at the point <a>X</a> of the original variables
  //!        (size _nX0), with the lifted variables computed from their expressions, the NCO
  //!        multipliers at zero, and the parameter values <a>P</a> if any; a lifted variable whose
  //!        expression cannot be evaluated at <a>X</a> is set to NaN
  std::vector<double> _lifted_values
    ( double const* X, double const* P=nullptr );

private:

  //! @brief Copy construction/assignment intentionally disabled; use deep_copy_from()
  MINLPREF
    ( MINLPREF<T> const& );
  MINLPREF<T>& operator=
    ( MINLPREF<T> const& );
};

//! @brief Timing functions (static member functions only; defined for the uses through the object)
template <typename T>
typename MINLPREF<T>::Stats MINLPREF<T>::stats;

template <typename T>
inline void
MINLPREF<T>::deep_copy_from
( MINLPREF<T> const& src, std::ostream& os )
{
  if( this == &src ) return;
  if( !src._issetup ) throw Exceptions( Exceptions::SETUP );
  
  options = src.options;

  // Original model specification (non-owning DAG pointer copied as-is)
  BASE_NLP::set( src );
  ModelReader::_varini = src.ModelReader::_varini;

  // Reset transient reformulation environments/caches
  _SEenv = t_elim();
  _SLenv = t_lift();
  _SQenv = src._SQenv; // copy of the quadratic forms, used by MINLPBND for DRLQ relaxations
  _SRenv = t_red();
  //_AEBND = t_aebnd();
  _SPXvar.clear();
  _SPFvar.clear();

  delete _dag;
  _dag = nullptr;

  _nP       = src._nP;
  _nX       = src._nX;
  _nX0      = src._nX0;
  _nX1      = src._nX1;
  _nF       = src._nF;
  _Pval     = src._Pval;
  _Pbnd     = src._Pbnd;
  _Xini     = src._Xini;
  _Xlow     = src._Xlow;
  _Xupp     = src._Xupp;
  _Xbnd     = src._Xbnd;
  _Xtyp     = src._Xtyp;
  _Xred     = src._Xred;
  _Flow     = src._Flow;
  _Fupp     = src._Fupp;
  _Fbnd     = src._Fbnd;
  _IINF     = src._IINF;
  _CPbnd    = src._CPbnd;
  _Iwk      = src._Iwk;
  _dwk      = src._dwk;
  _pbclass  = src._pbclass;
  _issetup  = src._issetup;
  _ismip    = src._ismip;
  _sgupdt   = true;
  _objsense = src._objsense;
  _ndxIndep = src._ndxIndep;
  _ndxDep   = src._ndxDep;
  _bndIndep = src._bndIndep;
  _bndDep   = src._bndDep;
  _tstart   = src._tstart;
  _AEstat   = src._AEstat;

  _Pvar.clear();
  _Xvar.clear();
  _Fvar.clear();
  _Pdep.clear();
  _Xdep.clear();
  _Fdep.clear();
  _Fops.clear();
  _Fallops = FFSubgraph();
  _Xlift.clear();
  _Xelim.clear();
  _Xlin.clear(); _Xquad.clear(); _Xpol.clear(); _Xgal.clear();
  _Flin.clear(); _Fquad.clear(); _Fpol.clear(); _Fgal.clear();
  _Fnlin.clear(); _Fctreq.clear();
  _Fsquad   = src._Fsquad;

  if( !src._dag )
    return;

  _dag = new FFGraph;

  if( _nP ){
    _Pvar.resize( _nP );
    _dag->insert( src._dag, _nP, src._Pvar.data(), _Pvar.data() );
  }
  if( _nX ){
    _Xvar.resize( _nX );
    _dag->insert( src._dag, _nX, src._Xvar.data(), _Xvar.data() );
  }
  if( _nF ){
    _Fvar.resize( _nF );
    _dag->insert( src._dag, _nF, src._Fvar.data(), _Fvar.data() );
  }

  for( auto const& it : src._Xlift ){
    FFVar Fi;
    _dag->insert( src._dag, 1, &it.second, &Fi );
    _Xlift.insert( std::make_pair( it.first, Fi ) );
  }

  for( auto const& it : src._Xelim ){
    FFVar Fi;
    _dag->insert( src._dag, 1, &it.second, &Fi );
    _Xelim.insert( std::make_pair( it.first, Fi ) );
  }

  _set_dependencies();
  _set_variable_class();
  _set_function_class();
  _set_subgraph( os );
  
  _issetup = true;
}

template <typename T>
inline void
MINLPREF<T>::setup
( std::ostream& os )
{
  _issetup = false;
  _IINF = BASE_OPT::INF * T(-1,1);
  _ismip = false;
  for( auto const& typ : _vartyp ){
    if( !typ ) continue;
    _ismip = true;
    break;
  }

  // full set of parameters
  std::vector<FFVar> Pvar = _par;

  // full set of decision variables
  std::vector<FFVar> Xvar = _var;
  _nX0 = Xvar.size();

  // full set of variable bounds and types
  _Xini = ModelReader::_varini;
  _Xlow = _varlb;
  _Xupp = _varub;
  _Xtyp = _vartyp;

  // full set of nonlinear functions (cost, constraints & equations)
  std::vector<FFVar> Fvar;
  _Flow.clear();
  _Fupp.clear();

  // cost function
  if( std::get<0>(_obj).size() > 1 ) throw Exceptions( Exceptions::MULTOBJ );
  _objsense = std::get<0>(_obj).size()? (std::get<0>(_obj)[0]==BASE_OPT::MIN? -1: 1): 0;
  std::get<0>(_obj).size()? Fvar.push_back( std::get<1>(_obj)[0] ): Fvar.push_back( 0 );
  _Flow.push_back( -BASE_OPT::INF );
  _Fupp.push_back(  BASE_OPT::INF );

  // constraints
  for( unsigned i=0; i<std::get<0>(_ctr).size(); i++ ){
    Fvar.push_back( std::get<1>(_ctr)[i] );
    switch( std::get<0>(_ctr)[i] ){
      case BASE_OPT::EQ: _Flow.push_back( 0. );             _Fupp.push_back( 0. );            break;
      case BASE_OPT::LE: _Flow.push_back( -BASE_OPT::INF ); _Fupp.push_back( 0. );            break;
      case BASE_OPT::GE: _Flow.push_back( 0. );             _Fupp.push_back( BASE_OPT::INF ); break;
    }
  }
 
  // set Fritz-John cuts and corresponding multipliers
  if( options.NCOCUTS ) _set_optimality_cuts( Xvar, Fvar, os );

  // local DAG copy
  if( _dag ) delete _dag;
  _dag = new FFGraph;
  _nP = Pvar.size(); _Pvar.resize( _nP );
  _dag->insert( BASE_NLP::_dag, _nP, Pvar.data(), _Pvar.data() );
  _nX = _nX1 = Xvar.size(); _Xvar.resize( _nX );
  _dag->insert( BASE_NLP::_dag, _nX, Xvar.data(), _Xvar.data() );
  _nF = Fvar.size(); _Fvar.resize( _nF );
  _dag->insert( BASE_NLP::_dag, _nF, Fvar.data(), _Fvar.data() );
#ifdef CANON__MINLPREF_DEBUG  
  _dag->output( _dag->subgraph( 1, _Fvar.data() ), " objective" );
#endif

  // Set default variable and function bounds
  _Xbnd.resize( _nX );
  for( unsigned i=0; i<_nX; i++ ) _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
  _Fbnd.resize( _nF );
  for( unsigned i=0; i<_nF; i++ ) _Fbnd[i] = T( _Flow[i], _Fupp[i] );

  // Identify variable and function sets and create subgraphs
  //_Xobj.set( _dag );
  _Xlift.clear();
  _Xelim.clear();
  _Xred.clear();
  _ndxDep.clear();
  _ndxIndep.clear();
  _Fsquad.clear();
  _SQenv.reset();
  _set_dependencies();
  _set_variable_class();
  _set_function_class();
  _sgupdt = true;

  //stats.reset();
  _issetup = true;
  if( options.DISPLEVEL ) _display_model( os );
  //std::cout << *_dag;
}

template <typename T>
inline
bool
MINLPREF<T>::_set_optimality_cuts
( std::vector<FFVar>& Xvar, std::vector<FFVar>& Fvar, std::ostream& os )
{
  if( options.DISPLEVEL )
    os << "# APPENDING FIRST-ORDER OPTIMALITY CONDITIONS" << std::endl;

  if( !BASE_NLP::set_nco( _Xtyp.data(), options.NCOADIFF==Options::ASA ) )
    return false;

  // cost multiplier
  Xvar.push_back( std::get<2>(_obj)[0] );
  _Xlow.push_back( 0. );
  _Xupp.push_back( 1. );
  _Xtyp.push_back( 0  );

  // constraint multipliers
  for( unsigned i=0; i<std::get<0>(_ctr).size(); ++i ){
    Xvar.push_back( std::get<2>(_ctr)[i] );
    _Xtyp.push_back( 0 ); // all constraint multipliers are continuous variables
    switch( std::get<0>(_ctr)[i] ){
      case BASE_OPT::LE:
      case BASE_OPT::GE: _Xlow.push_back(  0. ); _Xupp.push_back( 1. ); break;
      case BASE_OPT::EQ: _Xlow.push_back( -1. ); _Xupp.push_back( 1. ); break;
    }
  }

  // variable bound multipliers
  for( unsigned i=0; i<_nX0; i++ ){
    if( _Xtyp[i] ) continue;
    Xvar.push_back( _varlm[i] );
    Xvar.push_back( _varum[i] );
    _Xlow.insert( _Xlow.end(), 2, 0. );
    _Xupp.insert( _Xupp.end(), 2, 1. );
    _Xtyp.insert( _Xtyp.end(), 2, 0  );
  }
    
  // finally, Fritz-John cuts
  for( unsigned i=0; i<std::get<0>(_nco).size(); ++i ){
    Fvar.push_back( std::get<1>(_nco)[i] );
#ifdef CANON__MINLPREF_DEBUG_NCOCUTS
    BASE_NLP::_dag->output( BASE_NLP::_dag->subgraph( 1, &Fvar.back() ), " FOR NCO" );    
#endif
    switch( std::get<0>(_nco)[i] ){
      case BASE_OPT::EQ: _Flow.push_back( 0. );             _Fupp.push_back( 0. );            break;
      case BASE_OPT::LE: _Flow.push_back( -BASE_OPT::INF ); _Fupp.push_back( 0. );            break;
      case BASE_OPT::GE: _Flow.push_back( 0. );             _Fupp.push_back( BASE_OPT::INF ); break;
    }
  }
  return true;
}

template <typename T>
inline std::set<unsigned>
MINLPREF<T>::untied_linear_variables
()
const
{
  // Variables of the DAG by their index in the dependencies
  std::map<long,unsigned> ndx;
  for( unsigned i=0; i<_nX; i++ ) ndx[ (long)_Xvar[i].id().second ] = i;

  // A constraint that depends on a variable in a nonlinear operation ties all its variables
  std::set<unsigned> untied = _Xlin;
  std::vector<unsigned> vars;
  for( unsigned j=1; j<_nF && j<_Fdep.size(); j++ ){
    vars.clear();
    bool tie = false;
    for( auto const& [id,typ] : _Fdep[j].dep() ){
      auto itn = ndx.find( (long)id );
      if( itn == ndx.end() ) continue; // parameter
      vars.push_back( itn->second );
      if( !_Xlin.count( itn->second ) ) tie = true;
    }
    if( tie ) for( unsigned const i : vars ) untied.erase( i );
  }
  return untied;
}

template <typename T>
inline
void
MINLPREF<T>::_update_model
()
{
  // update variable and function size and type
  _nX = _Xvar.size();
  _nF = _Fvar.size();
  _set_dependencies();
  _set_variable_class();
  _set_function_class();
}

template <typename T>
inline
void
MINLPREF<T>::_display_model
( std::ostream& os )
{
  os << std::endl
     << "#              |  VARIABLES      FUNCTIONS" << std::endl << std::right
     << "# -------------+---------------------------" << std::endl
     << "#  LINEAR      | " << std::setw(9) << _Xlin.size()  << std::setw(15) << _Flin.size()  << std::endl
     << "#  QUADRATIC   | " << std::setw(9) << _Xquad.size() << std::setw(15) << _Fquad.size() << std::endl
     << "#  POLYNOMIAL  | " << std::setw(9) << _Xpol.size()  << std::setw(15) << _Fpol.size()  << std::endl
     << "#  GENERAL     | " << std::setw(9) << _Xgal.size()  << std::setw(15) << _Fgal.size()  << std::endl
     << std::endl;
}

template <typename T>
inline void
MINLPREF<T>::_set_dependencies
()
{
  if( _nP ) _Pdep.assign( _nP, 0. );
  else      _Pdep.clear();
  
   _Xdep.resize( _nX );
  for( unsigned i=0; i<_nX; ++i )
    _Xdep[i].indep( _Xvar[i].id().second );

  _Fdep.resize( _nF );
  for( unsigned i=0; i<_nF; i++ )
    if( _nP ) _dag->eval( 1, &_Fvar[i], &_Fdep[i], _nX, _Xvar.data(), _Xdep.data(), _nP, _Pvar.data(), _Pdep.data() );
    else      _dag->eval( 1, &_Fvar[i], &_Fdep[i], _nX, _Xvar.data(), _Xdep.data() );
}

template <typename T>
inline void
MINLPREF<T>::_set_variable_class
()
{
  FFDep Fworst( 0. );
  for( auto const& dep : _Fdep )
    Fworst += dep;
#ifdef CANON__MINLPREF_DEBUG
  std::cout << "DEPS <- " << Fworst << std::endl;
#endif

  _Xlin.clear();
  _Xquad.clear();
  _Xpol.clear();
  _Xgal.clear();

  for( unsigned i=0; i<_nX; i++ ){
    auto it = Fworst.dep().find( _Xvar[i].id().second );
    if( it == Fworst.dep().end() ) _Xlin.insert( i );
    else switch( it->second ){
     case FFDep::L: _Xlin.insert( i );  break;
     case FFDep::Q: _Xquad.insert( i ); break;
     case FFDep::P: _Xpol.insert( i );  break;
     case FFDep::R:
     case FFDep::N: _Xgal.insert( i ); break;
    }
  }
}

template <typename T>
inline void
MINLPREF<T>::_set_function_class
()
{
  _Flin.clear();
  _Fquad.clear();
  _Fpol.clear();
  _Fgal.clear();
  _Fnlin.clear();
  _Fctreq.clear();
 
  _pbclass = FFDep::L;
  for( unsigned j=0; j<_nF; j++ ){
    auto depworst = _Fdep[j].worst();
    switch( depworst ){
     case FFDep::L: _Flin.insert( j );                      break;
     case FFDep::Q: _Fquad.insert( j ); _Fnlin.insert( j ); break;
     case FFDep::P: _Fpol.insert( j );  _Fnlin.insert( j ); break;
     case FFDep::R:
     case FFDep::N: _Fgal.insert( j );  _Fnlin.insert( j ); break;
    }
    if( _pbclass < depworst ) _pbclass = depworst;
    if( j && _Flow[j] == 0. && _Fupp[j] == 0. ) _Fctreq.insert( j );
  }
}


template <typename T>
inline void
MINLPREF<T>::_set_subgraph
( std::ostream& os )
{
  if( !_sgupdt ) return;
  if( options.DISPLEVEL > 1 )
    os << "# GENERATING EXPRESSION TREES" << std::endl;

  _Fops.clear();
  for( auto const& Fj : _Fvar )
    _Fops.push_back( _dag->subgraph( 1, &Fj ) );
  for( auto const& [i,Fi] : _Xlift )
    _Fops.push_back( _dag->subgraph( 1, &Fi ) );
  _Fallops = _dag->subgraph( _nF, _Fvar.data() );
#ifdef CANON__MINLPREF_DEBUG  
  _dag->output( _Fallops, " FOR ALL FUNCTIONS" );    
#endif
  _sgupdt = false;
}

template <typename T>
inline
bool
MINLPREF<T>::lift_polynomial_subexpressions
( bool const add2dag, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  //if( _Fgal.empty() ) return false;
  if( _Fnlin.empty() ) return false;
  _update_options(); // virtual function

  _SLenv.set( _dag );
  _SLenv.options = options.SLIFT;
  _SLenv.options.BASIS = t_ffpoly::Options::MONOM; // the reformulations work on polynomials in the monomial basis
  if( options.DISPLEVEL )
    os << "# LIFTING POLYNOMIAL SUBEXPRESSIONS" << std::endl;
#ifdef CANON__MINLPREF_DEBUG_LIFT
    std::cout << std::endl << _Fnlin.size() << " NONLINEAR CONSTRAINT" << (_Fnlin.size()>1?"S:":":") << std::endl;
    auto sgExpr = _dag->subgraph( _Fnlin, _Fvar.data() );
    std::vector<double> Xval( _Xvar.size(), 0.5 ), Fval( _Fvar.size() );
    _dag->eval( sgExpr, _Fnlin, _Fvar.data(), Fval.data(), _Xvar.size(), _Xvar.data(), Xval.data() );
    auto vExpr  = FFExpr::subgraph( _dag, sgExpr );
    auto jt = _Fnlin.cbegin();
    for( auto const& expr : vExpr ){
      assert( jt != _Fnlin.cend() );
      std::cout << Fval[*jt] << " = " << expr << std::endl;
      ++jt;
    }
#endif
  _SLenv.process( _Fnlin, _Fvar.data(), true );
  //_SLenv.process( _Fgal, _Fvar.data(), true );
#ifdef CANON__MINLPREF_DEBUG_LIFT
  { std::cout << _SLenv << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
#endif
  if( !add2dag ) return true;

  // update lifted constraints
  std::map<FFVar const*, unsigned, lt_FFVar> Frem;
  assert( _Fnlin.size() == _SLenv.Dep().size() );
  auto it = _Fnlin.begin();
  //assert( _Fgal.size() == _SLenv.Dep().size() );
  //auto itgal = _Fgal.begin();
  for( auto const& expr : _SLenv.Dep() ){
    // Earmark constraint if expression matches a variable
    if( *it && expr.opdef().first->type == FFOp::VAR )
      Frem[&expr] = *it;
    else
      _Fvar[*it] = expr;
      // Do not modify lower and upper constraint range
    ++it;
  }
  
  // append auxiliary variables
  if( options.DISPLEVEL > 1 )
    os << "# " << _SLenv.Aux().size() << " AUXILIARY VARIABLE" << (_SLenv.Aux().size()>1?"S":"") << std::endl;
  for( auto const& [pAux,pVar] : _SLenv.Aux() ){
#ifdef CANON__MINLPREF_DEBUG_LIFT
    double Xliftval;
    _dag->eval( 1, pAux, &Xliftval, _Xvar.size(), _Xvar.data(), Xval.data() );
    Xval.push_back( Xliftval );
    auto sgAux = _dag->subgraph( 1, pAux );
    auto vAux  = FFExpr::subgraph( _dag, sgAux );
    std::cout << Xval.back() << " = " << *pVar << " = " << vAux[0] << std::endl;
#endif
    _Xlift[_Xvar.size()] = *pAux; // <- stores original DAG expression
    _Xvar.push_back( *pVar );
    auto itVar = Frem.find( pVar );
    // Inherit function bounds in case the lifted constraint corresponds to current auxiliary variable 
    _Xlow.push_back( itVar != Frem.end()? _Flow[itVar->second]: -BASE_OPT::INF );
    _Xupp.push_back( itVar != Frem.end()? _Fupp[itVar->second]:  BASE_OPT::INF );
    //_Xbnd.push_back( T( _Xlow.back(), _Xupp.back() ) );
    _Xtyp.push_back( 0 );
  }
  // with AUXINT, the auxiliary variables of polynomials with integer coefficients in integer
  // variables are integer -- by passes, an expression being in other auxiliary variables
  if( options.AUXINT ){
    std::vector<t_ffpoly> SPX;
    for( bool changed = true; changed; ){
      changed = false;
      for( auto const& [i,expr] : _Xlift ){
        if( i < _nX || _Xtyp[i] > 0 || !_integer_valued( expr, SPX ) ) continue;
        _Xtyp[i] = 1;
        changed = true;
      }
    }
  }
#ifdef CANON__MINLPREF_DEBUG_LIFT
    std::cout << std::endl << _SLenv.Dep().size() << " NONLINEAR LIFTED CONSTRAINT" << (_SLenv.Dep().size()>1?"S:":":") << std::endl;
    _dag->eval( _SLenv.Dep().size(), _SLenv.Dep().data(), Fval.data(), _Xvar.size(), _Xvar.data(), Xval.data() );
    for( unsigned i=0; i<_SLenv.Dep().size(); ++i )
      std::cout << _SLenv.Dep()[i] << " = " << Fval[i] << std::endl;
#endif

  // eliminate lifted constraints that correspond to new lifted variables -- Frem is ordered by
  // variable, so the constraint indices are collected first and erased from the last one
  std::set<unsigned> Ferase;
  for( auto const& [pvar,i] : Frem ) Ferase.insert( i );
  _erase_functions( Ferase );

  // append auxiliary polynomial constraints
  for( auto const& poly : _SLenv.Poly() ){
    _Fvar.push_back( poly );
    _Flow.push_back( 0. );
    _Fupp.push_back( 0. );
    //_Fbnd.push_back( T( _Flow.back(), _Fupp.back() ) );
  }

  // append auxiliary non-polynomial constraints
  for( auto const& trans : _SLenv.Trans() ){
    _Fvar.push_back( trans );
    _Flow.push_back( 0. );
    _Fupp.push_back( 0. );
    //_Fbnd.push_back( T( _Flow.back(), _Fupp.back() ) );
  }


  // update variable and function size and type
  assert( _Fvar.size() == _Flow.size() && _Fvar.size() == _Fupp.size() ); 
  _sgupdt = true;
  _update_model();
  update_bounds( nullptr, nullptr, nullptr, false, os );
  if( options.DISPLEVEL ) _display_model( os );
  
  return true;
}

template <typename T>
inline bool
MINLPREF<T>::_flatten_functions
( std::set<unsigned> const& Fndx, bool const add2dag, std::set<unsigned>* Fdone )
{
  if( Fdone ) Fdone->clear();
  if( Fndx.empty() ) return false;

  // With parameters, only the functions that are polynomials in the parameters too are expanded: the
  // classes of the functions take the parameters for constants, and the expansion is not relied upon
  // to refuse every operation that is not polynomial -- the sparse polynomials of MC++ 5.2.1 and
  // earlier take the real power of a parameter for its power by the integer part of the exponent,
  // so that pow(p,0.3)*x was flattened to x
  std::set<unsigned> Fparpol;
  if( _nP ){
    std::vector<FFDep> XD( _nX ), PD( _nP );
    for( unsigned ix=0; ix<_nX; ix++ ) XD[ix].indep( _Xvar[ix].id().second );
    for( unsigned ip=0; ip<_nP; ip++ ) PD[ip].indep( _Pvar[ip].id().second );
    for( unsigned const& i : Fndx ){
      FFDep D;
      try{ _dag->eval( 1, &_Fvar[i], &D, _nX, _Xvar.data(), XD.data(), _nP, _Pvar.data(), PD.data() ); }
      catch(...){ continue; }
      if( D.worst() <= FFDep::P ) Fparpol.insert( i );
    }
    if( Fparpol.empty() ) return false;
  }
  std::set<unsigned> const& Fexp = _nP? Fparpol: Fndx; // functions expanded

  // Create vector of all semi-algebraic expressions: polynomials in the monomial basis, which the variables
  // carry into the expansion whatever the default basis of the sparse polynomials (mc::SPoly::Options::BASIS)
  _SPXvar.resize( _nX );
  for( unsigned ix=0; ix<_nX; ix++ ){
    FFVar* pXvar = _dag->find_var( _Xvar[ix] );
    _SPXvar[ix] = t_ffpoly( std::make_pair( t_ffmon( pXvar ), 1. ), t_ffpoly::Options::MONOM ); // vector _Xvar may be resized!
  }
  // The parameters are polynomial variables too: a function is expanded in the variables and the
  // parameters, and the parameters end up in the coefficients of its monomials in the variables
  std::vector<t_ffpoly> SPPvar( _nP );
  for( unsigned ip=0; ip<_nP; ip++ )
    SPPvar[ip] = t_ffpoly( std::make_pair( t_ffmon( _dag->find_var( _Pvar[ip] ) ), 1. ), t_ffpoly::Options::MONOM );
  _SPFvar.resize( _nF );
  std::set<unsigned> Fpol = Fexp;
  try{
    if( _nP ) _dag->eval( Fexp, _Fvar.data(), _SPFvar.data(), _nX, _Xvar.data(), _SPXvar.data(), _nP, _Pvar.data(), SPPvar.data() );
    else      _dag->eval( Fexp, _Fvar.data(), _SPFvar.data(), _nX, _Xvar.data(), _SPXvar.data() );
  }
  catch(...){
    // Exception caught in case of non-polynomial term, e.g. in the parameters: the functions are
    // then expanded one at a time, and those that are not polynomial are left as they are
    Fpol.clear();
    for( unsigned const& i : Fexp ){
      try{
        if( _nP ) _dag->eval( 1, &_Fvar[i], &_SPFvar[i], _nX, _Xvar.data(), _SPXvar.data(), _nP, _Pvar.data(), SPPvar.data() );
        else      _dag->eval( 1, &_Fvar[i], &_SPFvar[i], _nX, _Xvar.data(), _SPXvar.data() );
        Fpol.insert( i );
      }
      catch(...){
        continue;
      }
    }
    if( Fpol.empty() ) return false;
  }
  if( Fdone ) *Fdone = Fpol;
#ifdef CANON__MINLPREF_DEBUG_FLATTEN
  for( unsigned const& i : Fpol ){
    std::ostringstream ostr; ostr << " of expression F[" << i << "]";
    _dag->output( _dag->subgraph( 1, &_Fvar[i] ), ostr.str() );
    std::cout << "Polynomial expression " << i << ":\n" << _SPFvar[i];
  }
  {std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum;}
#endif
  if( !add2dag ) return true;
  
  // Substitute flattened expressions in DAG
  for( unsigned const& i : Fpol ){
    _Fvar[i] = _SLenv.insert_dag( _SPFvar[i] );
#ifdef CANON__MINLPREF_DEBUG_LIFT
    std::ostringstream ostr; ostr << " of flattened expression F[" << i << "]";
    _dag->output( _dag->subgraph( 1, &_Fvar[i] ), ostr.str() );
#endif
  }

  // The expression trees of the functions are generated anew at the next update of the bounds, and
  // the classes of the functions are those of the flattened ones: without this, the propagation
  // and the relaxations went on with the trees of the functions as they were before
  _sgupdt = true;
  _update_model();

  return true;
}

template <typename T>
inline bool
MINLPREF<T>::flatten_linear_functions
( bool const add2dag )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _update_options(); // virtual function
  return _flatten_functions( _Flin, add2dag );
}

template <typename T>
inline bool
MINLPREF<T>::flatten_quadratic_functions
( bool const add2dag )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _update_options(); // virtual function
  return _flatten_functions( _Fquad, add2dag );
}

template <typename T>
inline bool
MINLPREF<T>::flatten_polynomial_functions
( bool const add2dag )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _update_options(); // virtual function
  return _flatten_functions( _Fpol, add2dag );
}

template <typename T>
inline bool
MINLPREF<T>::quadratize_polynomial_functions
( bool const add2dag, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _tstart = stats.start();
  _update_options(); // virtual function
    
  // Flatten quadratic and polynomial expressions -- those that are not polynomial, e.g. in the
  // parameters, are left as they are
  std::set<unsigned> Fall = _Fpol, Ftpol;
  Fall.insert( _Fquad.cbegin(), _Fquad.cend() );
  if( !_flatten_functions( Fall, false, &Ftpol ) ) return false;

  // Transform variable indexing in quadratic and polynomial expressions. The parameters have keys
  // of their own, and are declared as such to the quadratization: they are part of the
  // coefficients, so that the quadratic forms hold for all their values
  std::map<FFVar const*, unsigned, lt_FFVar> FFmatch;
  unsigned ivar = 0;
  for( auto const& var : _Xvar ) FFmatch[&var] = ivar++;
  std::set<unsigned> Pkey;
  for( unsigned ip=0; ip<_nP; ip++ ){
    FFmatch[&_Pvar[ip]] = _parkey( ip );
    Pkey.insert( _parkey( ip ) );
  }
  unsigned ifun = 0;
  std::vector<t_poly> SPol( Ftpol.size(), t_poly( typename t_poly::t_poly(), t_poly::Options::MONOM ) );
  for( unsigned const& i : Ftpol ){
    for( auto const& [FFmon,coef] : _SPFvar[i].mapmon() ){
      t_mon mon( FFmon.tord, FFmon.expr, FFmatch ); 
      SPol[ifun] += std::make_pair( mon, coef );
    }
    ++ifun;
  }

  // Apply quadratisation to polynomial expressions
  _SQenv.reset();
  _SQenv.options = options.POLY.SQUAD;
  _SQenv.set_parameter( Pkey );
  if( options.DISPLEVEL )
    os << "# PERFORMING QUADRATIC DECOMPOSITION" << std::endl;
  _SQenv.process( SPol.size(), SPol.data(), &t_poly::mapmon, t_quad::Options::MONOM );
  _Fsquad = Ftpol;
  if( options.POLY.SQUADOPTIM ){
    if( options.DISPLEVEL )
      os << "# OPTIMIZING QUADRATIC DECOMPOSITION" << std::endl;
    // the time left, within the limit set for this MIP
    _SQenv.options.MIPSLV.TIMELIMIT = std::min( options.POLY.SQUAD.MIPSLV.TIMELIMIT,
                                                options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) ) );
    _SQenv.optimize( true );
  }
#ifdef CANON__MINLPREF_DEBUG_LIFT
  double viol = _SQenv.check( SPol.size(), SPol.data(), &t_poly::mapmon, t_quad::Options::MONOM );
  std::cout << "violation: " << viol << std::endl << _SQenv << std::endl;
  {std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
#endif
  if( !add2dag ) return true;

  // Lifted variables by expression: a monomial that a lifted variable already stands for, e.g. a
  // product lifted by lift_polynomial_subexpressions, is not lifted a second time
  std::map< FFVar::pt_idVar, unsigned > Xliftexpr;
  for( auto const& [i,Fi] : _Xlift ) Xliftexpr.insert( std::make_pair( Fi.id(), i ) );

  // Add higher-order monomials in basis to DAG; with AUXINT, a monomial in integer variables is an
  // integer variable -- in the Chebyshev basis too, whose polynomials have integer coefficients
  std::map< t_mon, FFVar, lt_mon > mapmon; 
  for( auto const& mon : _SQenv.SetMon() ){
    if( mon.tord == 1 ) mapmon[mon] = _Xvar[mon.expr.cbegin()->first];
    if( mon.tord <= 1 ) continue;
    FFVar const* pAux = _insert_monexpr( mon, options.POLY.SQUAD.BASIS );
    auto itlift = Xliftexpr.find( pAux->id() );
    if( itlift != Xliftexpr.end() ){
      mapmon[mon] = _Xvar[itlift->second];
#ifdef CANON__MINLPBND_DEBUG_LIFT
      std::cout << "Monomial " << mon.display(options.POLY.SQUAD.BASIS) << " is lifted variable " << _Xvar[itlift->second] << std::endl;
#endif
      continue;
    }
    FFVar Xmon( _dag );
    FFVar const* pVar = _dag->find_var( Xmon );
    Xliftexpr.insert( std::make_pair( pAux->id(), (unsigned)_Xvar.size() ) );
    _Xlift[_Xvar.size()] = *pAux; // <- stores monomial DAG expression
    _Xvar.push_back( *pVar );
    _Xlow.push_back( -BASE_OPT::INF );
    _Xupp.push_back(  BASE_OPT::INF );
    bool monint = options.AUXINT;
    for( auto const& [ix,iexp] : mon.expr ) monint = monint && _Xtyp[ix] > 0;
    _Xtyp.push_back( monint? 1: 0 );
    mapmon[mon] = *pVar;
#ifdef CANON__MINLPBND_DEBUG_LIFT
    std::cout << "Lifted monomial " << *pVar << " := " << mon.display(options.POLY.SQUAD.BASIS) << std::endl;
    _dag->output( _dag->subgraph( 1, pAux ) );
#endif
  }

  // Substitute lifted quadratic expressions. A constraint that vanishes with the monomials replaced
  // by lifted variables, e.g. the definition of a lifted product that is now a monomial of the
  // quadratic forms and defined by a reduction cut below, is erased further down
  // A function whose coefficients hold parameters has one quadratic form for each parameter
  // monomial in its coefficients, at consecutive positions (see mc::SQuad::ParFct): it is the sum
  // of these forms multiplied by their parameter monomials
  std::map<unsigned,unsigned> Ftrivial; // function -> position among the quadratized functions
  std::vector<t_quadterms> Feqterms;    // terms of the equality constraints f = 0
  t_quadterms terms;
  double cst = 0.;
  auto const& ParFct = _SQenv.ParFct();
  unsigned iquad = 0, ipol = 0;
  for( auto i : Ftpol ){
    unsigned const iquad0 = iquad;
    for( ; iquad < ParFct.size() && ParFct[iquad].first == ipol; ++iquad ){}
    if( iquad == iquad0 ) throw Exceptions( Exceptions::INTERN );
    if( iquad == iquad0+1 && !ParFct[iquad0].second.tord ){
      // without parameter: a single quadratic form
      if( i && _terms_quad( _SQenv.MatFct()[iquad0], mapmon, terms, cst ) ){
        // (not the objective, nor a constant outside its bounds, which is left to make the model infeasible)
        if( terms.empty() && cst >= _Flow[i] && cst <= _Fupp[i] )
          Ftrivial[i] = ipol;
        else if( cst == 0. && _Flow[i] == 0. && _Fupp[i] == 0. )
          Feqterms.push_back( terms );
      }
      _Fvar[i] = _insert_quad( _SQenv.MatFct()[iquad0], mapmon );
    }
    else{
      FFVar Fquad( 0. );
      for( unsigned k=iquad0; k<iquad; ++k ){
        if( ParFct[k].second.tord ) Fquad += _parmon_expr( ParFct[k].second ) * _insert_quad( _SQenv.MatFct()[k], mapmon );
        else                        Fquad += _insert_quad( _SQenv.MatFct()[k], mapmon );
      }
      _Fvar[i] = Fquad;
    }
    ++ipol;
#ifdef CANON__MINLPBND_DEBUG_LIFT
    std::ostringstream ostr; ostr << " of lifted quadratic expression F[" << i << "]";
    _dag->output( _dag->subgraph( 1, &_Fvar[i] ), ostr.str() );
#endif
  }
  
  // Append reduction quadratic cuts, unless a cut vanishes or repeats an equality constraint, up to
  // its sign (e.g. the definition of a lifted product)
  for( auto const& red : _SQenv.MatRed() ){
    if( _terms_quad( red, mapmon, terms, cst ) && cst == 0. ){
      if( terms.empty() ) continue;
      t_quadterms opposite( terms );
      for( auto& [ids,coef] : opposite ) coef = -coef;
      bool repeated = false;
      for( auto const& eqterms : Feqterms )
        if( eqterms == terms || eqterms == opposite ){ repeated = true; break; }
      if( repeated ) continue;
      Feqterms.push_back( terms );
    }
    _Fvar.push_back( _insert_quad( red, mapmon ) );
    _Flow.push_back( 0. );
    _Fupp.push_back( 0. );
#ifdef CANON__MINLPBND_DEBUG_LIFT
    std::ostringstream ostr; ostr << " of reduction quadratic cut";
    _dag->output( _dag->subgraph( 1, &_Fvar.back() ), ostr.str() );
#endif
  }

  // Append positive semi-definite cuts
  if( options.POLY.PSDCUTS ){
    _SQenv.tighten( options.POLY.PSDCUTS>1? true: false );
    for( auto const& psd : _SQenv.MatPSD() ){
      if( _terms_quad( psd, mapmon, terms, cst ) && terms.empty() && cst >= 0. ) continue;
      _Fvar.push_back( _insert_quad( psd, mapmon ) );
      _Flow.push_back( 0. );
      _Fupp.push_back( BASE_OPT::INF );
#ifdef CANON__MINLPBND_DEBUG_LIFT
      std::ostringstream ostr; ostr << " of semi-definite quadratic cut >=0";
      _dag->output( _dag->subgraph( 1, &_Fvar.back() ), ostr.str() );
#endif
    }
  }

  // Erase the constraints that vanished, with their quadratic forms, from the last one
  for( auto it = Ftrivial.crbegin(); it != Ftrivial.crend(); ++it ){
    auto const& [i,pos] = *it;
    _Fvar.erase( _Fvar.begin() + i );
    _Flow.erase( _Flow.begin() + i );
    _Fupp.erase( _Fupp.begin() + i );
    if( i < _Fbnd.size() ) _Fbnd.erase( _Fbnd.begin() + i );
    _SQenv.erase_fct( pos );
  }
  if( !Ftrivial.empty() ){
    std::set<unsigned> Fsquad;
    for( unsigned const& j : _Fsquad ){
      if( Ftrivial.count( j ) ) continue;
      unsigned shift = 0;
      for( auto const& [i,pos] : Ftrivial ) if( i < j ) ++shift;
      Fsquad.insert( j - shift );
    }
    _Fsquad.swap( Fsquad );
  }

  // update variable and function size and type
  _sgupdt = true;
  _update_model();
  update_bounds( nullptr, nullptr, nullptr, false, os );
  if( options.DISPLEVEL ) _display_model( os );
  
  return true;
}

template <typename T>
inline
bool
MINLPREF<T>::_terms_quad
( t_quad::map_SQuad const& quad, std::map< t_mon, FFVar, lt_mon > const& mapmon,
  t_quadterms& terms, double& cst )
const
{
  // Coefficients of the terms in the DAG variables that stand for the monomials: constant,
  // linear (variable, void), square or bilinear (variable, variable)
  typedef FFVar::pt_idVar t_id;
  t_id const none( FFVar::CINT, -1 );
  terms.clear();
  cst = 0.;
  for( auto const& [ijmon,coef] : quad ){
    t_mon const* mon1 = ijmon.first;
    t_mon const* mon2 = ijmon.second;
    if( !mon1->tord && !mon2->tord ){ cst += coef; continue; }
    if( !mon1->tord ) std::swap( mon1, mon2 );
    auto it1 = mapmon.find( *mon1 );
    if( it1 == mapmon.end() ) return false;
    if( !mon2->tord ){ terms[ std::make_pair( it1->second.id(), none ) ] += coef; continue; }
    auto it2 = mapmon.find( *mon2 );
    if( it2 == mapmon.end() ) return false;
    t_id id1 = it1->second.id(), id2 = it2->second.id();
    if( id2 < id1 ) std::swap( id1, id2 );
    terms[ std::make_pair( id1, id2 ) ] += coef;
  }
  for( auto it = terms.begin(); it != terms.end(); )
    it = ( it->second == 0.? terms.erase( it ): std::next( it ) );
  return true;
}

template <typename T>
inline bool
MINLPREF<T>::_integer_valued
( FFVar const& expr, std::vector<t_ffpoly>& SPX )
const
{
  // The variables of _Xvar as polynomials in the monomial basis, those appended since the last call
  for( size_t i=SPX.size(); i<_Xvar.size(); ++i )
    SPX.push_back( t_ffpoly( std::make_pair( t_ffmon( _dag->find_var( _Xvar[i] ) ), 1. ), t_ffpoly::Options::MONOM ) );
  // An expression that is not a polynomial in these variables -- a division, a real power, a
  // parameter -- is not integer-valued as far as this test goes. Its class is checked first: the
  // sparse polynomials of MC++ take the real power of a polynomial for its power by the integer part
  // of the exponent, without an exception. The parameters are given to the dependency evaluation,
  // so that an expression in a parameter is told apart without the evaluation failing: MC++ prints
  // a message to std::cerr for a missing variable before it throws
  std::vector<FFDep> XD( _Xvar.size() ), PD( _nP );
  for( unsigned i=0; i<_Xvar.size(); ++i ) XD[i].indep( _Xvar[i].id().second );
  for( unsigned i=0; i<_nP; ++i ) PD[i].indep( _Pvar[i].id().second );
  FFDep D;
  try{
    if( _nP ) _dag->eval( 1, &expr, &D, _Xvar.size(), _Xvar.data(), XD.data(), _nP, _Pvar.data(), PD.data() );
    else      _dag->eval( 1, &expr, &D, _Xvar.size(), _Xvar.data(), XD.data() );
  }
  catch(...){ return false; }
  if( D.worst() > FFDep::P ) return false;
  for( unsigned i=0; i<_nP; ++i )
    if( D.dep().count( _Pvar[i].id().second ) ) return false;
  t_ffpoly P;
  try{ _dag->eval( 1, &expr, &P, _Xvar.size(), _Xvar.data(), SPX.data() ); }
  catch(...){ return false; }
  std::map<FFVar const*, unsigned, lt_FFVar> index; // index in _Xvar of the variables of the DAG
  for( unsigned i=0; i<_Xvar.size(); ++i ) index[_dag->find_var( _Xvar[i] )] = i;
  for( auto const& [mon,coef] : P.mapmon() ){
    if( !std::isfinite( coef ) || coef != std::round( coef ) ) return false;
    for( auto const& [pvar,iexp] : mon.expr ){
      auto it = index.find( pvar );
      if( it == index.end() || _Xtyp[it->second] <= 0 ) return false;
    }
  }
  return true;
}

template <typename T>
inline
FFVar
MINLPREF<T>::_insert_ffpol
( t_ffpoly const& pol )
const
{
  FFVar varpol( 0. );
#ifdef CANON__MINLPREF_DEBUG_RED
  std::cout << "inserting: " << pol.display( pol.mapmon(), pol.basis(), pol.options.DISPLEN, true ) << std::endl;
#endif
  for( auto const& [mon,coef] : pol.mapmon() ){
    if( mon.tord ){
      auto [pAux,pVar] = _insert_ffmon( mon, pol.basis(), true );
      varpol += coef * (*pAux);
    }
    else
      varpol += coef;
  }
  return varpol;
}

template <typename T>
inline
std::pair< FFVar const*, FFVar const* >
MINLPREF<T>::_insert_ffmon
( t_ffmon const& mon, int const BASIS, bool const noaux )
const
{
  // define power monomial expression
  FFVar Xlift( 1e0 );
  for( auto const& [pvar,iord] : mon.expr ){
    switch( BASIS ){
     // Monomial basis
     case t_ffpoly::Options::MONOM:
      Xlift *= pow( *pvar, (int)iord );
      break;
     // Chebyshev basis
     case t_ffpoly::Options::CHEB:
      Xlift *= _insert_cheb( *pvar, iord );
      break;
    }
  }
#ifdef CANON__MINLPBND_DEBUG_RED
  std::ostringstream ostr; ostr << " of lifted monomial";
  _dag->output( _dag->subgraph( 1, &Xlift ), ostr.str() );
#endif
  FFVar* pXlift = _dag->find_var( Xlift );
  assert( pXlift != nullptr );
  if( noaux ) return std::make_pair( pXlift, nullptr );

  // define power monomial variable
  FFVar Xmon( _dag );
  FFVar* pXmon = _dag->find_var( Xmon );
  return std::make_pair( pXlift, pXmon );
}

template <typename T>
inline
FFVar
MINLPREF<T>::_insert_quad
( t_quad::map_SQuad const& quad, std::map< t_mon, FFVar, lt_mon >& mapmon )
const
{
  FFVar varpol( 0. );
  for( auto const& [ijmon,coef] : quad ){
    if( !ijmon.first->tord && !ijmon.second->tord )
      varpol += coef;
    else if( !ijmon.first->tord ){
#ifdef CANON__MINLPBND_DEBUG_LIFT
      assert( mapmon.count( *ijmon.second ) );
#endif
      varpol += coef * mapmon[*ijmon.second];
    }
    else if( ijmon.first == ijmon.second ){
#ifdef CANON__MINLPBND_DEBUG_LIFT
      assert( mapmon.count( *ijmon.first ) );
#endif
      varpol += coef * sqr( mapmon[*ijmon.second] );
    }
    else{
#ifdef CANON__MINLPBND_DEBUG_LIFT
      assert( mapmon.count( *ijmon.first ) && mapmon.count( *ijmon.second ) );
#endif
      varpol += coef * ( mapmon[*ijmon.first] * mapmon[*ijmon.second] );
    }
  }
  return varpol;
}

template <typename T>
inline
std::pair< FFVar const*, FFVar const* >
MINLPREF<T>::_insert_mon
( t_mon const& mon, int const BASIS )
const
{
  // define power monomial expression
  FFVar const* pXlift = _insert_monexpr( mon, BASIS );

  // define power monomial variable
  FFVar Xmon( _dag );
  FFVar* pXmon = _dag->find_var( Xmon );

  return std::make_pair( pXlift, pXmon );
}

template <typename T>
inline
FFVar const*
MINLPREF<T>::_insert_monexpr
( t_mon const& mon, int const BASIS )
const
{
  // define power monomial expression
  FFVar Xlift( 1e0 );
  for( auto const& [ivar,iord] : mon.expr ){
    switch( BASIS ){
     // Monomial basis
     case t_ffpoly::Options::MONOM:
      Xlift *= pow( _Xvar[ivar], (int)iord );
      break;
     // Chebyshev basis
     case t_ffpoly::Options::CHEB:
      Xlift *= _insert_cheb( _Xvar[ivar], iord );
      break;
    }
  }
  return _dag->find_var( Xlift );
}

template <typename T>
inline
FFVar
MINLPREF<T>::_insert_cheb
( FFVar const& x, const unsigned n )
const
{
  switch( n ){
    case 0:  return 1.;
    case 1:  return x;
    case 2:  return 2.*sqr(x)-1.;
    default: return n%2? 2.*_insert_cheb(x,n/2)*_insert_cheb(x,n/2+1)-x:
                         2.*sqr(_insert_cheb(x,n/2))-1.;
    //default: return 2.*x*_insert_cheb(x,n-1)-_insert_cheb(x,n-2);
  }
}
/*
template <typename T>
inline bool
MINLPREF<T>::update_initials
( double const* Xini, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );

  // Update initial values
  _Xini.resize( _nX, 0. ); // any NCO variable initialized to zero
  for( unsigned i=0; Xini && i<_nX0; i++ )
    _Xini[i] = Xini[i];

  // Update subgraphs 
  _set_subgraph( os );
  
  // Propagate initial values for lifted variables
  unsigned j=0; 
  bool noexcp = true;
  for( auto const& [i,Fi] : _Xlift ){
    try{
      double Xi;
#ifdef CANON__MINLPREF_DEBUG_BOUNDS
      _dag->output( _dag->subgraph( 1, &Fi ), " FOR LIFTED VARIABLE" );    
#endif
      _dag->eval( _Fops.at(_nF+j), _dwk, 1, &Fi, &Xi, _nX1, _Xvar.data(), _Xini.data() );
#ifdef CANON__MINLPREF_DEBUG_INITIALS
      std::cout << "Xini[ " << i << "] = " << Xi << std::endl;
#endif
    }
    catch(...){
      // No cut added for function #j in case DAG evaluation failed
      continue;
      noexcp = false;
    }
    j++;
  }

  return noexcp;
}
*/
template <typename T>
inline bool
MINLPREF<T>::update_bounds
( T const* X, double const* Pval, double const* Finc, bool const resetbnd, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _update_options(); // virtual function
  update_parameters( Pval );

  // Variable bounds
  unsigned const nX0 = _Xbnd.size();
  _Xbnd.resize( _nX );
  if( resetbnd )
    for( unsigned i=0; i<_nX; i++ )   _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
  else
    for( unsigned i=nX0; i<_nX; i++ ) _Xbnd[i] = T( _Xlow[i], _Xupp[i] );
  for( unsigned i=0; i<_nX0; i++ )
    if( X && !_Xelim.count(i) && !Op<T>::inter( _Xbnd[i], X[i], _Xbnd[i] ) ) return false;
  
  // Update subgraphs 
  _set_subgraph( os );
  
  // Bound propagation for lifted variables, in increasing index order: the expression of a lifted
  // variable may depend on other lifted variables with lower indices, whose bounds are then updated
  unsigned j=0; 
  for( auto const& [i,Fi] : _Xlift ){
    FFSubgraph& sgi = _Fops.at(_nF+j++); // subgraph of current lifted variable
    if( _nP && _Pbnd.size() != _nP ) continue; // parameter values not set yet
    try{
      T Xi;
#ifdef CANON__MINLPREF_DEBUG_BOUNDS
      _dag->output( _dag->subgraph( 1, &Fi ), " FOR LIFTED VARIABLE" );    
#endif
      if( _nP )
        _dag->eval( sgi, _Iwk, 1, &Fi, &Xi, _nX, _Xvar.data(), _Xbnd.data(),
                    _nP, _Pvar.data(), _Pbnd.data() );
      else
        _dag->eval( sgi, _Iwk, 1, &Fi, &Xi, _nX, _Xvar.data(), _Xbnd.data() );
#ifdef CANON__MINLPREF_DEBUG_BOUNDS
      std::cout << "Xbnd[ " << i << "] = " << _Xbnd[i] << std::endl;
      std::cout << "Xprop[ " << i << "] = " << Xi << std::endl;
#endif
      if( !Op<T>::inter( _Xbnd[i], Xi, _Xbnd[i] ) ) return false;
    }
    catch(...){
      // Bounds of lifted variable unchanged in case DAG evaluation failed
      continue;
    }
  }

  // Function bounds
  unsigned const nF0 = _Fbnd.size();
  _Fbnd.resize( _nF );
  if( resetbnd )
    for( unsigned i=0; i<_nF; i++ )   _Fbnd[i] = T( _Flow[i], _Fupp[i] );
  else
    for( unsigned i=nF0; i<_nF; i++ ) _Fbnd[i] = T( _Flow[i], _Fupp[i] );

  if( !Finc ) _Fbnd[0] = T( _Flow[0], _Fupp[0] );
  else if( _objsense == -1 && !Op<T>::inter( _Fbnd[0], T(-BASE_OPT::INF,*Finc), _Fbnd[0] ) ) return false;
  else if( _objsense ==  1 && !Op<T>::inter( _Fbnd[0], T( *Finc,BASE_OPT::INF), _Fbnd[0] ) ) return false;

  return true;
}

template <typename T>
inline
int
MINLPREF<T>::_propagate_bounds
()
{
#ifdef CANON__MINLPREF_DEBUG_CP
  _dag->output( _Fallops );
#endif
  
  // Apply constraint propagation
  //auto tstart = stats.start();
  int flag = 0;
  if( _nP )
    flag = _dag->reval( _Fallops, _CPbnd, _nF, _Fvar.data(), _Fbnd.data(), _nX, _Xvar.data(),
                        _Xbnd.data(), _nP, _Pvar.data(), _Pbnd.data(), _IINF, options.CPMAX,
                        options.CPTHRES );
  else
    flag = _dag->reval( _Fallops, _CPbnd, _nF, _Fvar.data(), _Fbnd.data(), _nX, _Xvar.data(),
                        _Xbnd.data(), _IINF, options.CPMAX, options.CPTHRES );
  //std::cout << "flag = " << flag << std::endl;
  //stats.walltime_cprop += stats.walltime( tstart );
  
#ifdef CANON__MINLPREF_DEBUG_CP
  std::cout << "\nReduced Box:\n";
  int i=0;
  for( auto const& bnd : _CPbnd )
    std::cout << "WK[" << i++ << "] = " << bnd << std::endl;
#endif

  if( flag < 0 ) return flag;

  // Round binary and integer variables accordingly -- infeasible if no integer value is left
  for( unsigned ix=0; ix<_nX; ++ix ){
    if( _Xtyp[ix] == 0 ) continue;
    double const xL = std::ceil( Op<T>::l(_Xbnd[ix]) ), xU = std::floor( Op<T>::u(_Xbnd[ix]) );
    if( xL > xU ) return -1;
    _Xbnd[ix] = T( xL, xU );
  }

  return flag;
}

template <typename T>
inline
void
MINLPREF<T>::update_parameters
( double const* Pval )
{
  // Update parameter values
  if( Pval ){
    _Pval.assign( Pval, Pval+_nP );
    _Pbnd.assign( Pval, Pval+_nP );
  }
  
#ifdef CANON__MINLPSLV_DEBUG
  for( size_t i=0; !Pvar.empty() && i<_nP; i++ )
    std::cout << "  Pval[" << i << "] = " << Pval[i] << std::endl;
#endif
}

template <typename T>
inline
bool
MINLPREF<T>::propagate_bounds
( T const* X, double const* Pval, double const* Finc, const bool resetbnd, std::ostream& os )
{
  //if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  //_update_options(); // virtual function
  //_update_parameters( Pval );

  // Update variable bounds
  if( !update_bounds( X, Pval, Finc, resetbnd, os ) ){
    if( options.DISPLEVEL )
      os << "# BOUND PROPAGATION: MODEL FOUND INFEASIBLE" << std::endl;
    return false;
  }

  int cpred = _propagate_bounds();
  if( cpred < 0 ){
    if( options.DISPLEVEL )
      os << "# BOUND PROPAGATION: MODEL FOUND INFEASIBLE (ROUND " << -cpred << ")" << std::endl;
    return false;
  }
  if( options.DISPLEVEL )
    os << "# BOUND PROPAGATION: " << cpred << " ROUNDS" << std::endl;
  return true;
}

template <typename T>
inline
void
MINLPREF<T>::_search_invertible_constraints
( std::ostream& os )
{
  // Nothing selected without equality constraints
  _ndxDep.clear();
  _ndxIndep.clear();
  if( _Fctreq.empty() ){
    _SEenv.set( _dag );
    return;
  }
  
  // Set negative weight to discrete variable to prevent their elimination
  std::map<FFVar,double,lt_FFVar> weiVar;
  if( !options.ELIMDISCR )
    for( unsigned i=0; i<_nX; ++i )
      if( _Xtyp[i] > 0 ) weiVar[_Xvar[i]] = -1.;

  // Set negative weight to user-specified variables to prevent their elimination
  if( !options.ELIMVARKEEP.empty() ){
    for( unsigned i=0; i<_nX; ++i ){
      std::ostringstream oss;
      oss << _Xvar[i];
      if( options.ELIMVARKEEP.count( oss.str() ) )
        weiVar[_Xvar[i]] = -1.;
    }
  }

  // Preference among the eliminations of as many variables: a weight just below one for a variable
  // that participates nonlinearly in some function of the model, and a small penalty for the use of
  // a nonlinear constraint. All the penalties together stay below one, the weight of a variable, so
  // that the number of variables eliminated comes first
  std::map<FFVar,double,lt_FFVar> weiCtr;
  if( options.ELIMLINPREF ){
    double const penalty = 1. / ( 2.*_nX + 1. );
    for( unsigned i=0; i<_nX; ++i )
      if( !_Xlin.count( i ) && !weiVar.count( _Xvar[i] ) ) weiVar[_Xvar[i]] = 1. - penalty;
    for( unsigned const& j : _Fctreq )
      if( !_Flin.count( j ) ) weiCtr[_Fvar[j]] = -penalty;
  }

  // Selection of the eliminations, all inversion types together, by a single MIP
  _SEenv.set( _dag );
  _SEenv.options = options.SELIM;
  // The time left, within the limit set for this MIP (SELIM.MIPSLV.TIMELIMIT): its best selection
  // is taken when the limit is reached, which can come long before the optimal one is proven
  _SEenv.options.MIPSLV.TIMELIMIT = std::min( options.SELIM.MIPSLV.TIMELIMIT,
                                              options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) ) );
  _SEenv.process( _Fctreq, _Fvar.data(), weiVar, std::map<FFVar,FFVar,lt_FFVar>(), true, weiCtr );

  if( options.DISPLEVEL )
    os << _SEenv;

  // Track dependent and independent variables
  unsigned const nDep = _SEenv.VarElim().size();
  _ndxDep.resize( nDep );
  std::set<FFVar const*, lt_FFVar> setVar;
  std::vector<FFVar> vDep( nDep ), vSys( nDep );

  //auto itel = _SEenv.VarElim().crbegin();
  //auto itdep = vDep.rbegin(), itsys = vSys.rbegin();
  //auto itndx = _ndxDep.rbegin(); 
  auto itel = _SEenv.VarElim().cbegin();
  auto itdep = vDep.begin(), itsys = vSys.begin();
  auto itndx = _ndxDep.begin(); 

  //for( ; itel != _SEenv.VarElim().crend(); ++itel, ++itdep, ++itsys, ++itndx ){
  for( ; itel != _SEenv.VarElim().cend(); ++itel, ++itdep, ++itsys, ++itndx ){
    auto const& [pvar,pctr,paux] = *itel;

    // track inverted constraint in _Fvar -- by its type and index in the DAG: a constraint that is a
    // variable of the model (x = 0) and one that is an expression may hold the same index
    auto ite = _Fctreq.cbegin();
    for( ; ite != _Fctreq.cend(); ++ite )
      if( pctr->id() == _Fvar[*ite].id() ) break;
    assert( ite != _Fctreq.cend() );
    *itsys = _Fvar[*ite];
    itndx->second = *ite;

    // track candidate variable in _Xvar
    unsigned i = 0;
    for( ; i<_nX; ++i )
      if( pvar->id().second == _Xvar[i].id().second ) break;
    *itdep = _Xvar[i];
    itndx->first = i;

    // track other participating variables in _Xvar
    auto sgsys = _dag->subgraph( 1, &_Fvar[*ite] );
    for( auto const& Op : sgsys.l_op ){
      if( Op->type != FFOp::VAR || Op->varout[0]->id().second == _Xvar[i].id().second ) continue;
      setVar.insert( Op->varout[0] );
    }
  }

  // remove dependent variables from participating variables -- done after the loop since the
  // constraint of a dependent variable may involve the dependent variables of other constraints
  for( auto const& [i,j] : _ndxDep ) setVar.erase( &_Xvar[i] );

  // all other participating variables in _Xvar
  _ndxIndep.clear();
  _ndxIndep.reserve( setVar.size() );
  unsigned k = 0;
  for( auto const& var : _Xvar ){
    if( setVar.find( &var ) != setVar.end() ) _ndxIndep.push_back( k );
    k++;
  }

  // Form triangular system of invertible constraints -- only needed to check uniqueness
  _AEstat = t_aebnd::FAILURE;
  if( !options.ELIMGSBND || !nDep ) return;
  _AEBND.reset_par();
  _AEBND.reset_var();
  _AEBND.set_dag( _dag );
  for( unsigned const& k : _ndxIndep ) _AEBND.add_var( _Xvar[k] );
  //auto const& pVar : setVar ) _AEBND.add_var( *pVar );
  _AEBND.set_dep( vDep, vSys );
  _AEBND.options = options.AEBND;
  // Block ib of the system without IOR and IB corresponds to the variable _SEenv.VarElim()[ib]
  _AEstat = _AEBND.setup( nDep, nullptr, nullptr, nullptr, os );
}

template <typename T>
inline
bool
MINLPREF<T>::_bound_invertible_constraints
()
{
  if( _AEstat != t_aebnd::NORMAL ) return false;
  _bndIndep.clear();
  _bndIndep.reserve( _ndxIndep.size() );
  _bndDep.clear();
  _bndDep.reserve( _ndxDep.size() );
  for( auto const& ndx : _ndxIndep ) _bndIndep.push_back( _Xbnd[ndx] );
  for( auto const& [ndx,eqn] : _ndxDep ) _bndDep.push_back( _Xbnd[ndx] );
  std::vector<T> bndDep0 = _bndDep;
  return( _AEBND.solve( _bndIndep.data(), _bndDep.data(), bndDep0.data() ) == t_aebnd::NORMAL );
}

template <typename T>
inline
bool
MINLPREF<T>::eliminate_invertible_constraints
( bool const add2dag, std::ostream& os )
{
  _update_options(); // virtual function
  if( options.DISPLEVEL )
    os << "# SEARCHING INVERTIBLE CONSTRAINTS" << std::endl;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _tstart = stats.start();
  
  try{
    _search_invertible_constraints( os );
  }
  catch( typename t_elim::Exceptions const& e ){
    // No elimination if the search fails -- the model is unchanged
    if( options.DISPLEVEL )
      os << "# ELIMINATION FAILED: " << e.what() << std::endl;
    _ndxDep.clear();
    _ndxIndep.clear();
    _SEenv.set( _dag ); // discard partial results
    return false;
  }

  if( _Fctreq.empty() || _SEenv.VarElim().empty() ){
    if( options.DISPLEVEL )
      os << "# NONE DETECTED" << std::endl;
    return false;
  }

  // Search only: the selection is read from invertible_constraints, and the model is unchanged
  if( !add2dag ) return true;

  if( options.DISPLEVEL )
    os << "# ELIMINATING UP TO " << _SEenv.VarElim().size() << " VARIABLES" << std::endl;

  // Bound dependent variables of invertible equality constraints using Gauss-Siedel interval methods
  if( options.ELIMGSBND && !_bound_invertible_constraints() ){
    if( options.DISPLEVEL )
      os << "# NONE ELIMINATED: THE GAUSS-SEIDEL TEST OF THE INVERSES FAILED" << std::endl;
    return false;
  }

  // Building expressions of eliminated variables
  std::vector<FFVar> VarEl, VarElExpr;
  VarEl.reserve( _SEenv.VarElim().size() );
  VarElExpr.reserve( _SEenv.VarElim().size() );

  // State of the functions and of the eliminated variables, restored if the elimination is refused
  // after the substitutions
  auto const Fvar0 = _Fvar;
  auto const Flow0 = _Flow, Fupp0 = _Fupp;
  auto const Fbnd0 = _Fbnd;
  auto const Xelim0 = _Xelim;

  std::set<unsigned> Felim;
  std::ostringstream orefused; // variables whose elimination is refused by the uniqueness test
  std::ostringstream oundefined; // variables whose expression is not defined over the variable ranges

  auto itel = _SEenv.VarElim().cbegin();
  auto itndx = _ndxDep.cbegin();
  for( unsigned iblk=0; itel!=_SEenv.VarElim().cend(); ++itel, ++itndx, ++iblk ){
    auto const& [pvar,pctr,paux] = *itel;
#ifdef CANON__MINLPREF_DEBUG_ELIM
    auto sgXi = _dag->subgraph( 1, paux );
    auto exXi = mc::FFExpr::subgraph( _dag, sgXi );
    std::cout << *pvar << " = " << exXi[0] << std::endl;
#endif

    // check uniqueness of inverted constraint for current variable ranges
    if( options.ELIMGSBND && !_AEBND.uniblk( iblk ) ){
      orefused << " " << *pvar;
      continue;
    }

    // perform composition
    auto&& Xaux = _dag->compose( {*paux}, VarEl, VarElExpr );

    // The expression of the variable must be defined over the variable ranges, with the uniqueness
    // of the inverse: an operation of it on a range that leaves its domain -- the square root of
    // an expression that can be negative, from the inverse of a square -- is refused by the interval
    // arithmetic, and the reduced model could then not be relaxed in any box that holds such points
    if( options.ELIMGSBND && !Xaux[0].cst() && ( !_nP || _Pbnd.size() == _nP ) ){
      bool defined = true;
      try{
        T Xrng;
        if( _nP ) _dag->eval( 1, &Xaux[0], &Xrng, _nX, _Xvar.data(), _Xbnd.data(), _nP, _Pvar.data(), _Pbnd.data() );
        else      _dag->eval( 1, &Xaux[0], &Xrng, _nX, _Xvar.data(), _Xbnd.data() );
        defined = ( Op<T>::l(Xrng) <= Op<T>::u(Xrng) ); // not NaN
      }
      catch(...){
        defined = false;
      }
      if( !defined ){
        oundefined << " " << *pvar;
        continue;
      }
    }

    // track inverted variable/constraint in _Xvar and _Fvar
    auto const& [i,j] = *itndx;

    // substitute equality constraint with inverted expression and corresponding bounds
    if( _Xlow[i] > -0.999*BASE_OPT::INF || _Xupp[i] < 0.999*BASE_OPT::INF ){
      _Fvar[j] = Xaux[0];
      _Flow[j] = _Xlow[i];
      _Fupp[j] = _Xupp[i];
      _Fbnd[j] = T( _Xlow[i], _Xupp[i] );
#ifdef CANON__MINLPREF_DEBUG_ELIM
      std::cout << "KEEPING CONSTRAINT " << _Fvar[j] << " IN " << _Fbnd[j] << std::endl;
#endif
    }
    else{
      Felim.insert( j );
    }

    // Enforce eliminated variable bound through min/max. An expression that is a constant of the
    // DAG -- a variable fixed by its constraint -- is clamped as a number: MC++ folds the min or
    // max of two numbers, not of a number and a constant of the DAG, and the operation left
    // between two constants has no variable in the polyhedral image to stand on
    if( Xaux[0].cst() ){
      double const val = Xaux[0].num().val(), clamped = std::min( std::max( val, _Xlow[i] ), _Xupp[i] );
      if( clamped != val ) Xaux[0] = *_dag->add_constant( clamped );
    }
    else{
      if( _Xlow[i] > -0.999*BASE_OPT::INF )
        Xaux[0] = max( Xaux[0], _Xlow[i] );
      if( _Xupp[i] <  0.999*BASE_OPT::INF )
        Xaux[0] = min( Xaux[0], _Xupp[i] );
    }

    _Xelim[i] = Xaux[0];
    VarEl.push_back( _Xvar[i] );
    // A constant is substituted as a plain number: MC++ folds the operations on numbers, not
    // those on the constants of the DAG, which it would keep as operations between constants --
    // sqr(0) for a variable fixed at 0 -- and such an operation has no variable in the
    // polyhedral image to stand on
    VarElExpr.push_back( Xaux[0].cst()? FFVar( Xaux[0].num().val() ): Xaux[0] );
#ifdef CANON__MINLPREF_DEBUG_ELIM
    std::ostringstream ostr;
    ostr << " OF DEPENDENT VARIABLE " << _Xvar[i];
    _dag->output( _dag->subgraph( Xaux ), ostr.str() );
    { std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
#endif
  }

  // Eliminations refused by the uniqueness test or for an inverse that is not defined over the
  // variable ranges. With none left, the model is unchanged: its
  // functions are not moved into a reduced-space operation over all the variables
  if( options.DISPLEVEL && !orefused.str().empty() )
    os << "# NOT ELIMINATED, INVERSE NOT PROVEN UNIQUE:" << orefused.str() << std::endl;
  if( options.DISPLEVEL && !oundefined.str().empty() )
    os << "# NOT ELIMINATED, INVERSE NOT DEFINED OVER THE VARIABLE RANGES:" << oundefined.str() << std::endl;
  if( VarEl.empty() ){
    if( options.DISPLEVEL )
      os << "# NONE ELIMINATED" << std::endl;
    return false;
  }

#ifdef CANON__MINLPREF_DEBUG_ELIM
  for( unsigned j=0; j<VarEl.size(); ++j )
    std::cout << VarEl[j] << " >> " << VarElExpr[j] << std::endl;
#endif
 
  // Building expressions of remaining constraints
#ifdef CANON__MINLPREF_DEBUG_ELIM
  for( unsigned j=0; j<_Fvar.size(); ++j ){
    std::ostringstream ostr;
    ostr << " OF FUNCTION " << _Fvar[j];
    _dag->output( _dag->subgraph( {_Fvar[j]} ), ostr.str() );
    { std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
  }
#endif

  auto Fred = _dag->compose( _Fvar, VarEl, VarElExpr );

  // The functions held by the reduced-space operation are relaxed from the ranges of their
  // variables -- McCormick relaxations by default, as cuts at the mid-point of the ranges -- including
  // the variables in their linear terms, which need no range in the full-space model. With a range
  // that is unbounded, or so wide that the mid-point takes up the digits of the cuts, the constants
  // of the cuts are lost to rounding and the cuts are not valid: no elimination then
  bool rngrelax = false;
  for( auto const& meth : options.OPELIM.RELAX )
    if( meth != options.OPELIM.INT && meth != options.OPELIM.AUX ) rngrelax = true;
  if( rngrelax ){
    std::set<unsigned> Xwide;
    std::vector<FFDep> Xdep( _nX ), Pdep( _nP, FFDep( 0. ) );
    for( unsigned i=0; i<_nX; ++i ) Xdep[i].indep( _Xvar[i].id().second );
    for( unsigned j=0; j<Fred.size(); ++j ){
      if( Felim.count( j ) || !Fred[j].dag() ) continue;
      FFDep Fdep;
      if( _nP ) _dag->eval( 1, &Fred[j], &Fdep, _nX, _Xvar.data(), Xdep.data(), _nP, _Pvar.data(), Pdep.data() );
      else      _dag->eval( 1, &Fred[j], &Fdep, _nX, _Xvar.data(), Xdep.data() );
      if( !options.ELIMLINCTR && Fdep.worst() <= FFDep::L ) continue; // not held by the operation
      for( unsigned i=0; i<_nX; ++i )
        if( Fdep.dep().count( _Xvar[i].id().second ) && !( Op<T>::diam( _Xbnd[i] ) < options.ELIMMAXDIAM ) )
          Xwide.insert( i );
    }
    if( !Xwide.empty() ){
      _Fvar = Fvar0;
      _Flow = Flow0;
      _Fupp = Fupp0;
      _Fbnd = Fbnd0;
      _Xelim = Xelim0;
      if( options.DISPLEVEL ){
        os << "# NONE ELIMINATED: RANGE TOO WIDE FOR THE RELAXATION OF THE REDUCED FUNCTIONS:";
        for( unsigned const& i : Xwide ) os << " " << _Xvar[i];
        os << std::endl;
      }
      return false;
    }
  }

  _erase_functions( Felim );
  for( unsigned j=0, k=0; j<Fred.size(); ++j )
    if( !Felim.count( j ) ) _Fvar[k++] = Fred[j];
  // a function that the substitutions make a number is kept as a constant of the DAG, as the
  // other constant functions are
  for( auto& Fj : _Fvar )
    if( !Fj.dag() ) Fj = *_dag->add_constant( Fj.num().val() );
  _update_model(); // To reflect nonlinearity in refomulated constraints

  // Update reduced variables
  _Xred.clear();
  for( unsigned i=0; i<_nX; ++i )
    if( !_Xelim.count( i ) ) _Xred.insert( i );

  if( options.DISPLEVEL ){
    os << "# INDEPENDENT VARIABLES:";
    for( auto const& i : _Xred ) 
      os << " " << _Xvar[i] << " IN " << _Xbnd[i];
    os << std::endl;
  }

#ifdef CANON__MINLPREF_DEBUG_ELIM
  for( unsigned j=0; j<_nF; ++j )
    _dag->output( _dag->subgraph( {_Fvar[j]} ) );
#endif

  // create DAGEXT subexpression and corresponding operation FFDAGEXT
  // exclude linear constraints from reduced space DAG if options.ELIMLINCTR=true
  std::set<unsigned> Fall;
  for( unsigned j=0; j<_nF; ++j ) Fall.insert( j );
  DAGEXT<T> DAGRS( _dag, _Xred, _Xvar, (options.ELIMLINCTR? Fall: _Fnlin), _Fvar );

  FFDAGEXT<T> OpRS;
  OpRS.options = options.OPELIM;
#ifdef CANON__MINLPREF_DEBUG_ELIM
  std::cout << "Options.OPELIM.RELAX = { ";
  for( auto const & m : OpRS.options.RELAX ) std::cout << m << " ";
  std::cout << "}\n";
#endif

  FFVar** FRS = OpRS( _Xred, _Xvar.data(), &DAGRS );
#ifdef CANON__MINLPREF_DEBUG_ELIM
  std::cout << std::endl;
  for( unsigned i=0; i<DAGRS.nout(); ++i ){
    auto sgFRSi = _dag->subgraph( 1, FRS[i] );
    //auto exFRSi = mc::FFExpr::subgraph( _dag, sgFRSi );
    _dag->output( sgFRSi );
    //std::cout << "FRS[" << i << "] = " << exFRSi[0] << std::endl;
  }  
#endif

  // substitute inverted expressions for FFDAGEXT operation outputs
  unsigned k = 0;
  for( unsigned const& j : (options.ELIMLINCTR? Fall: _Fnlin) )
    _Fvar[j] = *(FRS[k++]);

  // update variable and function size and type
  _sgupdt = true;
  //_update_model();
  if( options.DISPLEVEL ) _display_model( os );

#ifdef CANON__MINLPREF_DEBUG_ELIM
  for( unsigned i=0; i<_nX; ++i ){
    if( _Xelim.count( i ) ) continue;
    std::cout << "VARIABLE " << _Xvar[i] << " IN [" << _Xlow[i] << "," << _Xupp[i] << "]" << std::endl;
  }
  for( unsigned j=0; j<_nF; ++j )
    std::cout << "CONSTRAINT " << _Fvar[j] << " IN [" << _Flow[j] << "," << _Fupp[j] << "]" << std::endl;
#endif

  return true;
}

template <typename T>
inline
unsigned
MINLPREF<T>::_search_reduction_constraints
( std::set<unsigned> Ftpol, std::ostream& os )
{
  if( _Fctreq.empty() ) return 0;

  // Map linear, quadratic and polynomial expressions
  std::set<unsigned> Ftpoleq = Ftpol;
  for( auto itpol=Ftpoleq.begin(); itpol!=Ftpoleq.end(); ){
    if( _Fctreq.count(*itpol) ){
      ++itpol;
      continue;
    }
    itpol = Ftpoleq.erase( itpol );
  }

  // Populate polynomial reduction problem and search
  _SRenv.options = options.SRED;
  // the time left, within the limit set for this MIP
  _SRenv.options.MIPSLV.TIMELIMIT = std::min( options.SRED.MIPSLV.TIMELIMIT,
                                              options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) ) );
  // and within the limit set for the search as a whole
  _SRenv.options.TIMELIMIT = std::min( options.SRED.TIMELIMIT,
                                       options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) ) );

  // A reduction constraint obtained with a division is only implied where the divider does not
  // vanish: the variables whose range contains zero are excluded from the dividers. The range is
  // given by the variable bounds, intersected with the bounds from the last propagation if any;
  // a lifted variable whose bounds were not propagated is unbounded, hence excluded
  if( !_SRenv.options.NODIV && options.REDDIVCHK ){
    for( unsigned ix=0; ix<_nX; ix++ ){
      double xl = _Xlow[ix], xu = _Xupp[ix];
      if( ix < _Xbnd.size() ){
        if( Op<T>::l(_Xbnd[ix]) > xl ) xl = Op<T>::l(_Xbnd[ix]);
        if( Op<T>::u(_Xbnd[ix]) < xu ) xu = Op<T>::u(_Xbnd[ix]);
      }
      if( xl > 0. || xu < 0. ) continue;
      FFVar const* pXvar = _dag->find_var( _Xvar[ix] );
      if( pXvar ) _SRenv.options.NODIVVAR.insert( pXvar );
    }
  }

  // The parameters are part of the coefficients: the reduction constraints hold for all their values
  typename t_red::set_SVar Ppar;
  for( unsigned ip=0; ip<_nP; ip++ ){
    FFVar const* pPvar = _dag->find_var( _Pvar[ip] );
    if( pPvar ) Ppar.insert( pPvar );
  }
  _SRenv.set_parameter( Ppar );
  _SRenv.set_monomials( Ftpol, _SPFvar.data(), &t_ffpoly::mapmon );
  // with options.REDELIM, the search returns the number of linearized monomials, which may be zero
  // with reduction constraints present: the number of reduction constraints is returned here
  _SRenv.search_reductions( Ftpoleq, _SPFvar.data(), &t_ffpoly::mapmon, options.REDELIM );
  if( options.DISPLEVEL > 1 )
    os << _SRenv;
#ifdef CANON__MINLPREF_DEBUG_RED
  {std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
#endif
  return _SRenv.RedCtr().size();
}

template <typename T>
inline
bool
MINLPREF<T>::append_reduction_constraints
( bool const add2dag, std::ostream& os )
{
  _update_options(); // virtual function
  if( options.DISPLEVEL )
    os << "# SEARCHING REDUCTION CONSTRAINTS" << std::endl;
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _tstart = stats.start();
  
  std::set<unsigned> Fall = _Fpol, Ftpol;
  Fall.insert( _Fquad.cbegin(), _Fquad.cend() );
  Fall.insert( _Flin.cbegin(), _Flin.cend() );
  if( !_flatten_functions( Fall, false, &Ftpol ) ) return false;

  // no search without equality constraints: the reduction environment then holds an earlier search, if any
  bool const searched = !_Fctreq.empty();
  unsigned nred = _search_reduction_constraints( Ftpol, os );
  if( options.DISPLEVEL ){
    if( !searched ){}
    else if( _SRenv.interrupted() ){
      os << "# SEARCH STOPPED AT THE TIME LIMIT";
      if( _SRenv.order() ) os << ": ORDER " << _SRenv.order() << " COMPLETED";
      os << std::endl;
    }
    else if( !_SRenv.order() )
      os << "# NO SEARCH: MORE PRODUCTS AT ORDER 1 THAN SRED.PRODMAX" << std::endl;
    else if( _SRenv.order() < options.SRED.ORDER )
      os << "# SEARCH AT ORDER " << _SRenv.order() << ": MORE PRODUCTS AT ORDER " << options.SRED.ORDER
         << " THAN SRED.PRODMAX" << std::endl;
    if( !nred )
      os << "# NONE DETECTED" << std::endl;
    else{
      os << "# " << nred << " REDUCTION CONSTRAINT" << (nred>1?"S":"");
      if( options.REDELIM )
        os << ", " << _SRenv.ElimMon().size() << " MONOMIAL" << (_SRenv.ElimMon().size()>1?"S":"") << " LINEARIZED";
      os << std::endl;
    }
  }
  if( !nred || !add2dag ) return true;

  // Substitute linearized monomials
  if( options.REDELIM ){
    // append auxiliary variables for linearized monomials
    std::map< t_ffmon const*, FFVar const*, lt_ffmon > mapmonlin; 
    std::vector<t_ffpoly> SPX; // with AUXINT, a monomial in integer variables is an integer variable
    for( auto const& monlin : _SRenv.ElimMon() ){
      auto [pauxlin,pvarlin] = _insert_ffmon( monlin, t_ffpoly::Options::MONOM, false );
      bool const monint = options.AUXINT && _integer_valued( *pauxlin, SPX );
      _Xlift[_Xvar.size()] = *pauxlin; // <- stores monomial DAG expression
      _Xvar.push_back( *pvarlin );
      _Xlow.push_back( -BASE_OPT::INF );
      _Xupp.push_back(  BASE_OPT::INF );
      //_Xbnd.push_back( T( -BASE_OPT::INF, BASE_OPT::INF ) );
      _Xtyp.push_back( monint? 1: 0 );
      mapmonlin[&monlin] = pvarlin;
#ifdef CANON__MINLPBND_DEBUG_RED
      std::cout << "Linearized monomial " << *pvarlin << " := " << monlin.display(t_ffpoly::Options::MONOM) << std::endl;
      _dag->output( _dag->subgraph( 1, pauxlin ) );
#endif
    }

    // substitute auxiliary variables in existing polynomial expressions, except those multiplied
    // or divided to obtain the reduction constraints: these are free of the linearized monomials
    // and must be enforced as they are for the auxiliary variables to match their monomials
    for( auto const& i : Ftpol ){
      if( _SRenv.UsedCtr().count( i ) ) continue;
      // start with substituting most complex monomial
      for( auto itmonlin=mapmonlin.rbegin(); itmonlin!=mapmonlin.rend(); ++itmonlin ){
        auto const& [pmonlin,pvarlin] = *itmonlin;
        for( auto itmon=_SPFvar[i].mapmon().begin(); itmon!=_SPFvar[i].mapmon().end(); ){
          auto const& [mon,coef] = *itmon;
          if( !pmonlin->subseteq( mon ) ){
            ++itmon;
            continue;
          }
          t_ffmon newmon( mon );
          newmon -= *pmonlin;
          newmon += t_ffmon( pvarlin );
          _SPFvar[i].mapmon().insert( std::make_pair( newmon, coef ) );
          itmon = _SPFvar[i].mapmon().erase( itmon );
        }
      }
      // substitute existing DAG expression
      _Fvar[i] = _insert_ffpol( _SPFvar[i] );
#ifdef CANON__MINLPBND_DEBUG_RED
      std::ostringstream ostr; ostr << " of polynomial expression F[" << i << "]";
      _dag->output( _dag->subgraph( 1, &_Fvar[i] ), ostr.str() );
#endif
    }

    // substitute auxiliary variables in reduction polynomial expressions: only for the linearized
    // monomials themselves, not inside their multiples, so that the reduction constraints remain
    // linear in the auxiliary variables with constant coefficients
    _SPFvar = _SRenv.RedCtr(); // local copy
    for( unsigned i=0; i<_SPFvar.size(); ++i ){
      for( auto itmonlin=mapmonlin.rbegin(); itmonlin!=mapmonlin.rend(); ++itmonlin ){
        auto const& [pmonlin,pvarlin] = *itmonlin;
        for( auto itmon=_SPFvar[i].mapmon().begin(); itmon!=_SPFvar[i].mapmon().end(); ){
          auto const& [mon,coef] = *itmon;
          if( !pmonlin->subseteq( mon ) || !mon.subseteq( *pmonlin ) ){
            ++itmon;
            continue;
          }
          t_ffmon newmon( mon );
          newmon -= *pmonlin;
          newmon += t_ffmon( pvarlin );
          _SPFvar[i].mapmon().insert( std::make_pair( newmon, coef ) );
          itmon = _SPFvar[i].mapmon().erase( itmon );
        }
      }
      // append new DAG expression and bounds
      _Fvar.push_back( _insert_ffpol( _SPFvar[i] ) );
      _Flow.push_back( 0. );
      _Fupp.push_back( 0. );
#ifdef CANON__MINLPBND_DEBUG_RED
      std::ostringstream ostr; ostr << " of reduction polynomial cut F[" << _Fvar.size()-1 << "]";
      _dag->output( _dag->subgraph( 1, &_Fvar.back() ), ostr.str() );
#endif
    }
  }
  
  // Append reduction polynomial cuts without linearization
  else{
    // Append reduction polynomial cuts
    for( auto const& red : _SRenv.RedCtr() ){
      _Fvar.push_back( _insert_ffpol( red ) );
      _Flow.push_back( 0. );
      _Fupp.push_back( 0. );
#ifdef CANON__MINLPBND_DEBUG_RED
      std::ostringstream ostr; ostr << " of reduction polynomial cut F[" << _Fvar.size()-1 << "]";
      _dag->output( _dag->subgraph( 1, &_Fvar.back() ), ostr.str() );
#endif
    }
  }

  // update variable and function size and type
  assert( _Fvar.size() == _Flow.size() && _Fvar.size() == _Fupp.size() ); 
  _sgupdt = true;
  _update_model();
  update_bounds( nullptr, nullptr, nullptr, false, os );
  if( options.DISPLEVEL ) _display_model( os );
  
  return true;
}

template <typename T>
inline
bool
MINLPREF<T>::export_model
( std::string const gmsfile, double const* Xstart, std::ostream& os )
{
  if( !_issetup ) throw Exceptions( Exceptions::SETUP );
  _update_options(); // virtual function
  if( gmsfile.empty() ){
    if( options.DISPLEVEL > 0 )
      os << std::endl << "# GAMS FILENAME UNSPECIFIED" << std::endl;
    return false;
  }

  // Write relaxed model to GAMS file
  if( options.DISPLEVEL > 0 )
    os << std::endl << "# WRITING MODEL TO FILE: " << gmsfile << std::endl;
  GAMSWRITER<T> GMS;
  typename GAMSWRITER<T>::MODELTYPE type = (_Fgal.empty() && _Fpol.empty()?
                                           (_Fquad.empty()? GAMSWRITER<T>::MODELTYPE::LIN:
                                                            GAMSWRITER<T>::MODELTYPE::QUAD):
                                                            GAMSWRITER<T>::MODELTYPE::NLIN);

  //for( unsigned i=0; i<_nX; i++ ){
  //  if( Xinc && i<_nX0 )
  //    GMS.add_variable( _Xvar[i], _Xtyp[i], &_Xbnd[i], &Xinc[i] );
  //  else if( !_Xini.empty() && i<_nX0 ) // issue is GAMS passes an initialization by default...
  //    GMS.add_variable( _Xvar[i], _Xtyp[i], &_Xbnd[i], &_Xini[i] );
  //  else
  //    GMS.add_variable( _Xvar[i], _Xtyp[i], &_Xbnd[i], nullptr );
  //}
  for( unsigned i=0; i<_nX0; i++ ){
    if( _Xelim.count( i ) ) continue;
#ifdef CANON__MINLPREF_DEBUG_EXPORT
    std::cout << "MINLPREF::export_model ** Adding original variable " << _Xvar[i] << std::endl;
#endif
    GMS.add_variable( _Xvar[i], _Xtyp[i], &_Xbnd[i], Xstart? &Xstart[i]: nullptr );
    //std::cout << _Xvar[i] << " in " << _Xbnd[i] << std::endl;
#ifdef CANON__MINLPREF_DEBUG_INITIALS
    if( Xstart ) std::cout << "Xstart[ " << i << "] = " << Xstart[i] << std::endl;
#endif
  }
  std::vector<double> Xfull;
  if( Xstart ) Xfull = _lifted_values( Xstart, _Pval.size()==_nP? _Pval.data(): nullptr );
  for( auto const& [i,Fi] : _Xlift ){
#ifdef CANON__MINLPREF_DEBUG_EXPORT
    std::cout << "MINLPREF::export_model ** Adding lifted variable " << _Xvar[i] << std::endl;
#endif
    if( !Xstart || std::isnan( Xfull[i] ) )
      GMS.add_variable( _Xvar[i], _Xtyp[i], &_Xbnd[i], nullptr );
    else{
      GMS.add_variable( _Xvar[i], _Xtyp[i], &_Xbnd[i], &Xfull[i] );
#ifdef CANON__MINLPREF_DEBUG_INITIALS
      std::cout << "Xstart[ " << i << "] = " << Xfull[i] << std::endl;
#endif
    }
  }

  GMS.set_functions( _dag, type, _nF, _Fvar.data(), _nX, _Xvar.data() );
  GMS.set_objective( 0, _objsense>0? BASE_OPT::MAX: BASE_OPT::MIN );
  GMS.set_constraints( 0, _nF, _Fbnd.data() );
  GMS.write( gmsfile );
  return true;
}

template <typename T>
inline
void
MINLPREF<T>::_erase_functions
( std::set<unsigned> const& Fndx )
{
  if( Fndx.empty() ) return;
  for( auto it = Fndx.crbegin(); it != Fndx.crend(); ++it ){
    _Fvar.erase( _Fvar.begin() + *it );
    _Flow.erase( _Flow.begin() + *it );
    _Fupp.erase( _Fupp.begin() + *it );
    if( *it < _Fbnd.size() ) _Fbnd.erase( _Fbnd.begin() + *it );
  }

  // Update indices of quadratized functions -- the quadratic forms are discarded if one of
  // these functions is erased, as they no longer match the functions
  std::set<unsigned> Fsquad;
  for( unsigned const& j : _Fsquad ){
    if( Fndx.count( j ) ){
      Fsquad.clear();
      _SQenv.reset();
      break;
    }
    unsigned shift = 0;
    for( unsigned const& k : Fndx ) if( k < j ) ++shift;
    Fsquad.insert( j - shift );
  }
  _Fsquad.swap( Fsquad );
}

template <typename T>
inline
std::vector<double>
MINLPREF<T>::_lifted_values
( double const* X, double const* P )
{
  std::vector<double> Xfull( _nX, 0. );
  for( unsigned i=0; i<_nX0; ++i ) Xfull[i] = X[i];
  for( auto const& [i,Fi] : _Xlift ){
    try{
      if( _nP && P ) _dag->eval( 1, &Fi, &Xfull[i], i, _Xvar.data(), Xfull.data(), _nP, _Pvar.data(), P );
      else           _dag->eval( 1, &Fi, &Xfull[i], i, _Xvar.data(), Xfull.data() );
    }
    catch(...){
      Xfull[i] = std::numeric_limits<double>::quiet_NaN();
    }
  }
  return Xfull;
}

template <typename T>
inline
void
MINLPREF<T>::Options::display
( std::ostream& out )
const
{
  // Display MINLPREF Options
  out << std::left;
  out << std::setw(60) << "  APPEND NCO CUTS"
      << (NCOCUTS?"Y\n":"N\n");
  if( NCOCUTS ){
    out << std::setw(60) << "  METHOD FOR NCO CUTS";
    switch( NCOADIFF ){
     case FSA: out << "FSA\n"; break;
     case ASA: out << "ASA\n"; break;
    }
  }
  out << std::setw(60) << "  MAXIMUM CONSTRAINT PROPAGATION LOOPS"
      << CPMAX << std::endl;
  out << std::setw(60) << "  THRESHOLD FOR CONSTRAINT PROPAGATION LOOP"
      << std::fixed << std::setprecision(0)
      << CPTHRES*1e2 << "%\n";
  out << std::setw(60) << "  MAXIMUM CPU TIME (SEC)"
      << std::scientific << std::setprecision(1)
      << TIMELIMIT << std::endl;
  out << std::setw(60) << "  INTEGER AUXILIARY VARIABLES"
      << (AUXINT?"Y\n":"N\n");
  out << std::setw(60) << "  DISPLAY LEVEL"
      << DISPLEVEL << std::endl;
}

} // end namescape mc

#endif
