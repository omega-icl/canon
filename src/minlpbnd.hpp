// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_MINLPBND Bounding of Factorable Mixed-Integer Nonlinear Programs using MC++
\author Benoit Chachuat <tt>(b.chachuat@imperial.ac.uk)</tt>
\version 5
\date 2026

Consider a nonlinear optimization problem in the form:
\f{align*}
\mathcal{P}:\quad & \min_{x_1,\ldots,x_n}\ f(x_1,\ldots,x_n)\\
& {\rm s.t.}\ \ g_j(x_1,\ldots,x_n)\ \leq,=,\geq\ 0,\ \ j=1,\ldots,m\\
& \qquad x_i^L\leq x_i\leq x_i^U,\ \ i=1,\ldots,n\,,
\f}
where \f$f, g_1, \ldots, g_m\f$ are factorable, possibly nonlinear, real-valued functions; and \f$x_1, \ldots, x_n\f$ can be either continuous or integer decision variables. The class mc::MINLPBND computes rigorous bounds on the global solution of such (MI)NLP problems using various set arithmetics, as available in <A href="https://projects.coin-or.org/MCpp">MC++</A>.

\section sec_MINLPBND_bound How to Compute a Rigorous Bound on the Global Solution Value of my Optimization Model?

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
    case mc::MINLPBND<I>::MIP::OPTIMAL:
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

The return value of mc::MINLPBND is per the enumeration mc::MIPSLV<I>::STATUS (also mc::MINLPBND<I>::MIP::STATUS). The MIP solver is selected at run time with mc::MINLPBND::Options::MIPSLV::SOLVER, among the solvers compiled in (GUROBI, CPLEX, HIGHS). The following result is displayed (with the option mc::MINLPBND::Options::MIPSLV::DISPLEVEL defaulting to 1):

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

Other options can be modified to tailor the relaxations, tune the MIP solver, set a maximum CPU time, etc. These options can be modified through the public member mc::MINLPBND::options.
*/

//- Enable RLT cuts in addition to quadratization

#ifndef CANON__MINLPBND_HPP
#define CANON__MINLPBND_HPP

#include <stdexcept>
#include <chrono>

#include "minlpref.hpp"
#include "mipslv.hpp"

#include "polimage.hpp"
#include "scmodel.hpp"

//#undef CANON__MINLPBND_DEBUG
//#define CANON__MINLPBND_DEBUG_LIFT
//#define CANON__MINLPBND_SHOW_REDUC

namespace mc
{

//! @brief C++ base class for global bounding of factorable MINLP using MC++
////////////////////////////////////////////////////////////////////////
//! mc::MINLPBND is a C++ class for global bounding of factorable MINLP
//! using MC++
////////////////////////////////////////////////////////////////////////
template< typename T >
class MINLPBND
//#if defined (CANON__WITH_GAMS)
//: protected virtual  GAMSIO,
//  public virtual     MINLPREF<T>
//#else
: protected virtual  ModelReader,
  public virtual     MINLPREF<T>
//#endif
{
  // Typedef's
  typedef SMon< unsigned, std::less<unsigned> > t_mon;
  typedef lt_SMon< std::less<unsigned> > lt_mon;
  
  typedef SPoly< unsigned, std::less<unsigned> > t_poly;
  typedef std::map< t_mon, double, lt_mon > map_poly;
  typedef std::pair< t_mon const*, t_mon const* > t_prodmon;

  typedef SQuad< unsigned, std::less<unsigned> > t_quad;
  typedef lt_SQuad< std::less<unsigned> > lt_quad;

  typedef SLiftEnv t_lift;
  typedef SElimEnv t_elim;

public:

  //! @brief MIP solver of the polyhedral relaxations, with the solver selected at run time in options.MIPSLV.SOLVER
  typedef MIPSLV<T> MIP;

  //using BASE_NLP::dag;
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

  using MINLPREF<T>::problem_class;
  using MINLPREF<T>::dag;
  using MINLPREF<T>::variables;
  using MINLPREF<T>::lifted_variables;
  using MINLPREF<T>::eliminated_variables;
  using MINLPREF<T>::reduced_variables;
  using MINLPREF<T>::invertible_constraints;
  using MINLPREF<T>::contains_dagext;
  using MINLPREF<T>::functions;
  using MINLPREF<T>::variable_bounds;
  using MINLPREF<T>::update_bounds;
  using MINLPREF<T>::update_parameters;
  using MINLPREF<T>::propagate_bounds;
  using MINLPREF<T>::flatten_linear_functions;
  using MINLPREF<T>::flatten_quadratic_functions;
  using MINLPREF<T>::flatten_polynomial_functions;
  using MINLPREF<T>::lift_polynomial_subexpressions;
  using MINLPREF<T>::quadratize_polynomial_functions;
  using MINLPREF<T>::eliminate_invertible_constraints;
  using MINLPREF<T>::export_model;

  using ModelReader::read;

protected:

  using MINLPREF<T>::_dag;
  using MINLPREF<T>::_issetup;
  using MINLPREF<T>::_objsense;

  using MINLPREF<T>::_nP;
  using MINLPREF<T>::_Pvar;
  using MINLPREF<T>::_Pval;
  using MINLPREF<T>::_Pbnd;

  using MINLPREF<T>::_nX;
  using MINLPREF<T>::_nX0;
  using MINLPREF<T>::_nX1;
  using MINLPREF<T>::_Xvar;
  using MINLPREF<T>::_Xbnd;
  using MINLPREF<T>::_Xtyp;
  using MINLPREF<T>::_Xlin;
  using MINLPREF<T>::_Xquad;
  using MINLPREF<T>::_Xpol;
  using MINLPREF<T>::_Xgal;
  using MINLPREF<T>::_Xlift;
  using MINLPREF<T>::_Xelim;
  //using MINLPREF<T>::_Xobj;
  
  using MINLPREF<T>::_nF;
  using MINLPREF<T>::_Fvar;
  using MINLPREF<T>::_Fbnd;
  using MINLPREF<T>::_Flin;
  using MINLPREF<T>::_Fquad;
  using MINLPREF<T>::_Fpol;
  using MINLPREF<T>::_Fgal;
  using MINLPREF<T>::_Fops;
  using MINLPREF<T>::_Fallops;
  using MINLPREF<T>::_Fsquad;
  using MINLPREF<T>::_lifted_values;

  using MINLPREF<T>::_SQenv;

  //! @brief Constraint propagation as in MINLPREF, timed in Stats::walltime_cprop
  int _propagate_bounds
    ()
    {
      auto const tstart = stats.start();
      int const flag = MINLPREF<T>::_propagate_bounds();
      stats.walltime_cprop += stats.walltime( tstart );
      return flag;
    }
  using MINLPREF<T>::_dwk;
  using MINLPREF<T>::_Iwk;
  using MINLPREF<T>::_CPbnd;
  using MINLPREF<T>::_IINF;

  using MINLPREF<T>::_tstart;

protected:

  //! @brief environment for sparse quadratic form
  t_quad                    _SCQenv;
  //! @brief vector of auxiliary variables
  std::vector< FFVar >      _Xaux;
  //! @brief Maps of participating monomials in DAG, one for each relaxation method: the same
  //!        monomial key means different expressions with different bases or scalings
  std::map< int, std::map< t_mon, FFVar, lt_mon > > _Xmonmeth;
  //! @brief Map of participating monomials of the relaxation method being processed
  std::map< t_mon, FFVar, lt_mon >* _pXmon;

  //! @brief Polyhedral image environment
  PolImg<T>                 _POLenv;
  //! @brief Polyhedral image constant parameters
  std::vector< PolVar<T> >  _POLPvar;
  //! @brief Polyhedral image decision variables
  std::vector< PolVar<T> >  _POLXvar;
  //! @brief Polyhedral image auxiliary variables
  std::vector< PolVar<T> >  _POLXaux;
  //! @brief Map of monomials in polyhedral image
  std::map< t_mon, PolVar<T>, lt_mon > _POLXmon;
  //! @brief Map of monomial products in polyhedral image
  std::map< t_prodmon, PolVar<T>, lt_quad > _POLXprodmon;
  //! @brief Polyhedral image function variables
  std::vector< PolVar<T> >  _POLFvar;
  //! @brief Storage vector for function evaluation in polyhedral relaxation arithmetic
  std::vector< PolVar<T> >  _POLwk;

  //! @brief Chebyshev model environment
  SCModel<T>* _SCMenv;
  //! @brief Chebyshev variables
  std::vector< SCVar<T> >   _SCMXvar;
  //! @brief Chebyshev constraint variables
  std::vector< SCVar<T> >   _SCMFvar;
  //! @brief Storage vector for function evaluation in Chebyshev arithmetic
  std::vector< SCVar<T> >   _SCMwk;
  //! @brief Chebyshev basis map
  std::map< t_mon, FFVar, lt_mon > _SCMXmon;

  //! @brief MIP solver
  MIP*                      _MIPSLV;

public:

  //! @brief Constructor
  MINLPBND
    ()
    : _pXmon( nullptr ),
      _SCMenv( nullptr ),
      _MIPSLV( nullptr )
    { _MIPSLV = new MIP; }

  //! @brief Destructor
  virtual ~MINLPBND
    ()
    {
      // Release the MIP solver of _SCQenv before _MIPSLV: both may hold a Gurobi
      // environment, and if _MIPSLV is deleted first, Gurobi process-global state is
      // freed before _SCQenv's destructor runs.
      _SCQenv.release_mip();
      delete _MIPSLV;
      delete _SCMenv;
    }

  //! @brief Copy constructor using deep-copy semantics for prepared MINLP state
  MINLPBND
    ( MINLPBND<T> const& src )
    : MINLPBND()
    { deep_copy_from( src ); }

  //! @brief Assignment operator using deep-copy semantics for prepared MINLP state
  MINLPBND<T>& operator=
    ( MINLPBND<T> const& src )
    {
      if( this != &src ) deep_copy_from( src );
      return *this;
    }

  //! @brief Deep-copy current reformulated MINLP state and options from another MINLPBND
  //!        Active runtime relaxation / solver state is intentionally reset.
  void deep_copy_from
    ( MINLPBND<T> const& src,
      bool const copy_stats = true,
      std::ostream& os = std::cout );

  //! @brief MINLPBND options
  struct Options
  : public MINLPREF<T>::Options
  {
    using MINLPREF<T>::Options::TIMELIMIT;
    using MINLPREF<T>::Options::DISPLEVEL;
    using MINLPREF<T>::Options::PSDQUADCUTS;
    using MINLPREF<T>::Options::DCQUADCUTS;
    using MINLPREF<T>::Options::DCQUADTOL;
    using MINLPREF<T>::Options::DCQUADMAXRATIO;

    //! @brief Reset to the default options of a bounder in a complete search (mc::MINLGO, mc::MINLCP): the bounder of the presolve if <a>presolve</a>, else that of the search; with <a>reduced</a>, for a reduced-space search where variables are eliminated through invertible equality constraints; with <a>nonconvex</a>, for a relaxation that retains quadratic, nonlinear and disjunctive terms for the MIP solver
    void reset_search
      ( bool const presolve, bool const reduced=false, bool const nonconvex=false );

    //! @brief Reset options
    void reset
      ()
      {
        MINLPREF<T>::Options::reset();

        RELAXMETH               = { DRL };

        SUBSETDRL               = 0;
        SUBSETSCM               = 0;

        OBBTMIG                 = 1e-6;
        OBBTMAX                 = 5;
        OBBTTHRES               = 5e-2;
        OBBTBKOFF               = 1e-7;
        OBBTLIN                 = 1;
        OBBTCONT                = true;
        BKPTDELTA               = 0.;
        BKPTVARS                = ALLVARS;

        LINCTRSEP               = false;
        BCHPRIM                 = 0;

        MONSCALE                = true;
        SCMODPROP               = 3;
        SCMODCUTS               = 0;
        SCMODDMAX               = BASE_OPT::INF;
        SCMODEL.reset();
        SCMODEL.MIXED_IA        = true;
        SCMODEL.MIG_ATOL        = 1e-13; // compatibility with Gurobi
        
        POLIMG.reset();
        POLIMG.BREAKPOINT_TYPE  = PolImg<T>::Options::BIN;
        POLIMG.ALLOW_DISJ       = {};
        
        MIPSLV.reset();
        MIPSLV.SAFEBND          = MIP::SAFELP; // proven LP bounds in lower bounding and OBBT
        MIPSLV.DISPLEVEL        = 0;
        //MIPSLV.DUALRED        = 1;
        //MIPSLV.PRESOLVE       = 1;
        MIPSLV.TIMELIMIT        = TIMELIMIT;
        
        SCQUAD.reset();
        SCQUAD.BASIS            = t_quad::Options::CHEB;
        SCQUAD.ORDER            = t_quad::Options::INC;
        SCQUAD.REDUC            = false;
      }

    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Assignment operator
    Options& operator=
      ( Options const& options )
      {
        MINLPREF<T>::Options::operator=( options );
        RELAXMETH     = options.RELAXMETH;
        SUBSETDRL     = options.SUBSETDRL;
        SUBSETSCM     = options.SUBSETSCM;
        OBBTMIG       = options.OBBTMIG;
        OBBTMAX       = options.OBBTMAX;
        OBBTTHRES     = options.OBBTTHRES;
        OBBTBKOFF     = options.OBBTBKOFF;
        OBBTLIN       = options.OBBTLIN;
        OBBTCONT      = options.OBBTCONT;
        BKPTDELTA     = options.BKPTDELTA;
        BKPTVARS      = options.BKPTVARS;
        LINCTRSEP     = options.LINCTRSEP;
        BCHPRIM       = options.BCHPRIM;
        MONSCALE      = options.MONSCALE;
        SCMODPROP     = options.SCMODPROP;
        SCMODCUTS     = options.SCMODCUTS;
        SCMODDMAX     = options.SCMODDMAX;
        SCMODEL       = options.SCMODEL;
        POLIMG        = options.POLIMG;
        SCQUAD        = options.SCQUAD;
        MIPSLV        = options.MIPSLV;
        return *this ;
      }

    //! @brief Relaxation strategy
    enum RELAX{
      DRL=0,  //!< McCormick-derived polyhedral cuts
      DRLQ,   //!< McCormick-derived polyhedral and quadratic cuts
      SCDRL,  //!< Chebyshev-derived polyhedral cuts (controlled by parameters SCMODPROP and SCMODCUT)
      SCQ     //!< Chebyshev-derived polyhedral and quadratic cuts (controlled by parameters SCMODPROP and SCMODCUT)
    };

    //! @brief Relaxation methods
    std::set<RELAX> RELAXMETH;
    //! @brief Exclusion from decomposition-relaxation-linearization: 0: none; 1: non-polynomial functions; 2: polynomial functions
    unsigned SUBSETDRL;
    //! @brief Exclusion from Chebyshev model: 0: none; 1: non-polynomial functions; 2: polynomial functions
    unsigned SUBSETSCM;
    //! @brief Minimum variable range for application of bounds tighteneting
    double   OBBTMIG;
    //! @brief Maximum rounds of optimization-based bounds tighteneting
    unsigned OBBTMAX;
    //! @brief Threshold for repeating optimization-based bounds tighteneting (minimum relative reduction in any variable)
    double   OBBTTHRES;
    //! @brief Backoff of tightened variable bounds to compensate for numerical errors
    double   OBBTBKOFF;
    //! @brief Whether to apply optimization-based bounds tighteneting on: 0: linear constraints only; 1: linear constraints first; 2: joint linear & nonlinear constraints
    unsigned OBBTLIN;
    //! @brief Whether to relax binary/integer variables as continuous during optimization-based bounds tighteneting
    bool     OBBTCONT;
    //! @brief Variables given breakpoints by refine_polrelax
    enum BKPT_VARS{
      ALLVARS=0,  //!< Every variable of the polyhedral image that takes part in cuts, intermediate factors of the DAG included
      MODELVARS,  //!< Variables of the reformulated model only: original, lifted and auxiliary variables
      ORIGVARS    //!< Variables of the original model only
    };
    //! @brief Breakpoints added by refine_polrelax around the point of the relaxation: besides the point itself, at the point -/+ width/BKPTDELTA, where width is that of the interval between breakpoints that holds the point (as in the adaptive partitioning of Nagarajan et al., 2019); 0 for the point only [Default: 0]
    double   BKPTDELTA;
    //! @brief Variables given breakpoints by refine_polrelax (BKPT_VARS) [Default: ALLVARS]
    int      BKPTVARS;
    //! @brief Whether to separate linear constraints prior to relaxation
    bool     LINCTRSEP;
    //! @brief Set higher branch priority to primary variables (e.g. over auxiliary variables in quadratization)
    unsigned BCHPRIM;
    //! @brief Whether to scale monomials in sparse quadratic form
    bool     MONSCALE;
    //! @brief Chebyhev model propagation order (0: no propag.)
    unsigned SCMODPROP;
    //! @brief Chebyhev model cut order (0: same as propag.)
    unsigned SCMODCUTS;
    //! @brief Chebyhev model maximum diameter for cut generation
    double   SCMODDMAX;
    //! @brief CModel options
    typename SCModel<T>::Options SCMODEL;
    //! @brief PolImg (polyhedral relaxation) options
    typename PolImg<T>::Options POLIMG;
    //! @brief SQuad options for quadratization of sparse Chebyshev models
    typename t_quad::Options SCQUAD;
    //! @brief MIPSLV (mixed-integer optimization) options, incl. the solver in MIPSLV.SOLVER -- with safe bounds MIPSLV.SAFEBND = SAFELP by default (proven bounds of the LP relaxations and of the bound tightening LPs, backed-off bounds of the MIP relaxations), see mc::MIPSLV
    typename MIP::Options MIPSLV;

    //! @brief Display
    void display
      ( std::ostream& out=std::cout )
      const;
  } options;

  //! @brief MINLPBND computational statistics
  struct Stats
  : MINLPREF<T>::Stats
  {
    using MINLPREF<T>::Stats::start;
    using MINLPREF<T>::Stats::walltime;
    using MINLPREF<T>::Stats::to_time;

    //! @brief Reset statistics
    void reset()
      { walltime_cprop = walltime_polimg = walltime_setmip = walltime_slvmip =
        std::chrono::microseconds(0); total_slvmip = 0; }
    //! @brief Display statistics
    void display
      ( std::ostream& os = std::cout )
      const
      { os << std::fixed << std::setprecision(2) << std::right
           << std::endl
           << "#  WALL-CLOCK TIMES" << std::endl
           << "#  CTR PROPAG: " << std::setw(10) << to_time( walltime_cprop )  << " SEC" << std::endl
           << "#  POL IMAGE:  " << std::setw(10) << to_time( walltime_polimg ) << " SEC" << std::endl
           << "#  MIP SETUP:  " << std::setw(10) << to_time( walltime_setmip ) << " SEC" << std::endl
           << "#  MIP SOLVE:  " << std::setw(10) << to_time( walltime_slvmip ) << " SEC, "
                                << total_slvmip << " PROBLEMS" << std::endl   << std::endl; }
    //! @brief Cumulated wall-clock time for constraint propagation (in microseconds)
    std::chrono::microseconds walltime_cprop;
    //! @brief Cumulated wall-clock time for polyhedral relaxation construction (in microseconds)
    std::chrono::microseconds walltime_polimg;
    //! @brief Cumulated wall-clock time for setting-up MIP model (in microseconds)
    std::chrono::microseconds walltime_setmip;
    //! @brief Cumulated wall-clock time for solving MIP model (in microseconds)
    std::chrono::microseconds walltime_slvmip;
    //! @brief Total number of MIP model solves
    unsigned total_slvmip;
  } stats;

  //! @brief Setup optimization model before bounding
  void setup
    ( std::ostream& os=std::cout );

  //! @brief Propagate bounds, starting with variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a>, and using the options specified in <a>MINLPREF::Options::CPMAX</a> and <a>MINLPREF::Options::CPTHRES</a> -- returns updated variable bounds <a>X</a>
  bool propagate_bounds
    ( T const* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      const bool resetbnd=true, std::ostream& os=std::cout )
    {
      auto tstart = stats.start();
      bool flag = MINLPREF<T>::propagate_bounds( Xbnd, Pval, Finc, resetbnd, os );
      stats.walltime_cprop += stats.walltime( tstart );
      return flag;
    }

  //! @brief Set polyhedral relaxation
  void init_polrelax
    ();

  //! @brief Update polyhedral relaxation cuts
  void update_polrelax
    ( unsigned const addcut=2, bool const contcuts=false, bool const resetcut=true );

  //! @brief Refine the polyhedral relaxation by adding breakpoints to the variables selected by
  //!        options.BKPTVARS: at the point of the last relaxation (and around it with
  //!        options.BKPTDELTA), and at the point <a>Xinc</a> of the original variables if given.
  //!        If none of these is new, the widest interval between breakpoints of each variable is
  //!        bisected. Returns the number of breakpoints added, 0 only if every interval is too
  //!        narrow to be divided
  unsigned refine_polrelax
    ( double const* Xinc=nullptr, bool const resetcuts=true );

  //! @brief Setup and solve model relaxation in the variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a> at point <a>Xinc</a>, and applying <a>nref</a> breakpoint refinements
  int relax_model
    ( T const* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      double const* Xinc=nullptr, unsigned const nref=0, bool const resetbnd=true,
      bool const reinit=true, std::string const gmsfile="", std::ostream& os=std::cout );

  //! @brief Setup and solve model relaxation in the variable subdomain <a>Xbnd</a> at a given point <a>Xval</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a> at point <a>Xinc</a>, and applying <a>nref</a> breakpoint refinements
  int relax_eval
    ( double const* Xval, T const* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      double const* Xinc=nullptr, unsigned const nref=0, bool const resetbnd=true,
      bool const reinit=true, std::ostream& os=std::cout );

  //! @brief Setup and solve bound reduction problems using polyhedral relaxations of optimization model, starting with variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a>, and using the options specified in <a>MINLPBND::Options::OBBTMAX</a> and <a>MINLPBND::Options::OBBTTHRES</a> -- returns updated variable bounds <a>X</a>, and number of iterative refinements <a>nred</a>
  int reduce_bounds
    ( unsigned& nred, T* Xbnd=nullptr, double const* Pval=nullptr, double const* Finc=nullptr,
      bool const resetbnd=true, bool const reinit=true );

  //! @brief Enclose the range of the model functions over the variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, by forward evaluation in interval arithmetic and, with <a>scmord</a> > 0, in sparse Chebyshev model arithmetic of that order for the functions in <a>Fndx</a> (all the functions if null); the two enclosures of a function are intersected. The ranges the functions are constrained to play no part. A function that cannot be evaluated has enclosure [-BASE_OPT::INF,BASE_OPT::INF]. If <a>Xenc</a> is given, it returns the subdomain of the original variables within their declared bounds, where the range of a variable eliminated by eliminate_invertible_constraints encloses its expression in the other variables. Returns false, leaving <a>Fenc</a> and <a>Xenc</a> unchanged, if the subdomain is empty within the declared variable bounds
  bool enclose_functions
    ( std::vector<T>& Fenc, T const* Xbnd=nullptr, double const* Pval=nullptr,
      unsigned const scmord=0, std::set<unsigned> const* Fndx=nullptr,
      std::vector<T>* Xenc=nullptr );

  //! @brief Bound function <a>iF</a> of the model from above (<a>uplo</a> true) or from below over the variable subdomain <a>Xbnd</a>, with optional model constants <a>Pval</a>, by maximising or minimising its polyhedral relaxation with the ranges of all the functions ignored: the bound holds at every point of the subdomain, whether or not it satisfies the constraints. With <a>setup</a> false, the relaxation of the previous call is solved again for another function or direction, and <a>Xbnd</a>, <a>Pval</a>, <a>reinit</a> are not used. The bound is returned in <a>Fbnd</a> when the status returned is MIP::OPTIMAL or MIP::SUBOPTIMAL -- proven for an LP relaxation with the safe bounds of options.MIPSLV.SAFEBND -- and the point of the relaxation, for the original variables, in <a>Xsol</a> if given (left empty without a solution)
  int bound_function
    ( unsigned const iF, bool const uplo, double& Fbnd, T const* Xbnd=nullptr,
      double const* Pval=nullptr, bool const setup=true, bool const reinit=true,
      std::vector<double>* Xsol=nullptr );

  //! @brief Value of function <a>iF</a> of the model at the point <a>Xval</a> of the original variables, with optional model constants <a>Pval</a> -- NaN if it cannot be evaluated
  double eval_function
    ( unsigned const iF, double const* Xval, double const* Pval=nullptr );

  //! @brief Reduce the model: constraint propagation from the subdomain <a>Xbnd</a> of the original variables (their declared bounds if null), with optional model constants <a>Pval</a>, then, with <a>level</a> 1 or 2, elimination of variables through invertible equality constraints for a reduced-space search. On return, <a>Xbnd</a> holds the propagated bounds. Returns false if constraint propagation finds the model infeasible, in which case nothing is eliminated
  bool reduce_model
    ( int const level, T* Xbnd=nullptr, double const* Pval=nullptr, std::ostream& os=std::cout );

  //! @brief Reformulate the model by <a>level</a> -- 0: none; 1: lifting of polynomial subexpressions preserving factorization, then flattening of the linear, quadratic and polynomial functions; 2: as 1, with quadratization of the polynomial functions; 3: as 1, without preserving factorization and with lifting of divisions; 4: as 3, with quadratization -- then search and append reduction constraints if <a>redcuts</a> > 0. options.TIMELIMIT is the time allowed for the whole, and holds the time left on return
  void reformulate_model
    ( int const level, int const redcuts=0, std::ostream& os=std::cout );

    //! @brief Test whether all variables of a given type are bounded
  bool bounded_domain
    ( double const& maxdiam, FFDep::TYPE const type )
    const;

  //! @brief Get const pointer to MIP solver
  MIP const* relax_solver
    ()
    const
    { return _MIPSLV; }

  //! @brief Get non-const pointer to MIP solver
  MIP * relax_solver
    ()
    { return _MIPSLV; }

private:

  //! @brief Update MINLPREF baseclass options
  virtual void _update_options
    ();

  //! @brief Time point to enable TIMELIMIT option
  //std::chrono::time_point<std::chrono::system_clock> _tstart;

  //! @brief Setup and solve model relaxation in the variable subdomain <a>Xbnd</a> at a given point <a>Xval</a>, with optional model constants <a>Pval</a>, for the incumbent value <a>Finc</a> at point <a>Xinc</a>, and applying <a>nref</a> breakpoint refinements
  int _solve_relax
    ( double const* Xval, T const* Xbnd, double const* Pval, double const* Finc,
      double const* Xinc, unsigned const nref, bool const resetbnd,
      bool const reinit, std::string const gmsfile, std::ostream& os );

  //! @brief Test if bounds are tight
  bool _tight
    ();

 //! @brief Tighten variable bounds in optimization model using polyhedral relaxation
  int _reduce
    ();
  //! @brief Solve bound reduction problem for lower/upper <a>uplo</a> bound on variable <a>ix</a>
  int _reduce
    ( unsigned const ix, bool const uplo );

  //! @brief Set model linear cuts
  void _set_cuts_LIN
   ();

  //! @brief Set model McCormick-derived cuts
  void _set_cuts_DRL
    ( bool const SQuadCuts );

  //! @brief Set model Chebyshev-derived cuts
  void _set_cuts_SCM
    ( bool const SQuadCuts );

  //! @brief Compute bound for given Chebyshev basis function 
  T _bnd_cheb
    ( T const& x, const unsigned n )
    const;

  //! @brief Compute bound of (unscaled) monomial <a>mon</a>
  T _bnd_mon
    ( t_mon const& mon, int const BASIS )
    const;

  //! @brief Set monomials from quadratic forms in polyhedral image
  void _set_mon_SQ
    ( t_quad const& SQenv, int const BASIS, bool const SCALED,
      bool const DAGINSERT );

  //! @brief Append cuts for quadratic form in polynomial image
  void _set_cuts_SQ
    ( t_quad& SQenv, std::set<unsigned> const& ndxF, bool const chkrem );

  //! @brief Set monomials from Chebyshev models in polyhedral image
  void _set_mon_SCDRL
    ( std::set<unsigned> const& ndxF, int const BASIS, bool const SCALED,
      bool const DAGINSERT );

  //! @brief Append cuts for Chebyshev models in polynomial image
  void _set_cuts_SCDRL
    ( std::set<unsigned> const& ndxF );

  //! @brief Set cuts for monomials in polyhedral image
  void _set_mon_DRL
    ( t_mon const& mon, int const BASIS, bool const SCALED, bool const DAGINSERT );

  //! @brief Add cuts for monomials in polyhedral image
  void _add_mon_DRL
    ();

  //! @brief Get monomial <a>mon</a> from DAG monomial map <a>*_pXmon</a> or add it to the map if absent
  FFVar const& _get_mon
    ( t_mon const& mon, int const BASIS, bool const DAGINSERT );

  //! @brief Get range for quadratic terms from <a>mat</a>
  T _get_range
    ( t_quad::map_SQuad const& mat );

  //! @brief Get range for linear combination of monomials <a>eigterm</a>
  T _get_range
    ( t_quad::map_SPoly const& eigterm );

  //! @brief Append cuts for DC factorization in polyhedral image
  PolVar<T> _append_cuts_dcdec
    ( t_quad::map_SPoly const& eigterm );

  //! @brief Append cuts for monomial product in polyhedral image
  PolVar<T> _append_cuts_monprod
    ( t_quad::key_SQuad const& ijmon );

  //! @brief Append quadratic terms from <a>mat</a> to cuts
  void _add_to_cuts
    ( t_quad::map_SQuad const& mat, PolCut<T>* cut1=nullptr, PolCut<T>* cut2=nullptr );

  //! @brief Append quadratic terms from <a>mat</a> to cuts with or without DC factorization
  void _add_to_cuts
    ( t_quad const& SQenv, t_quad::map_SQuad const& mat, PolCut<T>* cut1=nullptr,
      PolCut<T>* cut2=nullptr );

  //! @brief Function computing Hausdorff distance between intervals
  template <typename U> static double _dH
    ( U const& X, U const& Y );
  //! @brief Function computing relative reduction between interval vectors
  template <typename U> static double _reducrel
    ( unsigned const n, U const* Xred, U const* X );
  //! @brief Function computing relative reduction between interval vectors
  template <typename U> static double _reducrel
    ( unsigned const n, U const* Xred, const U*X, U const* X0 );
};

template <typename T>
inline void
MINLPBND<T>::deep_copy_from
( MINLPBND<T> const& src, bool const copy_stats, std::ostream& os )
{
  if( this == &src ) return;

  MINLPREF<T>::deep_copy_from( src, os );

  options = src.options;
  MINLPREF<T>::options = options;

  if( copy_stats ) stats = src.stats;
  else             stats.reset();

  // Reset transient relaxation runtime state. This avoids sharing any
  // active solver/model handles across threads while preserving the
  // prepared reformulated MINLP held in the MINLPREF base class.
  _SCQenv = t_quad();
  _Xaux.clear();
  _Xmonmeth.clear();
  _pXmon = nullptr;

  _POLenv.reset();
  _POLenv.options = options.POLIMG;
  _POLPvar.clear();
  _POLXvar.clear();
  _POLXaux.clear();
  _POLXmon.clear();
  _POLXprodmon.clear();
  _POLFvar.clear();
  _POLwk.clear();

  if( _SCMenv ){
    delete _SCMenv;
    _SCMenv = nullptr;
  }
  _SCMXvar.clear();
  _SCMFvar.clear();
  _SCMwk.clear();
  _SCMXmon.clear();

  if( _MIPSLV ) delete _MIPSLV;
  _MIPSLV = new MIP;
  _MIPSLV->options = options.MIPSLV;
}

template <typename T>
inline void
MINLPBND<T>::setup
( std::ostream& os )
{
  MINLPREF<T>::options = options;
  MINLPREF<T>::setup( os );
  stats.reset();
}

template <typename T>
inline void
MINLPBND<T>::_update_options
()
{
  MINLPREF<T>::options = options;
  //stats.reset();
}

template <typename T>
inline bool
MINLPBND<T>::bounded_domain
( double const& maxdiam, FFDep::TYPE const type )
const
{
  switch( type ){
    case FFDep::L: for( auto i : _Xlin  ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
    case FFDep::Q: for( auto i : _Xquad ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
    case FFDep::P: for( auto i : _Xpol  ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
    case FFDep::R:
    case FFDep::N: for( auto i : _Xgal  ) if( Op<T>::diam( _Xbnd[i] ) >= maxdiam ) return false; break;
  }
  return true;
}

template <typename T>
inline void
MINLPBND<T>::Options::reset_search
( bool const presolve, bool const reduced, bool const nonconvex )
{
  Options& O = *this;

  // Relaxation
  O.reset();
  O.LINCTRSEP                 = 1;
  O.RELAXMETH                 = { O.DRL };
  O.SUBSETDRL                 = O.SUBSETSCM = 0;

  // Quadratic, nonlinear and disjunctive terms are retained for the MIP solver in a nonconvex
  // Relaxation only, and never in presolve
  if( !presolve && nonconvex ){
    O.POLIMG.ALLOW_QUAD                                    = 1;
    O.POLIMG.ALLOW_NLIN                                    = { FFOp::IPOW, FFOp::DPOW, FFOp::CHEB, FFOp::SQRT, FFOp::EXP,  FFOp::LOG,
                                                                        FFOp::COS,  FFOp::SIN,  FFOp::TAN,  FFOp::ACOS, FFOp::ASIN, FFOp::ATAN, 
                                                                        FFOp::TANH }; //FFOp::FABS, FFOp::MINF, FFOp::MAXF };
    O.POLIMG.ALLOW_DISJ                                    = { FFOp::FABS, FFOp::FSTEP, FFOp::MINF, FFOp::MAXF };
  }
  else{
    O.POLIMG.ALLOW_QUAD                                    = 0;
    O.POLIMG.ALLOW_NLIN                                    = {};
    O.POLIMG.ALLOW_DISJ                                    = {};
  }
  O.POLIMG.AGGREG_LQ          = 1;
  O.POLIMG.SANDWICH_RTOL      = 1e-3;
  O.POLIMG.SANDWICH_MAXCUT    = 5;
  O.BCHPRIM                   = 0;

  // Bound tightening and constraint propagation
  O.OBBTLIN                   = ( presolve? 1: 2 );
  O.OBBTCONT                  = 1;
  O.OBBTMAX                   = 2;
  O.OBBTTHRES                 = 2e-1;
  O.OBBTBKOFF                 = 1e-7;
  O.OBBTMIG                   = 1e-6;
  O.CPMAX                     = 20;
  O.CPTHRES                   = 1e-10;
  O.NCOCUTS                   = 0;
  O.NCOADIFF                  = O.FSA;
  O.DISPLEVEL                 = 1;

  // Elimination of variables
  O.ELIMDISCR                 = 0;
  // Reduced space: an elimination only where the inverse is unique over the variable ranges, which also
  // Refuses quotients by an expression whose range contains zero
  O.ELIMGSBND                 = ( reduced? 1: 0 );
  O.ELIMLINCTR                = 0;
  O.ELIMLINPREF               = 1;
  if( !reduced ){
    O.SELIM.ELIMLIN             = 1;
    O.SELIM.ELIMMLIN            = 0;
    O.SELIM.ELIMNLIN            = {};
  }
  else{
    O.SELIM.ELIMLIN             = 1;
    O.SELIM.ELIMMLIN            = 1;
    O.SELIM.ELIMNLIN            = { mc::FFInv::Options::INV, mc::FFInv::Options::SQRT, mc::FFInv::Options::EXP, mc::FFInv::Options::LOG, mc::FFInv::Options::RPOW };
  }
  O.OPELIM.RELAX              = { O.OPELIM.MC };
  O.OPELIM.SBLIN              = 0;
  O.OPELIM.SBSEED             = 42;
  O.OPELIM.SCMODORD           = 3;
  O.OPELIM.SCBERNORD          = 0;
  O.OPELIM.PWCDIV             = 16;
  O.OPELIM.PWCREL             = 0;
  O.OPELIM.PWCSLOPE           = 1;
  O.OPELIM.PWCSHADOW          = 1;
  O.OPELIM.PWLINI             = 16;
  O.OPELIM.PWLMAX             = 16;
  O.OPELIM.PWLREL             = 0;
  O.OPELIM.PWLSHADOW          = 1;

  // Lifting, reduction constraints, quadratization
  O.SLIFT.LIFTDIV             = 0;
  O.SLIFT.LIFTIPOW            = 0;
  O.SLIFT.KEEPFACT            = 1;

  O.REDELIM                   = 0;
  O.SRED.ORDER                = 1;

  O.MONSCALE                  = 0;
  O.SCMODPROP                 = 15;
  O.SCMODEL.MIG_ATOL          = 1e-10;
  O.SCMODEL.MIG_RTOL          = 1e-10;

  O.SQUAD.BASIS               = O.SQUAD.MONOM;
  O.SQUAD.ORDER               = O.SQUAD.DEC;
  O.SQUAD.PREPROC             = 1;
  O.SQUAD.REDUC               = 0;
  O.QUADOPTIM                 = 0;
  O.PSDQUADCUTS               = 0;
  O.DCQUADCUTS                = 0;

  // The common options of the MIP solver (safe bounds: the default, SAFELP),
  // Then those of each MIP solver
  O.MIPSLV.MIPRELGAP          = 1e-3;
  O.MIPSLV.MIPABSGAP          = 1e-5;
  O.MIPSLV.DISPLEVEL          = ( !presolve && nonconvex? 1: 0 );
  O.MIPSLV.OUTPUTFILE         = "";
  O.MIPSLV.THREADS            = 0;
#ifdef CANON__USE_GUROBI
  O.MIPSLV.GUROBI.PRESOLVE    = -1;
  O.MIPSLV.GUROBI.LPWARMSTART = 2;
  O.MIPSLV.GUROBI.FUNCNONLINEAR = 1;
  O.MIPSLV.GUROBI.FUNCMAXVAL  = 1e6;
  O.MIPSLV.GUROBI.PWLRELGAP   = 1e-5;
  O.MIPSLV.GUROBI.OBBT        = -1;
  O.MIPSLV.GUROBI.HEURISTICS  = 5e-2;
  O.MIPSLV.GUROBI.QCPEQFACTOR = 1;
  O.MIPSLV.GUROBI.SCALEFLAG   = -1;
  O.MIPSLV.GUROBI.MIPFOCUS    = 0;
  O.MIPSLV.GUROBI.NUMERICFOCUS = 0;
#endif
#ifdef CANON__USE_CPLEX
  O.MIPSLV.CPLEX.PRESOLVE     = true;
  O.MIPSLV.CPLEX.MIPFOCUS     = 0;
  O.MIPSLV.CPLEX.NUMERICFOCUS = false;
#endif
}

template <typename T>
inline bool
MINLPBND<T>::reduce_model
( int const level, T* X, double const* Pval, std::ostream& os )
{
  // Domain contraction for both linear and nonlinear constraints
  if( !propagate_bounds( X, Pval, nullptr, true, os ) ) return false;
  for( unsigned i=0; X && i<_nX0; i++ ) X[i] = _Xbnd[i];

  // Elimination of variables
  if( level >= 1 && level <= 2 )
    eliminate_invertible_constraints( true, os );
  return true;
}

template <typename T>
inline void
MINLPBND<T>::reformulate_model
( int const level, int const redcuts, std::ostream& os )
{
  auto const tstart = stats.start();
  double const timelimit = options.TIMELIMIT;

  // Lifting & quadratization & flattening
  if( level >= 1 && level <= 4 ){
    if( level == 1 || level == 2 ){
      options.SLIFT.LIFTDIV  = 0;
      options.SLIFT.LIFTIPOW = 0;
      options.SLIFT.KEEPFACT = 1;
    }
    else{
      options.SLIFT.LIFTDIV  = 1;
      options.SLIFT.LIFTIPOW = 0;
      options.SLIFT.KEEPFACT = 0;
    }
    lift_polynomial_subexpressions( true, os );
    flatten_linear_functions( true );
    if( level == 2 || level == 4 )
      quadratize_polynomial_functions( true, os );
    else{
      flatten_quadratic_functions( true );
      flatten_polynomial_functions( true );
    }
  }

  // Search for redundant constraints, in the time left
  options.TIMELIMIT = timelimit - stats.to_time( stats.walltime( tstart ) );
  if( redcuts > 0 )
    this->append_reduction_constraints( true, os );
}

template <typename T>
inline bool
MINLPBND<T>::enclose_functions
( std::vector<T>& Fenc, T const* X, double const* Pval, unsigned const scmord,
  std::set<unsigned> const* Fndx, std::vector<T>* Xenc )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  if( _nP && !Pval && _Pval.size() != _nP )
    throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );

  // Variable bounds: the subdomain within the declared bounds, lifted variables from their expressions
  if( !update_bounds( X, Pval, nullptr, true ) ) return false;

  // Interval enclosures
  std::vector<T> Fval( _nF, T( -BASE_OPT::INF, BASE_OPT::INF ) );
  for( unsigned j=0; j<_nF; j++ ){
    try{
      T Fj;
      if( _nP ) _dag->eval( this->_Fops[j], _Iwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), _Xbnd.data(),
                            _nP, _Pvar.data(), _Pbnd.data() );
      else      _dag->eval( this->_Fops[j], _Iwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), _Xbnd.data() );
      if( Op<T>::l(Fj) <= Op<T>::u(Fj) ) Fval[j] = Fj; // not NaN
    }
    catch(...){}
  }

  // Sparse Chebyshev model enclosures
  if( scmord ){
    SCModel<T> SCMenv( scmord );
    SCMenv.options = options.SCMODEL;
    std::vector<SCVar<T>> SCMXvar( _nX ), SCMPvar( _nP ), SCMwk;
    for( unsigned i=0; i<_nX; i++ ){
      SCMXvar[i].set( &SCMenv, i, _Xbnd[i] );
      if( SCMenv.scalvar().at(i) <= options.SCMODEL.MIG_ATOL )
        SCMXvar[i] = _Xbnd[i];
    }
    for( unsigned i=0; i<_nP; i++ ) SCMPvar[i] = _Pval[i];

    for( unsigned j=0; j<_nF; j++ ){
      if( Fndx && !Fndx->count( j ) ) continue;
      try{
        SCVar<T> Fj;
        if( _nP ) _dag->eval( this->_Fops[j], SCMwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), SCMXvar.data(),
                              _nP, _Pvar.data(), SCMPvar.data() );
        else      _dag->eval( this->_Fops[j], SCMwk, 1, &_Fvar[j], &Fj, _nX, _Xvar.data(), SCMXvar.data() );
        T const Bj = Fj.B();
        T Ij;
        if( Op<T>::l(Bj) <= Op<T>::u(Bj) && Op<T>::inter( Ij, Bj, Fval[j] ) ) Fval[j] = Ij;
      }
      catch(...){}
    }
  }

  // Subdomain of the original variables, the eliminated ones from their expressions
  if( Xenc ){
    std::vector<T> Xval( _Xbnd.begin(), _Xbnd.begin()+_nX0 );
    for( auto const& [i,Fi] : _Xelim ){
      if( i >= _nX0 ) continue;
      try{
        T Xi;
        auto sgi = _dag->subgraph( 1, &Fi );
        if( _nP ) _dag->eval( sgi, _Iwk, 1, &Fi, &Xi, _nX, _Xvar.data(), _Xbnd.data(), _nP, _Pvar.data(), _Pbnd.data() );
        else      _dag->eval( sgi, _Iwk, 1, &Fi, &Xi, _nX, _Xvar.data(), _Xbnd.data() );
        T Ii;
        if( Op<T>::l(Xi) <= Op<T>::u(Xi) && Op<T>::inter( Ii, Xi, Xval[i] ) ) Xval[i] = Ii;
      }
      catch(...){}
    }
    Xenc->swap( Xval );
  }

  Fenc.swap( Fval );
  return true;
}

template <typename T>
inline int
MINLPBND<T>::bound_function
( unsigned const iF, bool const uplo, double& Fbnd, T const* X, double const* Pval,
  bool const setup, bool const reinit, std::vector<double>* Xsol )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  if( iF >= _nF ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
  _tstart = stats.start();
  if( Xsol ) Xsol->clear();

  if( setup ){
    if( _nP && !Pval ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );

    // The function ranges are freed while the relaxation is set up: the bounds are then propagated
    // forward only, and the relaxation holds every point of the subdomain
    std::vector<double> Flow( _nF, -BASE_OPT::INF ), Fupp( _nF, BASE_OPT::INF );
    this->_Flow.swap( Flow );
    this->_Fupp.swap( Fupp );
    bool feas = false;
    try{
      feas = update_bounds( X, Pval, nullptr, true ) && _propagate_bounds() >= 0;
      if( feas ){
        _MIPSLV->options = options.MIPSLV;
        if( reinit ) init_polrelax();
        update_polrelax( 2, false, reinit? false: true );
      }
    }
    catch(...){
      this->_Flow.swap( Flow );
      this->_Fupp.swap( Fupp );
      throw;
    }
    this->_Flow.swap( Flow );
    this->_Fupp.swap( Fupp );
    if( !feas ) return MIP::INFEASIBLE;
  }

  // Maximise or minimise the relaxed function
  auto tMIP = stats.start();
  _MIPSLV->set_objective( _POLFvar[iF], uplo? BASE_OPT::MAX: BASE_OPT::MIN );
  _MIPSLV->options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
  _MIPSLV->solve();
  stats.walltime_slvmip += stats.walltime( tMIP );
  stats.total_slvmip ++;

  int const flag = _MIPSLV->get_status();
  if( flag != MIP::OPTIMAL && flag != MIP::SUBOPTIMAL ) return flag;
  Fbnd = _MIPSLV->get_objective_bound();
  if( Xsol && _MIPSLV->has_solution() ){
    Xsol->resize( _nX0 );
    for( unsigned i=0; i<_nX0; i++ ){
      try{ (*Xsol)[i] = _MIPSLV->get_variable( _Xvar[i] ); }
      catch(...){ (*Xsol)[i] = Op<T>::mid( _Xbnd[i] ); } // variable not in the relaxation
    }
  }
  return flag;
}

template <typename T>
inline double
MINLPBND<T>::eval_function
( unsigned const iF, double const* Xval, double const* Pval )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  if( iF >= _nF ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
  if( _nP && !Pval && _Pval.size() != _nP )
    throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  // Original variables at the point; lifted variables, if any, from their expressions in index order
  std::vector<double> Xfull( _nX, 0. );
  for( unsigned i=0; i<_nX0; i++ ) Xfull[i] = Xval[i];
  double const* P = Pval? Pval: _Pval.data();
  try{
    std::vector<double> dwk;
    for( auto const& [i,Fi] : _Xlift ){
      auto sgi = _dag->subgraph( 1, &Fi );
      if( _nP ) _dag->eval( sgi, dwk, 1, &Fi, &Xfull[i], _nX, _Xvar.data(), Xfull.data(), _nP, _Pvar.data(), P );
      else      _dag->eval( sgi, dwk, 1, &Fi, &Xfull[i], _nX, _Xvar.data(), Xfull.data() );
    }
    double Fval = 0.;
    auto sgF = _dag->subgraph( 1, &_Fvar[iF] );
    if( _nP ) _dag->eval( sgF, dwk, 1, &_Fvar[iF], &Fval, _nX, _Xvar.data(), Xfull.data(), _nP, _Pvar.data(), P );
    else      _dag->eval( sgF, dwk, 1, &_Fvar[iF], &Fval, _nX, _Xvar.data(), Xfull.data() );
    return Fval;
  }
  catch(...){
    return std::numeric_limits<double>::quiet_NaN();
  }
}

template <typename T>
inline int
MINLPBND<T>::relax_eval
( double const* Xval, T const* X, double const* Pval, double const* Finc, double const* Xinc, const unsigned nref,
  const bool resetbnd, bool const reinit, std::ostream& os )
{
  return _solve_relax( Xval, X, Pval, Finc, Xinc, nref, resetbnd, reinit, "", os );
}

template <typename T>
inline int
MINLPBND<T>::relax_model
( T const* X, double const* Pval, double const* Finc, double const* Xinc, const unsigned nref,
  const bool resetbnd, bool const reinit, std::string const gmsfile, std::ostream& os )
{
  return _solve_relax( nullptr, X, Pval, Finc, Xinc, nref, resetbnd, reinit, gmsfile, os );
}

template <typename T>
inline int
MINLPBND<T>::_solve_relax
( double const* Xval, T const* X, double const* Pval, double const* Finc, double const* Xinc, const unsigned nref,
  const bool resetbnd, bool const reinit, std::string const gmsfile, std::ostream& os )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  _tstart = stats.start();

  // Update parameter values
  if( _nP && !Pval ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  update_parameters( Pval );

  // Update variable bounds
  if( !update_bounds( X, Pval, Finc, resetbnd ) ) return MIP::INFEASIBLE;
  int cpred = _propagate_bounds();
  if( cpred < 0 ) return MIP::INFEASIBLE;

  // Reset polyhedral image, LP variables and cuts
  _MIPSLV->options = options.MIPSLV;
  if( reinit ) init_polrelax(); // <<== COULD PASS Xinc HERE TOO??
  update_polrelax( 2, false, reinit? false: true );
#ifdef CANON__MINLPBND_DEBUG
  std::cout << _POLenv;
#endif

  // Write relaxed model to GAMS file
  if( !gmsfile.empty() ){
    GAMSWRITER<T> GMS;
    GMS.set_cuts( &_POLenv, true );
    for( unsigned i=0; i<_nX0; i++ ){
      GMS.set_variable( _POLXvar[i], Xinc? &Xinc[i]: nullptr );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      if( Xinc ) std::cout << "Xinc[ " << i << "] = " << Xinc[i] << std::endl;
#endif
    }
    if( Xinc ){
      auto const Xfull = _lifted_values( Xinc, Pval );
      for( auto const& [i,Fi] : _Xlift ){
        if( std::isnan( Xfull[i] ) ) continue;
        GMS.set_variable( _POLXvar[i], &Xfull[i] );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
        std::cout << "Xinc[ " << i << "] = " << Xfull[i] << std::endl;
#endif
      }
    }
    GMS.set_objective( _POLFvar[0], _objsense>0? BASE_OPT::MAX: BASE_OPT::MIN );
    GMS.write( gmsfile );
    if( options.MIPSLV.DISPLEVEL > 0 )
      os << std::endl << "# WRITING MIP MODEL TO FILE " << gmsfile << std::endl;
    return MIP::OTHER;
  }

  // Set-up variable initial guess and branch priority
  std::vector<double> Xfull;
  if( Xinc ) Xfull = _lifted_values( Xinc, Pval );
  auto set_start = [&](){
    for( unsigned i=0; i<_nX0; i++ ){
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      std::cout << "Initialize " << _POLXvar[i] << "(DAG: " << _POLXvar[i].var() << ")" << std::endl;
#endif
      if( !_MIPSLV->set_variable( _POLXvar[i], Xinc? &Xinc[i]: nullptr, options.BCHPRIM, true ) )
        throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      if( Xinc ) std::cout << "Xinc[ " << i << "] = " << Xinc[i] << std::endl;
#endif
    }
    for( auto const& [i,Fi] : _Xlift ){
      if( !Xinc || std::isnan( Xfull[i] ) ) continue;
      if( !_MIPSLV->set_variable( _POLXvar[i], &Xfull[i], 0, true ) )
        throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
#ifdef CANON__MINLPBND_DEBUG_INITIALS
      std::cout << "Xinc[ " << i << "] = " << Xfull[i] << std::endl;
#endif
    }
  };
  set_start();

  // Set-up extra constraints in MIP solver for point value -- they stay in the MIP model, so the
  // solution remains available from relax_solver(), until the next relaxation is set up
  auto set_point = [&](){
    for( unsigned i=0; Xval && i<_nX; i++ ){
      // No constraint on a variable that has been eliminated or does not participate in the relaxation
      if( _Xelim.count( i ) ) continue;
      auto itv = _POLenv.Vars().find( _Xvar[i].id() );
      if( itv == _POLenv.Vars().end() || !itv->second->has_cuts() ) continue;
      _MIPSLV->add_constraint( *(itv->second), EQ, Xval[i] );
#ifdef CANON__MINLPBND_DEBUG
      std::cout << "Add constraint: " << _Xvar[i] << " = " << Xval[i] << std::endl;
#endif
    }
  };
  set_point();

  bool hasfloor = false;
  double floor = 0., backoff = 0.;
  for( unsigned iref=0; ; iref++ ){
    // Set-up relaxed objective, options, and solve polyhedral relaxation
    auto tMIP = stats.start();
    // Without an objective, the relaxation is a feasibility problem with zero objective
    if( _objsense ) _MIPSLV->set_objective( _POLFvar[0], _objsense>0? BASE_OPT::MAX: BASE_OPT::MIN );
    else            _MIPSLV->set_objective( 0, (PolVar<T> const*)nullptr, (double const*)nullptr, BASE_OPT::MIN );
    if( hasfloor ) _MIPSLV->set_objective_floor( floor, backoff );
    _MIPSLV->options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
    _MIPSLV->solve();
    stats.walltime_slvmip += stats.walltime( tMIP );
    stats.total_slvmip ++;

    // Break if relaxation unsuccessful or refinement iteration exceeded
    // Accept both optimal and suboptimal MIP solutions - could be dangerous?
    if( iref >= nref || !_MIPSLV->has_solution()
     || ( _MIPSLV->get_status() != MIP::OPTIMAL
       && _MIPSLV->get_status() != MIP::SUBOPTIMAL ) ) break;

    // With safe bounds, the bound of this pass also holds for the refined relaxations, whose MIP
    // bounds cannot be proven: they are backed off by the correction measured on this pass
    if( _MIPSLV->options.SAFEBND != MIP::NOSAFE ){
      floor    = _MIPSLV->get_objective_bound();
      backoff  = _MIPSLV->bound_correction();
      if( !std::isfinite( backoff ) ) backoff = 0.;
      hasfloor = std::isfinite( floor );
    }

    // Refine relaxation via additional breakpoints, and pass the refined cuts to the MIP solver
    refine_polrelax( Xinc );
    update_polrelax( 2, false, false );
    set_start();
    set_point();
#ifdef CANON__MINLPBND_DEBUG
    std::cout << _POLenv;
    { int dum; std::cout << "PAUSED --"; std::cin >> dum; }
#endif
  }

  return _MIPSLV->get_status();
}

template <typename T>
inline int
MINLPBND<T>::_reduce
( unsigned const ix, bool const uplo )
{
#ifdef CANON__MINLPBND_DEBUG
  std::cout << "\nTIGHTENING OF VARIABLE " << ix << (uplo?"U":"L") << ":\n";
//  std::cout << _POLenv;
#endif
  // Set-up lower/upper bound objective, options, and solve polyhedral relaxation
  auto tMIP = stats.start();
  _MIPSLV->set_objective( _POLXvar[ix], (uplo? BASE_OPT::MAX: BASE_OPT::MIN) );
  _MIPSLV->options.TIMELIMIT = options.TIMELIMIT - stats.to_time( stats.walltime( _tstart ) );
  _MIPSLV->solve();
  stats.walltime_slvmip += stats.walltime( tMIP );
  stats.total_slvmip ++;

  return _MIPSLV->get_status();
}

template <typename T>
inline bool
MINLPBND<T>::_tight
()
{
  // test if current bounds are tight
  for( unsigned i=0; i<_nX; i++ )
    if( Op<T>::diam( _Xbnd[i] ) > options.OBBTMIG ) return false;
  return true;
}

template <typename T>
inline int
MINLPBND<T>::_reduce
()
{
  // solve reduction subproblems from closest to farthest from bounds
  std::multimap<double,std::pair<unsigned,bool>> vardomred, vardomredupd;
  std::pair<unsigned,bool> varini;
  for( unsigned i=0; i<_nX; i++ ){
    // do not reduce variable whose domain is less than OBBTMIG
    if( Op<T>::diam( _Xbnd[i] ) < options.OBBTMIG ) continue;
    // do not reduce variable that is eliminated through invertible constraints
    if( _Xelim.count( i ) ) continue;
    // do not reduce variable that does not participate in relaxation
    auto itv = _POLenv.Vars().find( _Xvar[i].id() );
    if( itv == _POLenv.Vars().end() || !itv->second->has_cuts() ) continue;
    
    varini.first = i;
    varini.second = false; // lower bound
    double dist = 1.;
    vardomred.insert( std::pair<double,std::pair<unsigned,bool>>(dist,varini) );
    varini.second = true;  // upper bound
    vardomred.insert( std::pair<double,std::pair<unsigned,bool>>(dist,varini) );
#ifdef CANON__MINLPBND_DEBUG
    std::cout << "Reduction candidate: " << _Xvar[i] << std::endl;
#endif
  }
  
  // anything to reduce?
  if( vardomred.empty() ) return MIP::OPTIMAL;

  unsigned nred=0;
  for( ; !vardomred.empty(); nred++ ){
    // upper/lower range reduction for current subproblem
    auto itv = vardomred.begin();
    unsigned const ix = (*itv).second.first;
    bool const uplo  = (*itv).second.second;
    double xL = Op<T>::l( _Xbnd[ix] ), xU = Op<T>::u( _Xbnd[ix] );
    _reduce( ix, uplo );

    // Accept both optimal and suboptimal MIP solutions - could be dangerous?
    if( _MIPSLV->get_status() == MIP::OPTIMAL
     || _MIPSLV->get_status() == MIP::SUBOPTIMAL ){
      switch( (int)uplo ){
       case false: // lower bound
        xL = _MIPSLV->get_objective_bound();
        if( options.OBBTBKOFF > 0. )
          xL -= options.OBBTBKOFF + std::fabs(xL)*options.OBBTBKOFF;
        if( _Xtyp[ix] > 0 ) xL = std::ceil( xL );
        if( !Op<T>::inter(  _Xbnd[ix], _Xbnd[ix], T(xL,xU+1.) ) ) _Xbnd[ix] = xU;
        break;
       case true: // upper bound
        xU = _MIPSLV->get_objective_bound();
        if( options.OBBTBKOFF > 0. )
          xU += options.OBBTBKOFF + std::fabs(xU)*options.OBBTBKOFF;;
        if( _Xtyp[ix] > 0 ) xU = std::floor( xU );
        if( !Op<T>::inter(  _Xbnd[ix], _Xbnd[ix], T(xL-1.,xU) ) ) _Xbnd[ix] = xL;
        break;
      }
        
#ifdef CANON__MINLPBND_DEBUG
      std::cout << "  UPDATED RANGE OF VARIABLE #" << ix << ": " << _Xbnd[ix] << std::endl;
#endif
      // update map of candidate reduction subproblems -- distances from the solution if any
      vardomredupd.clear();
      bool const hassol = _MIPSLV->has_solution();
      for( ++itv; itv!=vardomred.end(); ++itv ){
        if( !hassol ){
          vardomredupd.insert( *itv );
          continue;
        }
        try{
          unsigned const ix = (*itv).second.first;
          bool const uplo  = (*itv).second.second;
          double dist = ( uplo? std::fabs( _MIPSLV->get_variable( _Xvar[ix] ) - Op<T>::u( _Xbnd[ix] ) ):
                                std::fabs( _MIPSLV->get_variable( _Xvar[ix] ) - Op<T>::l( _Xbnd[ix] ) ) )
                        / Op<T>::diam( _Xbnd[ix] ); // consider relative distance to bound
          if( dist <= options.OBBTTHRES ) continue;
          if( dist > (*itv).first ) dist = (*itv).first;
          vardomredupd.insert( std::pair<double,std::pair<unsigned,bool>>(dist,std::make_pair(ix,uplo)) );
        }
        catch( typename MIP::Exceptions& e ){
          // keep the candidate with its current distance if its value is unavailable
          vardomredupd.insert( *itv );
        }
      }
      vardomred.swap( vardomredupd );
      continue;
    }

    // Some variables may be unbounded
    else if( _MIPSLV->get_status() != MIP::UNBOUNDED
          && _MIPSLV->get_status() != MIP::INFORUNBND ){
#ifdef CANON__MINLPBND_PAUSE_INFEASIBLE
      int dum; std::cout << "Infeasible or interrupted problem - PAUSED"; std::cin >> dum;
#endif
      break;
    }
    
    vardomred.erase( itv );
  }
#ifdef CANON__MINLPBND_DEBUG
  std::cout << "SOLVED " << nred << " RANGE REDUCTION LPs OUT OF " << 2*_nX << std::endl;
#endif

  return _MIPSLV->get_status();
}

template <typename T>
inline int
MINLPBND<T>::reduce_bounds
( unsigned& nred, T* X, double const* Pval, double const* Finc, const bool resetbnd,
  bool const reinit )
{
  if( !_issetup ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::SETUP );
  _tstart = stats.start();

  // Update parameter values
  if( _nP && !Pval ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  update_parameters( Pval );

  // Update variable bounds
  if( !update_bounds( X, Pval, Finc, resetbnd ) ) return MIP::INFEASIBLE;
  int cpred = _propagate_bounds();
  if( cpred < 0 ) return MIP::INFEASIBLE;
  if( _tight() ){
    for( unsigned i=0; X && i<_nX0; i++ ) X[i] = _Xbnd[i];
    return MIP::OPTIMAL;
  }

  nred = 0;
  double vred = 0.;
  int flag = MIP::OPTIMAL;
  if( options.OBBTMAX > 0 ){

    // Reset polyhedral image, LP variables and cuts
    _MIPSLV->options = options.MIPSLV;
    if( reinit ) init_polrelax();
#ifdef CANON__MINLPBND_DEBUG
    std::cout << _POLenv;
#endif
#ifdef CANON__MINLPBND_SHOW_REDUC
    std::cout << "\nOriginal Box:\n";
    for( unsigned i=0; i<_nX; i++ ){
      if( _Xelim.count( i ) ) continue;
        std::cout << _Xvar[i] << " = " << _Xbnd[i] << std::endl;
    }
#endif

    // Main loop for relaxation and domain reduction
    std::vector<T> Xbnd0 = _Xbnd, Xbnd1( _nX );
    for( ; nred < options.OBBTMAX; nred++ ){
      Xbnd1 = _Xbnd;

      // Optimization-based domain reduction considering linear functions only
      if( !_Flin.empty() && options.OBBTLIN < 2 ){
        update_polrelax( 0, options.OBBTCONT, true );
#ifdef CANON__MINLPBND_DEBUG
        //std::cout << *_dag;
        std::cout << _POLenv;
#endif
        flag = _reduce();
        if( flag != MIP::OPTIMAL   && flag != MIP::SUBOPTIMAL
         && flag != MIP::UNBOUNDED && flag != MIP::INFORUNBND ) break;

        // Constraint propagation-based domain reduction considering all functions
        cpred = _propagate_bounds();
        if( cpred < 0 ){
          flag = MIP::INFEASIBLE;
          break;
        }
        if( _tight() ){
          flag = MIP::OPTIMAL;
          break;
        }
      }
    
      // Optimization-based domain reduction considering nonlinear functions as well
      if( options.OBBTLIN > 0 ){
        if( !_Flin.empty() && options.OBBTLIN < 2 )
          update_polrelax( 1, options.OBBTCONT, false );
        else
          update_polrelax( 2, options.OBBTCONT, true );
#ifdef CANON__MINLPBND_DEBUG
        //std::cout << *_dag;
        std::cout << _POLenv;
#endif
        flag = _reduce();
        if( flag != MIP::OPTIMAL   && flag != MIP::SUBOPTIMAL
         && flag != MIP::UNBOUNDED && flag != MIP::INFORUNBND ) break;

        // Constraint propagation-based domain reduction considering all functions
        cpred = _propagate_bounds();
        if( cpred < 0 ){
#ifdef CANON__MINLPBND_SHOW_REDUC
          std::cout << "Infeasibility during constraint propagation (" << cpred << ")\n";
#endif
          flag = MIP::INFEASIBLE;
          break;
        }
        if( _tight() ){
          flag = MIP::OPTIMAL;
          break;
        }
      }
    
      // Check reduction ratio
      vred = _reducrel( _nX, _Xbnd.data(), Xbnd1.data(), Xbnd0.data() );
      if( vred < options.OBBTTHRES ) break;
#ifdef CANON__MINLPBND_SHOW_REDUC
      std::cout << "Reduction #" << nred+1 << ": "
                << std::fixed << std::setprecision(2) << vred*1e2 << "%\n";
      std::cout << "\nReduced Box:\n";
      for( unsigned i=0; i<_nX; i++ ){
        if( _Xelim.count( i ) ) continue;
        std::cout << _Xvar[i] << " = " << _Xbnd[i] << std::endl;
      }
      { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
    }
  }
  
  // Update user bounds <a>X</a>
  for( unsigned i=0; X && i<_nX0; i++ ) X[i] = _Xbnd[i];

#ifdef CANON__MINLPBND_SHOW_REDUC
  std::cout << "Reduction #" << nred+1 << ": (" << flag << ") "
            << std::fixed << std::setprecision(2) << vred*1e2 << "%\n";
  std::cout << "\nReduced Box:\n";
  for( unsigned i=0; i<_nX; i++ ){
   if( _Xelim.count( i ) ) continue;
    std::cout << _Xvar[i] << " = " << _Xbnd[i] << std::endl;
  }
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif

  return flag;
}

template <typename T>
inline void
MINLPBND<T>::init_polrelax
()
{
  auto tstart = stats.start();

  // Reset polyhedral image
  _POLenv.reset();
  _POLenv.options = options.POLIMG;

  // Set polyhedral dependent variables
  _POLFvar.clear();
  auto itF = _Fvar.begin();
  for( unsigned i=0; itF!=_Fvar.end(); ++itF, i++ ){
    _POLFvar.push_back( PolVar<T>( &_POLenv, *itF, _Fbnd[i], true ) );
    //std::cout << "_POLFvar[" << i << "]: " << _POLFvar[i] << " <- " << *itF << std::endl;
  }

  // Set polyhedral parameters: variables of the image fixed at their values, since the cuts of
  // an operation are written in the image variables of its operands, constants of the DAG aside
  if( _nP && _Pval.size() != _nP ) throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::PARAM );
  _POLPvar.clear();
  auto itP = _Pvar.begin();
  for( unsigned i=0; itP!=_Pvar.end(); ++itP, i++ ){
    _POLPvar.push_back( PolVar<T>( &_POLenv, *itP, T( _Pval[i] ), true ) );
    //std::cout << "_POLPvar[" << i << "]: " << _POLPvar[i] << " <- " << *itP << std::endl;
  }

  // Set polyhedral main variables
  _POLXvar.clear();
  auto itX = _Xvar.begin();
  for( unsigned i=0; itX!=_Xvar.end(); ++itX, i++ ){
    _POLXvar.push_back( PolVar<T>( &_POLenv, *itX, _Xbnd[i], (_Xtyp[i]? false: true) ) );
    //std::cout << "_POLXvar[" << i << "]: " << _POLXvar[i] << " <- " << *itX << std::endl;
  }

  // Initialize relevant environments to construct relaxations
  for( auto const& meth : options.RELAXMETH ){
    switch( meth ){
    
      // Add McCormick-derived polyhedral cuts
      default:
      case Options::DRL:
      case Options::DRLQ:
        break;

     // Add Chebyshev-derived polyhedral cuts
     case Options::SCDRL:
       // Reset Chebyshev basis map in DAG
       _Xmonmeth[Options::SCDRL].clear();

       // Resize auxiliary variables in DAG and polyhedral image
       _Xaux.reserve( _nX );
       _POLXaux.reserve( _nX );
       // **no break** to continue into SCQ
       
     case Options::SCQ:
       // Chebyshev model environment reset
       if( _SCMenv && (_SCMenv->setvar().size() != _nX || _SCMenv->maxord() != options.SCMODPROP) ){
         _SCMXvar.clear();
         delete _SCMenv; _SCMenv = nullptr;   
       }
       if( !_SCMenv ){
         // Set Chebyshev model
         _SCMenv = new SCModel<T>( options.SCMODPROP );
         _SCMenv->options = options.SCMODEL;
         _SCMXvar.resize( _nX );
       }
       break;
    }
  }
  
  stats.walltime_polimg += stats.walltime( tstart );
}

template <typename T>
inline void
MINLPBND<T>::update_polrelax
( unsigned const addcuts, bool const contcuts, bool const resetcuts )
{
  auto tstart = stats.start();

  // Reset polyhedral cuts
  if( resetcuts ) _POLenv.reset_cuts();

  // Reset monomial vectors
  _POLXmon.clear();
  _POLXprodmon.clear();

  // UPDATE PARAMETERS???
  
  // Update polyhedral main variables
  auto itX = _POLXvar.begin();
  for( unsigned i=0; itX!=_POLXvar.end(); ++itX, i++ ){
    itX->update( _Xbnd[i] );
    //std::cout << "_POLXvar[" << i << "]: " << _POLXvar[i] << " in " << itX->range() << std::endl;
  }

  // Update polyhedral dependents with a new set of cuts: their ranges are those of the last
  // relaxation otherwise, over another subdomain, and only the linear and McCormick-derived cuts
  // propagate them anew -- they are intersected with the function bounds below
  if( resetcuts )
    for( unsigned i=0; i<_nF; i++ ) _POLFvar[i].update( _Fbnd[i] );

  // Add linear cuts
  if( addcuts != 1 ) _set_cuts_LIN();

  // Add nonlinear cuts
  if( addcuts > 0 ) for( auto && meth : options.RELAXMETH ){
    // Monomials of each method are kept apart
    _POLXmon.clear();
    _POLXprodmon.clear();
    _pXmon = &_Xmonmeth[meth];
    switch( meth ){

      // Add McCormick-derived polyhedral cuts
      default:
      case Options::DRL:
        // Add polyhedral cuts
        _set_cuts_DRL( false );
        break;

      // Add McCormick-derived polyhedral and quadratic cuts
      case Options::DRLQ:
        // Add polyhedral cuts
        _set_cuts_DRL( true );
        break;

      // Add Chebyshev-derived polyhedral cuts
      case Options::SCDRL:
        // Add polyhedral cuts
        _set_cuts_SCM( false );
        break;

      // Add Chebyshev-derived polyhedral and quadratic cuts
      case Options::SCQ:
        // Add quadratic cuts
        _set_cuts_SCM( true );
        break;
    }
  }

  // Update polyhedral dependent bounds
  for( unsigned i=0; i<_nF; i++ ){
    T Fupdi = _Fbnd[i];
    if( Op<T>::inter( Fupdi, _Fbnd[i], _POLFvar[i].range() ) )
      _POLFvar[i].update( Fupdi );
    else
      _POLFvar[i].update( _Fbnd[i] );
  }

  stats.walltime_polimg += stats.walltime( tstart );

  // Input cuts in MIP solver
  auto CONTRELAX = _MIPSLV->options.CONTRELAX;
  _MIPSLV->options.CONTRELAX = contcuts;
  tstart = stats.start();
  _MIPSLV->set_cuts( &_POLenv, true );
  stats.walltime_setmip += stats.walltime( tstart );
  _MIPSLV->options.CONTRELAX = CONTRELAX;
}

template <typename T>
inline unsigned
MINLPBND<T>::refine_polrelax
( double const* Xinc, bool const resetcuts )
{
  auto tstart = stats.start();

  // Variables of the image given breakpoints: those that take part in cuts, among the selected
  std::set<typename PolVar<T>::t_idVar> sel;
  size_t const nsel = ( options.BKPTVARS == Options::ORIGVARS? _nX0: _nX );
  if( options.BKPTVARS != Options::ALLVARS )
    for( unsigned i=0; i<nsel && i<_nX; i++ ){
      auto itv = _POLenv.Vars().find( _Xvar[i].id() );
      if( itv != _POLenv.Vars().end() ) sel.insert( itv->second->id() );
    }
  std::vector<PolVar<T>*> vars;
  for( auto itv=_POLenv.Vars().begin(); itv!=_POLenv.Vars().end(); ++itv ){
    if( !itv->second->has_cuts() ) continue;
    if( options.BKPTVARS != Options::ALLVARS && !sel.count( itv->second->id() ) ) continue;
    vars.push_back( itv->second );
  }

  // Add a breakpoint, counted if new
  unsigned nadd = 0;
  auto add = [&]( PolVar<T>* pv, double const x ){
    if( !std::isfinite( x ) ) return;
    size_t const n0 = pv->breakpts().size();
    pv->add_breakpt( x );
    nadd += pv->breakpts().size() - n0;
  };

  // Interval between breakpoints (or bounds) that holds x, x excluded from its ends
  auto active = [&]( PolVar<T> const* pv, double const x ){
    double xl = Op<T>::l( pv->range() ), xu = Op<T>::u( pv->range() );
    for( double const b : pv->breakpts() ){
      if( b < x && b > xl ) xl = b;
      if( b > x && b < xu ) xu = b;
    }
    return std::make_pair( xl, xu );
  };

  // Breakpoints at the point of the relaxation, and around it
  if( _MIPSLV->has_solution() ){
    for( auto pv : vars ){
      double const Xval = _MIPSLV->get_variable( *pv );
      auto const [xl,xu] = active( pv, Xval );
      add( pv, Xval );
      if( options.BKPTDELTA > 0. ){
        double const d = ( xu - xl ) / options.BKPTDELTA;
        if( Xval - d > xl ) add( pv, Xval - d );
        if( Xval + d < xu ) add( pv, Xval + d );
      }
#ifdef CANON__MINLPBND_SHOW_BREAKPTS
      std::cout << pv->name() << " " << Xval << " " << pv->range() << std::scientific << std::setprecision(4);
      for( auto it = pv->breakpts().begin(); it!=pv->breakpts().end(); ++it )
        std::cout << "  " << *it;
      std::cout << std::endl;
#endif
    }
  }

  // Breakpoints at the incumbent
  if( Xinc ){
    for( unsigned i=0; i<_nX0; i++ ){
      auto itv = _POLenv.Vars().find( _Xvar[i].id() );
      if( itv == _POLenv.Vars().end() ) continue;
      if( options.BKPTVARS != Options::ALLVARS && !sel.count( itv->second->id() ) ) continue;
      add( itv->second, Xinc[i] );
    }
  }

  // Nothing new: bisect the widest interval of each variable, so that the relaxation changes
  if( !nadd ){
    for( auto pv : vars ){
      double xl = Op<T>::l( pv->range() ), wmax = 0., xmid = 0.;
      std::vector<double> ends( pv->breakpts().begin(), pv->breakpts().end() );
      ends.push_back( Op<T>::u( pv->range() ) );
      for( double const xu : ends ){
        if( xu <= xl ) continue;
        if( xu - xl > wmax ){ wmax = xu - xl; xmid = 0.5 * ( xl + xu ); }
        xl = xu;
      }
      if( wmax > 0. && std::isfinite( wmax ) ) add( pv, xmid );
    }
  }

  // Copies of the model variables, with the breakpoints of the image
  for( unsigned i=0; i<_nX; i++ ){
    auto itv = _POLenv.Vars().find( _Xvar[i].id() );
    if( itv == _POLenv.Vars().end() || !itv->second->has_cuts() ) continue;
    _POLXvar[i].update( _Xbnd[i] );
  }

  // Reset polyhedral cuts
  if( resetcuts ) _POLenv.reset_cuts();
  stats.walltime_polimg += stats.walltime( tstart );
  return nadd;
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_LIN
()
{
 // Add polyhedral cuts for each linear function
 //_POLFvar.resize( _nF );
 for( unsigned j=0; options.LINCTRSEP && j<_nF; j++ ){
   if( _Flin.find( j ) == _Flin.end() ) continue;
   try{
#ifdef CANON__MINLPBND_DEBUG_DRL
      _dag->output( _Fops[j] );
      auto exFj  = FFExpr::subgraph( _dag, _Fops[j] );
      std::cout << "F[" << j << "] = " << exFj[0] << std::endl;
      std::cout << "F[" << j << "]: " << _POLFvar[j] << "  " << _POLFvar[j].var() << std::endl;
#endif
     if( _nP ) _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data(),
                           _nP, _Pvar.data(), _POLPvar.data() );
     else      _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data() );
     // Update bounds of intermediate factors from constraint propagation results
     if( options.CPMAX ){
       _dag->wkextract( _Fops[j], _Iwk, _Fallops, _CPbnd );
       for( unsigned i=0; i<_Fops[j].len_tap-_Fops[j].len_wrk; i++ ){
          if( Op<T>::inter( _Iwk[i], _Iwk[i], _POLwk[i].range() ) ){ // intersection needed for externals
#ifdef CANON__MINLPBND_DEBUG_DRL
            std::cout << _POLwk[i].var() << " " << _POLwk[i] << " " << _POLwk[i].range() << " => " << _Iwk[i] << std::endl;
#endif
           _POLwk[i].update( _Iwk[i] );
         }
       }
     }
     // Generate cuts
     _POLenv.generate_cuts( 1, &_POLFvar[j], false );
   }
   catch(...){
     // No cut added for function #j in case DAG evaluation failed
     continue;
   }
 }
#ifdef CANON__MINLPBND_DEBUG_LIN
 std::cout << _POLenv;
 { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_DRL
( bool const SQuadCuts )
{
  // Subset of functions to be relaxed -- with quadratic cuts, the functions whose quadratic forms
  // were computed by quadratize_polynomial_functions are relaxed from these forms (in _SQenv, in
  // the order of _Fsquad), whatever their class in the current model
  std::set<unsigned> Frel, Fsalg;
  if( SQuadCuts ) Fsalg = _Fsquad;
  for( unsigned j=0; j<_nF; j++ ){
    if( ( options.LINCTRSEP       && _Flin.find( j ) != _Flin.end() )   // exclude cut of linear function
     || ( options.SUBSETDRL == 1  && _Fgal.find( j ) != _Fgal.end() )   // exclude cut of non-polynomial function
     || ( options.SUBSETDRL == 2  && _Fgal.find( j ) == _Fgal.end() )   // exclude cut of polynomial function
     || Fsalg.count( j ) )                                               // exclude function with quadratic form
      continue;
    Frel.insert( j );
  }
  if( Frel.empty() && Fsalg.empty() ) return;

  // Add polyhedral cuts for selected functions
  bool const USEMOVE_SAVE = _dag->options.USEMOVE;
  if( options.CPMAX ) _dag->options.USEMOVE = false; // Disable move for constraint propagation
  for( unsigned j : Frel ){
    try{
#ifdef CANON__MINLPBND_DEBUG_DRL
      _dag->output( _Fops[j] );
      auto exFj  = FFExpr::subgraph( _dag, _Fops[j] );
      std::cout << "F[" << j << "] = " << exFj[0] << std::endl;
      std::cout << "F[" << j << "]: " << _POLFvar[j] << "  " << _POLFvar[j].var() << std::endl;
#endif
      if( _nP ) _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data(),
                            _nP, _Pvar.data(), _POLPvar.data() );
      else      _dag->eval( _Fops[j], _POLwk, 1, &_Fvar[j], &_POLFvar[j], _nX, _Xvar.data(), _POLXvar.data() );
  
      // Update bounds of intermediate factors from constraint propagation results
      if( options.CPMAX ){
        _dag->wkextract( _Fops[j], _Iwk, _Fallops, _CPbnd );
        //for( unsigned i=0; i<_Iwk.size(); i++ ){
        for( unsigned i=0; i<_Fops[j].len_tap-_Fops[j].len_wrk; i++ ){
          if( Op<T>::inter( _Iwk[i], _Iwk[i], _POLwk[i].range() ) ){ // intersection needed for externals
#ifdef CANON__MINLPBND_DEBUG_DRL
            std::cout << _POLwk[i].var() << " " << _POLwk[i] << " " << _POLwk[i].range() << " => " << _Iwk[i] << std::endl;
#endif
            _POLwk[i].update( _Iwk[i] );
          }
        }
      }

      // Generate cuts
      _POLenv.generate_cuts( 1, &_POLFvar[j], false );
#ifdef CANON__MINLPBND_DEBUG_DRL
      std::cout << "Cuts for F[" << j << "]\n";
      std::cout << _POLenv;
#endif
    }
    
    catch(...){
      // No cut added for function #j in case DAG evaluation failed
      continue;
    }
  }
  if( options.CPMAX ) _dag->options.USEMOVE = USEMOVE_SAVE;

  // Add polyhedral cuts for quadratised polynomial functions
  if( SQuadCuts && !Fsalg.empty() ){
    if( _SQenv.nFct() != Fsalg.size() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );

    // Options of the quadratic forms, which may have changed since they were computed
    _SQenv.options = options.SQUAD;

    // Set monomial vector from quadratic form into polyhedral image
    _set_mon_SQ( _SQenv, t_quad::Options::MONOM, false, false );

    // Add cuts for quadratic form into polynomial image
    _set_cuts_SQ( _SQenv, Fsalg, false );
  }

#ifdef CANON__MINLPBND_DEBUG_DRL
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_SCM
( bool const SQuadCuts )
{
  // Subset of functions to be relaxed
  std::set<unsigned> ndxF;
  for( unsigned j=0; j<_nF; j++ ){
    if( ( options.LINCTRSEP      && _Flin.find( j ) != _Flin.end() )   // exclude cut of linear function
     || ( options.SUBSETSCM == 1 && _Fgal.find( j ) != _Fgal.end() )   // exclude cut of non-polynomial function
     || ( options.SUBSETSCM == 2 && _Fgal.find( j ) == _Fgal.end() ) ) // exclude cut of polynomial function
      continue;
    ndxF.insert( j );
  }
  if( ndxF.empty() ) return;

  // Update sparse Chebyshev variable bounds
  for( unsigned i=0; i<_nX; i++ ){
    _SCMXvar[i].set( _SCMenv, i, _Xbnd[i] );
    if( _SCMenv->scalvar().at(i) <= options.SCMODEL.MIG_ATOL )
      _SCMXvar[i] = _Xbnd[i];
  }

  // Compute sparse Chebyshev model for each nonlinear function
  const unsigned MAXORD = (!options.SCMODCUTS || options.SCMODCUTS > options.SCMODPROP)?
                          options.SCMODPROP: options.SCMODCUTS;

  // Parameters: constants at their values
  std::vector<SCVar<T>> SCMPvar( _nP );
  for( unsigned i=0; i<_nP; i++ ) SCMPvar[i] = _Pval[i];

  _SCMFvar.assign( _nF, 0. );
  for( auto itF=ndxF.begin(); itF!=ndxF.end(); ){
    unsigned const j = *itF;
    try{
      if( _nP ) _dag->eval( _Fops[j], _SCMwk, 1, &_Fvar[j], &_SCMFvar[j], _nX, _Xvar.data(), _SCMXvar.data(),
                            _nP, _Pvar.data(), SCMPvar.data() );
      else      _dag->eval( _Fops[j], _SCMwk, 1, &_Fvar[j], &_SCMFvar[j], _nX, _Xvar.data(), _SCMXvar.data() );
#ifdef CANON__MINLPBND_DEBUG_SCM
      std::cout << "Chebyshev model for function F[" << j << "]: " << _SCMFvar[j];
#endif
      // Test for too large Chebyshev bounds or NaN
      if( !(Op<SCVar<T>>::diam(_SCMFvar[j]) <= options.SCMODDMAX) ) throw(0);

      // Convert and simplify sparse Chebyshev model
      switch( options.SCQUAD.BASIS ){
       case t_quad::Options::MONOM:
       {
        auto&& [coefmon,bndrem] = _SCMFvar[j].to_monomial( options.MONSCALE, options.SCMODEL.MIG_ATOL, options.SCMODEL.MIG_RTOL, MAXORD );
        _SCMFvar[j].set( coefmon );
        _SCMFvar[j].R() += bndrem;
        break;
       }
       case t_quad::Options::CHEB:
        _SCMFvar[j].simplify( options.SCMODEL.MIG_ATOL, options.SCMODEL.MIG_RTOL, MAXORD );
        break;
      }
    }

    catch( int ecode ){
#ifdef CANON__MINLPBND_DEBUG_SCM
      std::cout << "Chebyshev model bound too weak!\n";
#endif
      T IFvarj;
      Op<T>::inter( IFvarj, _IINF, _SCMFvar[j].B() );
      _SCMFvar[j] = IFvarj;
      itF = ndxF.erase( itF ); // Exclude polynomial from quadratization and cuts
      continue;
    }

    catch(...){
#ifdef CANON__MINLPBND_DEBUG_SCM
      std::cout << "Chebyshev model for function F[" << j << "]: failed" << std::endl;
#endif
      // No cut added for constraint #j in case evaluation failed
      _SCMFvar[j] = _IINF;
      itF = ndxF.erase( itF ); // Exclude polynomial from quadratization and cuts
      continue;
    }

    ++itF; // Increment only if current index wasn't erased from ndxF already
  }
 
  // Apply decomposition-linearization-relaxation to Chebyshev-derived cuts
  if( !SQuadCuts ){
    // Set monomial vector from Chebyshev model into polyhedral image
    _set_mon_SCDRL( ndxF, options.SCQUAD.BASIS, options.MONSCALE, true );

    // Add Chebyshev-derived cuts to polynomial image
    _set_cuts_SCDRL( ndxF );
  }
 
  // Apply quadratisation to Chebyshev-derived cuts
  else{
    // Perform quadratisation of polynomial part of sparse Chebyshev models
    _SCQenv.reset();
    _SCQenv.options = options.SCQUAD;
    _SCQenv.process( ndxF, _SCMFvar.data(), &SCVar<T>::coefmon, options.SCQUAD.BASIS ); // basis of the models, set above
#ifdef CANON__MINLPBND_DEBUG_SCM
    double viol = _SCQenv.check( ndxF, _SCMFvar.data(), &SCVar<T>::coefmon, options.SCQUAD.BASIS );
    std::cout << "violation: " << viol << std::endl << _SCQenv << std::endl;
    {std::cout << "PAUSED, ENTER <1> TO CONTINUE "; int dum; std::cin >> dum; }
#endif

    // Set monomial vector from quadratic forms into polyhedral image
    _set_mon_SQ( _SCQenv, options.SCQUAD.BASIS, options.MONSCALE, false );

    // Add quadratic cuts into polynomial image
    _set_cuts_SQ( _SCQenv, ndxF, true );
  }

#ifdef CANON__MINLPBND_DEBUG_SCM
 std::cout << _POLenv;
 { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_SCDRL
( std::set<unsigned> const& ndxF )
{
  // Add Chebyshev-derived cuts for selected expressions
  for( unsigned j : ndxF ){
    T Rj = _SCMFvar[j].R();
    double aj0 = _SCMFvar[j].constant( true ); // get constant coefficient and remove it from model
    _POLenv.add_cut( nullptr, PolCut<T>::GE, -Op<T>::u(Rj)-aj0, _POLXmon, _SCMFvar[j].coefmon(), _POLFvar[j],  -1. );
    _POLenv.add_cut( nullptr, PolCut<T>::LE, -Op<T>::l(Rj)-aj0, _POLXmon, _SCMFvar[j].coefmon(), _POLFvar[j],  -1. );
  }

#ifdef CANON__MINLPBND_DEBUG_SCDRL
  std::cout << _POLenv;
  { int dum; std::cin >> dum; }
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_mon_SQ
( t_quad const& SQenv, int const BASIS, bool const SCALED,
  bool const DAGINSERT )
{
  // Add all monomials in quadratic forms to polyhedral image
  for( auto const& mon : SQenv.SetMon() ){
    if( !mon.tord ) continue;
#ifdef CANON__MINLPBND_DEBUG_MONSQ
    std::cout << "Current monomial: " << mon.display(BASIS) << std::endl;
#endif
    if( _POLXmon.find( mon ) != _POLXmon.end() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
    _set_mon_DRL( mon, BASIS, SCALED, DAGINSERT );
  }

#ifdef CANON__MINLPBND_DEBUG_MONSQ
  std::cout << "Monomial map:" << std::endl;
  for( auto const& [mon,polvar] : _POLXmon )
    std::cout << " " << mon.display(BASIS) << " == " << polvar
              << " (DAG: " << polvar.var() << ")" << std::endl;
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
  if( !DAGINSERT ) return;

  // Add DRL cuts for participating monomials
  _add_mon_DRL();
#ifdef CANON__MINLPBND_DEBUG_MONSCDRL
  std::cout << "Monomial map:" << std::endl;
  for( auto const& [mon,polvar] : _POLXmon )
    std::cout << " " << mon.display(BASIS) << " == " << polvar
              << " (DAG: " << polvar.var() << ")" << std::endl;
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_mon_SCDRL
( std::set<unsigned> const& ndxF, int const BASIS, bool const SCALED,
  bool const DAGINSERT )
{
  // Add all monomials in sparse Chebyshev models to polyhedral image
  for( unsigned j : ndxF ){
    for( auto const& [mon,coef] : _SCMFvar[j].coefmon() ){
#ifdef CANON__MINLPBND_DEBUG_MONSCDRL
      std::cout << "Current monomial: " << mon.display(BASIS) << std::endl;
#endif
      _set_mon_DRL( mon, BASIS, SCALED, DAGINSERT );
    }
  }

#ifdef CANON__MINLPBND_DEBUG_MONSCDRL
  std::cout << "Monomial map:" << std::endl;
  for( auto const& [mon,polvar] : _POLXmon )
    std::cout << " " << mon.display(BASIS) << " == " << polvar
              << " (DAG: " << polvar.var() << ")" << std::endl;
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
  if( !DAGINSERT ) return;

  // Add DRL cuts for participating monomials
  _add_mon_DRL();
#ifdef CANON__MINLPBND_DEBUG_MONSCDRL
  std::cout << "Monomial map:" << std::endl;
  for( auto const& [mon,polvar] : _POLXmon )
    std::cout << " " << mon.display(BASIS) << " == " << polvar
              << " (DAG: " << polvar.var() << ")" << std::endl;
  std::cout << _POLenv;
  { int dum; std::cout << "PAUSED --"; std::cin >> dum; } 
#endif
}


template <typename T>
inline void
MINLPBND<T>::_add_mon_DRL
()
{
  // Gather the monomials of this relaxation in the DAG and, among them, those of first order with
  // their polyhedral variables: the independent variables of the others. *_pXmon also holds the
  // monomials of the earlier relaxations, which need not all participate in this one, e.g. after
  // the range of a variable has shrunk to where it is taken as a constant
  std::map< t_mon, FFVar, lt_mon > Xmon;
  _Xaux.clear();
  _POLXaux.clear();
  for( auto const& [mon,POLmon] : _POLXmon ){
    auto const itmon = _pXmon->find( mon );
    if( itmon == _pXmon->end() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
    Xmon.insert( Xmon.end(), *itmon );
    if( mon.tord > 1 ) continue;
    _Xaux.push_back( itmon->second );
    _POLXaux.push_back( POLmon );
  }

  // Add DRL cuts for participating monomials
  _dag->eval( _POLwk, Xmon, _POLXmon, _Xaux.size(), _Xaux.data(), _POLXaux.data() );
  _POLenv.generate_cuts( _POLXmon, false );

#ifdef CANON__MINLPBND_DEBUG_MONDRL
  _dag->output( _dag->subgraph( *_pXmon ) );
  { int dum; std::cin >> dum; }
#endif
}

template <typename T>
inline void
MINLPBND<T>::_set_mon_DRL
( t_mon const& mon, int const BASIS, bool const SCALED, bool const DAGINSERT )
{
  if( !mon.tord || _POLXmon.find( mon ) != _POLXmon.end() ) return;

  // The first-order monomials in the variables of a monomial expanded in the DAG are the
  // independent variables of its expression, whether or not they participate on their own
  if( DAGINSERT && mon.tord > 1 )
    for( auto const& [ivar,ord] : mon.expr )
      _set_mon_DRL( t_mon( ivar ), BASIS, SCALED, DAGINSERT );

  switch( BASIS ){
      
   // Case of power monomials
   case t_poly::Options::MONOM:
    if( !SCALED ){
      if( mon.tord == 1 ){
        // non-scaled first-order monomials correspond to existing variables
        auto const& ivar = mon.expr.begin()->first;
        (*_pXmon)[mon] = _Xvar[ivar];
        _POLXmon[mon] = _POLXvar[ivar];
#ifdef CANON__MINLPBND_DEBUG_MONDRL
        std::cout << " " << _POLXvar[ivar]  << " (DAG: " << _Xvar[ivar] << "): "
                  << _POLXvar[ivar].range() << ", " << _Xbnd[ivar] << std::endl;
#endif
      }
      else{
        // add unscaled power monomial to polyhedral image
	FFVar const& Xmon = _get_mon( mon, BASIS, DAGINSERT );
        _POLXmon[mon].set( &_POLenv, Xmon, _bnd_mon( mon, BASIS ), true );
#ifdef CANON__MINLPBND_DEBUG_MONDRL
        std::cout << " (" << mon.display(BASIS) << ") = "
                  << _POLXmon[mon] << " (DAG: " << _POLXmon[mon].var() << "): "
                  << _POLXmon[mon].range() << std::endl;
#endif
      }
      return;
    }

    // add scaled power monomial to polyhedral image
    _POLXmon[mon].set( &_POLenv, _get_mon( mon, BASIS, DAGINSERT ), (mon.gcexp()%2? T(-1e0,1e0): T(0e0,1e0)), true );
#ifdef CANON__MINLPBND_DEBUG_MONDRL
    std::cout << " (" << mon.display(BASIS) << ") = "
              << _POLXmon[mon] << " (DAG: " << _POLXmon[mon].var() << "): "
              << _POLXmon[mon].range() << std::endl;
#endif
    break;

    // Case of Chebyshev monomials
    case t_quad::Options::CHEB:
      // add Chebyshev monomial to polyhedral image
      _POLXmon[mon].set( &_POLenv, _get_mon( mon, BASIS, DAGINSERT ), T(-1e0,1e0), true );
#ifdef CANON__MINLPBND_DEBUG_MONDRL
      std::cout << " (" << mon.display(BASIS) << ") = "
                << _POLXmon[mon] << " (DAG: " << _POLXmon[mon].var() << "): "
                << _POLXmon[mon].range() << std::endl;
#endif
      break;
  }

  // Add linear cut between degree 1 monomial and actual (unscaled) decision variable
  if( mon.tord == 1 ){
    auto const& ivar = mon.expr.begin()->first;
#ifndef CANON__MINLPBND_DEBUG_MONDRL
    _POLenv.add_cut( nullptr, PolCut<T>::EQ, _SCMenv->refvar().at(ivar), _POLXvar[ivar],  1.,
                     _POLXmon[mon], -_SCMenv->scalvar().at(ivar) );
#else
    auto cutX = _POLenv.add_cut( nullptr, PolCut<T>::EQ, _SCMenv->refvar().at(ivar), _POLXvar[ivar],  1.,
                                 _POLXmon[mon], -_SCMenv->scalvar().at(ivar) );
    std::cout << "Scaling cut for variable X[" << ivar << "]: " << **cutX << std::endl;
#endif
  }
}

template <typename T>
inline void
MINLPBND<T>::_set_cuts_SQ
( t_quad& SQenv, std::set<unsigned> const& ndxF, bool const chkrem )
{
  // Add cuts for entries in MatFct. A function whose coefficients hold parameters has one
  // quadratic form for each parameter monomial in its coefficients, at consecutive positions
  // (see mc::SQuad::ParFct): they are combined at the current parameter values
  auto itF = ndxF.cbegin();
  auto const& ParFct = SQenv.ParFct();
  unsigned const nquad = SQenv.MatFct().size();
  t_quad::map_SQuad matpar;
  for( unsigned iquad=0; iquad<nquad; ){
    if( itF == ndxF.cend() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
    unsigned const iquad0 = iquad, ipol = ParFct[iquad].first;
    for( ; iquad < nquad && ParFct[iquad].first == ipol; ++iquad ){}
    bool const single = ( iquad == iquad0+1 && !ParFct[iquad0].second.tord );
    if( !single ){
      matpar.clear();
      for( unsigned k=iquad0; k<iquad; ++k ){
        double const parval = MINLPREF<T>::_parmon_value( ParFct[k].second );
        for( auto const& [ijmon,coef] : SQenv.MatFct()[k] ) matpar[ijmon] += parval * coef;
      }
    }
    auto const& mat = ( single? SQenv.MatFct()[iquad0]: matpar );
    PolCut<T> *cutF1 = nullptr, *cutF2 = nullptr;
    if( !chkrem || Op<T>::diam(_SCMFvar[*itF].R()) == 0. ){
      cutF1 = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, 0., _POLFvar[*itF], -1. );
    }
    else{
      cutF1 = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -Op<T>::l(_SCMFvar[*itF].R()), _POLFvar[*itF], -1. );
      cutF2 = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -Op<T>::u(_SCMFvar[*itF].R()), _POLFvar[*itF], -1. );
    }
    // Separate quadratic term
    _add_to_cuts( SQenv, mat, cutF1, cutF2 );
#ifdef CANON__MINLPBND_DEBUG_SQ
    std::cout << "Main cuts for function F[" << *itF << "]: " << *cutF1 << std::endl;
    if( cutF2 )  std::cout << "                             " << *cutF2 << std::endl;
#endif
    ++itF;
  }

  // Check entries in MatRed
#ifdef CANON__MINLPBND_DEBUG_SQ
  unsigned ired = 0;
#endif
  for( auto const& mat : SQenv.MatRed() ){
    PolCut<T> *cutR = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, 0. );
    //_add_to_cuts( mat, cutR );
    _add_to_cuts( SQenv, mat, cutR );
#ifdef CANON__MINLPBND_DEBUG_SQ
    std::cout << "Reduction cuts #" << ++ired << ": " << *cutR << std::endl;
#endif
  }

  // Check entries in MatPSD
  if( options.PSDQUADCUTS ){
#ifdef CANON__MINLPBND_DEBUG_SQ
    unsigned ipsd = 0;
#endif
    SQenv.tighten( options.PSDQUADCUTS>1? true: false );
    for( auto const& mat : SQenv.MatPSD() ){
      PolCut<T> *cutP = *_POLenv.add_cut( nullptr, PolCut<T>::GE, 0. );
      _add_to_cuts( mat, cutP );
#ifdef CANON__MINLPBND_DEBUG_SQ
      std::cout << "PSD cuts #" << ++ipsd << ": " << *cutP << std::endl;
#endif
    }
  }
}

template <typename T>
inline T
MINLPBND<T>::_bnd_cheb
( T const& x, const unsigned n )
const
{
  switch( n ){
    case 0:  return 1.;
    case 1:  return x;
    case 2:  return 2.*Op<T>::sqr(x)-1.;
    default: return n%2? 2.*_bnd_cheb(x,n/2)*_bnd_cheb(x,n/2+1)-x:
                         2.*Op<T>::sqr(_bnd_cheb(x,n/2))-1.;
    //default: return 2.*x*_bnd_cheb(x,n-1)-_bnd_cheb(x,n-2);
  }
}

template <typename T>
inline T
MINLPBND<T>::_bnd_mon
( t_mon const& mon, int const BASIS )
const
{
  // compute (unscaled) power monomial bound
  T bndmon( 1e0 );
  for( auto const& [ivar,iord] : mon.expr ){
    switch( BASIS ){
     // Monomial basis
     case t_poly::Options::MONOM:
      bndmon *= Op<T>::pow( _POLXvar[ivar].range(), (int)iord );
      break;
     // Chebyshev basis
     case t_poly::Options::CHEB:
      bndmon *= _bnd_cheb( _POLXvar[ivar].range(), iord );
      break;
    }
  }
  return bndmon;
}

template <typename T>
inline FFVar const&
MINLPBND<T>::_get_mon
( t_mon const& mon, int const BASIS, bool const DAGINSERT )
{
  if( !mon.tord )
    throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
  auto itXmapmon = _pXmon->find( mon );
  if( itXmapmon != _pXmon->end() ) return itXmapmon->second;

  if( mon.tord == 1 || !DAGINSERT ){
    FFVar Xmon( _dag );
    FFVar* pXmon = _dag->find_var( Xmon );
    (*_pXmon)[mon] = *pXmon;
    return *pXmon;
  }

  _Xaux.resize( mon.expr.size() );
  unsigned nvar = 0;
  for( auto const& [ivar,ord] : mon.expr ){
    // The first-order monomials in the variables are set beforehand, see _set_mon_DRL
    auto const itvar = _pXmon->find( t_mon(ivar) );
    if( itvar == _pXmon->end() )
      throw typename MINLPREF<T>::Exceptions( MINLPREF<T>::Exceptions::INTERN );
    FFVar const& var = itvar->second;
    switch( BASIS ){
      case t_poly::Options::MONOM: _Xaux[nvar++] = pow( var, (int)ord ); break;
      case t_poly::Options::CHEB:  _Xaux[nvar++] = cheb(var, ord );      break;
    }
  }
  FFVar Xmon;
  switch( BASIS ){
    case t_poly::Options::MONOM: Xmon = FFBase::prod( nvar, _Xaux.data() );    break;
    case t_poly::Options::CHEB:  Xmon = Op<FFVar>::prod( nvar, _Xaux.data() ); break;
  }
#ifdef CANON__MINLPBND_DEBUG_MONDRL
  std::cout << "Subgraph of monomial " << mon.display(BASIS) << std::endl;
  _dag->output( _dag->subgraph( 1, &Xmon ) );
  { int dum; std::cin >> dum; }
#endif
  FFVar* pXmon = _dag->find_var( Xmon );
  (*_pXmon)[mon] = *pXmon;
  return *pXmon;
}

template <typename T>
inline void
MINLPBND<T>::_add_to_cuts
( t_quad const& SQenv, t_quad::map_SQuad const& mat, PolCut<T>* cut1, PolCut<T>* cut2 )
{
  // DC decomposition not required
    if( !options.DCQUADCUTS )
      return _add_to_cuts( mat, cut1, cut2 );

  // DC decomposition required
  for( auto const& matsep : SQenv.separate( mat ) ){
  
    // Append monomial if single term
    if( matsep.size() == 1 ){
      _add_to_cuts( matsep, cut1, cut2 );
      continue;
    }

    // Eigenvalue decomposition: matsep = sum of eigval * eigterm^2; no DC cut if it fails
    auto const eigdec = SQenv.factorize( matsep );
    if( eigdec.empty() ){
      _add_to_cuts( matsep, cut1, cut2 );
      continue;
    }

    // An eigen-term whose eigenvalue is negligible against the largest one in magnitude is not
    // given a variable and cuts: its range goes into the right-hand side of the DC cut
    double const eigtol = options.DCQUADTOL * std::max( std::fabs( eigdec.cbegin()->first ),
                                                         std::fabs( eigdec.crbegin()->first ) );

    // No DC cut either if a retained eigen-term varies over a range much wider than the form:
    // the decomposition then cancels out wide terms, and its cuts would hardly be tighter than
    // the bounds of the form while making the relaxation badly scaled
    T const rangesep = _get_range( matsep );
    double const maxwidth = options.DCQUADMAXRATIO * Op<T>::diam( rangesep );
    bool wide = false;
    for( auto const& [eigval,eigterm] : eigdec ){
      if( std::fabs( eigval ) < eigtol ) continue;
      if( std::fabs( eigval ) * Op<T>::diam( Op<T>::sqr( _get_range( eigterm ) ) ) <= maxwidth ) continue;
      wide = true; // also if a width is not a number
      break;
    }
    if( wide ){
      _add_to_cuts( matsep, cut1, cut2 );
      continue;
    }

    // Introduce auxiliary variable in cuts and new auxiliary cut
    PolVar<T> POLsep( &_POLenv, rangesep, true );
    if( cut1 ) cut1->append( POLsep, 1. );
    if( cut2 ) cut2->append( POLsep, 1. );
    PolCut<T> *cutR = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, 0., POLsep, -1. );
    _add_to_cuts( matsep, cutR );
    T rangeneg( 0. );
    for( auto const& [eigval,eigterm] : eigdec )
      if( eigval != 0. && std::fabs( eigval ) < eigtol )
        rangeneg += eigval * Op<T>::sqr( _get_range( eigterm ) );
    double const negL = Op<T>::l( rangeneg ), negU = Op<T>::u( rangeneg );

    // Introduce auxiliary cuts for DC factorization: POLsep = sum of retained terms + neglected
    // terms, an equality if nothing is neglected and otherwise the sides with a finite bound
    PolCut<T> *cutDC1 = nullptr, *cutDC2 = nullptr;
    if( negL == 0. && negU == 0. )
      cutDC1 = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, 0., POLsep, -1. );
    else{
      if( negU <  BASE_OPT::INF )
        cutDC1 = *_POLenv.add_cut( nullptr, PolCut<T>::GE, -negU, POLsep, -1. );
      if( negL > -BASE_OPT::INF )
        cutDC2 = *_POLenv.add_cut( nullptr, PolCut<T>::LE, -negL, POLsep, -1. );
    }
    if( !cutDC1 && !cutDC2 ) continue;

    for( auto const& [eigval,eigterm] : eigdec ){
      if( std::fabs( eigval ) < eigtol ) continue;
      auto const& POLEVSQ = _append_cuts_dcdec( eigterm );
      if( cutDC1 ) cutDC1->append( POLEVSQ, eigval );
      if( cutDC2 ) cutDC2->append( POLEVSQ, eigval );
    }
  }
}

template <typename T>
inline void
MINLPBND<T>::_add_to_cuts
( t_quad::map_SQuad const& mat, PolCut<T>* cut1, PolCut<T>* cut2 )
{
  for( auto const& [ijmon,coef] : mat ){
    // Constant term
    if( !ijmon.first->tord && !ijmon.second->tord ){
      if( cut1 ) cut1->rhs() -= coef;
      if( cut2 ) cut2->rhs() -= coef;
    }
    // Linear term
    else if( !ijmon.first->tord ){
      if( cut1 ) cut1->append( _POLXmon[*ijmon.second], coef );
      if( cut2 ) cut2->append( _POLXmon[*ijmon.second], coef );
    }
    else if( !ijmon.second->tord ){
      if( cut1 ) cut1->append( _POLXmon[*ijmon.first], coef );
      if( cut2 ) cut2->append( _POLXmon[*ijmon.first], coef );
    }
    // Quadratic term
    else if( options.POLIMG.AGGREG_LQ && options.POLIMG.ALLOW_QUAD ){
      if( cut1 ) cut1->append( _POLXmon[*ijmon.first], _POLXmon[*ijmon.second], coef );
      if( cut2 ) cut2->append( _POLXmon[*ijmon.first], _POLXmon[*ijmon.second], coef );
    }
    else{
      auto POLprod = _append_cuts_monprod( ijmon );
      if( cut1 ) cut1->append( POLprod, coef );
      if( cut2 ) cut2->append( POLprod, coef );
    }
  }
}

template <typename T>
inline T
MINLPBND<T>::_get_range
( t_quad::map_SQuad const& mat )
{
  T range = 0.;
  for( auto const& [ijmon,coef] : mat ){
    // Constant term
    if( !ijmon.first->tord && !ijmon.second->tord )
      range += coef;
    // Linear term
    else if( !ijmon.first->tord )
      range += _POLXmon[*ijmon.second].range() * coef;
    else if( !ijmon.second->tord )
      range += _POLXmon[*ijmon.first].range() * coef;
    // Quadratic term
    else
      range += _POLXmon[*ijmon.first].range() * _POLXmon[*ijmon.second].range() * coef;
  }
  return range;
}

template <typename T>
inline T
MINLPBND<T>::_get_range
( t_quad::map_SPoly const& eigterm )
{
  T range = 0.;
  for( auto const& [mon,coef] : eigterm ){
    if( !mon.tord ) range += coef;
    else            range += _POLXmon[mon].range() * coef;
  }
  return range;
}

template <typename T>
inline PolVar<T>
MINLPBND<T>::_append_cuts_dcdec
( t_quad::map_SPoly const& eigterm )
{
  // New auxiliary variable and cut for linear combition of monomials
  PolCut<T> *cutEV = *_POLenv.add_cut( nullptr, PolCut<T>::EQ, 0. );
  T rangeEV = 0.;
  for( auto const& [mon,coef] : eigterm ){
    if( !mon.tord ){
      rangeEV += coef;
      cutEV->rhs() -= coef;
      continue;
    }
    auto const& POLmon = _POLXmon[mon];
    rangeEV += POLmon.range() * coef;
    cutEV->append( POLmon, coef );
  }
  PolVar<T> POLEV( &_POLenv, rangeEV, true );
  cutEV->append( POLEV, -1. );

  // New auxiliary variable and cut for square term
  PolVar<T> POLEVSQ( &_POLenv, Op<T>::sqr(rangeEV), true );
  _POLenv.append_cuts_SQR( POLEVSQ, POLEV );
  return POLEVSQ;
}

template <typename T>
inline PolVar<T>
MINLPBND<T>::_append_cuts_monprod
( t_quad::key_SQuad const& ijmon )
{
  // Seach for pair ijmon in _POLXprodmon
  auto itijmon = _POLXprodmon.find( ijmon );

  // Append the pair if non-existent
  if( itijmon == _POLXprodmon.end() ){
    if( ijmon.first == ijmon.second ){
      auto const& Xmon1 = _POLXmon[*ijmon.first];
      PolVar<T> POLprod( &_POLenv, Op<T>::sqr( Xmon1.range() ), true );
      _POLenv.append_cuts_SQR( POLprod, Xmon1 );
      itijmon = ( _POLXprodmon.insert( std::make_pair( ijmon, POLprod ) ) ).first;
#if defined( CANON__MINLPBND_DEBUG_SQ ) || defined( CANON__MINLPBND_DEBUG_SCQ )
      //std::cout << POLprod << std::endl;
      std::cout << "Auxiliary variable " << itijmon->second << ": " << Xmon1 << "^2" << std::endl;
#endif
    }
    else{
      auto const& Xmon1 = _POLXmon[*ijmon.first];
      auto const& Xmon2 = _POLXmon[*ijmon.second];
      PolVar<T> POLprod( &_POLenv, Xmon1.range() * Xmon2.range(), true );
      _POLenv.append_cuts_TIMES( POLprod, Xmon1, Xmon2 );
      itijmon = ( _POLXprodmon.insert( std::make_pair( ijmon, POLprod ) ) ).first;
#if defined( CANON__MINLPBND_DEBUG_SQ ) || defined( CANON__MINLPBND_DEBUG_SCQ )
      //std::cout << POLprod << std::endl;
      std::cout << "Auxiliary variable " << itijmon->second << ": " << Xmon1 << "·" << Xmon2 << std::endl;
#endif
    }
  }

  return itijmon->second;
}

template <typename T>
template <typename U>
inline double
MINLPBND<T>::_dH
( U const& X, U const& Y )
{
  return std::max( std::fabs(Op<U>::l(X)-Op<U>::l(Y)),
                   std::fabs(Op<U>::u(X)-Op<U>::u(Y)) );
}

template <typename T>
template <typename U>
inline double
MINLPBND<T>::_reducrel
( unsigned const n, U const* Xred, U const* X )
{
  double drel = 0.;
  for( unsigned ip=0; ip<n; ip++ )
    drel = std::max( drel, _dH( Xred[ip], X[ip] ) / Op<T>::diam( X[ip] ) );
  return drel;
}

template <typename T>
template <typename U>
inline double
MINLPBND<T>::_reducrel
( unsigned const n, U const* Xred, U const* X, U const* X0 )
{
  double drel = 0.;
  for( unsigned ip=0; ip<n; ip++ )
    drel = std::max( drel, _dH( Xred[ip], X[ip] ) / Op<T>::diam( X0[ip] ) );
  return drel;
}

template <typename T>
inline
void
MINLPBND<T>::Options::display
( std::ostream& out )
const
{
  // Display MINLPREF Options
  MINLPREF<T>::Options::display( out );
  
  // Display MINLPBND Options
  out << std::left;
  out << std::setw(60) << "  POLYHEDRAL RELAXATION APPROACH" << "[";
  for( auto && meth : RELAXMETH ){
   switch( meth ){
    case DRL:    out << " DRL";    break;
    case DRLQ:   out << " DRLQ";   break;
    case SCDRL:  out << " SCDRL";  break;
    case SCQ:    out << " SCQ";    break;
   }
  }
  out << " ]" << std::endl;
  out << std::setw(60) << "  ORDER OF CHEBYSHEV MODEL PROPAGATION";
  switch( SCMODPROP ){
   case 0:  out << "-\n"; break;
   default: out << SCMODPROP << std::endl; break;
  }
  out << std::setw(60) << "  ORDER OF CHEBYSHEV-DERIVED CUTS";
  if( !SCMODCUTS)
    switch( SCMODPROP ){
     case 0:  out << "-\n"; break;
     default: out << SCMODPROP << std::endl; break;
    }
  else 
    switch( SCMODCUTS ){
     case 0:  out << "-\n"; break;
     default: out << std::min(SCMODPROP,SCMODCUTS) << std::endl; break;
    }
  out << std::setw(60) << "  BREAKPOINTS AROUND THE RELAXATION POINT (WIDTH/DELTA)";
  if( BKPTDELTA > 0. ) out << BKPTDELTA << std::endl;
  else                 out << "-\n";
  out << std::setw(60) << "  VARIABLES GIVEN BREAKPOINTS"
      << ( BKPTVARS == ORIGVARS? "ORIGINAL": BKPTVARS == MODELVARS? "MODEL": "ALL" ) << std::endl;
  out << std::setw(60) << "  MAXIMUM OPTIMIZATION-BASED REDUCTION LOOPS"
      << OBBTMAX << std::endl;
  out << std::setw(60) << "  THRESHOLD FOR OPTIMIZATION-BASED REDUCTION LOOP"
      << std::fixed << std::setprecision(0)
      << OBBTTHRES*1e2 << "%\n";
  out << std::setw(60) << "  BACKOFF FOR OPTIMIZATION-BASED REDUCTION"
      << std::scientific << std::setprecision(1)
      << OBBTBKOFF << std::endl;
  out << std::setw(60) << "  MIP SOLVER"
      << MIP::name( MIPSLV.SOLVER ) << std::endl;
}

} // end namescape mc

#endif
