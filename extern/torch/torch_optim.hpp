// The optimizers of the C++ frontend of PyTorch (torch::optim: SGD, Adam, AdamW, Adagrad, RMSprop, LBFGS), ported to
// one parameter vector of doubles, for mc::NLPSLV_TORCH -- so that CANON runs them without LibTorch.
//
// Ported from PyTorch v2.15.0 (commit 31a77fc), torch/csrc/api/src/optim/{sgd,adam,adamw,adagrad,rmsprop,lbfgs}.cpp
// and the option defaults of torch/csrc/api/include/torch/optim/*.h; the algorithms are unchanged since v2.7.1.
// Copyright (c) 2016- Facebook, Inc (Adam Paszke) and the other copyright holders of PyTorch: see the file LICENSE of
// this directory, installed as torch_optim.LICENSE next to this header (BSD-3-Clause).  Changes for CANON: a single
// parameter group holding one dense vector of doubles in place of tensors; the gradient is given to step() rather than
// read from the parameter; no sparse gradients, no serialization, no learning-rate schedulers.  The arithmetic of each
// update is written as the tensor operations of PyTorch compute it, element by element; the reductions of LBFGS (dot
// products, sums) are summed in index order.  See README.md.

#ifndef CANON__TORCH_OPTIM_HPP
#define CANON__TORCH_OPTIM_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace mc
{
namespace torch_optim
{

typedef std::vector<double> Vec;

namespace detail
{
// Reductions of LBFGS, in index order
inline double dot( Vec const& a, Vec const& b )
{ double s = 0.; for( std::size_t i=0; i<a.size(); ++i ) s += a[i] * b[i]; return s; }
inline double abs_max( Vec const& a )
{ double m = 0.; for( double v : a ) m = std::max( m, std::fabs( v ) ); return m; }
inline double abs_sum( Vec const& a )
{ double s = 0.; for( double v : a ) s += std::fabs( v ); return s; }
// self.add_(other, alpha): self + alpha * other, fused as ATen's CPU kernel does (fmadd), for the same rounding
inline void add_( Vec& self, Vec const& other, double const alpha )
{ for( std::size_t i=0; i<self.size(); ++i ) self[i] = std::fma( alpha, other[i], self[i] ); }
} // namespace detail

//! @brief Optimizer updated with a gradient at each step: SGD, Adam, AdamW, Adagrad, RMSprop
class Stepwise
{
public:
  virtual ~Stepwise() = default;
  //! @brief One step from the parameters <a>p</a>, with the gradient <a>grad</a> of the loss at <a>p</a>
  virtual void step( Vec& p, Vec const& grad ) = 0;
};

//! @brief Options of SGD (torch::optim::SGDOptions)
struct SGDOptions
{
  explicit SGDOptions( double lr_ ): lr( lr_ ) {}
  double lr;
  double momentum = 0;
  double dampening = 0;
  double weight_decay = 0;
  bool nesterov = false;
};

//! @brief Stochastic gradient descent, with momentum and Nesterov momentum (torch::optim::SGD)
class SGD: public Stepwise
{
public:
  explicit SGD( SGDOptions const& o ): _o( o ) {}
  void step( Vec& p, Vec const& grad ) override
  {
    Vec d_p = grad;
    if( _o.weight_decay != 0 ) detail::add_( d_p, p, _o.weight_decay );         // d_p.add(p, weight_decay)
    if( _o.momentum != 0 ){
      if( !_hasbuf ){ _buf = d_p; _hasbuf = true; }                                // d_p.detach().clone()
      else
        for( std::size_t i=0; i<p.size(); ++i )                                     // buf.mul_(momentum).add_(d_p, 1-dampening)
          _buf[i] = _buf[i] * _o.momentum + ( 1 - _o.dampening ) * d_p[i];
      if( _o.nesterov ) detail::add_( d_p, _buf, _o.momentum );                    // d_p.add(buf, momentum)
      else d_p = _buf;
    }
    detail::add_( p, d_p, -1 * _o.lr );                                            // p.add_(d_p, -lr)
  }
private:
  SGDOptions _o;
  bool _hasbuf = false;
  Vec _buf;
};

//! @brief Options of Adam and AdamW (torch::optim::AdamOptions, AdamWOptions; weight_decay defaults to 0 for Adam,
//!        1e-2 for AdamW)
struct AdamOptions
{
  explicit AdamOptions( double lr_ = 1e-3 ): lr( lr_ ) {}
  double lr;
  std::tuple<double,double> betas = std::make_tuple( 0.9, 0.999 );
  double eps = 1e-8;
  double weight_decay = 0;
  bool amsgrad = false;
};

//! @brief Adam, with L2 weight decay (decoupled = false, torch::optim::Adam) or decoupled weight decay (decoupled =
//!        true, torch::optim::AdamW)
class Adam: public Stepwise
{
public:
  explicit Adam( AdamOptions const& o, bool const decoupled=false ): _o( o ), _decoupled( decoupled ) {}
  void step( Vec& p, Vec const& g ) override
  {
    std::size_t const n = p.size();
    Vec grad = g;
    if( _decoupled && _o.weight_decay != 0 )                                        // AdamW: p.mul_(1 - lr*weight_decay)
      for( std::size_t i=0; i<n; ++i ) p[i] = p[i] * ( 1 - _o.lr * _o.weight_decay );
    if( _step == 0 ){
      _exp_avg.assign( n, 0. ); _exp_avg_sq.assign( n, 0. );
      if( _o.amsgrad ) _max_exp_avg_sq.assign( n, 0. );
    }
    _step += 1;
    double const beta1 = std::get<0>( _o.betas ), beta2 = std::get<1>( _o.betas );
    double const bias_correction1 = 1 - std::pow( beta1, _step );
    double const bias_correction2 = 1 - std::pow( beta2, _step );
    if( !_decoupled && _o.weight_decay != 0 ) detail::add_( grad, p, _o.weight_decay );   // grad.add(p, weight_decay)
    for( std::size_t i=0; i<n; ++i ){
      _exp_avg[i]    = _exp_avg[i] * beta1 + ( 1 - beta1 ) * grad[i];               // exp_avg.mul_(beta1).add_(grad, 1-beta1)
      _exp_avg_sq[i] = _exp_avg_sq[i] * beta2 + ( 1 - beta2 ) * grad[i] * grad[i];  // .mul_(beta2).addcmul_(grad, grad, 1-beta2)
    }
    double const sqrt_bc2 = std::sqrt( bias_correction2 );
    double const step_size = _o.lr / bias_correction1;
    for( std::size_t i=0; i<n; ++i ){
      double v = _exp_avg_sq[i];
      if( _o.amsgrad ){ _max_exp_avg_sq[i] = std::max( _max_exp_avg_sq[i], v ); v = _max_exp_avg_sq[i]; }
      double const denom = std::sqrt( v ) / sqrt_bc2 + _o.eps;                      // (v.sqrt() / sqrt(bc2)).add_(eps)
      p[i] = p[i] + ( -step_size ) * _exp_avg[i] / denom;                           // p.addcdiv_(exp_avg, denom, -step_size)
    }
  }
private:
  AdamOptions _o;
  bool _decoupled;
  std::int64_t _step = 0;
  Vec _exp_avg, _exp_avg_sq, _max_exp_avg_sq;
};

//! @brief Options of Adagrad (torch::optim::AdagradOptions)
struct AdagradOptions
{
  explicit AdagradOptions( double lr_ = 1e-2 ): lr( lr_ ) {}
  double lr;
  double lr_decay = 0;
  double weight_decay = 0;
  double initial_accumulator_value = 0;
  double eps = 1e-10;
};

//! @brief Adagrad (torch::optim::Adagrad)
class Adagrad: public Stepwise
{
public:
  explicit Adagrad( AdagradOptions const& o ): _o( o )
  {
    if( !( o.lr >= 0 ) )                        throw std::invalid_argument( "Adagrad: invalid learning rate" );
    if( !( o.lr_decay >= 0 ) )                  throw std::invalid_argument( "Adagrad: invalid lr_decay value" );
    if( !( o.weight_decay >= 0 ) )              throw std::invalid_argument( "Adagrad: invalid weight_decay value" );
    if( !( o.initial_accumulator_value >= 0 ) ) throw std::invalid_argument( "Adagrad: invalid initial_accumulator_value" );
    if( !( o.eps >= 0 ) )                       throw std::invalid_argument( "Adagrad: invalid epsilon value" );
  }
  void step( Vec& p, Vec const& g ) override
  {
    std::size_t const n = p.size();
    if( _sum.size() != n ) _sum.assign( n, _o.initial_accumulator_value );          // full_like(p, initial_accumulator_value)
    _step += 1;
    Vec grad = g;
    if( _o.weight_decay != 0 ) detail::add_( grad, p, _o.weight_decay );
    double const clr = _o.lr / ( 1 + static_cast<double>( _step - 1 ) * _o.lr_decay );
    for( std::size_t i=0; i<n; ++i ){
      _sum[i] = _sum[i] + 1.0 * grad[i] * grad[i];                                  // sum.addcmul_(grad, grad, 1.0)
      double const std_i = std::sqrt( _sum[i] ) + _o.eps;                           // sum.sqrt().add_(eps)
      p[i] = p[i] + ( -clr ) * grad[i] / std_i;                                     // p.addcdiv_(grad, std, -clr)
    }
  }
private:
  AdagradOptions _o;
  std::int64_t _step = 0;
  Vec _sum;
};

//! @brief Options of RMSprop (torch::optim::RMSpropOptions)
struct RMSpropOptions
{
  explicit RMSpropOptions( double lr_ = 1e-2 ): lr( lr_ ) {}
  double lr;
  double alpha = 0.99;
  double eps = 1e-8;
  double weight_decay = 0;
  double momentum = 0;
  bool centered = false;
};

//! @brief RMSprop, optionally centered and with momentum (torch::optim::RMSprop)
class RMSprop: public Stepwise
{
public:
  explicit RMSprop( RMSpropOptions const& o ): _o( o ) {}
  void step( Vec& p, Vec const& g ) override
  {
    std::size_t const n = p.size();
    if( _step == 0 ){
      _square_avg.assign( n, 0. );
      if( _o.momentum > 0 ) _momentum_buffer.assign( n, 0. );
      if( _o.centered ) _grad_avg.assign( n, 0. );
    }
    _step += 1;
    Vec grad = g;
    if( _o.weight_decay != 0 ) detail::add_( grad, p, _o.weight_decay );
    double const alpha = _o.alpha;
    for( std::size_t i=0; i<n; ++i ){
      _square_avg[i] = _square_avg[i] * alpha + ( 1 - alpha ) * grad[i] * grad[i]; // square_avg.mul_(alpha).addcmul_(g, g, 1-alpha)
      double avg;
      if( _o.centered ){
        _grad_avg[i] = _grad_avg[i] * alpha + ( 1 - alpha ) * grad[i];             // grad_avg.mul_(alpha).add_(grad, 1-alpha)
        avg = std::sqrt( _square_avg[i] + ( -1 ) * _grad_avg[i] * _grad_avg[i] ) + _o.eps;
      }
      else
        avg = std::sqrt( _square_avg[i] ) + _o.eps;
      if( _o.momentum > 0 ){
        _momentum_buffer[i] = _momentum_buffer[i] * _o.momentum + 1 * grad[i] / avg;   // buf.mul_(momentum).addcdiv_(grad, avg)
        p[i] = p[i] + ( -_o.lr ) * _momentum_buffer[i];                                // p.add_(buf, -lr)
      }
      else
        p[i] = p[i] + ( -_o.lr ) * grad[i] / avg;                                      // p.addcdiv_(grad, avg, -lr)
    }
  }
private:
  RMSpropOptions _o;
  std::int64_t _step = 0;
  Vec _square_avg, _momentum_buffer, _grad_avg;
};

//! @brief Options of LBFGS (torch::optim::LBFGSOptions); max_eval defaults to max_iter*5/4
struct LBFGSOptions
{
  explicit LBFGSOptions( double lr_ = 1 ): lr( lr_ ) {}
  double lr;
  std::int64_t max_iter = 20;
  std::optional<std::int64_t> max_eval = std::nullopt;
  double tolerance_grad = 1e-7;
  double tolerance_change = 1e-9;
  std::int64_t history_size = 100;
  std::optional<std::string> line_search_fn = std::nullopt;
};

//! @brief Limited-memory BFGS, with fixed steps or a strong-Wolfe line search (torch::optim::LBFGS)
class LBFGS
{
public:
  //! @brief Loss at <a>x</a>, with its gradient in <a>g</a> (resized by the closure)
  typedef std::function<double( Vec const& x, Vec& g )> Closure;

  explicit LBFGS( LBFGSOptions const& o ): _o( o )
  {
    if( !_o.max_eval.has_value() ) _o.max_eval = ( _o.max_iter * 5 ) / 4;
    if( _o.line_search_fn.has_value() && *_o.line_search_fn != "strong_wolfe" )
      throw std::invalid_argument( "LBFGS: only 'strong_wolfe' is supported" );
  }

  //! @brief Up to max_iter iterations from the parameters <a>p</a>, updated in place; the loss at the start point
  double step( Vec& p, Closure const& closure )
  {
    double const lr = _o.lr;
    std::int64_t const max_iter = _o.max_iter;
    double const tolerance_grad = _o.tolerance_grad, tolerance_change = _o.tolerance_change;
    std::int64_t const history_size = _o.history_size;

    // evaluate initial f(x) and df/dx
    Vec flat_grad;
    double const orig_loss = closure( p, flat_grad );
    double loss = orig_loss;
    std::int64_t current_evals = 1;
    _func_evals += 1;
    bool opt_cond = ( detail::abs_max( flat_grad ) <= tolerance_grad );
    if( opt_cond ) return orig_loss;

    std::int64_t n_iter = 0;
    while( n_iter < max_iter ){
      n_iter += 1;
      _n_iter += 1;

      // compute gradient descent direction
      if( _n_iter == 1 ){
        _d = flat_grad; for( auto& v : _d ) v = -v;                                  // flat_grad.neg()
        _H_diag = 1.;
        _old_dirs.clear(); _old_stps.clear(); _ro.clear();
      }
      else{
        // do lbfgs update (update memory)
        std::size_t const n = p.size();
        Vec y( n ), s( n );
        for( std::size_t i=0; i<n; ++i ){ y[i] = flat_grad[i] - _prev_flat_grad[i]; s[i] = _d[i] * _t; }
        double const ys = detail::dot( y, s );
        if( ys > 1e-10 ){
          if( static_cast<std::int64_t>( _old_dirs.size() ) == history_size ){
            _old_dirs.pop_front(); _old_stps.pop_front(); _ro.pop_front();
          }
          _old_dirs.push_back( y );
          _old_stps.push_back( s );
          _ro.push_back( 1. / ys );
          _H_diag = ys / detail::dot( y, y );
        }
        std::int64_t const num_old = static_cast<std::int64_t>( _old_dirs.size() );
        if( _al.empty() ) _al.assign( history_size, 0. );
        Vec q = flat_grad; for( auto& v : q ) v = -v;
        for( std::int64_t i = num_old - 1; i > -1; i-- ){
          _al[i] = detail::dot( _old_stps[i], q ) * _ro[i];
          detail::add_( q, _old_dirs[i], -_al[i] );
        }
        Vec r( n );
        for( std::size_t k=0; k<n; ++k ) r[k] = q[k] * _H_diag;                         // torch::mul(q, H_diag)
        for( std::int64_t i=0; i<num_old; ++i ){
          double const be_i = detail::dot( _old_dirs[i], r ) * _ro[i];
          detail::add_( r, _old_stps[i], _al[i] - be_i );
        }
        _d = r;
      }

      _prev_flat_grad = flat_grad;
      _prev_loss = loss;

      // compute step length: reset initial guess for step size
      if( _n_iter == 1 ) _t = std::min( 1., 1. / detail::abs_sum( flat_grad ) ) * lr;
      else               _t = lr;

      // directional derivative
      double const gtd = detail::dot( flat_grad, _d );
      if( gtd > -tolerance_change ) break;

      std::int64_t ls_func_evals = 0;
      if( _o.line_search_fn.has_value() ){
        Vec const x_init = p;
        std::tie( loss, flat_grad, _t, ls_func_evals ) = _strong_wolfe( closure, x_init, _t, _d, loss, flat_grad, gtd );
        detail::add_( p, _d, _t );                                                     // _add_grad(t, d)
        opt_cond = ( detail::abs_max( flat_grad ) <= tolerance_grad );
      }
      else{
        // no line search, simply move with fixed step
        detail::add_( p, _d, _t );
        if( n_iter != max_iter ){
          loss = closure( p, flat_grad );
          opt_cond = detail::abs_max( flat_grad ) <= tolerance_grad;
          ls_func_evals = 1;
        }
      }
      current_evals += ls_func_evals;
      _func_evals += ls_func_evals;

      // check conditions
      if( n_iter == max_iter ) break;
      if( current_evals >= *_o.max_eval ) break;
      if( opt_cond ) break;
      double dmax = 0.;
      for( double v : _d ) dmax = std::max( dmax, std::fabs( v * _t ) );            // d.mul(t).abs().max()
      if( dmax <= tolerance_change ) break;
      if( std::fabs( loss - _prev_loss ) < tolerance_change ) break;
    }
    return orig_loss;
  }

  //! @brief Number of evaluations of the closure so far
  std::int64_t func_evals() const { return _func_evals; }
  //! @brief Number of iterations so far
  std::int64_t n_iter() const { return _n_iter; }

private:
  LBFGSOptions _o;
  // State (LBFGSParamState)
  std::int64_t _func_evals = 0, _n_iter = 0;
  double _t = 0, _prev_loss = 0, _H_diag = 1.;
  Vec _d, _prev_flat_grad, _al;
  std::deque<Vec> _old_dirs, _old_stps;
  std::deque<double> _ro;

  // ported from https://github.com/torch/optim/blob/master/polyinterp.lua (through PyTorch)
  static double _cubic_interpolate( double x1, double f1, double g1, double x2, double f2, double g2,
                                    std::optional<std::pair<double,double>> bounds = std::nullopt )
  {
    auto [xmin_bound, xmax_bound] = bounds.has_value()? *bounds: std::minmax( { x1, x2 } );
    double const d1 = ( g1 + g2 ) - ( 3 * ( f1 - f2 ) / ( x1 - x2 ) );
    double const d2_square = std::pow( d1, 2 ) - g1 * g2;
    if( d2_square >= 0 ){
      double const d2 = std::sqrt( d2_square );
      double min_pos = 0;
      if( x1 <= x2 ) min_pos = x2 - ( ( x2 - x1 ) * ( ( g2 + d2 - d1 ) / ( g2 - g1 + 2 * d2 ) ) );
      else           min_pos = x1 - ( ( x1 - x2 ) * ( ( g1 + d2 - d1 ) / ( g1 - g2 + 2 * d2 ) ) );
      return std::clamp( min_pos, xmin_bound, xmax_bound );
    }
    return ( xmin_bound + xmax_bound ) / 2;
  }

  // Loss and gradient at x + t d (_directional_evaluate)
  static std::tuple<double,Vec> _directional_evaluate( Closure const& closure, Vec const& x, double const t, Vec const& d )
  {
    Vec xt = x;
    detail::add_( xt, d, t );
    Vec g;
    double const loss = closure( xt, g );
    return std::make_tuple( loss, std::move( g ) );
  }

  static std::tuple<double,Vec,double,std::int64_t> _strong_wolfe
    ( Closure const& closure, Vec const& x, double t, Vec const& d, double const f, Vec g, double const gtd,
      double const c1 = 1e-4, double const c2 = 0.9, double const tolerance_change = 1e-9, double const max_ls = 25 )
  {
    double const d_norm = detail::abs_max( d );
    auto [f_new, g_new] = _directional_evaluate( closure, x, t, d );
    std::int64_t ls_func_evals = 1;
    double gtd_new = detail::dot( g_new, d );

    // bracket an interval containing a point satisfying the Wolfe criteria
    double t_prev = 0, f_prev = f, gtd_prev = gtd;
    Vec g_prev = g;
    bool done = false;
    int ls_iter = 0;
    std::vector<double> bracket, bracket_f, bracket_gtd;
    std::vector<Vec> bracket_g;

    while( ls_iter < max_ls ){
      if( ( f_new > ( f + c1 * t * gtd ) ) || ( ls_iter > 1 && ( f_new >= f_prev ) ) ){
        bracket = { t_prev, t }; bracket_f = { f_prev, f_new }; bracket_g = { g_prev, g_new };
        bracket_gtd = { gtd_prev, gtd_new };
        break;
      }
      if( std::fabs( gtd_new ) <= ( -c2 * gtd ) ){
        bracket = { t, t }; bracket_f = { f_new, f_new }; bracket_g = { g_new, g_new };
        done = true;
        break;
      }
      if( gtd_new >= 0 ){
        bracket = { t_prev, t }; bracket_f = { f_prev, f_new }; bracket_g = { g_prev, g_new };
        bracket_gtd = { gtd_prev, gtd_new };
        break;
      }
      // interpolate
      double const min_step = t + 0.01 * ( t - t_prev );
      double const max_step = t * 10;
      double const tmp = t;
      t = _cubic_interpolate( t_prev, f_prev, gtd_prev, t, f_new, gtd_new, std::make_pair( min_step, max_step ) );
      // next step
      t_prev = tmp; f_prev = f_new; g_prev = g_new; gtd_prev = gtd_new;
      std::tie( f_new, g_new ) = _directional_evaluate( closure, x, t, d );
      ls_func_evals += 1;
      gtd_new = detail::dot( g_new, d );
      ls_iter += 1;
    }
    // reached max number of iterations?
    if( ls_iter == max_ls ){
      bracket = { 0, t }; bracket_f = { f, f_new }; bracket_g = { g, g_new };
    }

    // zoom phase
    bool insuf_progress = false;
    int low_pos = 0, high_pos = 1;
    if( !( bracket_f[0] <= bracket_f[1] ) ){ low_pos = 1; high_pos = 0; }
    while( !done && ( ls_iter < max_ls ) ){
      t = _cubic_interpolate( bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1] );
      double const bracket_max = std::max( bracket[0], bracket[1] );
      double const bracket_min = std::min( bracket[0], bracket[1] );
      double const eps = 0.1 * ( bracket_max - bracket_min );
      if( std::min( bracket_max - t, t - bracket_min ) < eps ){
        // interpolation close to boundary
        if( insuf_progress || ( t >= bracket_max ) || ( t <= bracket_min ) ){
          t = ( std::fabs( t - bracket_max ) < std::fabs( t - bracket_min ) )? bracket_max - eps: bracket_min + eps;
          insuf_progress = false;
        }
        else
          insuf_progress = true;
      }
      else
        insuf_progress = false;

      // Evaluate new point
      std::tie( f_new, g_new ) = _directional_evaluate( closure, x, t, d );
      ls_func_evals += 1;
      gtd_new = detail::dot( g_new, d );
      ls_iter += 1;

      if( ( f_new > ( f + c1 * t * gtd ) ) || ( f_new >= bracket_f[low_pos] ) ){
        // Armijo condition not satisfied or not lower than lowest point
        bracket[high_pos] = t; bracket_f[high_pos] = f_new; bracket_g[high_pos] = g_new;
        bracket_gtd[high_pos] = gtd_new;
        if( bracket_f[0] <= bracket_f[1] ){ low_pos = 0; high_pos = 1; }
        else{ low_pos = 1; high_pos = 0; }
      }
      else{
        if( std::fabs( gtd_new ) <= ( -c2 * gtd ) ) done = true;          // Wolfe conditions satisfied
        else if( ( gtd_new * ( bracket[high_pos] - bracket[low_pos] ) ) >= 0 ){
          // old high becomes new low
          bracket[high_pos] = bracket[low_pos]; bracket_f[high_pos] = bracket_f[low_pos];
          bracket_g[high_pos] = bracket_g[low_pos]; bracket_gtd[high_pos] = bracket_gtd[low_pos];
        }
        // new point becomes new low
        bracket[low_pos] = t; bracket_f[low_pos] = f_new; bracket_g[low_pos] = g_new; bracket_gtd[low_pos] = gtd_new;
      }

      // line-search bracket is so small
      if( ( std::fabs( bracket[1] - bracket[0] ) * d_norm ) < tolerance_change ) break;
    }

    t = bracket[low_pos];
    f_new = bracket_f[low_pos];
    g_new = bracket_g[low_pos];
    return std::make_tuple( f_new, g_new, t, ls_func_evals );
  }
};

} // namespace torch_optim
} // namespace mc

#endif
