// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later
//
// mc::AMPLIO: reader of AMPL models (.nl files, and .mod files through the AMPL executable) on the
// AMPL MP library. The earlier implementation on the AMPL solver library (ASL), amplio_asl.hpp with
// amplio_undef.hpp, was removed in CANON 5.0.
//
// Compilation flags:
// - CANON__WITH_MP: reading .nl files, with the AMPL MP library (https://github.com/ampl/mp)
// - CANON__WITH_AMPL: reading .mod files too, by calling the AMPL executable to write the .nl file;
//   implies CANON__WITH_MP. Its value is the executable, e.g. -DCANON__WITH_AMPL=\"/opt/ampl/ampl\",
//   or the directory that holds it (-DCANON__WITH_AMPL=\"/opt/ampl\"), as with CANON__WITH_GAMS;
//   without a value (-DCANON__WITH_AMPL), the ampl of a directory added with
//   mc::extcall::add_search_path( "ampl", dir ) -- e.g. by the Python module canon, that of the
//   package ampl_module_base of amplpy --, or else the one found in the PATH. At run time, the
//   environment variable AMPL_EXE, where set, takes the place of that value.
//
// AMPL writes the .nl file of a .mod file without its presolve, so that the model read is the
// model of the file; mc::AMPLIO::options.PRESOLVE turns the presolve of AMPL back on.
#ifndef CANON__AMPLIO_MP_HPP
#define CANON__AMPLIO_MP_HPP

#if defined(CANON__WITH_AMPL) && !defined(CANON__WITH_MP)
#define CANON__WITH_MP
#endif

#include <iostream>
#include "ffexpr.hpp"
#include "base_nlp.hpp"

#if defined(CANON__WITH_MP)
#include <mp/nl.h>
#include <mp/problem.h>
#include <mp/expr.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#if defined(CANON__WITH_AMPL)
#include "extcall.hpp"
#endif
#endif

namespace mc {

class AMPLIO : public virtual BASE_NLP {
protected:
  using BASE_NLP::_var;
  using BASE_NLP::_vartyp;
  using BASE_NLP::_varlb;
  using BASE_NLP::_varub;
  using BASE_NLP::_varlm;
  using BASE_NLP::_varum;
  using BASE_NLP::set_obj;
  using BASE_NLP::add_ctr;

public:
  using BASE_NLP::dag;
  using BASE_NLP::var;
  using BASE_NLP::vartyp;
  using BASE_NLP::varlb;
  using BASE_NLP::varub;
  using BASE_NLP::obj;
  using BASE_NLP::ctr;

  AMPLIO() : BASE_NLP(), _dag(nullptr), _nvar(0), _nctr(0) {}
  virtual ~AMPLIO() { delete _dag; }

  //! @brief Options of the AMPL reader. They are shared by all the objects that read a model,
  //!        of which mc::AMPLIO is a base class: set them through mc::AMPLIO::options, before the
  //!        call to read
  struct Options {
    //! @brief Constructor
    Options() : PRESOLVE(false) {}
    //! @brief Whether AMPL presolves the model of a .mod file before it writes the .nl file that
    //!        is read. The presolve of AMPL tightens the variable bounds from the constraints, in
    //!        floating-point arithmetic, and removes the constraints and variables that it can do
    //!        without: the model read is then not the model of the file -- the box in which
    //!        mc::MINLCP searches is not the declared one, for instance -- while CANON has its
    //!        own presolve. A model file that sets <tt>option presolve</tt> itself keeps its
    //!        setting. No effect on a .nl file, which is read as it is [Default: false]
    bool PRESOLVE;
  };

  //! @brief Options of the AMPL reader, shared by all the objects that read a model
  inline static Options options;

#if defined(CANON__WITH_MP)
  //! @brief Read an AMPL model: .nl file, or .mod file with CANON__WITH_AMPL. Returns false if
  //!        the file cannot be read, or the AMPL executable fails; throws for a .mod file without
  //!        CANON__WITH_AMPL, and for a model with features that cannot be translated
  bool read(std::string const& modelfile, bool const init=false,
            int const verb=0);
#endif

#if defined(CANON__WITH_AMPL)
  //! @brief AMPL executable that reads .mod files: AMPL_EXE from the environment where set,
  //!        otherwise the value of CANON__WITH_AMPL (an executable, or a directory holding ampl),
  //!        otherwise the ampl of a directory added with mc::extcall::add_search_path("ampl", dir),
  //!        otherwise ampl from the PATH
  static std::string ampl_executable() {
    return extcall::locate(std::getenv("AMPL_EXE"), "AMPL_EXE", extcall::flag_value(CANON__WITH_AMPL), "ampl", "CANON__WITH_AMPL").exe;
  }
#endif

protected:
  FFGraph* _dag;
  int _nvar;
  int _nctr;
  std::vector<double> _varini;
  std::vector<std::string> _varname;
  std::vector<std::string> _ctrname;
  // Constraint of the file (its index in _ctrname) that each constraint of the model comes from: a
  // constraint of the file without bounds gives none, one with two distinct bounds gives two
  std::vector<int> _ctrrow;

private:
#if defined(CANON__WITH_MP)
  // The MP Problem owns its expression nodes during _populate().
  // No ASL global variables, reverse opcodes, or ASL macros are needed.
  FFVar _walk(mp::NumericExpr e, mp::Problem const& problem,
              std::vector<FFVar>& common,
              std::vector<unsigned char>& common_state);
  FFVar _linear(mp::LinearExpr const& lin) const;
  bool _populate(mp::Problem& problem, bool init, bool disp,
                 std::string const& stub);

  static std::string ampl_quote(std::string const& s) {
    std::string r = "'";
    for (char c : s) {
      if (c == '\'') r += "''";
      else r += c;
    }
    return r + "'";
  }

  static std::vector<std::string> read_names(std::string const& filename) {
    std::vector<std::string> names;
    std::ifstream is(filename);
    std::string line;
    while (std::getline(is, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      names.push_back(line);
    }
    return names;
  }

  static double bound(double v, bool lower) {
    if (std::isnan(v))
      throw std::runtime_error("AMPLIO(MP): NaN bound");
    if (std::isinf(v)) return lower ? -BASE_OPT::INF : BASE_OPT::INF;
    return v;
  }

  static FFVar power(FFVar const& base, double exponent) {
    if (std::isfinite(exponent) &&
        std::floor(exponent) == exponent &&
        exponent >= std::numeric_limits<int>::min() &&
        exponent <= std::numeric_limits<int>::max())
      return mc::pow(base, static_cast<int>(exponent));
    return mc::pow(base, exponent);
  }
#endif
};

#if defined(CANON__WITH_MP)

inline bool AMPLIO::read(std::string const& modelfile,
                        bool const init, int const verb) {
  namespace fs = std::filesystem;
  const fs::path input(modelfile);
  const std::string ext = input.extension().string();
  if (ext != ".mod" && ext != ".nl")
    throw std::runtime_error("AMPLIO(MP): expected .mod or .nl: " + modelfile);

  fs::path nlfile = input;
  nlfile.replace_extension(".nl");
  fs::path stub = nlfile;
  stub.replace_extension("");

  if (ext == ".mod") {
#if !defined(CANON__WITH_AMPL)
    throw std::runtime_error("AMPLIO(MP): reading " + modelfile + " needs the AMPL executable, "
                             "which this build does not call (compile with -DCANON__WITH_AMPL)");
#else
    std::string const exe = ampl_executable();
    // An executable given with its path must exist; one without is looked for in the PATH
    if (extcall::missing(exe)) {
      std::cerr << "AMPLIO(MP): AMPL executable " << exe << " not found (set by "
                << extcall::locate(std::getenv("AMPL_EXE"), "AMPL_EXE", extcall::flag_value(CANON__WITH_AMPL), "ampl", "CANON__WITH_AMPL").from
                << ")" << std::endl;
      return false;
    }
    if (verb) std::cout << "Invoking " << exe << " to generate .nl file from "
                        << modelfile << std::endl;
    const fs::path script = stub.string() + "_amplio.run";
    {
      std::ofstream os(script);
      if (!os) throw std::runtime_error("AMPLIO(MP): cannot create " + script.string());
      os << "option auxfiles 'rc';\n";
      // The model as written in the file, unless the presolve of AMPL is asked for
      if (!options.PRESOLVE) os << "option presolve 0;\n";
      os << "model " << ampl_quote(modelfile) << ";\n"
         << "write " << ampl_quote("g" + stub.string()) << ";\n";
    }
    // Previous .nl file removed first: a failed AMPL run must not leave an old one to be read
    std::error_code ec;
    fs::remove(nlfile, ec);
    const int code = extcall::run(extcall::quote(exe) + " " + extcall::quote(script.string()));
    fs::remove(script, ec);
    if (code == extcall::NOTFOUND) {
      std::cerr << "AMPLIO(MP): AMPL executable " << exe << " not found: give it with "
                   "-DCANON__WITH_AMPL=\"/path/to/ampl\" or the environment variable AMPL_EXE" << std::endl;
      return false;
    }
    if (code) {
      std::cerr << "AMPLIO(MP): " << exe << " returned " << code << " for " << modelfile << std::endl;
      return false;
    }
#endif
  }

  // Use a short-lived Problem to keep its MP expression nodes alive
  // throughout the translation, without retaining MP state afterward.
  // A file that cannot be opened or parsed returns false, as with the ASL
  // reader; content that cannot be translated throws (see _walk/_populate).
  mp::Problem problem;
  try {
    mp::ReadNLFile(nlfile.string(), problem);
  }
  catch (std::exception const& e) {
    std::cerr << "AMPLIO(MP): " << e.what() << std::endl;
    return false;
  }
  if (verb) {
    std::cout << "AMPL Model loaded.  Vars: " << problem.num_vars()
              << "  Cons: " << problem.num_algebraic_cons()
              << "  Objs: " << problem.num_objs() << std::endl;
    if (problem.num_objs() > 1)
      std::cout << "  Warning: " << problem.num_objs()
                << " objectives present; only the first is imported.\n";
  }
  return _populate(problem, init, verb != 0, stub.string());
}

inline FFVar AMPLIO::_linear(mp::LinearExpr const& lin) const {
  FFVar result(0.0);
  for (auto const& t : lin) {
    const int j = t.var_index();
    if (j < 0 || j >= _nvar)
      throw std::runtime_error("AMPLIO(MP): invalid linear variable index " + std::to_string(j));
    if (t.coef()) result += t.coef() * _var[j];
  }
  return result;
}

inline FFVar AMPLIO::_walk(mp::NumericExpr e, mp::Problem const& problem,
                          std::vector<FFVar>& common,
                          std::vector<unsigned char>& common_state) {
  if (!e) return FFVar(0.0);
  using namespace mp;
  using K = mp::expr::Kind;
  const K kind = e.kind();

  if (kind == mp::expr::NUMBER)
    return FFVar(mp::Cast<mp::NumericConstant>(e).value());

  if (kind == mp::expr::VARIABLE) {
    int j = mp::Cast<mp::Reference>(e).index();
    if (j < 0 || j >= _nvar)
      throw std::runtime_error("AMPLIO(MP): invalid variable reference " + std::to_string(j));
    return _var[j];
  }

  if (kind == mp::expr::COMMON_EXPR) {
    int j = mp::Cast<mp::Reference>(e).index();
    if (j < 0 || j >= static_cast<int>(common.size()))
      throw std::runtime_error("AMPLIO(MP): invalid common expression reference " + std::to_string(j));
    if (common_state[j] == 1)
      throw std::runtime_error("AMPLIO(MP): cyclic common expression " + std::to_string(j));
    if (common_state[j] == 2) return common[j];
    common_state[j] = 1;
    auto ce = problem.common_expr(j);
    if (!ce.is_known())
      throw std::runtime_error("AMPLIO(MP): undefined common expression " + std::to_string(j));
    FFVar v = _linear(ce.linear_expr());
    if (ce.nonlinear_expr()) v += _walk(ce.nonlinear_expr(), problem, common, common_state);
    common[j] = v;
    common_state[j] = 2;
    return v;
  }

  if (kind >= mp::expr::FIRST_UNARY && kind <= mp::expr::LAST_UNARY) {
    FFVar x = _walk(mp::Cast<mp::UnaryExpr>(e).arg(), problem, common, common_state);
    switch (kind) {
      case mp::expr::MINUS: return -x;
      case mp::expr::ABS:   return mc::fabs(x);
      case mp::expr::SQRT:  return mc::sqrt(x);
      case mp::expr::POW2:  return mc::sqr(x);
      case mp::expr::EXP:   return mc::exp(x);
      case mp::expr::LOG:   return mc::log(x);
      case mp::expr::LOG10: return mc::log(x) / std::log(10.0);
      case mp::expr::SIN:   return mc::sin(x);
      case mp::expr::COS:   return mc::cos(x);
      case mp::expr::TAN:   return mc::tan(x);
      case mp::expr::ASIN:  return mc::asin(x);
      case mp::expr::ACOS:  return mc::acos(x);
      case mp::expr::ATAN:  return mc::atan(x);
      case mp::expr::SINH:  return mc::sinh(x);
      case mp::expr::COSH:  return mc::cosh(x);
      case mp::expr::TANH:  return mc::tanh(x);
      default: break;
    }
  }

  if (kind >= mp::expr::FIRST_BINARY && kind <= mp::expr::LAST_BINARY) {
    auto binary = mp::Cast<mp::BinaryExpr>(e);
    // The original ASL reader supported the following binary operations.
    switch (kind) {
      case mp::expr::ADD: return _walk(binary.lhs(), problem, common, common_state)
                                + _walk(binary.rhs(), problem, common, common_state);
      case mp::expr::SUB: return _walk(binary.lhs(), problem, common, common_state)
                                - _walk(binary.rhs(), problem, common, common_state);
      case mp::expr::MUL: return _walk(binary.lhs(), problem, common, common_state)
                                * _walk(binary.rhs(), problem, common, common_state);
      case mp::expr::DIV: return _walk(binary.lhs(), problem, common, common_state)
                                / _walk(binary.rhs(), problem, common, common_state);
      case mp::expr::POW:
        return mc::pow(_walk(binary.lhs(), problem, common, common_state),
                       _walk(binary.rhs(), problem, common, common_state));
      case mp::expr::POW_CONST_BASE: {
        auto base = mp::Cast<mp::NumericConstant>(binary.lhs());
        if (!base) throw std::runtime_error("AMPLIO(MP): malformed constant-base power");
        return mc::pow(FFVar(base.value()),
                       _walk(binary.rhs(), problem, common, common_state));
      }
      case mp::expr::POW_CONST_EXP: {
        auto exponent = mp::Cast<mp::NumericConstant>(binary.rhs());
        if (!exponent) throw std::runtime_error("AMPLIO(MP): malformed constant-exponent power");
        return power(_walk(binary.lhs(), problem, common, common_state), exponent.value());
      }
      default: break;
    }
  }

  if (kind == mp::expr::SUM || kind == mp::expr::MIN || kind == mp::expr::MAX) {
    auto list = mp::Cast<mp::IteratedExpr>(e);
    if (kind != mp::expr::SUM && list.num_args() == 0)
      throw std::runtime_error("AMPLIO(MP): min/max has no operands");
    FFVar result(0.0);
    bool first = true;
    for (auto arg : list) {
      FFVar x = _walk(arg, problem, common, common_state);
      if (first) result = x;
      else if (kind == mp::expr::SUM) result += x;
      else if (kind == mp::expr::MIN) result = mc::min(result, x);
      else result = mc::max(result, x);
      first = false;
    }
    return result;
  }

  throw std::runtime_error("AMPLIO(MP): unsupported expression kind "
                           + std::to_string(static_cast<int>(kind))
                           + " (" + mp::expr::str(kind) + ")");
}

inline bool AMPLIO::_populate(mp::Problem& problem, bool const init,
                             bool const disp, std::string const& stub) {
  if (problem.num_logical_cons() != 0)
    throw std::runtime_error("AMPLIO(MP): logical constraints not supported by BASE_NLP");
  if (problem.HasComplementarity())
    throw std::runtime_error("AMPLIO(MP): complementarity constraints are not supported");
  // Special ordered sets are declared with the suffixes sosno and ref of the variables: a model
  // read without them would be another model
  if (problem.suffixes(mp::suf::VAR).Find("sosno"))
    throw std::runtime_error("AMPLIO(MP): special ordered sets (suffix sosno) are not supported");

  _nvar = problem.num_vars();
  _nctr = problem.num_algebraic_cons();
  _var.resize(_nvar);
  _vartyp.resize(_nvar);
  _varlb.resize(_nvar);
  _varub.resize(_nvar);
  _varlm.resize(_nvar);
  _varum.resize(_nvar);
  _varname.assign(_nvar, std::string());
  _ctrname.assign(_nctr, std::string());
  _ctrrow.clear();

  auto colnames = read_names(stub + ".col");
  auto rownames = read_names(stub + ".row");

  // Initial point only where the .nl file gives one (an empty _varini lets
  // the solver choose its own, as with the ASL reader); missing entries are 0.
  _varini.clear();
  if (init && problem.InitialValues().size()) {
    auto values = problem.InitialValues();
    _varini.resize(_nvar, 0.0);
    for (int i = 0; i < _nvar && static_cast<std::size_t>(i) < values.size(); ++i)
      _varini[i] = values[i];
  }

  // Objective and constraints of a model read before refer to the DAG
  // deleted below
  BASE_NLP::reset_obj();
  BASE_NLP::reset_ctr();
  delete _dag;
  BASE_NLP::_dag = _dag = new FFGraph;
  std::ios_base::fmtflags const coutflags = std::cout.flags();
  std::streamsize const coutprec = std::cout.precision();

  for (int i = 0; i < _nvar; ++i) {
    auto v = problem.var(i);
    _varlb[i] = bound(v.lb(), true);
    _varub[i] = bound(v.ub(), false);
    if (_varlb[i] > _varub[i])
      throw std::runtime_error("AMPLIO(MP): invalid bounds on variable " + std::to_string(i));
    switch (v.type()) {
      case mp::var::CONTINUOUS: _vartyp[i] = 0; break;
      case mp::var::INTEGER: _vartyp[i] = 1; break;
      default: throw std::runtime_error("AMPLIO(MP): unsupported variable type");
    }
    std::string name = i < static_cast<int>(colnames.size()) && !colnames[i].empty()
                        ? colnames[i] : ("x" + std::to_string(i));
    _varname[i] = name;
    _var[i].set(_dag, name);
    _varlm[i].set(_dag);
    _varum[i].set(_dag);
    if (disp) {
      std::cout << name << ":" << std::scientific << std::setprecision(5);
      if (!_varini.empty()) std::cout << std::setw(12) << _varini[i];
      std::cout << " [";
      if (_varlb[i] > -BASE_OPT::INF) std::cout << _varlb[i]; else std::cout << "-INF";
      std::cout << " : ";
      if (_varub[i] < BASE_OPT::INF) std::cout << _varub[i]; else std::cout << "+INF";
      std::cout << "] " << (_vartyp[i] ? "INTEGER" : "CONTINUOUS") << '\n';
    }
  }

  std::vector<FFVar> common(problem.num_common_exprs(), FFVar(0.0));
  std::vector<unsigned char> common_state(problem.num_common_exprs(), 0);

  if (problem.num_objs()) {
    auto o = problem.obj(0);
    FFVar expression = _linear(o.linear_expr());
    if (o.nonlinear_expr()) expression += _walk(o.nonlinear_expr(), problem, common, common_state);
    const auto sense = o.type() == mp::obj::MAX ? BASE_OPT::MAX : BASE_OPT::MIN;
    if (disp) {
      auto sg = _dag->subgraph(1, &expression);
      auto ex = FFExpr::subgraph(_dag, sg);
      std::cout << (sense == BASE_OPT::MIN ? "min: " : "max: ")
                << std::fixed << ex.front() << std::endl;
    }
    BASE_NLP::set_obj(sense, expression);
  }

  for (int i = 0; i < _nctr; ++i) {
    auto c = problem.algebraic_con(i);
    std::string name = i < static_cast<int>(rownames.size()) && !rownames[i].empty()
                        ? rownames[i] : ("c" + std::to_string(i));
    _ctrname[i] = name;
    FFVar expression = _linear(c.linear_expr());
    if (c.nonlinear_expr()) expression += _walk(c.nonlinear_expr(), problem, common, common_state);
    const double lb = bound(c.lb(), true);
    const double ub = bound(c.ub(), false);
    if (lb > ub) throw std::runtime_error("AMPLIO(MP): invalid constraint bounds " + name);
    if (disp) {
      auto sg = _dag->subgraph(1, &expression);
      auto ex = FFExpr::subgraph(_dag, sg);
      std::cout << name << ": " << ex.front() << std::scientific << " [";
      if (lb > -BASE_OPT::INF) std::cout << lb; else std::cout << "-INF";
      std::cout << " : ";
      if (ub < BASE_OPT::INF) std::cout << ub; else std::cout << "+INF";
      std::cout << "]\n";
    }
    if (isequal(lb, ub)) {
      BASE_NLP::add_ctr(BASE_OPT::EQ, expression - lb);
      _ctrrow.push_back(i);
    }
    else {
      if (lb > -BASE_OPT::INF) {
        BASE_NLP::add_ctr(BASE_OPT::GE, expression - lb);
        _ctrrow.push_back(i);
      }
      if (ub < BASE_OPT::INF) {
        BASE_NLP::add_ctr(BASE_OPT::GE, ub - expression);
        _ctrrow.push_back(i);
      }
    }
  }
  if (disp) {
    std::cout.flags(coutflags);
    std::cout.precision(coutprec);
  }
  return true;
}
#endif

} // namespace mc
#endif // CANON__AMPLIO_MP_HPP
