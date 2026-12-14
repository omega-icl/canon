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
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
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

  //! @brief Form in which the expressions of a .nl file are built in the DAG
  enum FORM_TYPE {
    ASIS=0,  //!< As the file has them
    QUAD,    //!< Constant factors of products gathered; quadratic functions from their monomials
    QUADSQ   //!< As QUAD, with the squares of sums kept in the quadratic functions
  };

  //! @brief Options of the AMPL reader. They are shared by all the objects that read a model,
  //!        of which mc::AMPLIO is a base class: set them through mc::AMPLIO::options, before the
  //!        call to read
  struct Options {
    //! @brief Constructor
    Options() : PRESOLVE(false), FORM(QUAD) {}
    //! @brief Whether AMPL presolves the model of a .mod file before it writes the .nl file that
    //!        is read. The presolve of AMPL tightens the variable bounds from the constraints, in
    //!        floating-point arithmetic, and removes the constraints and variables that it can do
    //!        without: the model read is then not the model of the file -- the box in which
    //!        mc::MINLCP searches is not the declared one, for instance -- while CANON has its
    //!        own presolve. A model file that sets <tt>option presolve</tt> itself keeps its
    //!        setting. No effect on a .nl file, which is read as it is [Default: false]
    bool PRESOLVE;
    //! @brief Form in which the expressions of a .nl file are built in the DAG, on which the
    //!        relaxations depend. ASIS: as the file has them. QUAD: the constant factors of a
    //!        product, a quotient or an opposite are gathered in one coefficient -- 3*x*y and
    //!        x*(5*y) are 3*(x*y) and 5*(x*y), with the product x*y as one operation, shared by
    //!        the functions it is in --, and an objective or a constraint that is a quadratic
    //!        polynomial is built from its monomials, c*x, c*sqr(x) and c*(x*y), its products of
    //!        sums expanded: the form in which the GAMS libraries hand over a quadratic function
    //!        (mc::GAMSIO::API), so that a GAMS model gives the same relaxations by either route.
    //!        QUADSQ: as QUAD, but the square of a sum of two terms or more in a quadratic
    //!        function is kept as it is, a convex term whose expansion holds products of two
    //!        variables. A quadratic function of more than a million monomials is left as it
    //!        is written. The functions that mc::GAMSIO reads through the GAMS libraries
    //!        (mc::GAMSIO::API) and that are not quadratic follow this option too: their
    //!        constant factors are gathered unless it is ASIS [Default: QUAD]
    FORM_TYPE FORM;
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
  FFVar _walk_asis(mp::NumericExpr e, mp::Problem const& problem,
                   std::vector<FFVar>& common,
                   std::vector<unsigned char>& common_state);
  FFVar _linear(mp::LinearExpr const& lin) const;

  // Constant factor and expression of a product, a quotient or an opposite; a number has no
  // expression
  struct Scaled {
    double coef;
    FFVar expr;
    bool number;
    FFVar value() const { return number ? FFVar(coef) : coef * expr; }
  };
  Scaled _scaled(mp::NumericExpr e, mp::Problem const& problem,
                 std::vector<FFVar>& common,
                 std::vector<unsigned char>& common_state);

  // Sum of a constant and of variables with their coefficients, by index
  struct Affine {
    double cst = 0.;
    std::map<int, double> lin;
  };
  // Quadratic polynomial in the variables of the model: a sum as above, the products of two
  // variables with their coefficients, by pair of indices, the smaller first, and the squares
  // of sums that are kept (QUADSQ), each with its coefficient. No coefficient is zero
  struct QuadPoly : Affine {
    std::map<std::pair<int, int>, double> quad;
    std::vector<std::pair<double, Affine>> squares;
    int degree() const { return !quad.empty() || !squares.empty() ? 2 : !lin.empty() ? 1 : 0; }
    template <typename M, typename K>
    static void add(M& map, K const& key, double const coef) {
      if (coef == 0.) return;
      auto [it, ins] = map.insert(std::make_pair(key, coef));
      if (!ins && (it->second += coef) == 0.) map.erase(it);
    }
    void add(QuadPoly const& p, double const scal) {
      cst += scal * p.cst;
      if (scal == 0.) return;
      for (auto const& [j, c] : p.lin) add(lin, j, scal * c);
      for (auto const& [ij, c] : p.quad) add(quad, ij, scal * c);
      for (auto const& [c, sq] : p.squares) squares.push_back(std::make_pair(scal * c, sq));
    }
  };
  // Largest number of products of two variables in a function built from its monomials
  static constexpr std::size_t QUADMAX = 1000000;
  static bool _product(QuadPoly const& a, QuadPoly const& b, QuadPoly& pol, bool keepsq);
  bool _quadratic(mp::NumericExpr e, mp::Problem const& problem, QuadPoly& pol,
                  std::vector<unsigned char>& visiting) const;
  FFVar _monomials(QuadPoly const& pol) const;
  FFVar _function(mp::LinearExpr const& lin, mp::NumericExpr nonlin,
                  mp::Problem const& problem, std::vector<FFVar>& common,
                  std::vector<unsigned char>& common_state);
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

// A product, a quotient or an opposite with its constant factors gathered in one coefficient, so
// that the expression they multiply is one operation of the DAG whatever the coefficient
inline AMPLIO::Scaled AMPLIO::_scaled(mp::NumericExpr e, mp::Problem const& problem,
                                      std::vector<FFVar>& common,
                                      std::vector<unsigned char>& common_state) {
  if (e) {
    const mp::expr::Kind kind = e.kind();
    if (kind == mp::expr::NUMBER)
      return { mp::Cast<mp::NumericConstant>(e).value(), FFVar(), true };
    if (kind == mp::expr::MINUS) {
      Scaled a = _scaled(mp::Cast<mp::UnaryExpr>(e).arg(), problem, common, common_state);
      a.coef = -a.coef;
      return a;
    }
    if (kind == mp::expr::MUL || kind == mp::expr::DIV) {
      auto binary = mp::Cast<mp::BinaryExpr>(e);
      Scaled a = _scaled(binary.lhs(), problem, common, common_state);
      Scaled b = _scaled(binary.rhs(), problem, common, common_state);
      if (kind == mp::expr::MUL) {
        if (a.number) { b.coef *= a.coef; return b; }
        if (b.number) { a.coef *= b.coef; return a; }
        return { a.coef * b.coef, a.expr * b.expr, false };
      }
      // a division by the number zero is left to the DAG, as it is written
      if (b.number && b.coef == 0.) return { 1., a.value() / FFVar(0.0), false };
      if (b.number) { a.coef /= b.coef; return a; }
      if (a.number) return { a.coef / b.coef, 1. / b.expr, false };
      return { a.coef / b.coef, a.expr / b.expr, false };
    }
  }
  return { 1., _walk_asis(e, problem, common, common_state), false };
}

// Product of two polynomials whose degrees add up to two at most: false otherwise, or where the
// product would hold more than QUADMAX monomials. With keepsq, the square of a sum of two terms
// or more is kept
inline bool AMPLIO::_product(QuadPoly const& a, QuadPoly const& b, QuadPoly& pol,
                             bool const keepsq) {
  if (a.degree() + b.degree() > 2) return false;
  if (a.lin.size() * b.lin.size() > QUADMAX) return false;
  QuadPoly p;
  if (keepsq && a.degree() == 1 && (a.lin.size() > 1 || a.cst != 0.)
   && a.cst == b.cst && a.lin == b.lin) {
    p.squares.push_back(std::make_pair(1., static_cast<Affine const&>(a)));
    pol = std::move(p);
    return true;
  }
  p.cst = a.cst * b.cst;
  for (auto const& [j, c] : a.lin) QuadPoly::add(p.lin, j, b.cst * c);
  for (auto const& [j, c] : b.lin) QuadPoly::add(p.lin, j, a.cst * c);
  for (auto const& [ij, c] : a.quad) QuadPoly::add(p.quad, ij, b.cst * c);
  for (auto const& [ij, c] : b.quad) QuadPoly::add(p.quad, ij, a.cst * c);
  for (auto const& [c, sq] : a.squares)
    if (b.cst != 0.) p.squares.push_back(std::make_pair(b.cst * c, sq));
  for (auto const& [c, sq] : b.squares)
    if (a.cst != 0.) p.squares.push_back(std::make_pair(a.cst * c, sq));
  for (auto const& [i, ci] : a.lin)
    for (auto const& [j, cj] : b.lin)
      QuadPoly::add(p.quad, std::make_pair(std::min(i, j), std::max(i, j)), ci * cj);
  pol = std::move(p);
  return true;
}

// The expression as a quadratic polynomial in the variables: false if it is not one, or cannot be
// read as one -- the expression is then built as it is written, and _walk reports what is wrong
// with it, if anything
inline bool AMPLIO::_quadratic(mp::NumericExpr e, mp::Problem const& problem, QuadPoly& pol,
                               std::vector<unsigned char>& visiting) const {
  pol = QuadPoly();
  if (!e) return true;
  const mp::expr::Kind kind = e.kind();
  bool const keepsq = (options.FORM == QUADSQ);

  if (kind == mp::expr::NUMBER) {
    pol.cst = mp::Cast<mp::NumericConstant>(e).value();
    return std::isfinite(pol.cst);
  }

  if (kind == mp::expr::VARIABLE) {
    int j = mp::Cast<mp::Reference>(e).index();
    if (j < 0 || j >= _nvar) return false;
    pol.lin[j] = 1.;
    return true;
  }

  if (kind == mp::expr::COMMON_EXPR) {
    int j = mp::Cast<mp::Reference>(e).index();
    if (j < 0 || j >= static_cast<int>(visiting.size()) || visiting[j]) return false;
    auto ce = problem.common_expr(j);
    if (!ce.is_known()) return false;
    QuadPoly nonlin;
    visiting[j] = 1;
    bool const ok = _quadratic(ce.nonlinear_expr(), problem, nonlin, visiting);
    visiting[j] = 0;
    if (!ok) return false;
    for (auto const& t : ce.linear_expr()) {
      if (t.var_index() < 0 || t.var_index() >= _nvar) return false;
      QuadPoly::add(pol.lin, t.var_index(), t.coef());
    }
    pol.add(nonlin, 1.);
    return true;
  }

  if (kind == mp::expr::MINUS || kind == mp::expr::POW2) {
    QuadPoly a;
    if (!_quadratic(mp::Cast<mp::UnaryExpr>(e).arg(), problem, a, visiting)) return false;
    if (kind == mp::expr::POW2) return _product(a, a, pol, keepsq);
    pol.add(a, -1.);
    return true;
  }

  if (kind == mp::expr::ADD || kind == mp::expr::SUB || kind == mp::expr::MUL
   || kind == mp::expr::DIV || kind == mp::expr::POW || kind == mp::expr::POW_CONST_EXP) {
    auto binary = mp::Cast<mp::BinaryExpr>(e);
    QuadPoly a, b;
    if (!_quadratic(binary.lhs(), problem, a, visiting)
     || !_quadratic(binary.rhs(), problem, b, visiting)) return false;
    switch (kind) {
      case mp::expr::ADD: pol = std::move(a); pol.add(b, 1.); return true;
      case mp::expr::SUB: pol = std::move(a); pol.add(b, -1.); return true;
      case mp::expr::MUL: return _product(a, b, pol, keepsq);
      case mp::expr::DIV:
        if (b.degree() || b.cst == 0.) return false;
        pol.add(a, 1. / b.cst);
        return true;
      default:   // a power with the exponent 1 or 2
        if (b.degree() || (b.cst != 1. && b.cst != 2.)) return false;
        if (b.cst == 2.) return _product(a, a, pol, keepsq);
        pol = std::move(a);
        return true;
    }
  }

  if (kind == mp::expr::SUM) {
    for (auto arg : mp::Cast<mp::IteratedExpr>(e)) {
      QuadPoly a;
      if (!_quadratic(arg, problem, a, visiting)) return false;
      pol.add(a, 1.);
    }
    return true;
  }

  return false;
}

// A quadratic polynomial from its monomials: the constant, the variables, their squares and
// products, each with its coefficient outside -- the terms of a quadratic function of the GAMS
// libraries (mc::GAMSIO::API) --, then the squares of sums that were kept
inline FFVar AMPLIO::_monomials(QuadPoly const& pol) const {
  FFVar result(pol.cst);
  for (auto const& [j, c] : pol.lin) result += c * _var[j];
  for (auto const& [ij, c] : pol.quad) {
    if (ij.first == ij.second) result += c * mc::sqr(_var[ij.first]);
    else result += c * (_var[ij.first] * _var[ij.second]);
  }
  for (auto const& [c, sq] : pol.squares) {
    FFVar sum(sq.cst);
    for (auto const& [j, cj] : sq.lin) sum += cj * _var[j];
    result += c * mc::sqr(sum);
  }
  return result;
}

// Objective or constraint of the file, from its linear and nonlinear parts
inline FFVar AMPLIO::_function(mp::LinearExpr const& lin, mp::NumericExpr nonlin,
                              mp::Problem const& problem, std::vector<FFVar>& common,
                              std::vector<unsigned char>& common_state) {
  FFVar result = _linear(lin);   // checks the indices of the variables
  if (!nonlin) return result;
  if (options.FORM != ASIS) {
    QuadPoly pol;
    std::vector<unsigned char> visiting(problem.num_common_exprs(), 0);
    if (_quadratic(nonlin, problem, pol, visiting)) {
      for (auto const& t : lin) QuadPoly::add(pol.lin, t.var_index(), t.coef());
      return _monomials(pol);
    }
  }
  return result + _walk(nonlin, problem, common, common_state);
}

inline FFVar AMPLIO::_walk(mp::NumericExpr e, mp::Problem const& problem,
                          std::vector<FFVar>& common,
                          std::vector<unsigned char>& common_state) {
  if (options.FORM == ASIS) return _walk_asis(e, problem, common, common_state);
  return _scaled(e, problem, common, common_state).value();
}

inline FFVar AMPLIO::_walk_asis(mp::NumericExpr e, mp::Problem const& problem,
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
    FFVar expression = _function(o.linear_expr(), o.nonlinear_expr(), problem, common,
                                 common_state);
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
    FFVar expression = _function(c.linear_expr(), c.nonlinear_expr(), problem, common,
                                 common_state);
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
