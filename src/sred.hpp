// Copyright (C) Benoit Chachuat, Imperial College London.
// All Rights Reserved.
// This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
// SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

/*!
\page page_SRED Detection of Reduction Constraints in Sparse Polynomial Constraints
\author Benoit Chachuat
\version 5
\date 2026

The class mc::SRed defined in <tt>sred.hpp</tt> identifies <b>reduction constraints</b> from a given set of sparse polynomial equality constraints. The starting point is the reduced RLT approach introduced by <A href="https://doi.org/10.1111/j.1475-3995.2004.00438.x">Liberti (2004)</A> and <A href="https://doi.org/10.1007/s10898-006-9005-4">Liberti & Pantelides (2006)</A>, which uses graph theory to identify new quadratic constraints from existing linear equality constraints and participating bilinear terms, namely reduction constraints. The class mc::SRed generalizes this approach in three ways:
- It searches for new polynomial equality constraints based on existing polynomial equality constraints and participating monomial terms;
- It enables the formation of reduction constraint both through multiplication and division of existing polynomial equality constraints with (monomials of) the participating variables;
- It conducts the search in a single graph of all the multiplications and divisions and of all the new monomials they create -- the unified graph outlined at the end of <A href="https://doi.org/10.1007/s10898-006-9005-4">Liberti & Pantelides (2006)</A> -- instead of one graph per multiplier variable, and it searches exhaustively when the problem is small enough.
.
In essence, mc::SRed identifies linearity embedded into polynomial programs and may be applied as a pre-processing step to simplify polynomial programs in practice. 


\section sec_SRED_idea How Does the Detection Algorithm Work?

The starting point is a set of participating monomials, \f$\mathcal{M} := \{ m_i({\bf v}) \}_{1\leq i\leq n_{\rm mon}}\f$ and polynomial equality constraints,
\f{align*}
  f_\lambda({\bf v}) := \sum_{k=1}^{M_\lambda} a_{\lambda,k}\cdot m_{\lambda,k}({\bf v}) =\ & 0,\ \ \lambda\in 1\ldots n_{\rm pol}
\f}
with monomials \f$m_{\lambda,k}({\bf v})\f$ in the variables \f$v_j\f$, \f$1\leq j\leq n_{\rm var}\f$. Each constraint is multiplied by each monomial \f$t({\bf v})\f$ of degree 1 up to the reduction order -- and divided by it, if divisions are enabled. A monomial of such a <i>product</i> \f$t\cdot f_\lambda\f$ is <i>new</i> if it has degree 2 or more and is not in \f$\mathcal{M}\f$. A <b>reduction constraint</b> is a linear combination of products in which the new monomials cancel, and which is linearly independent of the original constraints: a new relation between existing monomials. The search proceeds in three steps.

<b>Step 1: products that bring nothing are removed.</b> For any two constraints and any monomial \f$h\f$, the identity \f$h\cdot f_\mu\cdot f_\lambda - h\cdot f_\lambda\cdot f_\mu = 0\f$ is a linear dependence between products: for two linear constraints \f$f_1 := a\,v_1+b\,v_2-c\f$ and \f$f_2 := d\,v_1+e\,v_2-g\f$ and \f$h=1\f$, it reads \f$a\,v_1 f_2 + b\,v_2 f_2 - d\,v_1 f_1 - e\,v_2 f_1 = c\,f_2 - g\,f_1\f$. These dependences (trivial syzygies) are many, more so as the order increases, and each of them looks like a reduction constraint until the elimination shows that it is not. With the option <tt>PRUNE</tt>, one product is removed for each of them. Let \f$g\f$ be in the span of the constraints before \f$f_\lambda\f$, with largest monomial \f${\rm lm}(g)\f$ in the graded order of the monomials. The product of \f$f_\lambda\f$ by \f$t = h\cdot{\rm lm}(g)\f$ is removed, since
\f{align*}
  t\cdot f_\lambda =\ & -h\cdot\left(g-{\rm lm}(g)\right)\cdot f_\lambda + h\cdot f_\lambda\cdot g
\f}
is a combination of products of \f$f_\lambda\f$ by smaller multipliers and of products of earlier constraints, provided these are within the order. By induction, the products that remain span the same polynomials as all of them, together with the constraints. The polynomials \f$g\f$ are taken from an echelon form of the constraints, so their largest monomials are all different. This is the syzygy criterion of the F5 algorithm for Groebner bases (Faugère, 2002), applied to the matrix of the products. For linear constraints in echelon form, the largest monomials are the basic variables of a basis of the constraint matrix: a product is removed when its multiplier holds the basic variable of an earlier constraint, and the largest monomials of the products that remain are exactly the monomials of degree 2 or more that hold a basic variable, each one once. These products are thus linearly independent and express every such monomial through monomials in the nonbasic variables alone, which is the result of <A href="https://doi.org/10.1007/s10898-011-9757-3">Sherali, Dalkiran & Liberti (2012)</A> that the RLT identities in the nonbasic variables imply all the others, obtained there from a basis of the constraint matrix rather than of the much larger system of all the products.

<b>Step 2: products that are passed to the elimination.</b> Consider the bipartite graph with the products on one side, the new monomials on the other, and an edge when a product holds a new monomial. In the terms of <A href="https://doi.org/10.1007/s10898-006-9005-4">Liberti & Pantelides (2006)</A>, a set of \f$\nu\f$ products connected to fewer than \f$\nu\f$ new monomials is a <i>dilation</i>: eliminating the new monomials from these products must leave at least one combination without any. They build one such graph for each multiplier variable, with the linear constraints on one side and the variables that do not form an existing bilinear term with the multiplier on the other, and note in closing that multiplications by different variables can share a new term, which calls for a single graph of all the multiplications; mc::SRed uses this single graph, for multipliers and dividers of any degree and for polynomial constraints.
- If no more than <tt>ALLMAX</tt> products are left after removing those that cannot take part in a reduction constraint, they are all passed to the elimination, and the search is exhaustive: no reduction constraint of the order is missed (see mc::SRed::exhaustive). If the rows fill in beyond <tt>FILLMAX</tt> times their coefficients in the course of that elimination, it is given up for a selection, as below. A product that holds a new monomial found in no other product cannot take part, since nothing can cancel that monomial; it is removed, and this is repeated until each new monomial left is in two products at least.
- Otherwise a selection is made, of the smallest set of products with the largest excess of products over new monomials. With <tt>SELECT</tt> at <tt>MATCH</tt>, a maximum matching between products and new monomials is computed (Hopcroft & Karp, 1973), and the selection is the set of products reached from an unmatched product along alternating paths. This is the search for dilations of Liberti & Pantelides: each search for an augmenting path that fails visits a dilation, and the selection is the union of them, known as the over-determined part of the graph (Dulmage & Mendelsohn, 1958). <A href="https://doi.org/10.1007/978-3-642-30850-5_8">Cafieri <I>et al.</I> (2012)</A> pose a closely related selection for polynomial problems as a binary program, which they also solve through matchings and dilations.
- With <tt>SELECT</tt> at <tt>MIP</tt>, the selection is made by solving this binary program with mc::MIPSLV,
\f{align*}
\min\ &\ (1+\epsilon)\sum_{c} h_c - \sum_{p} s_p\\
\text{s.t.}\ &\ h_c \geq s_p, \ \ \text{for each product $p$ and each new monomial $c$ of $p$}\\
             &\ s_p\in\{0,1\},\ h_c\in[0,1]
\f}
where \f$s_p=1\f$ if product \f$p\f$ is selected, \f$h_c=1\f$ if new monomial \f$c\f$ is created, and \f$\epsilon\f$ (option <tt>REDTOL</tt>) favours the smallest selection. Each constraint has one coefficient \f$+1\f$ and one \f$-1\f$, so the constraint matrix is totally unimodular and the linear relaxation, obtained with <tt>MIPSLV.CONTRELAX</tt>, has the same solution (a maximum-weight closure problem; Picard, 1976). The matching gives this solution too, without solver nor tolerance, as long as \f$\epsilon\f$ times the number of new monomials is below 1; beyond, the program may forgo a reduction constraint that costs more than \f$1/\epsilon\f$ new monomials.
.
A selection only counts products and new monomials. It misses the combinations in which the new monomials cancel through the values of the coefficients -- matrices that are structurally nonsingular but numerically singular, as Liberti & Pantelides point out -- and pruning makes this more likely, because the products it removes are sometimes the ones that made a combination visible. For instance, take \f$f_1 := v_0+v_1+v_2-1\f$ and \f$f_2 := v_2+v_3-1\f$ with the monomials \f$v_2^2\f$ and \f$v_2v_3\f$ present. The product \f$v_2\cdot f_2 = v_2^2+v_2v_3-v_2\f$ holds no new monomial: it is a reduction constraint by itself, and a selection finds it. Pruning removes it, \f$v_2\f$ being the largest monomial of \f$f_1\f$: it is the combination \f$v_2 f_1 + v_3 f_1 - v_0 f_2 - v_1 f_2 + f_2 - f_1\f$, in which the four new monomials \f$v_0v_2\f$, \f$v_1v_2\f$, \f$v_0v_3\f$, \f$v_1v_3\f$ cancel in pairs. Four products for four new monomials: a selection takes none of them and finds nothing, whereas the elimination of all four -- the exhaustive search -- returns \f$v_2^2+v_2v_3-v_3+v_0+v_1-v_2=0\f$, which is \f$v_2\cdot f_2 + f_1 - f_2\f$. A selection after pruning gives the smallest eliminations, but may thus lose a few reduction constraints when few monomials are present; set <tt>PRUNE</tt> to false to make the selection among all the products.

<b>Step 3: elimination.</b> Let \f$M\f$ be the number of products passed to the elimination and \f$N\f$ the number of new monomials they hold. Written over the monomials, the products read
\f{align*}
  {\bf A}\cdot{\bf n}({\bf v}) + {\bf B}\cdot{\bf m}({\bf v}) = &\ {\bf 0}
\f}
with \f${\bf n}({\bf v})\f$ the \f$N\f$ new monomials, \f${\bf m}({\bf v})\f$ the existing ones, and \f${\bf A}\f$ an \f$M\f$-by-\f$N\f$ matrix. A reduction constraint is \f${\bf y}^{\sf T}{\bf B}\cdot{\bf m}({\bf v})=0\f$ for a vector \f${\bf y}\f$ such that \f${\bf y}^{\sf T}{\bf A}={\bf 0}\f$.

The new monomials are eliminated from the products by Gaussian elimination, one new monomial at a time, and the monomial is eliminated from the products that have not served as pivot yet. A product holds a few monomials only, whatever the number of products, and the matrix is stored and eliminated as sparse rows; the pivots are chosen to keep it sparse. The new monomials are taken by increasing number of products that hold them, and the pivot is the product with the fewest monomials among those whose coefficient of the new monomial is within a factor 10 of the largest one -- the one with the multiplier or divider of lowest degree in case of ties. A pivot taken on the largest coefficient alone fills the matrix in, and the rounding errors that build up with it can then be taken for pivots. A product that is left without pivot at the end holds no new monomial any more: it is a polynomial \f$r({\bf v})\f$ in the existing monomials only, namely a linear combination of the products, which vanishes wherever the original constraints hold. At least \f$M-N\f$ such polynomials are obtained, and more when the matrix \f${\bf A}\f$ is rank deficient. Not all of them are useful: the dependences between products that were not removed in step 1 cancel out or reproduce the original constraints. A polynomial \f$r({\bf v})\f$ is therefore retained as a <b>reduction constraint</b> \f$r({\bf v})=0\f$ only if:
- it does not vanish, and stands out of the span, over the monomials, of the original constraints and of the reduction constraints already retained: scaled to norm 1, its distance to that span (orthogonal projection) must exceed the square root of <tt>RKRTOL</tt>. A combination that differs from the known polynomials by rounding errors only is not a new constraint, and as an equality in a relaxation it would contradict them;
- it passes a verification: the multipliers of the products in the combination are recovered from the record of the elimination, and the combination is computed anew from the products. The new monomials must cancel in it to rounding errors -- to within <tt>RKRTOL</tt>/1000 of the sum of the magnitudes of the multipliers of the products -- and it is this recomputed polynomial that is returned, scaled to a largest coefficient of magnitude 1. Rounding errors can otherwise build up in a large elimination, to the point of producing polynomials that are not implied by the constraints.
.
Coefficients are scaled to a largest magnitude of 1 in each product, and those below <tt>RKRTOL</tt> times the sum of the magnitudes subtracted from a product in the course of the elimination are taken as zero.

<b>Orders in turn.</b> A search at order \f$k\f$ is made as the searches at orders \f$1,\ldots,k\f$ in turn, each with the reduction constraints of the lower orders among the polynomials that are already known: it returns those of order \f$k-1\f$, and what the multipliers of degree \f$k\f$ add to them. A search of the highest order alone may return fewer, since its candidates are combinations of many more products, in which the part that is new can be too small to be told from rounding errors.

<b>Limits.</b> The number of products grows as the number of constraints times the number of variables to the power of the order. They are enumerated with their monomials as lists of integers, and their new monomials numbered through a hash table: about 0.1 GB and one second for a million products. If it exceeds <tt>PRODMAX</tt> at the order <tt>ORDER</tt>, the search is made at the highest order at which it does not (mc::SRed::order), and not at all if it does at order 1. A search that takes longer than <tt>TIMELIMIT</tt> is stopped, and returns the reduction constraints of the orders it has completed (mc::SRed::interrupted, mc::SRed::order).

<b>Divisions.</b> With <tt>NODIV</tt> set to false, each constraint is also divided by each monomial \f$t\f$ of degree 1 up to the order. A term of the quotient \f$f_\lambda/t\f$ that is not a monomial, because \f$t\f$ does not divide it, counts as new, and the search proceeds as above. A reduction constraint obtained with a division is <i>not</i> implied by the constraints everywhere: \f$f_\lambda({\bf v})/t({\bf v})\f$ vanishes wherever \f$f_\lambda\f$ does and \f$t({\bf v})\neq 0\f$, but not necessarily where \f$t({\bf v})=0\f$. For instance, dividing \f$v_0v_1+v_0v_2-v_0=0\f$ by \f$v_0\f$ gives \f$v_1+v_2-1=0\f$, which the points with \f$v_0=0\f$ and \f$v_1+v_2\neq 1\f$ violate although they satisfy the original constraint. Such a reduction constraint is therefore implied only if none of the variables of its dividers can be zero. mc::SRed does not know the range of the variables: the variables that can be zero are to be listed in the option <tt>NODIVVAR</tt>, and no constraint is then divided by a monomial that holds one of them (they are still used as multipliers). mc::MINLPREF fills this set from the variable bounds. Divisions by a variable that can be zero remain possible, by leaving it out of <tt>NODIVVAR</tt>, when the solutions lost in this way are of no interest.


\section sec_SRED_lin Which Monomials are Linearized by the Reduction Constraints?

Reduction constraints are linear relations between monomials. With the option <tt>LINEARIZE</tt> of mc::SRed::search_reductions, a set of nonlinear monomials is determined that these relations <i>imply</i>: each of them can be replaced by a variable \f$w_i\f$ in the model, without the constraint \f$w_i = m_i({\bf v})\f$, because the reduction constraints leave no other value for \f$w_i\f$. To see when this holds, let \f$r_k({\bf v}) = \sum_\lambda g_{k,\lambda}({\bf v})\cdot f_\lambda({\bf v})\f$ be the reduction constraints, with \f$f_\lambda\f$ the constraints multiplied or divided to obtain them, and let \f$z_i := w_i - m_i({\bf v})\f$. Replacing monomials by variables in \f$r_k\f$ gives \f$\sum_\lambda g_{k,\lambda}({\bf v})\cdot f_\lambda({\bf v}) + \sum_i c_{k,i}\,z_i = 0\f$ with \f$c_{k,i}\f$ the coefficient of \f$m_i\f$ in \f$r_k\f$. Provided that the constraints \f$f_\lambda({\bf v})=0\f$ are still enforced as they are, this reduces to the linear system \f$\sum_i c_{k,i}\,z_i = 0\f$ with constant coefficients, whose only solution is \f${\bf z}={\bf 0}\f$ when the columns of the linearized monomials are linearly independent. The rules are therefore:
- the candidates are the nonlinear monomials of the reduction constraints that do not appear in any of the constraints \f$f_\lambda\f$ multiplied or divided to obtain them (returned by mc::SRed::UsedCtr). With one of its own monomials replaced by a variable, \f$f_\lambda({\bf v})=0\f$ would no longer be enforced, and the reduction constraints only enforce \f$g_{k,\lambda}({\bf v})\cdot f_\lambda({\bf v})=0\f$, which leaves \f$f_\lambda\f$ free wherever the multiplier vanishes;
- among the candidates, a largest set with linearly independent columns in the coefficient matrix of the reduction constraints is selected. Its size is the rank of this matrix whatever the priority; the option <tt>LINPRIO</tt> decides which monomials enter first: those found in most reduction constraints (<tt>COUNT</tt>, default), or those of highest degree, then found in most reduction constraints (<tt>DEGREE</tt>).
.
The same argument tells how to use the result: the monomials returned by mc::SRed::ElimMon are replaced by variables where they appear as such in the reduction constraints, not inside their multiples; the constraints in mc::SRed::UsedCtr are left as they are; and anywhere else in the model the new variables may also be substituted inside larger monomials.

When the constraints multiplied are linear, this is the argument of <A href="https://doi.org/10.1007/s10898-006-9005-4">Liberti & Pantelides (2006)</A> for bilinear terms, where \f${\bf A}{\bf z}={\bf 0}\f$ and a nonsingular block of \f${\bf A}\f$ give \f${\bf z}={\bf 0}\f$, and of <A href="https://doi.org/10.1007/978-3-642-30850-5_8">Cafieri <I>et al.</I> (2012)</A> for monomials of higher degree, where the monomials that can be replaced are as many as the rank of the system. The first rule above is what the extension to polynomial constraints requires. As to which monomials to linearize among the possible sets, Cafieri <I>et al.</I> choose them greedily so as to remove the terms with the largest gap between their convex and concave envelopes, which needs the variable bounds; <tt>LINPRIO</tt> offers two priorities that do not.


\section sec_SRED_par What if the Coefficients of the Constraints Depend on Parameters?

Some of the variables may be declared as <b>parameters</b> with the method mc::SRed::set_parameter, before the monomials are set and the search is made. Parameters are treated like coefficients, so that the result holds whatever their values:
- a monomial stands for its part in the other variables: \f$q\,v_1v_2\f$ with \f$q\f$ a parameter is the monomial \f$v_1v_2\f$ with the coefficient \f$q\f$. It is new if \f$v_1v_2\f$ is not among the participating monomials, and parameters are never multipliers nor dividers;
- the combinations of products are still made with numbers: two terms cancel only if they hold the same parameters to the same powers, so \f$q\,v_1v_2\f$ does not cancel with \f$v_1v_2\f$. The reduction constraints returned are thus implied by the constraints for all the values of the parameters, and their coefficients may hold parameters. A reduction constraint that would need a combination with multipliers that depend on the parameters is not found;
- products are only removed (option <tt>PRUNE</tt>) through the identities between constraints without parameter;
- the monomials linearized are chosen among those whose coefficient holds no parameter in any reduction constraint, since the rank that makes them implied must not depend on the parameters.
.
Without parameters, the search is unchanged.


\section sec_SRED_use How Do I Search for Reduction Constraints?

For illustration, consider the following pair of linear and quadratic constraints in three variables \f$x_0,x_1,x_2\f$:
\f{align*}
  0 = & x_0 + x_1 - 1\\ 
  0 = & x_0^2 - x_1^2 - x_2
\f}

The search for reduction constraints requires the header file <tt>sred.hpp</tt> to be included:

\code
#include "sred.hpp"
\endcode

Sparse polynomials are created for each constraint:

\code
const unsigned NX = 3, NF = 2;
mc::SPoly X[NX];
for( unsigned i=0; i<NX; i++ ) X[i].var( i );
mc::SPoly F[NF];
F[0] = X[0] + X[1] - 1.;
F[1] = sqr(X[0]) - sqr(X[1]) - X[2];
\endcode

Next, an environment <a>mc::SRed</a> is defined and the methods <a>mc::SRed::set_monomials</a> and <a>mc::SRed::search_reductions</a> are invoked to define the list of existing monomials and to search for new reduction constraints, respectively:

\code
mc::SRed SRF;
SRF.set_monomials( NF, F, &t_SPoly::mapmon );
SRF.search_reductions( NF, F, &t_SPoly::mapmon );
cout << SRF;
\endcode

The following information is displayed in this instance:

\verbatim
  2 Monomial List: [ [0]^2 [1]^2 ]

  3 Multiplier/Divider List: [ [0] [1] [2] ]

  1 Reduction Constraint:
   0 = 1.00000e+00 [0] - 1.00000e+00 [1] - 1.00000e+00 [0]^2 + 1.00000e+00 [1]^2

  1 Linearizable Monomial: [ [1]^2 ]
\endverbatim

These results show that the algorithm has identified the following reduction constraint:
\f{align*}
  0 =\ & x_0 - x_1 + x_0^2 - x_1^2
\f}
It is easy to check that this new constraint is obtained upon multiplying the existing linear constraint \f$0 = x_0 + x_1 - 1\f$ with either variable \f$x_0\f$ or \f$x_1\f$ then subtracting them to eliminate the cross-term \f$x_0x_1\f$. Notice also that the solution set of the new reduction constraint is \f$\left\{x_0,x_1\middle| x_0+x_1=1 \vee x_0-x_1=0 \right\}\f$, which is indeed redundant with the original constraint \f$ x_0+x_1=1\f$.


\section sec_SRED_opt What are the options in mc::SRed and how do I set them?

The public static class member mc::SRed::options that can be used to set/modify the options; e.g.,

\code
      SRF.options.ORDER            = 2;
      SRF.options.SELECT           = mc::SRed<>::Options::MIP;
      SRF.options.MIPSLV.SOLVER    = mc::MIPSLV<mc::Interval>::HIGHS;
      SRF.options.MIPSLV.DISPLEVEL = 0;
\endcode

The available options are the following:

<TABLE border="1">
 <TR><TH><b>Name</b>  <TD><b>Type</b> <TD><b>Default</b> <TD><b>Description</b>
 <TR><TD><tt>mc::SRed::Options::ORDER</tt> <TD><tt>unsigned int</tt> <TD>1 <TD>Order of reduction, i.e. maximal degree of multiplier/divider monomials
 <TR><TD><tt>mc::SRed::Options::NODIV</tt> <TD><tt>bool</tt> <TD>true <TD>Whether to disable divider variables in addition to multiplier variables. A reduction constraint obtained with a division is only implied where the divider does not vanish
 <TR><TD><tt>mc::SRed::Options::NODIVVAR</tt> <TD><tt>std::set<KEY,COMP></tt> <TD>empty <TD>Variables excluded from the dividers when divisions are enabled, e.g. those whose range contains zero: no constraint is divided by a monomial that holds one of them
 <TR><TD><tt>mc::SRed::Options::PRUNE</tt> <TD><tt>bool</tt> <TD>true <TD>Whether to remove the products that are combinations of other products through the identities \f$f_\lambda\cdot f_\mu - f_\mu\cdot f_\lambda = 0\f$
 <TR><TD><tt>mc::SRed::Options::ALLMAX</tt> <TD><tt>unsigned int</tt> <TD>500000 <TD>Largest number of products for which all of them are passed to the elimination, after removing those that hold a new monomial found in no other product: the search is then exhaustive, unless the elimination fills in beyond <tt>FILLMAX</tt>. A selection is made beyond this number, or always with 0
 <TR><TD><tt>mc::SRed::Options::FILLMAX</tt> <TD><tt>double</tt> <TD>3 <TD>Largest growth of the number of coefficients in the elimination of all the products (see <tt>ALLMAX</tt>), as a multiple of their number at the start: beyond it the search stops being exhaustive, and the elimination is made on a selection of the products; 0 for no limit
 <TR><TD><tt>mc::SRed::Options::PRODMAX</tt> <TD><tt>unsigned int</tt> <TD>5000000 <TD>Largest number of products that are enumerated -- the number of constraints times the number of monomials of degree 1 up to the order in the participating variables. If the order <tt>ORDER</tt> gives more, the search is made at the highest order that does not, and is not made if order 1 gives more (see mc::SRed::order); 0 for no limit
 <TR><TD><tt>mc::SRed::Options::TIMELIMIT</tt> <TD><tt>double</tt> <TD>600 <TD>Time limit of a search, in seconds of wall-clock time: a search that takes longer is stopped, and returns the reduction constraints of the orders it has completed (see mc::SRed::interrupted, mc::SRed::order)
 <TR><TD><tt>mc::SRed::Options::SELECT</tt> <TD><tt>int</tt> <TD>mc::SRed::Options::MATCH <TD>Selection of the products when not all of them are passed to the elimination: <tt>MATCH</tt>, by maximum matching between the products and the new monomials, without solver; <tt>MIP</tt>, by mixed-integer program with <tt>MIPSLV</tt>, or its linear relaxation with <tt>MIPSLV.CONTRELAX</tt>
 <TR><TD><tt>mc::SRed::Options::REDTOL</tt> <TD><tt>double</tt> <TD>1e-3 <TD>With <tt>SELECT=MIP</tt>, tolerance on new monomials in objective function to penalize operations that do not create redundancy
 <TR><TD><tt>mc::SRed::Options::ZEROTOL</tt> <TD><tt>double</tt> <TD>mc::machprec <TD>Tolerance on polynomial coefficients in reduction constraints
 <TR><TD><tt>mc::SRed::Options::RKATOL</tt> <TD><tt>double</tt> <TD>mc::machprec <TD>Absolute tolerance for rank computation using SVD
 <TR><TD><tt>mc::SRed::Options::RKRTOL</tt> <TD><tt>double</tt> <TD>1e-10 <TD>Relative tolerance for rank decisions: pivots, cancellation of the new monomials (<tt>RKRTOL</tt>/1000) and distance of a reduction constraint to the span of the known polynomials (square root of <tt>RKRTOL</tt>), with coefficients scaled to a largest magnitude of 1, and rank computation using SVD
 <TR><TD><tt>mc::SRed::Options::LINPRIO</tt> <TD><tt>int</tt> <TD>mc::SRed::Options::COUNT <TD>Priority for the monomials to linearize, among those that the reduction constraints allow: <tt>COUNT</tt>, the monomials found in most reduction constraints first; <tt>DEGREE</tt>, the monomials of highest degree first, then those found in most reduction constraints
 <TR><TD><tt>mc::SRed::Options::MIPSLV</tt> <TD><tt>mc::MIPSLV<mc::Interval>::Options</tt> <TD>see below <TD>Options of the MIP solver for <tt>SELECT=MIP</tt>, selected at run time with <tt>MIPSLV.SOLVER</tt> (GUROBI, CPLEX or HIGHS) among those compiled in. The defaults are those of mc::MIPSLV, except: <tt>FEASTOL</tt> and <tt>OPTIMTOL</tt> 1e-7, <tt>MIPRELGAP</tt> and <tt>MIPABSGAP</tt> 1e-3, <tt>TIMELIMIT</tt> 600 s, and <tt>GUROBI.HEURISTICS</tt> 0.2
 <TR><TD><tt>mc::SRed::Options::DISPLEVEL</tt> <TD><tt>int</tt> <TD>0 <TD>Display level for reduction procedure
 <TR><TD><tt>mc::SRed::Options::DISPLEN</tt> <TD><tt>unsigned int</tt> <TD>5 <TD>Number of digits in output stream
</TABLE>


\section sec_SRED_err What Errors Can Be Encountered during the Quadratization of a Multivariate Polynomial?

Errors are managed based on the exception handling mechanism of the C++ language. Each time an error is encountered, a class object of type mc::SQuad::Exceptions is thrown, which contains the type of error. It is the user's responsibility to test whether an exception was thrown during a quadratization, and then make the appropriate changes. Should an exception be thrown and not caught, the program will stop.

Possible errors encountered during quadratization of a multivariate polynomial are:

<TABLE border="1">
 <TR><TH><b>Number</b> <TD><b>Description</b>
 <TR><TH><tt>1</tt> <TD>Maximal problem size reached
 <TR><TH><tt>2</tt> <TD>Mixed-integer programming solver selected in <tt>MIPSLV.SOLVER</tt> not compiled in (with <tt>SELECT=MIP</tt>)
 <TR><TH><tt>3</tt> <TD>LU decomposition failed (no longer raised)
 <TR><TH><tt>4</tt> <TD>SV decomposition failed
 <TR><TH><tt>-33</tt> <TD>Internal error
</TABLE>


\section sec_SRED_refs References

- L Liberti, <A href="https://doi.org/10.1111/j.1475-3995.2004.00438.x">Reduction constraints for the global optimization of NLPs</A>, <i>International Transactions in Operation Research</i>, <b>11</b>(1):33-41, 2004.
- L Liberti, CC Pantelides, <A href="https://doi.org/10.1007/s10898-006-9005-4">An exact reformulation algorithm for large nonconvex NLPs involving bilinear terms</A>, <I>Journal of Global Optimization</I> <B>36</B>:161–189, 2006
- H Sherali, A Alameddine, <A href="https://doi.org/10.1007/BF00122429">A new reformulation-linearization technique for
bilinear programming problems</A>, <i>Journal of Global Optimization</i>, <b>2</b>:379-410.
- JP Ruiz, IE Grossmann, <A href="https://doi.org/10.1016/j.compchemeng.2011.01.035">Using redundancy to strengthen the relaxation for the global optimization of MINLP problems</A>, <I>Computers & Chemical Engineering</I> <B>35</B>:2729–2740, 2011.
- HD Sherali, E Dalkiran, L Liberti, <A href="https://doi.org/10.1007/s10898-011-9757-3">Reduced RLT representations for nonconvex polynomial programming problems</A>, <I>Journal of Global Optimization</I> <B>52</B>(3):447–469, 2012.
- S Cafieri, P Hansen, L Létocart, L Liberti, F Messine, <A href="https://doi.org/10.1007/978-3-642-30850-5_8">Compact relaxations for polynomial programming problems</A>, in <I>Experimental Algorithms -- SEA 2012</I>, LNCS <B>7276</B>:75–86, Springer, 2012.
- JE Hopcroft, RM Karp, An n^5/2 algorithm for maximum matchings in bipartite graphs, <I>SIAM Journal on Computing</I> <B>2</B>(4):225–231, 1973.
- AL Dulmage, NS Mendelsohn, Coverings of bipartite graphs, <I>Canadian Journal of Mathematics</I> <B>10</B>:517–534, 1958.
- JC Picard, Maximal closure of a graph and applications to combinatorial problems, <I>Management Science</I> <B>22</B>(11):1268–1272, 1976.
- JC Faugère, A new efficient algorithm for computing Gröbner bases without reduction to zero (F5), in <I>Proceedings of ISSAC 2002</I>, 75–83, ACM, 2002.
.
*/

#ifndef CANON__SRED_H
#define CANON__SRED_H

#include <list>
#include <tuple>
#include <climits>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>
#include <armadillo>

#include "spoly.hpp"
#include "interval.hpp"
#include "mipslv.hpp"
#if defined(__GLIBC__)
  #include <fenv.h>
#endif

#define CANON__SRED_CHECK
#undef  CANON__SRED_PROCESS_DEBUG
#undef  CANON__SRED_CHECK_START

namespace mc
{

//! @brief C++ structure for ordering of contraint-monomial pair
template <typename COMP=std::less<unsigned>>
struct lt_CtrMon
{
  // Comparison operator
  template <typename KEY>
  bool operator
    ()
    ( std::pair< unsigned, SMon<KEY,COMP> const* > const& iMon,
      std::pair< unsigned, SMon<KEY,COMP> const* > const& jMon )
    const
    {
      // Order based on constraint index first
      if( iMon.first < jMon.first ) return true;
      if( iMon.first > jMon.first ) return false;
      // Order based on multiplier monomial next
      if( lt_SMon<COMP>()( *iMon.second, *jMon.second ) ) return true;
      if( lt_SMon<COMP>()( *jMon.second, *iMon.second ) ) return false;
      // Pairs are identical on reaching this point
      return false;
    }
};

//! @brief C++ class for reformulation of sparse polynomial models as a set of quadratic forms
////////////////////////////////////////////////////////////////////////
//! mc::SQuad is a C++ class for reformulation of sparse polynomial
//! models as a set of quadratic forms via the introduction of
//! auxiliary variables (lifting). Sparse monomial are defined using the
//! class mc::SPolyModel. 
////////////////////////////////////////////////////////////////////////
template <typename KEY=unsigned, typename COMP=std::less<unsigned>>
class SRed
////////////////////////////////////////////////////////////////////////
{
  template <typename K, typename C> friend std::ostream& operator<< ( std::ostream&, SRed<K,C> const& );
 
public:

  typedef unsigned long long t_size;
  typedef SMon<KEY,COMP> t_SMon;
  typedef SPoly<KEY,COMP> t_SPoly;
  typedef SMonExt<KEY,COMP> t_SMonExt;
  typedef std::set< KEY, COMP > set_SVar;
  typedef std::set< t_SMon, lt_SMon<COMP> > set_SMon;
  typedef std::set< t_SMonExt, lt_SMonExt<COMP> > set_SMonExt;
  typedef std::set< t_SMonExt const*, lt_pSMonExt<COMP> > set_pSMonExt;
  typedef std::map< t_SMon, double, lt_SMon<COMP> > map_SPoly;
  typedef std::map< std::pair< unsigned, t_SMon const* >, set_pSMonExt, lt_CtrMon<COMP> > map_CtrMon;
  typedef MIPSLV<Interval> t_MIP;

  //! @brief Options of mc::SRed
  struct Options
  {
    //! @brief Reset options
    void reset
      ()
      {
        ORDER         = 1;
        NODIV         = true;
        NODIVVAR.clear();
        REDTOL        = 1e-3;
        ZEROTOL       = DBL_EPSILON;
        RKATOL        = DBL_EPSILON;
        RKRTOL        = 1e-10;
        LINPRIO       = COUNT;
        SELECT        = MATCH;
        PRUNE         = true;
        ALLMAX        = 500000;
        FILLMAX       = 3.;
        PRODMAX       = 5000000;
        TIMELIMIT     = 600;
        MIPSLV.reset();
        MIPSLV.FEASTOL    = 1e-7;
        MIPSLV.OPTIMTOL   = 1e-7;
        MIPSLV.MIPRELGAP  = 1e-3;
        MIPSLV.MIPABSGAP  = 1e-3;
        MIPSLV.TIMELIMIT  = 600;
        MIPSLV.DISPLEVEL  = 1;
#if defined(CANON__USE_GUROBI)
        MIPSLV.GUROBI.HEURISTICS = 0.2;
#endif
        DISPLEVEL     = 0;
        DISPLEN       = 5;
      }

    //! @brief Constructor
    Options()
      { reset(); }

    //! @brief Assignment operator
    Options& operator=
      ( Options const& opt )
      {
        ORDER           = opt.ORDER;
        NODIV           = opt.NODIV;
        NODIVVAR        = opt.NODIVVAR;
        REDTOL          = opt.REDTOL;
        ZEROTOL         = opt.ZEROTOL;
        RKATOL          = opt.RKATOL;
        RKRTOL          = opt.RKRTOL;
        LINPRIO         = opt.LINPRIO;
        SELECT          = opt.SELECT;
        PRUNE           = opt.PRUNE;
        ALLMAX          = opt.ALLMAX;
        FILLMAX         = opt.FILLMAX;
        PRODMAX         = opt.PRODMAX;
        TIMELIMIT       = opt.TIMELIMIT;
        MIPSLV          = opt.MIPSLV;
        DISPLEVEL       = opt.DISPLEVEL;
        DISPLEN         = opt.DISPLEN;
        return *this ;
      }

    //! @brief Available priorities for the monomials to linearize
    enum PRIORITY_TYPE{
      COUNT=0,	//!< Monomials found in most reduction constraints first
      DEGREE	//!< Monomials of highest degree first
    };

    //! @brief Available selections of the products passed to the elimination
    enum SELECT_TYPE{
      MATCH=0,	//!< Maximum matching between the products and the new monomials they create
      MIP	//!< Mixed-integer program, or its linear relaxation with MIPSLV.CONTRELAX
    };

    //! @brief Reduction order
    unsigned ORDER;
    //! @brief Whether to disable divider variables in addition to multiplier variables. A reduction constraint obtained with a division is only implied by the constraints where the divider does not vanish: enable divisions for variables that cannot be zero, and exclude the others with NODIVVAR (default: true)
    bool NODIV;
    //! @brief Variables excluded from the dividers when divisions are enabled (NODIV false), e.g. those whose range contains zero: a constraint is not divided by a monomial that holds one of them. These variables are still used as multipliers (default: empty)
    set_SVar NODIVVAR;
    //! @brief Tolerance on variable to penalize operations that do not create redundancy (default: 1e-3)
    double REDTOL;
    //! @brief Tolerance on polynomial coefficients in reduction constraints (default: mc::machprec())
    double ZEROTOL;
    //! @brief Absolute tolerance for rank computation using SVD (default: mc::machprec())
    double RKATOL;
    //! @brief Relative tolerance for rank decisions: pivots, cancellation of the new monomials (RKRTOL/1000) and distance of a reduction constraint to the span of the known polynomials (square root of RKRTOL), with coefficients scaled to a largest magnitude of 1, and rank computation using SVD (default: 1e-10)
    double RKRTOL;
    //! @brief Priority for the monomials to linearize, among those that the reduction constraints allow: COUNT, the monomials found in most reduction constraints first (default); DEGREE, the monomials of highest degree first, then those found in most reduction constraints
    int LINPRIO;
    //! @brief Selection of the products of a constraint with a multiplier or divider that are passed to the elimination, when not all of them are (see ALLMAX): MATCH, by a maximum matching between the products and the new monomials they create, without solver (default); MIP, by a mixed-integer program solved with MIPSLV -- or its linear relaxation with MIPSLV.CONTRELAX, which has the same solution
    int SELECT;
    //! @brief Whether to remove the products that are combinations of other products through the trivial syzygies f_i*f_j - f_j*f_i = 0 (default: true)
    bool PRUNE;
    //! @brief Largest number of products for which all of them are passed to the elimination, after removing those that hold a new monomial found in no other product: the search is then exhaustive for the order, and no selection is made. Beyond this number, a selection is made with SELECT (default: 500000; 0 to always make a selection)
    unsigned ALLMAX;
    //! @brief Largest growth of the number of coefficients in the elimination of all the products that can take part in a reduction constraint (see ALLMAX), as a multiple of their number at the start: beyond it the search stops being exhaustive, and the elimination is made on a selection of the products (see SELECT); 0 for no limit (default: 3)
    double FILLMAX;
    //! @brief Largest number of products of a constraint with a multiplier that are enumerated: if the order ORDER gives more, the search is made at the highest order that does not, and is not made if order 1 gives more (see mc::SRed::order). The number of products is the number of constraints times the number of monomials of degree 1 up to the order in the participating variables; 0 for no limit (default: 5000000)
    unsigned PRODMAX;
    //! @brief Time limit of a search, in seconds of wall-clock time: a search that takes longer is stopped, and returns the reduction constraints of the orders it has completed (see mc::SRed::interrupted, mc::SRed::order) (default: 600)
    double TIMELIMIT;
    //! @brief Options of the MIP solver for SELECT=MIP, selected at run time with MIPSLV.SOLVER among those compiled in
    typename t_MIP::Options MIPSLV;
    //! @brief Display level for reduction procedure
    int DISPLEVEL;
    //! @brief Number of digits in output stream for sparse polynomial coefficients
    unsigned DISPLEN;
  } options;
    
  //! @brief Exceptions of mc::SRed
  class Exceptions
  {
   public:
    //! @brief Enumeration type for SQuad exception handling
    enum TYPE{
      MAXSIZE  = 1,   //!< Maximal problem size reached
      MIPERR,         //!< MIP solver selected in options.MIPSLV.SOLVER not compiled in
      LUERR,          //!< LU decomposition failed (no longer raised)
      SVDERR,         //!< SV decomposition of coefficient matrix failed
      INTERNAL = -33  //!< Internal error
    };
    //! @brief Constructor for error <a>ierr</a>
    Exceptions( TYPE ierr ) : _ierr( ierr ){}
    //! @brief Error flag
    int ierr(){ return _ierr; }
    //! @brief Error description
    std::string what(){
      switch( _ierr ){
       case MAXSIZE:
        return "mc::SRed\t Maximal problem size reached";
      case MIPERR:
        return "mc::SRed\t Mixed-integer programming solver not compiled in";
      case LUERR:
        return "mc::SRed\t LU decomposition failed";
      case SVDERR:
        return "mc::SRed\t SV decomposition failed";
       case INTERNAL:
       default:
        return "mc::SRed\t Internal error";
      }
    }
   private:
    TYPE _ierr;
  };

protected:

  //! @brief Set of existing monomials in reduction problem
  set_SMon _SetMon;

  //! @brief Set of variables treated as parameters: they belong to the coefficients, not to the monomials
  set_SVar _SetPar;

  //! @brief Set of multiplier/divider monomials in reduction problem
  set_SMon _SetMonOp;

  //! @brief Set of particpating variables in reduction problem
  set_SVar _SetVar;

  //! @brief Monomial as the list of its variables and exponents: index of a variable, exponent, index of the next variable, ..., by increasing index and without zero exponent. The exponents of a quotient may be negative
  typedef std::vector<int> t_key;

  //! @brief Monomials in the form t_key, numbered in the order they are entered: the lists are stored one after the other, and found through a hash table
  struct t_Keys
  {
    //! @brief The lists, one after the other
    std::vector<int> data;
    //! @brief Position of the list of each monomial in data, and end of the last one
    std::vector<size_t> pos;
    //! @brief Hash table with open addressing: number of a monomial plus one, 0 for a free slot
    std::vector<unsigned> slot;

    t_Keys() { clear(); }

    //! @brief Remove the monomials and release their storage
    void clear
      ()
      {
        std::vector<int>().swap( data );
        std::vector<size_t>( 1, 0 ).swap( pos );
        std::vector<unsigned>( 1024, 0 ).swap( slot );
      }

    //! @brief Number of monomials
    unsigned size
      ()
      const
      { return pos.size() - 1; }

    //! @brief Hash value of a list
    static size_t hash
      ( int const* key, size_t const len )
      {
        std::uint64_t h = 1469598103934665603ull;
        for( size_t k=0; k<len; ++k ){
          h ^= (std::uint64_t)(unsigned)key[k];
          h *= 1099511628211ull;
        }
        return (size_t)( h ^ ( h >> 29 ) );
      }

    //! @brief Whether monomial <a>i</a> is <a>key</a>
    bool same
      ( unsigned const i, t_key const& key )
      const
      {
        return pos[i+1] - pos[i] == key.size() && std::equal( key.begin(), key.end(), data.begin() + pos[i] );
      }

    //! @brief Number of monomial <a>key</a>, size() if it was not entered
    unsigned find
      ( t_key const& key )
      const
      {
        size_t const mask = slot.size() - 1;
        for( size_t s = hash( key.data(), key.size() ) & mask; ; s = ( s + 1 ) & mask ){
          if( !slot[s] ) return size();
          if( same( slot[s]-1, key ) ) return slot[s]-1;
        }
      }

    //! @brief Number of monomial <a>key</a>, which is entered if it was not
    unsigned enter
      ( t_key const& key )
      {
        size_t mask = slot.size() - 1, s = hash( key.data(), key.size() ) & mask;
        for( ; slot[s]; s = ( s + 1 ) & mask )
          if( same( slot[s]-1, key ) ) return slot[s]-1;
        unsigned const i = size();
        data.insert( data.end(), key.begin(), key.end() );
        pos.push_back( data.size() );
        slot[s] = i + 1;
        // the table is kept at most half full
        if( 2 * pos.size() > slot.size() ){
          std::vector<unsigned> big( 2 * slot.size(), 0 );
          mask = big.size() - 1;
          for( unsigned j=0; j<=i; ++j ){
            size_t t = hash( data.data() + pos[j], pos[j+1] - pos[j] ) & mask;
            while( big[t] ) t = ( t + 1 ) & mask;
            big[t] = j + 1;
          }
          slot.swap( big );
        }
        return i;
      }
  };

  //! @brief Term of a constraint: its monomial, and the part of it in the variables that are not parameters
  struct t_term
  {
    t_key full, var;
    unsigned tordvar;
    bool par;
  };

  //! @brief Index of the variables and parameters in the monomials of the form t_key, and the reverse
  std::map<KEY,int,COMP> _VarNdx;
  std::vector<KEY> _NdxVar;

  //! @brief Multiplier/divider monomials in the order of _SetMonOp, their form t_key and their position
  std::vector<t_SMon const*> _Mul;
  std::vector<t_key> _MulKey;
  std::map<t_SMon const*,unsigned> _MulPos;

  //! @brief Position of each constraint of the search, and its terms with a nonzero coefficient
  std::map<unsigned,unsigned> _CtrPos;
  std::vector< std::vector<t_term> > _CtrTerm;

  //! @brief Existing monomials (_SetMon) and new monomials of the products, in the form t_key
  t_Keys _KeyMon, _KeyNew;

  //! @brief Products of a constraint with a multiplier or a divider, in the order of the multipliers then of the constraints -- those removed as combinations of other products left out: constraint, position of the multiplier, whether it is a division, and the new monomials it creates (those of product r are _ProdNew[_ProdPos[r]] to _ProdNew[_ProdPos[r+1]-1])
  std::vector<unsigned> _ProdCtr, _ProdMul;
  std::vector<bool> _ProdDiv;
  std::vector<size_t> _ProdPos;
  std::vector<unsigned> _ProdNew;

  //! @brief Whether some of the products are divisions
  bool _anydiv;

  //! @brief Start of the last search
  std::chrono::steady_clock::time_point _tstart;

  //! @brief Whether the last search has run past its time limit
  bool _overtime
    ()
    const
    { return std::chrono::duration<double>( std::chrono::steady_clock::now() - _tstart ).count() > options.TIMELIMIT; }

  //! @brief Form t_key of a monomial
  template <typename MON>
  t_key _key
    ( MON const& mon )
    const
    {
      t_key key;
      key.reserve( 2 * mon.expr.size() );
      for( auto const& [var,ord] : mon.expr ){
        key.push_back( _VarNdx.at( var ) );
        key.push_back( (int)ord );
      }
      return key;
    }

  //! @brief Extended monomial of a form t_key
  t_SMonExt _monkey
    ( t_Keys const& keys, unsigned const i )
    const
    {
      t_SMonExt mon;
      for( size_t k=keys.pos[i]; k<keys.pos[i+1]; k+=2 )
        mon.expr[_NdxVar[keys.data[k]]] = keys.data[k+1];
      return mon;
    }

  //! @brief Product (<a>sign</a> 1) or quotient (<a>sign</a> -1) <a>c</a> of monomial <a>a</a> by monomial <a>b</a>
  static void _keyop
    ( t_key const& a, t_key const& b, int const sign, t_key& c )
    {
      c.clear();
      size_t i = 0, j = 0;
      while( i < a.size() || j < b.size() ){
        if( j == b.size() || ( i < a.size() && a[i] < b[j] ) ){
          c.push_back( a[i] ); c.push_back( a[i+1] ); i += 2;
        }
        else if( i == a.size() || b[j] < a[i] ){
          c.push_back( b[j] ); c.push_back( sign * b[j+1] ); j += 2;
        }
        else{
          int const ord = a[i+1] + sign * b[j+1];
          if( ord ){ c.push_back( a[i] ); c.push_back( ord ); }
          i += 2; j += 2;
        }
      }
    }

  //! @brief Whether monomial <a>a</a> divides monomial <a>b</a>, both without negative exponent
  static bool _keydiv
    ( t_key const& a, t_key const& b )
    {
      size_t j = 0;
      for( size_t i=0; i<a.size(); i+=2 ){
        while( j < b.size() && b[j] < a[i] ) j += 2;
        if( j == b.size() || b[j] != a[i] || b[j+1] < a[i+1] ) return false;
      }
      return true;
    }

  //! @brief Release the products and their monomials, once the selected ones are built
  void _Prod_reset
    ()
    {
      _KeyMon.clear();
      _KeyNew.clear();
      std::vector<unsigned>().swap( _ProdCtr );
      std::vector<unsigned>().swap( _ProdMul );
      std::vector<bool>().swap( _ProdDiv );
      std::vector<size_t>().swap( _ProdPos );
      std::vector<unsigned>().swap( _ProdNew );
      std::vector< std::vector<t_term> >().swap( _CtrTerm );
      std::vector<t_key>().swap( _MulKey );
      std::vector<t_SMon const*>().swap( _Mul );
      _MulPos.clear();
      _CtrPos.clear();
      _anydiv = false;
    }

  //! @brief Set of original polynomial constraints multiplied or divided to obtain the reduction constraints
  std::set<unsigned> _ndxCtrUse;

  //! @brief whether the MIP solver has sent an exception
  bool _MIPexcpt;

  //! @brief whether all the products that can take part in a reduction constraint were passed to the elimination
  bool _exhaustive;

  //! @brief Whether the last search was stopped at the time limit
  bool _interrupted;

  //! @brief Order of the search in progress, then highest order completed by the last search
  unsigned _order;

  //! @brief Row operation of the elimination: <a>mul</a> times product <a>piv</a> subtracted from product <a>row</a>
  struct t_op{ unsigned row, piv; double mul; };

  //! @brief Sparse product: its nonzero coefficients by increasing column
  typedef std::vector< std::pair<unsigned,double> > t_row;

  //! @brief Gaussian elimination of the columns below <a>nnew</a> from the sparse rows <a>row</a>. A row that served as pivot is marked in <a>pivoted</a>; <a>mag</a> adds up the sizes of what was subtracted from each row; the row operations are appended to <a>ops</a>. Returns 0 when the elimination is complete, 1 if <a>stop</a> returns true in the course of it, and 2 if the rows come to hold more than <a>nnzmax</a> coefficients (no limit with 0)
  template <typename STOP>
  static int _eliminate
    ( std::vector<t_row>& row, unsigned const nnew, std::vector<unsigned> const& rank, double const tol,
      std::vector<bool>& pivoted, std::vector<double>& mag, std::vector<t_op>& ops, STOP const& stop,
      size_t const nnzmax=0 )
    {
      // Sparsity is kept by the choice of the pivots: the columns are taken by increasing number of
      // rows that hold them at the start, and the pivot of a column is the shortest of the rows whose
      // coefficient is within a factor 10 of the largest one -- the first in the order of rank in
      // case of ties --, so that the multipliers stay bounded. A column held by a single row costs
      // no operation
      double const PIVTHR = 0.1;
      unsigned const nrow = row.size();
      size_t nnz = 0;
      for( auto const& r : row ) nnz += r.size();
      std::vector< std::vector<unsigned> > colrow( nnew );
      for( unsigned r=0; r<nrow; ++r )
        for( auto const& [c,a] : row[r] )
          if( c < nnew ) colrow[c].push_back( r ); else break;
      std::vector<unsigned> colord( nnew );
      for( unsigned c=0; c<nnew; ++c ) colord[c] = c;
      std::stable_sort( colord.begin(), colord.end(),
        [&colrow]( unsigned const i, unsigned const j ){ return colrow[i].size() < colrow[j].size(); } );

      pivoted.assign( nrow, false );
      mag.assign( nrow, 1. );
      std::vector<unsigned> seen( nrow, nnew );
      std::vector< std::pair<unsigned,double> > cand;
      t_row work;
      auto const ltcol = []( std::pair<unsigned,double> const& e, unsigned const c ){ return e.first < c; };
      unsigned count = 0;
      for( unsigned const c : colord ){
        if( !( ++count % 64 ) && stop() ) return 1;
        if( nnzmax && nnz > nnzmax ) return 2;
        // rows that hold the column: the list may name a row twice, or one that lost its coefficient
        cand.clear();
        double amax = 0.;
        for( unsigned const r : colrow[c] ){
          if( pivoted[r] || seen[r] == c ) continue;
          seen[r] = c;
          auto it = std::lower_bound( row[r].begin(), row[r].end(), c, ltcol );
          if( it == row[r].end() || it->first != c ) continue;
          double const a = std::fabs( it->second );
          if( a <= tol * mag[r] ){ row[r].erase( it ); --nnz; continue; }
          cand.push_back( std::make_pair( r, it->second ) );
          if( a > amax ) amax = a;
        }
        std::vector<unsigned>().swap( colrow[c] );
        if( cand.empty() ) continue;
        unsigned ip = cand.size();
        for( unsigned i=0; i<cand.size(); ++i ){
          if( std::fabs( cand[i].second ) < PIVTHR * amax ) continue;
          if( ip == cand.size() ){ ip = i; continue; }
          unsigned const r = cand[i].first, p = cand[ip].first;
          if( row[r].size() < row[p].size() || ( row[r].size() == row[p].size() && rank[r] < rank[p] ) ) ip = i;
        }
        unsigned const p = cand[ip].first;
        double const ap = cand[ip].second;
        pivoted[p] = true;
        double pmax = 0.;
        for( auto const& [j,v] : row[p] ) if( std::fabs( v ) > pmax ) pmax = std::fabs( v );
        for( auto const& [r,a] : cand ){
          if( r == p ) continue;
          // row r less mul times row p: the two are merged, the column eliminated and the
          // coefficients that cancel left out; a new coefficient in a column to eliminate is recorded
          double const mul = a / ap;
          work.clear();
          auto ir = row[r].cbegin(), er = row[r].cend();
          auto ipv = row[p].cbegin(), ep = row[p].cend();
          while( ir != er || ipv != ep ){
            if( ipv == ep || ( ir != er && ir->first < ipv->first ) ){ work.push_back( *ir ); ++ir; continue; }
            if( ir == er || ipv->first < ir->first ){
              if( ipv->first != c ){
                work.push_back( std::make_pair( ipv->first, -mul * ipv->second ) );
                if( ipv->first < nnew ) colrow[ipv->first].push_back( r );
              }
              ++ipv; continue;
            }
            if( ir->first != c ){
              double const w = ir->second - mul * ipv->second;
              if( w != 0. ) work.push_back( std::make_pair( ir->first, w ) );
            }
            ++ir; ++ipv;
          }
          nnz += work.size();
          nnz -= row[r].size();
          row[r].assign( work.begin(), work.end() );
          mag[r] += std::fabs( mul ) * pmax;
          ops.push_back( { r, p, mul } );
        }
      }
      return 0;
    }


  //! @brief Products selected for the elimination: constraint and multiplier or divider monomial
  std::vector< std::pair< unsigned, t_SMon const* > > _SelMul, _SelDiv;

  //! @brief Set of monomials in MIP optimization model
  set_SMon _MIP_SetMon;

  //! @brief Dummy monomial storing partipating variables and their higest degrees in reduction problem
  t_SMon _VarDeg;

  //! @brief MIP model, solved with the solver selected in options.MIPSLV.SOLVER
  t_MIP _MIP;

  //! @brief map of binary variables for candidate multiplier monomials for each constraint
  std::map< std::pair< unsigned, t_SMon const* >, MIPVar, lt_CtrMon<COMP> > _MIP_CtrMul;

  //! @brief map of binary variables for candidate divider monomials for each constraint
  std::map< std::pair< unsigned, t_SMon const* >, MIPVar, lt_CtrMon<COMP> > _MIP_CtrDiv;

  //! @brief map of variables for new monomials from multiplication
  std::map< unsigned, MIPVar > _MIP_NewMul;

  //! @brief map of variables for new monomials from division
  std::map< unsigned, MIPVar > _MIP_NewDiv;

  //! @brief dense coefficient matrix for constraint reduction
  arma::mat _mat;

  //! @brief Coefficients of the new monomials in each product selected: column of the monomial and coefficient
  std::vector< std::vector< std::pair<unsigned,double> > > _coef;

  //! @brief right-hand side vector for constraint reduction
  std::vector< t_SPoly > _rhs;

  //! @brief Zero polynomial in the monomial basis, that of the products of monomials taken here -- whatever the default basis of the sparse polynomials (mc::SPoly::Options::BASIS)
  static t_SPoly _zero
    ()
    { return t_SPoly( typename t_SPoly::t_poly(), t_SPoly::Options::MONOM ); }

  //! @brief Reduction polynomial constraints
  std::vector< t_SPoly > _RedCtr;

  //! @brief sparse coefficient matrix for monomial elimination
  std::vector< std::map< t_SMon const*, double, lt_pSMon<COMP> > > _lhs;

  //! @brief Map of candidate monomials to variables for elimination
  std::map< t_SMon const*, unsigned, lt_pSMon<COMP> > _mapMonVar;

  //! @brief Map of variables for elimination to candidate monomials
  std::map< unsigned, t_SMon const* > _mapVarMon;

  //! @brief Map of variables with associated weights/priorities
  std::map<unsigned,double> _mapVarWeight;

  //! @brief Map of weights/priorities with associated variables
  std::multimap<double,unsigned> _mapWeightVar;

  //! @brief Set of eliminated monomials through exact linearization
  set_SMon _setMonElim;

  //! @brief Search at the order _order, with the reduction constraints of the lower orders in _RedCtr; returns false if it is not completed
  template <typename POL>
  bool _search_order
    ( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
      std::vector<t_SMon> const& lead, std::map<unsigned,unsigned>& ctrdeg, std::map<unsigned,unsigned>& ctrnlead );

  //! @brief Select the products passed to the elimination: all those that can take part in a reduction constraint if <a>tryall</a> and they are no more than options.ALLMAX, else a selection of them
  void _select
    ( std::set<unsigned> const& ndxSPol, bool const tryall );

  //! @brief Select the products through the graph of products and new monomials: all of them but those with a new monomial found in no other product if <a>all</a>, else by maximum matching
  void _graph_select
    ( std::set<unsigned> const& ndxSPol, bool const all );

  //! @brief Optimize for maximal reduction constraints
  void _MIP_optimize
    ( std::set<unsigned> const& ndxSPol );

  //! @brief Solve MIP optimization model for reduction constraint search
  void _MIP_solve
    ();

  //! @brief Encode MIP optimization model for reduction constraint search
  void _MIP_encode
    ( std::set<unsigned> const& ndxSPol );

  //! @brief Display MIP optimal solution for reduction constraint search
  void _MIP_display
    ();

  //! @brief Reset MIP optimization model for reduction constraint search
  void _MIP_reset
    ();

  //! @brief Retrieve value of MIP variable after solve
  double _MIP_getval
    ( MIPVar const& v ) const
    { return _MIP.get_variable( v ); }

  //! @brief Reset the reduction constraints
  void _Reduc_reset
    ();

  //! @brief Reset the elimination variables
  void _Elim_reset
    ();

  //! @brief Search for exact linearization for monomials participating in the sparse polynomials in array <a>pSPol</a>
  template <typename POL>
  unsigned _search_linearizations
    ( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const );

public:

  //! @brief Default Constructor
  SRed
    ()
    : _anydiv(false), _MIPexcpt(false), _exhaustive(false), _interrupted(false), _order(0), _nord(0), _nvar(0),
      _nmon(0), _posord(nullptr), _expmon(nullptr), _binom(nullptr)
    {}

  //! @brief Destructor
  virtual ~SRed
    ()
    {
      _cleanmon();
    }

  //! @brief Release the MIP model and solver (e.g. its licence); safe to call before
  //!        destruction to control teardown order relative to other objects using the solver
  void release_mip
    ()
    { _MIP.release(); }

  //! @brief Whether the last search of reduction constraints could not solve its MIP model (with options.SELECT=MIP)
  bool mip_failed
    ()
    const
    { return _MIPexcpt; }

  //! @brief Whether the last search was exhaustive at its highest order: all the products that can take part in a reduction constraint were passed to the elimination (see options.ALLMAX, options.FILLMAX), so no reduction constraint of this order is missed unless the elimination itself loses it to rounding
  bool exhaustive
    ()
    const
    { return _exhaustive; }

  //! @brief Whether the last search was stopped because it took longer than options.TIMELIMIT: it then returns the reduction constraints of the orders it has completed (see order)
  bool interrupted
    ()
    const
    { return _interrupted; }

  //! @brief Highest order completed by the last search: options.ORDER, or a lower one if the number of products exceeded options.PRODMAX or if the search was stopped at the time limit -- 0 if no order was completed
  unsigned order
    ()
    const
    { return _order; }

  //! @brief Declare the variables <a>Par</a> as parameters, in place of any declared before: they are treated like coefficients, so that the reduction constraints hold for all their values (a monomial stands for its part in the other variables; parameters are neither multipliers nor dividers; terms cancel only if they hold the same parameters). Call without argument for no parameter. To be set before set_monomials and search_reductions
  void set_parameter
    ( set_SVar const& Par=set_SVar() )
    { _SetPar = Par; }

  //! @brief Return set of parameters
  set_SVar const& SetPar
    ()
    const
    { return _SetPar; }

  //! @brief Process the sparse polynomials in array <a>pSPol</a> indexed by <a>ndxSPol</a> to extract their participating monomials
  template <typename POL>
  void set_monomials
    ( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
      bool const APPEND=false );

  //! @brief Process the <a>nSPol</a> sparse polynomials in array <a>pSPol</a> to extract their participating monomials
  template <typename POL>
  void set_monomials
    ( unsigned const nSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
      bool const APPEND=false );

  //! @brief Process the sparse polynomials <a>SPol</a> to extract their participating monomials
  template <typename POL>
  void set_monomials
    ( POL const& SPol, map_SPoly const& (POL::*mapmon)() const,
      bool const APPEND=false );

  //! @brief Search for reduction constraints based on the sparse polynomials in array <a>pSPol</a> indexed by <a>ndxSPol</a>. Returns the number of linearized monomials with <a>LINEARIZE</a>, else the number of reduction constraints
  template <typename POL>
  unsigned search_reductions
    ( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
      bool const LINEARIZE=true );

  //! @brief Search for reduction constraints based on the <a>nSPol</a >sparse polynomials in array <a>pSPol</a>
  template <typename POL>
  unsigned search_reductions
    ( unsigned const nSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
      bool const LINEARIZE=true );

  //! @brief Return reduction polynomial constraints
  std::vector<t_SPoly> const& RedCtr
    ()
    const
    { return _RedCtr; }

  //! @brief Return set of eliminated monomials through exact linearization
  set_SMon const& ElimMon
    ()
    { return _setMonElim; }

  //! @brief Return positions of the polynomial constraints that were multiplied or divided to obtain the reduction constraints. Their monomials are never eliminated, and they should be left as they are when the eliminated monomials are replaced by variables
  std::set<unsigned> const& UsedCtr
    ()
    const
    { return _ndxCtrUse; }

private:

  //! @brief Whether monomial <a>mon</a> holds a parameter
  bool _haspar
    ( t_SMon const& mon )
    const
    {
      if( _SetPar.empty() ) return false;
      for( auto const& [var,ord] : mon.expr )
        if( _SetPar.count( var ) ) return true;
      return false;
    }

  //! @brief Part of monomial <a>mon</a> in the variables that are not parameters
  t_SMon _varmon
    ( t_SMon const& mon )
    const
    {
      if( !_haspar( mon ) ) return mon;
      t_SMon varmon;
      for( auto const& [var,ord] : mon.expr ){
        if( _SetPar.count( var ) ) continue;
        varmon.expr[var] = ord;
        varmon.tord += ord;
      }
      return varmon;
    }

  //! @brief Whether the constraints may be divided by monomial <a>mon</a>: divisions are enabled and none of its variables is excluded from the dividers
  bool _divok
    ( t_SMon const& mon )
    const
    {
      if( options.NODIV ) return false;
      for( auto const& [var,ord] : mon.expr )
        if( options.NODIVVAR.count( var ) ) return false;
      return true;
    }

  //! @brief Order of reduction
  unsigned _nord;

  //! @brief Number of variables
  unsigned _nvar;

  //! @brief Total number of monomial candidates
  t_size _nmon;

  //! @brief Positions of first monomial term of order <tt>iord=1,...,_nord</tt>
  t_size *_posord;

  //! @brief Variable exponents of monomial terms. The exponent for variable <tt>ivar</tt> in monomial term <tt>imon</tt> is at location <tt>imon*_nvar+ivar</tt>.
  unsigned *_expmon;

  //! @brief Array of <tt>(_nvar+_nord-1)*(_nord+1)</tt> contining binomial coefficients
  t_size *_binom;

  //! @brief Maximum binomial coefficients in array _binom
  std::pair<unsigned, unsigned> _binom_size;

  //! @brief Set reduction order and internal arrays
  void _sizemon
    ();

  //! @brief Clean up internal arrays
  void _cleanmon
    ();

  //! @brief Populate array <tt>_posord</tt> up to order <tt>nord</tt>
  void _set_posord
    ();

  //! @brief Populate array <tt>_expmon</tt> up to order <tt>nord</tt>
  void _set_expmon
    ();

  //! @brief Generate variable exponents <tt>iexp</tt> for subsequent monomial order <tt>iord</tt>
  void _next_expmon
    ( unsigned *iexp, const unsigned iord )
    const;

  //! @brief Get index of monomial term with variable exponents <tt>iexp</tt> in <tt>1,...,_nmon</tt>
  t_size _loc_expmon
    ( const unsigned *iexp )
    const;
    
  //! @brief Populate array <tt>_binom</tt> with binomial coefficients up to order <tt>nord</tt>
  void _set_binom
    ();

  //! @brief Get binomial coefficient \f$\left(\stackrel{n}{k}\right)\f$
  t_size _get_binom
    ( const unsigned n, const unsigned k )
    const;

  //! @brief Get matrix rank from singular value array
  unsigned _rank
    ( arma::vec const& sv )
    const;
};

//template <typename KEY, typename COMP>
//inline typename SRed<KEY,COMP>::Options SRed<KEY,COMP>::options;


////////////////////////////////////////////////////////////////////////


template <typename KEY, typename COMP>
template <typename POL >
inline 
void
SRed<KEY,COMP>::set_monomials
( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
  bool const APPEND )
{
  if( !APPEND ) _SetMon.clear();
  for( unsigned const& i : ndxSPol )
    set_monomials( pSPol[i], mapmon, true );
}

template <typename KEY, typename COMP>
template <typename POL >
inline 
void
SRed<KEY,COMP>::set_monomials
( unsigned const nSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
  bool const APPEND )
{
  if( !APPEND ) _SetMon.clear();
  for( unsigned i=0; i<nSPol; ++i )
    set_monomials( pSPol[i], mapmon, true );
}

template <typename KEY, typename COMP>
template <typename POL >
inline 
void
SRed<KEY,COMP>::set_monomials
( POL const& SPol, map_SPoly const& (POL::*mapmon)() const,
  bool const APPEND )
{
  if( !APPEND ) _SetMon.clear();
  for( auto const& [mon,coef] : (SPol.*mapmon)() ){
    // with parameters, a monomial stands for its part in the other variables
    if( !_haspar( mon ) ){
      if( mon.tord > 1 ) _SetMon.insert( mon );
      continue;
    }
    t_SMon const varmon = _varmon( mon );
    if( varmon.tord > 1 ) _SetMon.insert( varmon );
  }
}

template <typename KEY, typename COMP>
template <typename POL >
inline 
unsigned
SRed<KEY,COMP>::search_reductions
( unsigned const nSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
  bool const LINEARIZE )
{
  std::set<unsigned> ndxSPol;
  for( unsigned i=0; i<nSPol; ++i ) ndxSPol.insert(i);
  return search_reductions( ndxSPol, pSPol, mapmon, LINEARIZE );
}

template <typename KEY, typename COMP>
template <typename POL >
inline 
unsigned
SRed<KEY,COMP>::search_reductions
( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
  bool const LINEARIZE )
{
  _Reduc_reset();
  _interrupted = false;
  _order = options.ORDER;
  if( ndxSPol.empty() ) return 0;
#ifdef CANON__SRED_DEBUG
  for( auto const& i : ndxSPol )
    std::cout << "pSPol[" << i << "]: " << pSPol[i] << std::endl;
#endif
  
  // Keep track of participating variables in reduction problem
  _VarDeg.expr.clear();
  _VarDeg.tord = 0;
  for( auto const& mon : _SetMon )
    _VarDeg.hull( mon ); 
  for( auto const& i : ndxSPol )
    for( auto const& [mon,coef] : (pSPol[i].*mapmon)() ){
      if( coef == 0. ) continue;
      if( _haspar( mon ) ) _VarDeg.hull( _varmon( mon ) ); // parameters are neither multipliers nor dividers
      else                 _VarDeg.hull( mon );
    }
  _SetVar.clear();
  for( auto const& [var,ord] : _VarDeg.expr )
    _SetVar.insert( var );
  // No variable in any polynomial -- constraints that the substitution of fixed variables has left
  // as constants: nothing to multiply them by
  if( _SetVar.empty() ) return 0;

  // Order of the search: the highest one, up to options.ORDER, whose products -- the constraints
  // times the monomials of degree 1 up to the order -- are no more than options.PRODMAX
  _tstart = std::chrono::steady_clock::now();
  _exhaustive = false;
  _order = 0;
  unsigned ordmax = 0;
  double nmul = 1.;
  for( unsigned ord=1; ord<=options.ORDER; ++ord ){
    nmul *= double( _SetVar.size() + ord ) / double( ord );
    if( options.PRODMAX && ( nmul - 1. ) * ndxSPol.size() > options.PRODMAX ) break;
    ordmax = ord;
  }
  if( !ordmax ) return 0;

  // Leading monomials for the pruning of each constraint: those of an echelon form, over the
  // monomials, of the constraints before it (largest monomial first, so they are all different)
  std::map<unsigned,unsigned> ctrdeg, ctrnlead;
  std::vector<t_SMon> lead;
  if( options.PRUNE ){
    std::vector<map_SPoly> echelon;
    for( auto const& i : ndxSPol ){
      ctrdeg[i] = 0;
      ctrnlead[i] = lead.size();
      map_SPoly pol;
      double scal = 0.;
      bool ctrpar = false;
      for( auto const& [mon,coef] : (pSPol[i].*mapmon)() ){
        if( coef == 0. ) continue;
        if( _haspar( mon ) ){ ctrpar = true; break; }
        if( mon.tord > ctrdeg[i] ) ctrdeg[i] = mon.tord;
        if( std::fabs( coef ) > scal ) scal = std::fabs( coef );
        pol[mon] = coef;
      }
      // The identities used for pruning involve products by the monomials of both constraints,
      // which are not in the pool if they hold parameters: a constraint with parameters is not
      // pruned, and is not used to prune the constraints after it
      if( ctrpar ){
        ctrnlead[i] = 0;
        continue;
      }
      if( pol.empty() ) continue;
      for( auto& [mon,coef] : pol ) coef /= scal;
      for( unsigned b=0; b<lead.size(); ++b ){
        auto itpiv = pol.find( lead[b] );
        if( itpiv == pol.end() ) continue;
        double const mul = itpiv->second / echelon[b].at( lead[b] );
        for( auto const& [mon,coef] : echelon[b] ) pol[mon] -= mul * coef;
        pol.erase( lead[b] );
      }
      for( auto it=pol.begin(); it!=pol.end(); )
        if( std::fabs( it->second ) <= options.RKRTOL ) it = pol.erase( it ); else ++it;
      if( pol.empty() ) continue;
      lead.push_back( pol.crbegin()->first );
      echelon.push_back( pol );
    }
  }

  // The orders are searched in turn, each with the reduction constraints of the lower orders among
  // the polynomials that are already known: a search at order k returns those of order k-1, and
  // what the products by the monomials of degree k add to them. A search of the highest order
  // alone may return fewer: its candidates are combinations of many more products, in which what
  // is new can be too small a part to be told from rounding errors. If a search is not completed
  // within the time limit, the reduction constraints of the lower orders are returned
  for( unsigned ord=1; ord<=ordmax; ++ord ){
    _order = ord;
    if( _search_order( ndxSPol, pSPol, mapmon, lead, ctrdeg, ctrnlead ) ) continue;
    _order = ord - 1;
    if( _MIPexcpt ){
      _RedCtr.clear();
      _ndxCtrUse.clear();
      return 0;
    }
    break;
  }

  // Search linearization variables
  return( LINEARIZE? _search_linearizations( ndxSPol, pSPol, mapmon ): _RedCtr.size() );
}

template <typename KEY, typename COMP>
template <typename POL >
inline
bool
SRed<KEY,COMP>::_search_order
( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const,
  std::vector<t_SMon> const& lead, std::map<unsigned,unsigned>& ctrdeg, std::map<unsigned,unsigned>& ctrnlead )
{
  auto const overtime = [this](){ return _overtime(); };
  unsigned const nred0 = _RedCtr.size();
  std::set<unsigned> const ctruse0 = _ndxCtrUse;
  _SetMonOp.clear();
  _SelMul.clear();
  _SelDiv.clear();
  _rhs.clear();
  _coef.clear();
  _Prod_reset();

  // Generate set of multiplier/divider monomials
  _sizemon();

  // Multiplier/divider monomials
  for( t_size k=0; k<_nmon; ++k ){
    t_SMon kmon;
    unsigned j = 0;
    for( auto const& var : _SetVar ){
      unsigned const& exp = _expmon[ k*_nvar+(j++) ];
      if( !exp ) continue;
      kmon.expr[var] = exp;
      kmon.tord += exp;
    }
    if( kmon.tord ) _SetMonOp.insert( kmon );
  }

  // The products are enumerated with the monomials as lists of variable indices and exponents
  // (t_key) -- the variables then the parameters, in their order -- and the new monomials numbered
  // through a hash table: a product only costs the few operations on integers that its terms take
  _VarNdx.clear();
  _NdxVar.clear();
  {
    set_SVar all( _SetVar );
    all.insert( _SetPar.begin(), _SetPar.end() );
    for( auto const& var : all ){
      _VarNdx.insert( std::make_pair( var, (int)_NdxVar.size() ) );
      _NdxVar.push_back( var );
    }
  }
  for( auto const& mon : _SetMon ) _KeyMon.enter( _key( mon ) );
  for( auto const& mon : _SetMonOp ){
    _MulPos.insert( std::make_pair( &mon, (unsigned)_Mul.size() ) );
    _Mul.push_back( &mon );
    _MulKey.push_back( _key( mon ) );
  }
  for( auto const& i : ndxSPol ){
    _CtrPos.insert( std::make_pair( i, (unsigned)_CtrTerm.size() ) );
    _CtrTerm.push_back( std::vector<t_term>() );
    for( auto const& [mon,coef] : (pSPol[i].*mapmon)() ){
      if( coef == 0. ) continue;
      // with parameters, a term is new if its part in the other variables is
      t_term term;
      term.par  = _haspar( mon );
      term.full = _key( mon );
      t_SMon const monvar = ( term.par? _varmon( mon ): mon );
      term.var  = ( term.par? _key( monvar ): term.full );
      term.tordvar = monvar.tord;
      _CtrTerm.back().push_back( term );
    }
  }
  std::vector<t_key> leadkey;
  for( auto const& mon : lead ) leadkey.push_back( _key( mon ) );

  // New monomials of each product of a constraint with a multiplier or divider, the multipliers in
  // their order and the constraints in theirs
  _anydiv = false;
  t_key key;
  std::vector<unsigned> divlead;
  for( unsigned km=0; km<_Mul.size(); ++km ){
    if( overtime() ){
      _interrupted = true;
      _Prod_reset();
      return false;
    }
    t_SMon const& kmon = *_Mul[km];
    t_key const& kkey = _MulKey[km];
    bool const divok = _divok( kmon );
#ifdef CANON__SRED_DEBUG
    std::cout << "kmon: " << kmon.display(0) << std::endl;
#endif
    // Pruning: with g in the span of the constraints before f_i and kmon = h*lm(g), the identity
    // h*g*f_i = h*f_i*g gives kmon*f_i = -h*(g-lm(g))*f_i + h*f_i*g, a combination of products of
    // f_i by smaller multipliers and of products of the constraints before f_i by the monomials
    // of h*f_i, which are in the pool if their degree is within the order. This product adds
    // nothing to the span of the others and of the constraints: it is removed. The leading
    // monomials that divide the multiplier are found once for all the constraints
    divlead.clear();
    for( unsigned b=0; b<lead.size(); ++b )
      if( lead[b].tord && _keydiv( leadkey[b], kkey ) ) divlead.push_back( b );

    unsigned ic = 0;
    for( auto const& i : ndxSPol ){
      std::vector<t_term> const& terms = _CtrTerm[ic++];
      bool skipmul = false;
      if( options.PRUNE )
        for( unsigned const b : divlead ){
          if( b >= ctrnlead[i] ) break;
          if( kmon.tord + ctrdeg[i] <= _order + lead[b].tord ){ skipmul = true; break; }
        }

      // Multiplication: a term is new if it is not present and has order greater than one
      if( !skipmul ){
        _ProdCtr.push_back( i ); _ProdMul.push_back( km ); _ProdDiv.push_back( false );
        _ProdPos.push_back( _ProdNew.size() );
        for( auto const& term : terms ){
          if( term.tordvar + kmon.tord <= 1 ) continue;
          _keyop( term.var, kkey, 1, key );
          if( _KeyMon.find( key ) != _KeyMon.size() ) continue;
          if( term.par ) _keyop( term.full, kkey, 1, key );
          _ProdNew.push_back( _KeyNew.enter( key ) );
        }
      }

      // Division: a term is new if the divider does not divide it, or if the quotient is not
      // present and has order greater than one
      if( !divok ) continue;
      _anydiv = true;
      _ProdCtr.push_back( i ); _ProdMul.push_back( km ); _ProdDiv.push_back( true );
      _ProdPos.push_back( _ProdNew.size() );
      for( auto const& term : terms ){
        if( _keydiv( kkey, term.var ) ){
          if( term.tordvar <= kmon.tord + 1 ) continue;
          _keyop( term.var, kkey, -1, key );
          if( _KeyMon.find( key ) != _KeyMon.size() ) continue;
        }
        _keyop( term.full, kkey, -1, key );
        _ProdNew.push_back( _KeyNew.enter( key ) );
      }
    }
  }
  _ProdPos.push_back( _ProdNew.size() );

  // The products are selected, their rows built and the new monomials eliminated: with all the
  // products that can take part in a reduction constraint first, if they are no more than
  // options.ALLMAX, then with a selection of them if that elimination fills in too much
  double const tol = options.RKRTOL;
  std::vector<unsigned> rowctr, active;
  std::map< t_SMon, unsigned, lt_SMon<COMP> > colmon;
  std::vector<map_SPoly> ctrpol;
  std::vector<t_row> row;
  std::vector<bool> pivoted;
  std::vector<double> mag;
  std::vector<t_op> ops;
  unsigned nrow = 0, nnew = 0, nexi = 0;
  for( bool tryall=true; ; tryall=false ){
    // Select the products: no reduction constraint if the MIP model could not be solved
    _select( ndxSPol, tryall );
    if( _MIPexcpt ){
      _Prod_reset();
      return false;
    }
    if( _interrupted || overtime() ){
      _interrupted = true;
      _SelMul.clear();
      _SelDiv.clear();
      _Prod_reset();
      return false;
    }

    // Rows of the selected products: their new monomials, numbered as they come, and their
    // polynomial in the existing ones
    rowctr.clear();
    _rhs.clear();
    _coef.clear();
    std::vector<unsigned> roword, newcol( _KeyNew.size(), UINT_MAX );
    unsigned nnewcol = 0;
    for( int div=0; div<2; ++div ){
      for( auto const& [ctr,monop] : ( div? _SelDiv: _SelMul ) ){
        rowctr.push_back( ctr );
        roword.push_back( monop->tord );
        _rhs.push_back( _zero() );
        _coef.push_back( std::vector< std::pair<unsigned,double> >() );
        t_key const& kkey = _MulKey[_MulPos.at( monop )];
        auto iterm = _CtrTerm[_CtrPos.at( ctr )].cbegin();
        for( auto const& [mon,coef] : (pSPol[ctr].*mapmon)() ){
          if( coef == 0. ) continue;
          _keyop( (iterm++)->full, kkey, div? -1: 1, key );
          unsigned const inew = _KeyNew.find( key );
          if( inew == _KeyNew.size() ){
            if( div ) _rhs.back() += std::make_pair( mon - *monop, coef );
            else      _rhs.back() += std::make_pair( mon + *monop, coef );
            continue;
          }
          if( newcol[inew] == UINT_MAX ) newcol[inew] = nnewcol++;
          _coef.back().push_back( std::make_pair( newcol[inew], coef ) );
        }
      }
    }

#ifdef CANON__SRED_DEBUG
    unsigned irhs = 0;
    for( auto const& pol : _rhs )
      std::cout << "_rhs[" << irhs++ << "]: " << pol << std::endl;
    for( unsigned inew=0; inew<_KeyNew.size(); ++inew )
      if( newcol[inew] != UINT_MAX )
        std::cout << "_new[" << _monkey( _KeyNew, inew ).display(0) << "]: " << newcol[inew] << std::endl;
#endif
    std::vector<unsigned>().swap( newcol );

    // The selected products, scaled, are the sparse rows of a matrix over the new monomials first,
    // then the existing ones: a product holds a few monomials only, whatever the number of products.
    // The products are ordered by increasing multiplier degree, so the reduction constraints of
    // lowest order come first
    nrow = _rhs.size();
    nnew = nnewcol;
    colmon.clear();
    for( unsigned irow=0; irow<nrow; ++irow ){
      double scal = 0.;
      for( auto const& [mon,coef] : (pSPol[rowctr[irow]].*mapmon)() )
        if( std::fabs( coef ) > scal ) scal = std::fabs( coef );
      if( scal == 0. ) scal = 1.;
      for( auto& [monnew,coef] : _coef[irow] ) coef /= scal;
      _rhs[irow] /= scal;
      for( auto const& [mon,coef] : _rhs[irow].mapmon() )
        if( coef != 0. ) colmon.insert( std::make_pair( mon, colmon.size() ) );
    }
    ctrpol.clear();
    for( auto const& i : ndxSPol ){
      double scal = 0.;
      for( auto const& [mon,coef] : (pSPol[i].*mapmon)() )
        if( std::fabs( coef ) > scal ) scal = std::fabs( coef );
      if( scal == 0. ) continue;
      ctrpol.push_back( map_SPoly() );
      for( auto const& [mon,coef] : (pSPol[i].*mapmon)() ){
        if( coef == 0. ) continue;
        ctrpol.back()[mon] = coef / scal;
        colmon.insert( std::make_pair( mon, colmon.size() ) );
      }
    }
    // the reduction constraints of the lower orders are known too
    for( auto const& red : _RedCtr )
      for( auto const& [mon,coef] : red.mapmon() )
        if( coef != 0. ) colmon.insert( std::make_pair( mon, colmon.size() ) );
    nexi = colmon.size();
    row.assign( nrow, t_row() );
    size_t nnz = 0;
    for( unsigned irow=0; irow<nrow; ++irow ){
      row[irow].reserve( _coef[irow].size() + _rhs[irow].mapmon().size() );
      for( auto const& [col,coef] : _coef[irow] )
        row[irow].push_back( std::make_pair( col, coef ) );
      for( auto const& [mon,coef] : _rhs[irow].mapmon() )
        if( coef != 0. ) row[irow].push_back( std::make_pair( nnew + colmon[mon], coef ) );
      std::sort( row[irow].begin(), row[irow].end() );
      nnz += row[irow].size();
    }
    active.resize( nrow );
    std::vector<unsigned> rank( nrow );
    for( unsigned irow=0; irow<nrow; ++irow ) active[irow] = irow;
    std::stable_sort( active.begin(), active.end(),
      [&roword]( unsigned const i, unsigned const j ){ return roword[i] < roword[j]; } );
    for( unsigned k=0; k<nrow; ++k ) rank[active[k]] = k;

    // Gaussian elimination of the new monomials, one at a time, on the sparse rows. mag[r] adds up
    // the sizes of what was subtracted from product r: coefficients below RKRTOL*mag[r] are taken as
    // zero. The row operations are recorded. With all the products, the elimination is given up if
    // the rows fill in beyond options.FILLMAX times their coefficients, for a selection of them
    ops.clear();
    int const stat = _eliminate( row, nnew, rank, tol, pivoted, mag, ops, overtime,
                                 _exhaustive && options.FILLMAX > 0.? 1 + (size_t)( options.FILLMAX * nnz ): 0 );
    if( stat == 1 ){
      _interrupted = true;
      _Prod_reset();
      return false;
    }
    if( !stat ) break;
    _exhaustive = false;
  }
  _Prod_reset();

  // Orthonormal basis, over the existing monomials, of the polynomials that are already known:
  // the constraints themselves, then the reduction constraints as they are found. A constraint
  // enters the basis if it stands out of the span of the others by more than tolind. A reduction
  // constraint must stand out by much more, tolnew: a combination that differs from the known
  // polynomials by rounding errors only is not a new one, and as an equality in a relaxation it
  // would contradict them
  double const tolind = 1e2 * tol, tolnew = std::sqrt( tol ), tolres = 1e-3 * tol;
  std::vector<arma::vec> basis;
  auto remainder = [&basis]( arma::vec v ){
    double const nrm = arma::norm( v );
    if( nrm == 0. ) return v;
    v /= nrm;
    for( int pass=0; pass<2; ++pass )
      for( auto const& q : basis ) v -= arma::dot( q, v ) * q;
    return v;
  };
  auto append_if_independent = [&]( arma::vec const& v, double const thres ){
    arma::vec const w = remainder( v );
    double const nrm = arma::norm( w );
    if( nrm <= thres ) return false;
    basis.push_back( w / nrm );
    return true;
  };
  for( auto const& pol : ctrpol ){
    arma::vec v( nexi, arma::fill::zeros );
    for( auto const& [mon,coef] : pol ) v( colmon[mon] ) = coef;
    append_if_independent( v, tolind );
  }
  for( auto const& red : _RedCtr ){
    arma::vec v( nexi, arma::fill::zeros );
    for( auto const& [mon,coef] : red.mapmon() )
      if( coef != 0. ) v( colmon[mon] ) = coef;
    append_if_independent( v, tolind );
  }

  // A product left without pivot is a combination of products without any new monomial: a
  // candidate reduction constraint. If it does not vanish and is not in the span of the basis,
  // the multipliers of the products are recovered by replaying the row operations backwards and
  // the combination is computed anew from the products. It is retained if the new monomials
  // cancel in it to rounding errors -- to within tolres of the sum of the magnitudes of the
  // multipliers, the coefficients of a product being no larger than 1 -- and if it stands out of
  // the span of the basis
  std::vector<double> y( nrow );
  for( unsigned const r : active ){
    if( !nexi ) break;
    if( pivoted[r] ) continue;
    arma::vec b( nexi, arma::fill::zeros );
    for( auto const& [col,coef] : row[r] )
      if( col >= nnew ) b( col - nnew ) = coef;
    if( arma::abs( b ).max() <= tol * mag[r] ) continue;
    if( arma::norm( remainder( b ) ) <= tolnew ) continue;
    if( overtime() ){
      _RedCtr.resize( nred0, _zero() );
      _ndxCtrUse = ctruse0;
      _interrupted = true;
      return false;
    }

    std::fill( y.begin(), y.end(), 0. );
    y[r] = 1.;
    for( auto it=ops.crbegin(); it!=ops.crend(); ++it )
      if( y[it->row] != 0. ) y[it->piv] -= it->mul * y[it->row];
    std::map<unsigned,double> resnew;
    arma::vec v( nexi, arma::fill::zeros );
    double ysum = 0., ymax = 0.;
    for( unsigned k=0; k<nrow; ++k ){
      if( y[k] == 0. ) continue;
      ysum += std::fabs( y[k] );
      if( std::fabs( y[k] ) > ymax ) ymax = std::fabs( y[k] );
      for( auto const& [monnew,coef] : _coef[k] ) resnew[monnew] += y[k] * coef;
      for( auto const& [mon,coef] : _rhs[k].mapmon() )
        if( coef != 0. ) v( colmon[mon] ) += y[k] * coef;
    }
    double resmax = 0.;
    for( auto const& [monnew,coef] : resnew )
      if( std::fabs( coef ) > resmax ) resmax = std::fabs( coef );
    double const cmax = arma::abs( v ).max();
    if( resmax > tolres * ysum || cmax <= tolind * ysum ) continue;
    v /= cmax;
    if( !append_if_independent( v, tolnew ) ) continue;

    t_SPoly red( _zero() );
    for( auto const& [mon,col] : colmon )
      if( std::fabs( v(col) ) > tol ) red += std::make_pair( mon, v(col) );
    red.clean( 0. );
    _RedCtr.push_back( red );
    for( unsigned k=0; k<nrow; ++k )
      if( std::fabs( y[k] ) > tol * ymax ) _ndxCtrUse.insert( rowctr[k] );
  }

  return true;
}

template <typename KEY, typename COMP>
template <typename POL >
inline 
unsigned
SRed<KEY,COMP>::_search_linearizations
( std::set<unsigned> const& ndxSPol, POL const* pSPol, map_SPoly const& (POL::*mapmon)() const )
{
  _Elim_reset();
  //if( _ndxCtrUse.empty() && _RedCtr.empty() ) return 0;
  if( _RedCtr.empty() ) return 0;

  // Coefficient matrix and right-hand-side vector holding the linearized constraints
  // Process original polynomial constraints
  unsigned nvar = 0, nrhs = 0;
/*
  for( auto const& ictr : ndxSPol ){
  //for( auto const& ictr : _ndxCtrUse ){
    if( (pSPol[ictr].*mapmon)().rbegin()->first.tord < 2 ) continue;
    nrhs++;
    _lhs.push_back( std::map<t_SMon const*,double,lt_pSMon<COMP>>() );
    for( auto const& [mon,coef] : (pSPol[ictr].*mapmon)() ){
      if( coef == 0. || mon.tord < 2 )
        continue; // exclude zero, constant and linear terms from elimination
      auto const& [itmon,ins] = _mapMonVar.insert( std::make_pair( &mon, nvar ) );
      if( ins ){
        _mapVarMon.insert( std::make_pair( nvar, &mon ) );
        _mapVarWeight[nvar] = 1;
        nvar++;
      }
      else{
        _mapVarWeight[itmon->second]++;
      }
      _lhs.back().insert( std::make_pair( itmon->first, coef ) );
    }
  }
*/
  // The monomials of the constraints that were multiplied or divided to obtain the reduction
  // constraints stay: with one of them replaced by a variable, such a constraint would no longer
  // be enforced, and the reduction constraints do not enforce it for all values of the multiplier
  set_SMon MonUse;
  for( auto const& ictr : _ndxCtrUse )
    for( auto const& [mon,coef] : (pSPol[ictr].*mapmon)() ){
      if( coef == 0. ) continue;
      if( !_haspar( mon ) ){
        if( mon.tord > 1 ) MonUse.insert( mon );
        continue;
      }
      t_SMon const varmon = _varmon( mon );
      if( varmon.tord > 1 ) MonUse.insert( varmon );
    }
  // With parameters, so do the monomials whose coefficient holds a parameter in a reduction
  // constraint: the linearized monomials are implied if their columns in the coefficient matrix
  // are independent, which must hold for all the values of the parameters
  if( !_SetPar.empty() )
    for( auto const& red : _RedCtr )
      for( auto const& [mon,coef] : red.mapmon() ){
        if( coef == 0. || !_haspar( mon ) ) continue;
        t_SMon const varmon = _varmon( mon );
        if( varmon.tord > 1 ) MonUse.insert( varmon );
      }

  // Process reduction polynomial constraints
  for( unsigned ired=0; ired<_RedCtr.size(); ++ired ){
    if( _RedCtr[ired].mapmon().rbegin()->first.tord < 2 ) continue;
    nrhs++;
    _lhs.push_back( std::map<t_SMon const*,double,lt_pSMon<COMP>>() );
    for( auto const& [mon,coef] : _RedCtr[ired].mapmon() ){
      if( coef == 0. || mon.tord < 2 || _haspar( mon ) || MonUse.count( mon ) )
        continue; // exclude zero, constant and linear terms from elimination, and those in use
      auto const& [itmon,ins] = _mapMonVar.insert( std::make_pair( &mon, nvar ) );
      if( ins ){
        _mapVarMon.insert( std::make_pair( nvar, &mon ) );
        _mapVarWeight[nvar] = 1;
        nvar++;
      }
      else{
        _mapVarWeight[itmon->second]++;
      }
      _lhs.back().insert( std::make_pair( itmon->first, coef ) );
    }
  }
#ifdef CANON__SRED_DEBUG
  for( auto const& [mon,ndx] : _mapMonVar )
    std::cout << "_mapMonVar[" << mon->display(0) << "]: " << ndx << std::endl;
#endif

  // Terminate if size zero
  if( !nrhs || !nvar ) return 0;

  // Priority to the monomials of highest degree, then found in most reduction constraints
  if( options.LINPRIO == Options::DEGREE )
    for( auto& [var,wei] : _mapVarWeight )
      wei += _mapVarMon[var]->tord * ( _RedCtr.size() + 1. );

  // Map of variable weights
  for( auto const& [var,wei] : _mapVarWeight ){
    _mapWeightVar.insert( std::make_pair( wei, var ) );
#ifdef CANON__SRED_DEBUG
    std::cout << "_mapWeightVar[" << var << "]: " << wei << std::endl;
#endif
  }

  // Perform SVD of coefficient matrix
  _mat.zeros( nrhs, nvar );
  for( unsigned irow=0; irow<_lhs.size(); ++irow )
    for( auto const& [mon,coef] : _lhs[irow] )
      _mat( irow, _mapMonVar[mon] ) = coef;
#ifdef CANON__SRED_DEBUG
  std::cout << "\nMatrix A = \n" << _mat;
#endif

  arma::mat U;
  arma::vec S;
  arma::mat V;
  bool svdok = arma::svd( U, S, V, _mat );
  if( !svdok ) throw Exceptions( Exceptions::SVDERR );
#ifdef CANON__SRED_DEBUG
  std::cout << "\nSV DECOMPOSITION OF COEFFICIENT MATRIX: "
            << std::endl
            << "\nMatrix U:\n" << U
            << "\nVector S:\n" << S
            << "\nMatrix VT:\n" << V.t();
#endif

  unsigned rkmat = _rank( S );
#ifdef CANON__SRED_DEBUG
  std::cout << "\n Rank: " << rkmat << std::endl;
#endif
  if( !rkmat ) return 0;

  // Can all monomials be eliminated?
  if( rkmat == _mapMonVar.size() ){
    for( auto const& [mon,ndx] : _mapMonVar )
      _setMonElim.insert( *mon );
    return rkmat;
  }

  // Else identify maximal elimination
  arma::mat U1T = U.submat( 0, 0, nrhs-1, rkmat-1 ).t();
  arma::mat U1TA = U1T * _mat;
#ifdef CANON__SRED_DEBUG
  std::cout << "\nMatrix U1T * A = \n" << U1TA;
  arma::mat Smat( nrhs, nvar, arma::fill::zeros );
  for( unsigned i=0; i<rkmat; ++i )
    Smat(i,i) = S(i);
  std::cout << "\nMatrix S * VT = \n" << Smat * V.t();
#endif

  arma::mat SVTbasis( rkmat, rkmat, arma::fill::zeros );
  arma::vec Sband;
  unsigned irk = 0;
  for( auto itwei=_mapWeightVar.crbegin(); irk<rkmat && itwei!=_mapWeightVar.crend(); ++itwei ){
    auto const& [wei,var] = *itwei;
#ifdef CANON__SRED_DEBUG
    std::cout << "var = " << var << "  wei = " << wei << "  irk = " << irk << std::endl;
#endif
    for( unsigned i=0; i<rkmat; ++i )
      SVTbasis(i,irk) = U1TA(i,var);
    if( !irk ){
      _setMonElim.insert( *_mapVarMon[var] );
      irk++;
      continue;
    }
    arma::svd( Sband, SVTbasis );
    if( _rank( Sband ) == irk+1 ){
      _setMonElim.insert( *_mapVarMon[var] );
      irk++;
      continue;
    }
  }
  
  return rkmat;
}

template <typename KEY, typename COMP>
inline
unsigned
SRed<KEY,COMP>::_rank
( arma::vec const& sv )
const
{
  unsigned const dim = sv.n_elem;
  unsigned rank = dim;
  for( unsigned i=0; i<dim && rank>0; ++i, --rank ){
#ifdef CANON__SRED_DEBUG
    std::cout << "S(" << dim-i-1 << ") = " << sv(dim-i-1) << std::endl;
#endif
    if( sv(dim-i-1) > options.RKATOL
     && sv(dim-i-1) > options.RKRTOL*sv(0) ) break;
  }
  return rank;
}

template <typename KEY, typename COMP>
inline
void
SRed<KEY,COMP>::_Elim_reset
()
{
  _mapMonVar.clear();
  _mapVarMon.clear();
  _lhs.clear();
  _mapVarWeight.clear();
  _mapWeightVar.clear();
  _setMonElim.clear();
}

template <typename KEY, typename COMP>
inline
void
SRed<KEY,COMP>::_Reduc_reset
()
{
  _SetMonOp.clear();
  _SetVar.clear();
  _SelMul.clear();
  _SelDiv.clear();
  _Prod_reset();
  _ndxCtrUse.clear();

  _rhs.clear();
  _coef.clear();
  _RedCtr.clear();
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_select
( std::set<unsigned> const& ndxSPol, bool const tryall )
{
  _SelMul.clear();
  _SelDiv.clear();
  _MIPexcpt = false;
  _exhaustive = false;

  // All the products that can take part in a reduction constraint, if they are few enough
  if( tryall && options.ALLMAX ){
    _graph_select( ndxSPol, true );
    if( _SelMul.size() + _SelDiv.size() <= options.ALLMAX ){
      _exhaustive = true;
      return;
    }
    _SelMul.clear();
    _SelDiv.clear();
  }

  // Selection by maximum matching
  if( options.SELECT == Options::MATCH ){
    _graph_select( ndxSPol, false );
    return;
  }
  if( _overtime() ){
    _interrupted = true;
    return;
  }

  // Selection by mixed-integer or linear program
  _MIP_optimize( ndxSPol );
  if( _MIPexcpt ) return;
  for( auto const& [keyctr,mipvar] : _MIP_CtrMul )
    if( _MIP_getval( mipvar ) >= 0.9 ) _SelMul.push_back( keyctr );
  for( auto const& [keyctr,mipvar] : _MIP_CtrDiv )
    if( _MIP_getval( mipvar ) >= 0.9 ) _SelDiv.push_back( keyctr );
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_graph_select
( std::set<unsigned> const& /*ndxSPol*/, bool const all )
{
  // Bipartite graph: products (rows) and the new monomials they create (columns), as they were
  // enumerated. As in the MIP model, the new monomials of the multiplications and those of the
  // divisions are kept apart
  int const nrow = _ProdCtr.size(), ncol = ( _anydiv? 2: 1 ) * _KeyNew.size();
  auto const col = [this]( int const r, size_t const e ){
    return (int)( _anydiv? 2 * _ProdNew[e] + ( _ProdDiv[r]? 1: 0 ): _ProdNew[e] ); };
  std::vector<bool> keep( nrow, false );

  // All the products: a product with a new monomial that no other product holds cannot take
  // part in a combination without new monomial, and is removed; this is repeated until every
  // new monomial left is in two products at least. xorrow[c] combines the products left that
  // hold new monomial c: the product itself when it is the only one
  if( all ){
    std::vector<int> deg( ncol, 0 ), xorrow( ncol, 0 ), queue;
    for( int r=0; r<nrow; ++r )
      for( size_t e=_ProdPos[r]; e<_ProdPos[r+1]; ++e ){
        int const c = col( r, e );
        ++deg[c];
        xorrow[c] ^= r;
      }
    for( int c=0; c<ncol; ++c )
      if( deg[c] == 1 ) queue.push_back( c );
    keep.assign( nrow, true );
    for( size_t q=0; q<queue.size(); ++q ){
      int const c = queue[q];
      if( deg[c] != 1 ) continue;
      int const r = xorrow[c];
      keep[r] = false;
      for( size_t e=_ProdPos[r]; e<_ProdPos[r+1]; ++e ){
        int const c2 = col( r, e );
        xorrow[c2] ^= r;
        if( --deg[c2] == 1 ) queue.push_back( c2 );
      }
    }
  }

  // Maximum matching (Hopcroft and Karp), then the products reached from an unmatched product
  // along alternating paths: the smallest set of products with the largest excess of products
  // over new monomials. Each search that fails to match a product visits such a set (a
  // dilation, in the terms of Liberti and Pantelides)
  else{
    std::vector<int> matchrow( nrow, -1 ), matchcol( ncol, -1 ), dist( nrow ), queue;
    std::vector<size_t> next( nrow );
    for( ; ; ){
      if( _overtime() ){
        _interrupted = true;
        return;
      }
      queue.clear();
      for( int r=0; r<nrow; ++r ){
        dist[r] = ( matchrow[r] < 0? 0: -1 );
        if( !dist[r] ) queue.push_back( r );
      }
      bool found = false;
      for( size_t q=0; q<queue.size(); ++q ){
        int const r = queue[q];
        for( size_t e=_ProdPos[r]; e<_ProdPos[r+1]; ++e ){
          int const r2 = matchcol[col( r, e )];
          if( r2 < 0 ) found = true;
          else if( dist[r2] < 0 ){ dist[r2] = dist[r] + 1; queue.push_back( r2 ); }
        }
      }
      if( !found ) break;
      for( int r=0; r<nrow; ++r ) next[r] = _ProdPos[r];
      for( int r0=0; r0<nrow; ++r0 ){
        if( matchrow[r0] >= 0 ) continue;
        // depth-first search for an augmenting path along the layers, without recursion
        std::vector<int> path( 1, r0 );
        while( !path.empty() ){
          int const r = path.back();
          if( next[r] == _ProdPos[r+1] ){ dist[r] = -2; path.pop_back(); continue; }
          int const c = col( r, next[r]++ ), r2 = matchcol[c];
          if( r2 < 0 ){
            // augment: each product on the path takes the new monomial it just tried
            for( int k=path.size()-1; k>=0; --k ){
              int const rk = path[k], ck = col( rk, next[rk]-1 );
              matchcol[ck] = rk; matchrow[rk] = ck;
            }
            break;
          }
          if( dist[r2] == dist[r] + 1 ) path.push_back( r2 );
        }
      }
    }
    queue.clear();
    for( int r=0; r<nrow; ++r )
      if( matchrow[r] < 0 ){ keep[r] = true; queue.push_back( r ); }
    for( size_t q=0; q<queue.size(); ++q ){
      int const r = queue[q];
      for( size_t e=_ProdPos[r]; e<_ProdPos[r+1]; ++e ){
        int const r2 = matchcol[col( r, e )];
        if( r2 >= 0 && !keep[r2] ){ keep[r2] = true; queue.push_back( r2 ); }
      }
    }
  }

  for( int r=0; r<nrow; ++r ){
    if( !keep[r] ) continue;
    if( _ProdDiv[r] ) _SelDiv.push_back( std::make_pair( _ProdCtr[r], _Mul[_ProdMul[r]] ) );
    else              _SelMul.push_back( std::make_pair( _ProdCtr[r], _Mul[_ProdMul[r]] ) );
  }
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_MIP_optimize
( std::set<unsigned> const& ndxSPol )
{
  if( !t_MIP::available( options.MIPSLV.SOLVER ) )
    throw Exceptions( Exceptions::MIPERR );

  _MIPexcpt = false;
  try{
    _MIP_reset();
    _MIP_encode( ndxSPol );
    _MIP_solve();
    if( !_MIP.has_solution() )
      _MIPexcpt = true;
    else if( options.DISPLEVEL )
      _MIP_display();
  }
  catch( typename t_MIP::Exceptions const& e ){
    if( options.MIPSLV.DISPLEVEL )
      std::cout << e.what() << std::endl;
    _MIPexcpt = true;
  }
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_MIP_solve
()
{
#if defined(__GLIBC__)
  fedisableexcept( FE_ALL_EXCEPT );
#endif
  _MIP.options = options.MIPSLV;
  _MIP.solve();
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_MIP_encode
( std::set<unsigned> const& /*ndxSPol*/ )
{
  double const coef = 1. + options.REDTOL;

  // Minimize the number of new monomials (weight coef each) minus the number of operations
  MIPExpr obj;
  std::string name;
  for( unsigned r=0; r<_ProdCtr.size(); ++r ){
    unsigned const ctr = _ProdCtr[r];
    std::pair< unsigned, t_SMon const* > keyctr = std::make_pair( ctr, _Mul[_ProdMul[r]] );
    // a multiplication and the division that follows it for the same constraint and monomial share their name
    if( !_ProdDiv[r] || !r || _ProdDiv[r-1] || _ProdCtr[r-1] != ctr || _ProdMul[r-1] != _ProdMul[r] )
      name = std::to_string( ctr ) + "_" + std::to_string( _MIP_CtrMul.size() );

    // Binary variables and constraints for multiplication operations
    if( !_ProdDiv[r] ){
      auto [mipctrmul,insm] = _MIP_CtrMul.insert( std::make_pair( keyctr, _MIP.add_variable( 0., 1., t_MIP::BINARY, "mul" + name ) ) );
      obj.add( -1., mipctrmul->second );
      for( size_t e=_ProdPos[r]; e<_ProdPos[r+1]; ++e ){
        auto mipnewmul = _MIP_NewMul.find( _ProdNew[e] );
        if( mipnewmul == _MIP_NewMul.end() ){
          mipnewmul = _MIP_NewMul.insert( std::make_pair( _ProdNew[e], _MIP.add_variable( 0., 1., t_MIP::CONTINUOUS,
                        "newmul" + std::to_string( _MIP_NewMul.size() ) ) ) ).first;
          obj.add( coef, mipnewmul->second );
        }
        _MIP.add_constraint( mipnewmul->second, BASE_OPT::GE, mipctrmul->second );
      }
      continue;
    }

    // Binary variables and constraints for division operations
    auto [mipctrdiv,insd] = _MIP_CtrDiv.insert( std::make_pair( keyctr, _MIP.add_variable( 0., 1., t_MIP::BINARY, "div" + name ) ) );
    obj.add( -1., mipctrdiv->second );
    for( size_t e=_ProdPos[r]; e<_ProdPos[r+1]; ++e ){
      auto mipnewdiv = _MIP_NewDiv.find( _ProdNew[e] );
      if( mipnewdiv == _MIP_NewDiv.end() ){
        mipnewdiv = _MIP_NewDiv.insert( std::make_pair( _ProdNew[e], _MIP.add_variable( 0., 1., t_MIP::CONTINUOUS,
                      "newdiv" + std::to_string( _MIP_NewDiv.size() ) ) ) ).first;
        obj.add( coef, mipnewdiv->second );
      }
      _MIP.add_constraint( mipnewdiv->second, BASE_OPT::GE, mipctrdiv->second );
    }
  }
  _MIP.set_objective( obj, BASE_OPT::MIN );
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_MIP_display
()
{
  for( auto const& [keyctr,mipvar] : _MIP_CtrMul ){
    if( _MIP_getval(mipvar) < 0.9 ) continue;
    std::cout << "Multiply Ctr " << keyctr.first << " with Mon " << keyctr.second->display(0) << std::endl;
  }
  for( auto const& [keymon,mipvar] : _MIP_NewMul ){
    if( _MIP_getval(mipvar) < 0.9 ) continue;
    std::cout << "New Mon " << _monkey( _KeyNew, keymon ).display(0) << std::endl;
  }
  for( auto const& [keyctr,mipvar] : _MIP_CtrDiv ){
    if( _MIP_getval(mipvar) < 0.9 ) continue;
    std::cout << "Divide Ctr " << keyctr.first << " with Mon " << keyctr.second->display(0) << std::endl;
  }
  for( auto const& [keymon,mipvar] : _MIP_NewDiv ){
    if( _MIP_getval(mipvar) < 0.9 ) continue;
    std::cout << "New Mon " << _monkey( _KeyNew, keymon ).display(0) << std::endl;
  }
}

template <typename KEY, typename COMP>
inline void
SRed<KEY,COMP>::_MIP_reset
()
{
  _MIP_CtrMul.clear();
  _MIP_CtrDiv.clear();
  _MIP_NewMul.clear();
  _MIP_NewDiv.clear();
  _MIP.options = options.MIPSLV;
  _MIP.reset();
}

template <typename KEY, typename COMP>
inline 
void
SRed<KEY,COMP>::_sizemon
()
{
  //if( _SetVar.empty() ) throw Exceptions( Exceptions::SIZE );

  if( _nvar == _SetVar.size() && _nord == _order ) return;
  _nvar = _SetVar.size();
  _nord = _order;

  _cleanmon();
  _binom = new t_size[_nord?(_nvar+_nord-1)*(_nord+1):_nvar];
  _binom_size = std::make_pair( _nvar+_nord-1, _nord+1 );
  _set_binom();
  _posord = new t_size[_nord+2];
  _set_posord();
  _nmon = _posord[_nord+1];
  _expmon = new unsigned[_nmon*_nvar];
  _set_expmon();
}

template <typename KEY, typename COMP>
inline 
void
SRed<KEY,COMP>::_cleanmon()
{
  delete[] _expmon; _expmon = nullptr;
  delete[] _posord; _posord = nullptr;
  delete[] _binom;  _binom  = nullptr;
}

template <typename KEY, typename COMP>
inline 
void
SRed<KEY,COMP>::_set_posord
()
{
  _posord[0] = 0;
  _posord[1] = 1;
  for( unsigned i=1; i<=_nord; i++ ){
    t_size _posord_next = _posord[i] + _get_binom( _nvar+i-1, i );
    if( _posord_next > UINT_MAX )
      throw Exceptions( Exceptions::MAXSIZE );
    _posord[i+1] = _posord_next;
  }

#ifdef CANON__SRED_DEBUG
  mc::display( 1, _nord+2, _posord, 1, "_posord", std::cout );
#endif
}

template <typename KEY, typename COMP>
inline 
void
SRed<KEY,COMP>::_set_expmon
()
{
  unsigned *iexp = new unsigned[_nvar] ;
  for( unsigned k=0; k<_nvar; k++ )
    _expmon[k] = iexp[k] = 0;
  for( unsigned i=1; i<=_nord; i++ ){
    for( t_size j=_posord[i]; j<_posord[i+1]; j++ ){
      _next_expmon( iexp, _nvar );
      for( unsigned k=0; k<_nvar; k++ )
        _expmon[j*_nvar+k] = iexp[k];
    }
  }
  delete[] iexp;

#ifdef CANON__SRED_DEBUG
  mc::display( _nvar, _nmon, _expmon, _nvar, "_expmon", std::cout );
#endif
}

// Based on a code by John Burkardt
// http://people.sc.fsu.edu/~jburkardt/cpp_src/monomial/monomial.html
template <typename KEY, typename COMP>
inline 
void
SRed<KEY,COMP>::_next_expmon
( unsigned *x, const unsigned m )
const
{
  // Ensure that M>=1
  assert( m );

  // Find I, the index of the rightmost nonzero entry of X.
  unsigned i=0, im1, t;
  for( unsigned j=m; j>=1; j-- ){
    if ( x[j-1] ){
      i = j;
      break;
    }
  }

  // set T = X(I)
  // set X(I) to zero,
  // increase X(I-1) by 1,
  // increment X(D) by T-1.
  if( !i ){
    x[m-1] = 1;
    return;
  }
  else if( i == 1 ){
    t = x[0] + 1;
    im1 = m;
  }
  else{
    t = x[i-1];
    im1 = i - 1;
  }

  x[i-1] = 0;
  x[im1-1] = x[im1-1] + 1;
  x[m-1] = x[m-1] + t - 1;
}

template <typename KEY, typename COMP>
inline 
typename SRed<KEY,COMP>::t_size
SRed<KEY,COMP>::_loc_expmon
( const unsigned *iexp )
const
{
  unsigned ord = 0;
  for( unsigned i=0; i<_nvar; i++ ) ord += iexp[i];
#ifdef CANON__SRED_CHECK
  assert( ord<_nord+2 );
#endif
  t_size pos = _posord[ord];
  
  unsigned p = _nvar ; 
  for( unsigned i=0; i<_nvar-1; i++ ){
    p--;
    for( unsigned j=0; j<iexp[i]; j++ )
      pos += _get_binom( p-1+ord-j, ord-j );
    ord -= iexp[i];
  }

  return pos;    
}

template <typename KEY, typename COMP>
inline 
void
SRed<KEY,COMP>::_set_binom
()
{
  t_size *p;
  unsigned k;
  for( unsigned i=0; i<_nvar+_nord-1; i++ ){
    p = &_binom[i*(_nord+1)];
    *p = 1;
    p++;
    *p = i+1;
    p++;
    k = ( i+1<_nord? i+1: _nord );
    for( unsigned j=2; j<=k; j++, p++ ) *p = *(p-1) * (i+2-j)/j;
    for( unsigned j=k+1; j<=_nord; j++, p++ ) *p = 0.;
  }
#ifdef CANON__SRED_DEBUG
  std::cout << "nvar: " << _nvar << "  nord: " << _nord << std::endl;
  mc::display( _binom_size.second, _binom_size.first, _binom,
    _binom_size.second, "_binom", std::cout );
#endif
}

template <typename KEY, typename COMP>
inline 
typename SRed<KEY,COMP>::t_size
SRed<KEY,COMP>::_get_binom
( const unsigned n, const unsigned k )
const
{
#ifdef CANON__SRED_CHECK
  assert( n<=_binom_size.first );
  assert( k<=_binom_size.second );
  assert( k<=n );
#endif
  return( n? _binom[(n-1)*_binom_size.second+k]: 1 );
}

template <typename KEY, typename COMP>
inline std::ostream&
operator<<
( std::ostream& out, SRed<KEY,COMP> const& red )
{
  const int BASIS = 0;
  const unsigned DISPLEN = red.options.DISPLEN;
  out << std::scientific << std::setprecision(DISPLEN)
      << std::right;

  // Output current monomials
  out << std::endl << "  " << red._SetMon.size() << " Monomial List: [ ";
  for( auto const& mon : red._SetMon )
    out << mon.display( BASIS ) << " ";
  out << "]" << std::endl;

  // Output multiplier/divider monomials
  out << std::endl << "  " << red._SetMonOp.size() << " Multiplier/Divider List: [ ";
  for( auto const& mon : red._SetMonOp )
    out << mon.display( BASIS ) << " ";
  out << "]" << std::endl;

  // Output parameters
  if( !red._SetPar.empty() ){
    out << std::endl << "  " << red._SetPar.size() << " Parameter" << (red._SetPar.size()==1? "": "s") << ": [ ";
    for( auto const& par : red._SetPar ){
      SMon<KEY,COMP> mon;
      mon.expr[par] = 1; mon.tord = 1;
      out << mon.display( BASIS ) << " ";
    }
    out << "]" << std::endl;
  }

  // Output variables excluded from the dividers
  if( !red.options.NODIV && !red.options.NODIVVAR.empty() ){
    out << std::endl << "  " << red.options.NODIVVAR.size() << " Variable"
        << (red.options.NODIVVAR.size()==1? "": "s") << " Excluded from Dividers: [ ";
    for( auto const& var : red.options.NODIVVAR ){
      SMon<KEY,COMP> mon;
      mon.expr[var] = 1; mon.tord = 1;
      out << mon.display( BASIS ) << " ";
    }
    out << "]" << std::endl;
  }

  // Output reduction polynomial constraints
  if( red._RedCtr.size() ){
    out << std::endl << "  " << red._RedCtr.size() << " Reduction Constraint"
        << (red._RedCtr.size()==1? ":": "s:") << std::endl;
    for( auto const& ctr : red._RedCtr )
      out << "   0 = " << ctr.display( ctr.mapmon(), 0, red.options.DISPLEN, 1 ) << std::endl;
  }
  else
    out << std::endl << "  No Reduction Constraint" << std::endl;
  
  // Output eliminated monomials
  if( red._setMonElim.size() ){
    out << std::endl << "  " << red._setMonElim.size() << " Linearizable Monomial"
        << (red._RedCtr.size()==1? ": [ ": "s: [ ");
    for( auto const& mon : red._setMonElim )
      out << mon.display( BASIS ) << " ";
    out << "]" << std::endl;
  }
  else
    out << std::endl << "  No Linearizable Monomial" << std::endl;

  return out;
}

} // namespace mc

#endif
