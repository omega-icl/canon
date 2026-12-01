# Kinematics of a robot arm: 8 equations in 8 unknowns within [-1,1], with 16 real solutions.
# Model of test_roots.cpp, which looks for all of them with mc::MINLCP.
#
# CANON has AMPL write roots.nl from this file without the presolve of AMPL, so that the variable
# ranges and the equations reach the search as declared here.

var x1 >= -1, <= 1;
var x2 >= -1, <= 1;
var x3 >= -1, <= 1;
var x4 >= -1, <= 1;
var x5 >= -1, <= 1;
var x6 >= -1, <= 1;
var x7 >= -1, <= 1;
var x8 >= -1, <= 1;

subject to

e1: 4.731e-3*x1*x3 - 0.3578*x2*x3 - 0.1238*x1 + x7 - 1.637e-3*x2 - 0.9338*x4 - 0.3571 = 0;

e2: 0.2238*x1*x3 + 0.7623*x2*x3 + 0.2638*x1 - x7 - 0.07745*x2 - 0.6734*x4 - 0.6022 = 0;

e3: x6*x8 + 0.3578*x1 + 4.731e-3*x2 = 0;

e4: -0.7623*x1 + 0.2238*x2 + 0.3461 = 0;

e5: x1^2 + x2^2 - 1 = 0;

e6: x3^2 + x4^2 - 1 = 0;

e7: x5^2 + x6^2 - 1 = 0;

e8: x7^2 + x8^2 - 1 = 0;
