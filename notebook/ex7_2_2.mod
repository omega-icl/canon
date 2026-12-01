# Model ex7_2_2 of GLOBALLib: 6 variables, 4 bilinear equations and 1 concave inequality.
# Model of the notebook Reader_tutorial.ipynb. ex7_2_2.nl, ex7_2_2.col and ex7_2_2.row are the
# files that AMPL writes from this model: CANON has AMPL write them anew, without the presolve of
# AMPL, each time this file is read.

var x1 >= 0, <= 1;
var x2 >= 0, <= 1;
var x3 >= 0, <= 1;
var x4 >= 0, <= 1;
var x5 := 1E-5, >= 1E-5, <= 16;
var x6 := 1E-5, >= 1E-5, <= 16;

minimize obj:  - x4;

subject to

e2: 0.09755988*x1*x5 + x1 = 1;

e3: 0.0965842812*x2*x6 + x2 - x1 = 0;

e4: 0.0391908*x3*x5 + x3 + x1 = 1;

e5: 0.03527172*x4*x6 + x4 - x1 + x2 - x3 = 0;

e6: x5**0.5 + x6**0.5 <= 4;
