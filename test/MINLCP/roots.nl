g3 1 1 0	# problem unknown
 8 8 0 0 8 	# vars, constraints, objectives, ranges, eqns
 7 0 0 0 0 0	# nonlinear constrs, objs; ccons: lin, nonlin, nd, nzlb
 0 0	# network constraints: nonlinear, linear
 8 0 0 	# nonlinear vars in constraints, objectives, both
 0 0 0 1	# linear network variables; functions; arith, flags
 0 0 0 0 0 	# discrete variables: binary, integer, nonlinear (b,c,o)
 24 0 	# nonzeros in Jacobian, obj. gradient
 2 2	# max name lengths: constraints, variables
 0 0 0 0 0	# common exprs: b,c,o,c1,o1
C0	#e1
o0	#+
o2	#*
o2	#*
n0.004731
v0	#x1
v1	#x3
o16	#-
o2	#*
o2	#*
n0.3578
v2	#x2
v1	#x3
C1	#e2
o0	#+
o2	#*
o2	#*
n0.2238
v0	#x1
v1	#x3
o2	#*
o2	#*
n0.7623
v2	#x2
v1	#x3
C2	#e3
o2	#*
v5	#x6
v6	#x8
C3	#e5
o0	#+
o5	#^
v0	#x1
n2
o5	#^
v2	#x2
n2
C4	#e6
o0	#+
o5	#^
v1	#x3
n2
o5	#^
v4	#x4
n2
C5	#e7
o0	#+
o5	#^
v7	#x5
n2
o5	#^
v5	#x6
n2
C6	#e8
o0	#+
o5	#^
v3	#x7
n2
o5	#^
v6	#x8
n2
C7	#e4
n0
x0	# initial guess
r	#8 ranges (rhs's)
4 0.3571	#e1
4 0.6022	#e2
4 0	#e3
4 1	#e5
4 1	#e6
4 1	#e7
4 1	#e8
4 -0.3461	#e4
b	#8 bounds (on variables)
0 -1 1	#x1
0 -1 1	#x3
0 -1 1	#x2
0 -1 1	#x7
0 -1 1	#x4
0 -1 1	#x6
0 -1 1	#x8
0 -1 1	#x5
k7	#intermediate Jacobian column lengths
5
8
13
16
19
21
23
J0 5	#e1
0 -0.1238
1 0
2 -0.001637
3 1
4 -0.9338
J1 5	#e2
0 0.2638
1 0
2 -0.07745
3 -1
4 -0.6734
J2 4	#e3
0 0.3578
2 0.004731
5 0
6 0
J3 2	#e5
0 0
2 0
J4 2	#e6
1 0
4 0
J5 2	#e7
5 0
7 0
J6 2	#e8
3 0
6 0
J7 2	#e4
0 -0.7623
2 0.2238
