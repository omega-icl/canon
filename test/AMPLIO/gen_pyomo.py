"""Write .nl test models (with .row/.col names) covering the operations and features AMPLIO reads."""
import sys, os
import pyomo.environ as pe

out = sys.argv[1]
os.makedirs(out, exist_ok=True)

def write(m, name, labels=True):
    m.write(os.path.join(out, name + '.nl'), format='nl',
            io_options={'symbolic_solver_labels': labels})

# 1. every unary function, on variables kept inside their domains
m = pe.ConcreteModel()
m.x = pe.Var(range(1, 4), bounds=(0.1, 0.9), initialize={1: 0.5, 2: 0.25})
m.y = pe.Var(bounds=(-2, 2))
x, y = m.x, m.y
m.c = pe.ConstraintList()
for f in (pe.sin, pe.cos, pe.tan, pe.asin, pe.acos, pe.atan, pe.sinh, pe.cosh, pe.tanh,
          pe.exp, pe.log, pe.log10, pe.sqrt):
    m.c.add(f(x[1]) + 0.5 * f(x[2] * x[3]) <= 10)
m.c.add(abs(y - 0.5) + abs(x[1]) >= 0.1)
m.c.add(-(y * x[1]) - x[2] <= 3)
m.o = pe.Objective(expr=pe.exp(-y) * pe.log(x[3]) + y ** 2)
write(m, 'py_unary')

# 2. powers: constant exponents (integer, fractional, negative), constant base, variable exponent
m = pe.ConcreteModel()
m.x = pe.Var(bounds=(0.5, 3), initialize=1.5)
m.y = pe.Var(bounds=(0.2, 2), initialize=1.1)
x, y = m.x, m.y
m.c1 = pe.Constraint(expr=x ** 2 + x ** 3 + x ** 4 <= 200)
m.c2 = pe.Constraint(expr=x ** 2.5 + x ** -1 + x ** -2.5 + x ** 0.5 >= 0)
m.c3 = pe.Constraint(expr=2 ** x + 10 ** (x * y) + pe.exp(1) ** y <= 1e4)
m.c4 = pe.Constraint(expr=x ** y + (x + y) ** (y - 0.1) <= 100)
m.c5 = pe.Constraint(expr=(x + 1) ** 2 - (y - 1) ** 3 / (x + y) == 4)
m.o = pe.Objective(expr=x ** y, sense=pe.maximize)
write(m, 'py_power')

# 3. bounds and row types, integer and binary variables, linear and nonlinear parts, free variables
m = pe.ConcreteModel()
m.I = pe.RangeSet(1, 6)
m.x = pe.Var(m.I, bounds=(-5, 5), initialize=lambda m, i: 0.1 * i)
m.z = pe.Var(within=pe.Integers, bounds=(-3, 7))
m.b = pe.Var(within=pe.Binary)
m.w = pe.Var(within=pe.Integers, bounds=(0, 4))  # in a nonlinear term
m.f = pe.Var()                                    # free
m.h = pe.Var(bounds=(None, 4))                   # upper bound only
m.g = pe.Var(bounds=(-1, None))                  # lower bound only
m.fx = pe.Var(bounds=(2, 2))                     # fixed by bounds
m.eq = pe.Constraint(expr=sum(m.x[i] for i in m.I) + m.z == 3)
m.le = pe.Constraint(expr=m.x[1] * m.x[2] + 2 * m.b <= 4)
m.ge = pe.Constraint(expr=m.x[3] ** 2 - m.w * m.x[4] >= -10)
m.rg = pe.Constraint(expr=pe.inequality(-1, m.x[5] - m.x[6] ** 3 + m.f, 2))
m.rl = pe.Constraint(expr=pe.inequality(0, 3 * m.x[1] - 2 * m.x[2] + m.h - m.g, 5))  # linear range
m.lin = pe.Constraint(expr=m.z + m.b + m.w - m.fx <= 8)
m.o = pe.Objective(expr=sum((m.x[i] - i / 3) ** 2 for i in m.I) + m.z * m.b + 3 * m.w - m.f + 7.5)
write(m, 'py_bounds')

# 4. a named expression used in several places (written as a defined variable or inlined)
m = pe.ConcreteModel()
m.x = pe.Var(range(4), bounds=(0, 2), initialize=0.5)
m.e = pe.Expression(expr=pe.exp(m.x[0]) * m.x[1] + 2 * m.x[2] - m.x[3])
m.e2 = pe.Expression(expr=m.e ** 2 + m.x[0])
m.c1 = pe.Constraint(expr=m.e + m.e2 <= 10)
m.c2 = pe.Constraint(expr=pe.sin(m.e) + m.e2 * m.x[3] >= -5)
m.c3 = pe.Constraint(expr=m.e2 - m.x[2] == 1)
m.o = pe.Objective(expr=m.e * m.e2 + m.e)
write(m, 'py_named')

# 5. linear model, without names
m = pe.ConcreteModel()
m.x = pe.Var(range(5), bounds=(0, 10))
m.c = pe.ConstraintList()
for k in range(4):
    m.c.add(sum((i + k + 1) * m.x[i] for i in range(5)) <= 20 + k)
m.c.add(m.x[0] - m.x[4] == 1)
m.o = pe.Objective(expr=-sum(m.x[i] for i in range(5)))
write(m, 'py_linear', labels=False)

# 6. no objective, constant-only parts
m = pe.ConcreteModel()
m.x = pe.Var(bounds=(-1, 1))
m.y = pe.Var(bounds=(-1, 1))
m.c1 = pe.Constraint(expr=m.x ** 2 + m.y ** 2 <= 1)
m.c2 = pe.Constraint(expr=m.x * m.y + 0.25 >= 0)
write(m, 'py_noobj')

# 7. a larger sum of products
m = pe.ConcreteModel()
m.N = pe.RangeSet(0, 49)
m.x = pe.Var(m.N, bounds=(-1, 1), initialize=lambda m, i: 0.02 * i - 0.5)
m.c = pe.Constraint(m.N, rule=lambda m, i: sum(m.x[j] * m.x[(i + j) % 50] for j in m.N) <= 5)
m.o = pe.Objective(expr=sum(pe.cos(m.x[i]) * m.x[i] ** 2 for i in m.N))
write(m, 'py_large')
print('written')
