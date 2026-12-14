/* Copyright (C) Benoit Chachuat, Imperial College London.
   All Rights Reserved.
   This code is published under the EPL-2.0 with GPL-2.0-or-later as a Secondary License; see the LICENSE file.
   SPDX-License-Identifier: EPL-2.0 OR GPL-2.0-or-later

   check_slsqp_dll.c -- a first run of the SLSQP library that tools/ci/build_deps.sh builds for the Windows wheels
   (slsqp.dll, from extern/slsqp), before CANON is compiled against it: problem 71 of Hock and Schittkowski through the
   C binding (slsqp_c.F90), once, then 200 times on each of 8 threads with separate states -- the library is compiled
   with -frecursive for that.  Exit code 0 when every solve returns the known optimum, 17.0140172891.
   Also runs elsewhere (one thread): cc check_slsqp_dll.c <the SLSQP library> -lgfortran -lm */
#include <math.h>
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#endif

void* slsqp_c_create(int n, int m, int meq);
void  slsqp_c_destroy(void* h);
void  slsqp_c_iterate(void* h, double* x, const double* xl, const double* xu, double f, const double* c,
                      const double* g, const double* a, double* acc, int* iter, int* mode, double alphamin,
                      double alphamax, double tolf, double toldf, double toldx, int max_iter_ls, int nnls_mode,
                      double infinite_bound);
void  slsqp_c_multipliers(void* h, double* y);

typedef struct { double f, x[4], y[2]; int mode, iter; } result;

/* min x1 x4 (x1 + x2 + x3) + x3  s.t.  x1^2 + x2^2 + x3^2 + x4^2 = 40,  x1 x2 x3 x4 >= 25,  1 <= x <= 5 */
static void solve(result* r, double x1)
{
  enum { n = 4, m = 2, meq = 1 };
  double x[n] = { x1, 5., 5., 1. }, xl[n] = { 1., 1., 1., 1. }, xu[n] = { 5., 5., 5., 5. };
  double f = 0., c[m], g[n + 1], a[m * (n + 1)], acc = 1e-10;
  int iter = 200, mode = 0, k;
  void* h = slsqp_c_create(n, m, meq);
  for (;;) {
    if (mode == 0 || mode == 1) {                        /* functions: the equality first */
      f = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2];
      c[0] = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] - 40.;
      c[1] = x[0] * x[1] * x[2] * x[3] - 25.;
    }
    if (mode == 0 || mode == -1) {                       /* gradients: a is m by n+1, by columns */
      g[0] = x[3] * (2. * x[0] + x[1] + x[2]); g[1] = x[0] * x[3]; g[2] = x[0] * x[3] + 1.;
      g[3] = x[0] * (x[0] + x[1] + x[2]); g[4] = 0.;
      for (k = 0; k < n; ++k) { a[k * m] = 2. * x[k]; a[1 + k * m] = x[0] * x[1] * x[2] * x[3] / x[k]; }
      a[n * m] = a[1 + n * m] = 0.;
    }
    slsqp_c_iterate(h, x, xl, xu, f, c, g, a, &acc, &iter, &mode, 0.1, 1., 0., 0., 0., 0, 1, 1e30);
    if (mode != 1 && mode != -1) break;
  }
  r->f = x[0] * x[3] * (x[0] + x[1] + x[2]) + x[2]; r->mode = mode; r->iter = iter;
  for (k = 0; k < n; ++k) r->x[k] = x[k];
  slsqp_c_multipliers(h, r->y);
  slsqp_c_destroy(h);
}

static int wrong(const result* r) { return r->mode != 0 || fabs(r->f - 17.0140172891) > 1e-6; }

#ifdef _WIN32
static DWORD WINAPI many(LPVOID p)
{
  result* last = (result*)p; result r; int i, bad = 0;
  for (i = 0; i < 200; ++i) { solve(&r, 1. + (i % 5) * 0.5); bad += wrong(&r); }
  solve(last, 1.);
  if (bad) last->mode = 99;
  return 0;
}
#endif

int main(void)
{
  result r; int bad;
  solve(&r, 1.);
  printf("check_slsqp_dll: mode %d after %d iterations, f = %.10f at x = (%.6f, %.6f, %.6f, %.6f), multipliers %.6f %.6f\n",
         r.mode, r.iter, r.f, r.x[0], r.x[1], r.x[2], r.x[3], r.y[0], r.y[1]);
  bad = wrong(&r);
#ifdef _WIN32
  {
    enum { T = 8 };
    HANDLE th[T]; result rs[T]; int i;
    for (i = 0; i < T; ++i) th[i] = CreateThread(NULL, 0, many, &rs[i], 0, NULL);
    WaitForMultipleObjects(T, th, TRUE, INFINITE);
    for (i = 0; i < T; ++i)
      if (wrong(&rs[i]) || rs[i].iter != r.iter || fabs(rs[i].f - r.f) > 1e-9) {
        bad = 1; printf("check_slsqp_dll: thread %d differs (mode %d, f = %.10f, %d iterations)\n", i, rs[i].mode, rs[i].f, rs[i].iter);
      }
    printf("check_slsqp_dll: %d threads, 201 solves each: %s\n", T, bad ? "NOT all the same" : "all the same");
  }
#endif
  printf(bad ? "check_slsqp_dll: FAILED\n" : "check_slsqp_dll: passed\n");
  return bad;
}
