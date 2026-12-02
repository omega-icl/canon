/* grb_dlopen_test.c -- does the Gurobi library inside gurobipy accept the C API with your licence?
 *
 *   gcc -O1 -o grb_dlopen_test grb_dlopen_test.c -ldl
 *   ./grb_dlopen_test "$(python3 -c 'import gurobipy,glob,os; print(glob.glob(os.path.join(os.path.dirname(gurobipy.__file__),".libs","libgurobi*"))[0])')"
 *
 * Loads the library at run time (no Gurobi header or library at build time), then solves
 *   max x + y  s.t.  x + 2y <= 4,  3x + y <= 6,  x, y >= 0      (optimum 2.8 at x = 1.6, y = 1.2)
 * The licence is found as Gurobi always finds it (GRB_LICENSE_FILE, ~/gurobi.lic, WLS, token server).
 */
#include <dlfcn.h>
#include <stdio.h>

typedef struct _GRBenv GRBenv;
typedef struct _GRBmodel GRBmodel;

int main( int argc, char** argv )
{
  if( argc < 2 ){ fprintf( stderr, "usage: %s <path of libgurobiXY0.so>\n", argv[0] ); return 2; }
  void* lib = dlopen( argv[1], RTLD_NOW | RTLD_LOCAL );
  if( !lib ){ fprintf( stderr, "dlopen: %s\n", dlerror() ); return 1; }
#define LOAD( R, name, A ) R (*name) A = (R (*) A)dlsym( lib, #name ); if( !name ){ fprintf( stderr, "missing %s\n", #name ); return 1; }
  LOAD( void, GRBversion, ( int*, int*, int* ) );
  LOAD( int, GRBloadenv, ( GRBenv**, const char* ) );
  LOAD( const char*, GRBgeterrormsg, ( GRBenv* ) );
  LOAD( int, GRBnewmodel, ( GRBenv*, GRBmodel**, const char*, int, double*, double*, double*, char*, char** ) );
  LOAD( int, GRBaddconstr, ( GRBmodel*, int, int*, double*, char, double, const char* ) );
  LOAD( int, GRBsetintattr, ( GRBmodel*, const char*, int ) );
  LOAD( int, GRBoptimize, ( GRBmodel* ) );
  LOAD( int, GRBgetintattr, ( GRBmodel*, const char*, int* ) );
  LOAD( int, GRBgetdblattr, ( GRBmodel*, const char*, double* ) );
  LOAD( int, GRBgetdblattrarray, ( GRBmodel*, const char*, int, int, double* ) );
  LOAD( int, GRBfreemodel, ( GRBmodel* ) );
  LOAD( void, GRBfreeenv, ( GRBenv* ) );
  LOAD( int, GRBsetintparam, ( GRBenv*, const char*, int ) );
  LOAD( GRBenv*, GRBgetenv, ( GRBmodel* ) );
  LOAD( void*, GRBaddgenconstrNL, ( const char* ) );   /* only to report that it is there (Gurobi 12+) */
  int ma, mi, te; GRBversion( &ma, &mi, &te );
  printf( "library %s: Gurobi %d.%d.%d\n", argv[1], ma, mi, te );

  GRBenv* env = 0;
  if( GRBloadenv( &env, "" ) ){ printf( "GRBloadenv failed: %s\n", env? GRBgeterrormsg( env ): "(no environment)" ); return 1; }
  GRBmodel* m = 0;
  double obj[2] = { 1., 1. };
  int ind[2] = { 0, 1 };
  double c1[2] = { 1., 2. }, c2[2] = { 3., 1. };
  if( GRBnewmodel( env, &m, "t", 2, obj, 0, 0, 0, 0 ) || GRBsetintattr( m, "ModelSense", -1 )
   || GRBaddconstr( m, 2, ind, c1, '<', 4., 0 ) || GRBaddconstr( m, 2, ind, c2, '<', 6., 0 )
   || GRBsetintparam( GRBgetenv( m ), "OutputFlag", 0 ) || GRBoptimize( m ) ){
    printf( "C API call failed: %s\n", GRBgeterrormsg( env ) ); return 1;
  }
  int st; double f, x[2];
  GRBgetintattr( m, "Status", &st ); GRBgetdblattr( m, "ObjVal", &f ); GRBgetdblattrarray( m, "X", 0, 2, x );
  printf( "status %d (2 = optimal), objective %g at x = %g, y = %g -- expected 2.8 at 1.6, 1.2\n", st, f, x[0], x[1] );
  GRBfreemodel( m ); GRBfreeenv( env );
  return ( st == 2 && f > 2.8 - 1e-9 && f < 2.8 + 1e-9 )? 0: 1;
}
