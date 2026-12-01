!*******************************************************************************
!> C binding of the reverse-communication SLSQP core
!
!  The object-oriented interface of jacobwilliams/slsqp (slsqp_solver) keeps
!  its work array private, so the Lagrange multipliers it computes cannot be
!  retrieved; it also drives the evaluations through Fortran procedure
!  pointers.  This module binds the underlying reverse-communication routine
!  `slsqp` (slsqp_core) instead: the caller evaluates the functions and
!  gradients whenever `mode` asks for them, and reads the multipliers at the
!  end.  Each handle owns its own work array and line-search/SQP state, so
!  separate handles may be driven from separate threads (compile with
!  -frecursive, or -fopenmp, so that gfortran keeps local arrays off static
!  storage).
!
!  The binding is compiled only for double-precision builds (the default, or
!  REAL64): with REAL32 or REAL128 the module is empty.

    module slsqp_c_binding

#if !defined(REAL32) && !defined(REAL128)

    use, intrinsic :: iso_c_binding
    use slsqp_kinds, only: wp
    use slsqp_core,  only: slsqp, slsqpb_data, linmin_data

    implicit none

    private

    !> SLSQP works in `real(wp)`; this binding requires `wp = c_double`
    !! (the default build of slsqp, without REAL32/REAL128).
    integer,parameter :: wp_is_c_double = 1/merge(1,0,wp==c_double)

    type :: slsqp_c_state
        integer :: n   = 0   !! number of variables
        integer :: m   = 0   !! number of constraints
        integer :: meq = 0   !! number of equality constraints (first in `c`)
        integer :: la  = 1   !! leading dimension of `a`, `max(1,m)`
        integer :: l_w = 0   !! size of `w`
        real(wp),dimension(:),allocatable :: w  !! work array
        type(slsqpb_data) :: sdat               !! state of [[slsqpb]]
        type(linmin_data) :: ldat               !! state of [[linmin]]
    end type slsqp_c_state

    public :: slsqp_c_create, slsqp_c_destroy, slsqp_c_reset, slsqp_c_iterate, &
              slsqp_c_multipliers

    contains

!> Create a solver state for `n` variables, `m` constraints of which `meq` equalities.
    function slsqp_c_create(n,m,meq) result(h) bind(c,name='slsqp_c_create')

    integer(c_int),value :: n
    integer(c_int),value :: m
    integer(c_int),value :: meq
    type(c_ptr)          :: h

    type(slsqp_c_state),pointer :: s
    integer :: n1, mineq, lw_init, lw_check

    allocate(s)
    s%n   = n
    s%m   = m
    s%meq = meq
    s%la  = max(1,m)

    ! Work array: the larger of the size slsqp_solver%initialize allocates and
    ! the size slsqp checks for
    n1    = n + 1
    mineq = m - meq + 2*n1
    lw_init  = n1*(n1+1) + meq*(n1+1) + mineq*(n1+1) + &
               (n1-meq+1)*(mineq+2) + 2*mineq        + &
               (n1+mineq)*(n1-meq) + 2*meq + n1      + &
               n1*n/2 + 2*m + 3*n + 3*n1 + 1
    lw_check = (3*n1+m)*(n1+1) + (n1-meq+1)*(mineq+2) + 2*mineq + (n1+mineq)*(n1-meq) &
               + 2*meq + n1*n/2 + 2*m + 3*n + 4*n1 + 1
    s%l_w = max(lw_init,lw_check)
    allocate(s%w(s%l_w))
    s%w = 0.0_wp

    h = c_loc(s)

    end function slsqp_c_create

!> Release a solver state.
    subroutine slsqp_c_destroy(h) bind(c,name='slsqp_c_destroy')

    type(c_ptr),value :: h
    type(slsqp_c_state),pointer :: s

    if (.not. c_associated(h)) return
    call c_f_pointer(h,s)
    deallocate(s)

    end subroutine slsqp_c_destroy

!> Clear the state before a new solve (call with `mode = 0` next).
    subroutine slsqp_c_reset(h) bind(c,name='slsqp_c_reset')

    type(c_ptr),value :: h
    type(slsqp_c_state),pointer :: s

    call c_f_pointer(h,s)
    s%w = 0.0_wp
    call s%sdat%destroy()
    call s%ldat%destroy()

    end subroutine slsqp_c_reset

!> One reverse-communication step of SLSQP; see `slsqp` in slsqp_core for the
!! arguments.  `c` has length `max(1,m)`, `g` length `n+1`, and `a` is the
!! `max(1,m)` by `n+1` constraint Jacobian stored column-major.
    subroutine slsqp_c_iterate(h,x,xl,xu,f,c,g,a,acc,iter,mode, &
                               alphamin,alphamax,tolf,toldf,toldx, &
                               max_iter_ls,nnls_mode,infbnd) &
                               bind(c,name='slsqp_c_iterate')

    type(c_ptr),value             :: h
    real(c_double),dimension(*)   :: x
    real(c_double),dimension(*)   :: xl
    real(c_double),dimension(*)   :: xu
    real(c_double),value          :: f
    real(c_double),dimension(*)   :: c
    real(c_double),dimension(*)   :: g
    real(c_double),dimension(*)   :: a
    real(c_double)                :: acc
    integer(c_int)                :: iter
    integer(c_int)                :: mode
    real(c_double),value          :: alphamin
    real(c_double),value          :: alphamax
    real(c_double),value          :: tolf
    real(c_double),value          :: toldf
    real(c_double),value          :: toldx
    integer(c_int),value          :: max_iter_ls
    integer(c_int),value          :: nnls_mode
    real(c_double),value          :: infbnd

    type(slsqp_c_state),pointer :: s
    integer :: iter_, mode_

    call c_f_pointer(h,s)
    iter_ = iter
    mode_ = mode
    call slsqp(s%m,s%meq,s%la,s%n,x,xl,xu,f,c,g,a,acc,iter_,mode_, &
               s%w,s%l_w,s%sdat,s%ldat,alphamin,alphamax, &
               tolf,toldf,toldx,max_iter_ls,nnls_mode,infbnd)
    iter = iter_
    mode = mode_

    end subroutine slsqp_c_iterate

!> Lagrange multipliers of the general constraints from the last QP subproblem,
!! in the convention grad f = sum_j y(j) grad c(j) (+ bound terms), with
!! y(j) >= 0 for the inequalities c(j) >= 0.  These are the multipliers that
!! slsqp keeps in its work array at w(ir), with ir as laid out in `slsqp`;
!! w(1:m) holds the l1 penalty weights instead.
    subroutine slsqp_c_multipliers(h,y) bind(c,name='slsqp_c_multipliers')

    type(c_ptr),value           :: h
    real(c_double),dimension(*) :: y

    type(slsqp_c_state),pointer :: s
    integer :: n1, im, il, ix, ir

    call c_f_pointer(h,s)
    if (s%m<=0) return
    n1 = s%n + 1
    im = 1
    il = im + s%la
    ix = il + n1*s%n/2 + 1
    ir = ix + s%n
    y(1:s%m) = s%w(ir:ir+s%m-1)

    end subroutine slsqp_c_multipliers

#endif

    end module slsqp_c_binding
!*******************************************************************************
