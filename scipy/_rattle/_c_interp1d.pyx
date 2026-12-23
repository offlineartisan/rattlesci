# Cython bindings for capi/src/interp1d.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
from scipy._rattle._abi cimport check

cdef extern:
    int rsci_ppoly_eval_f64(const double *c, size_t k, size_t m, const double *x,
                            const double *xq, size_t n, int dx, int extrapolate,
                            double *out) noexcept nogil
    int rsci_bpoly_eval_f64(const double *c, size_t k, size_t m, const double *x,
                            const double *xq, size_t n, int extrapolate,
                            double *out) noexcept nogil
    int rsci_bspline_eval_f64(const double *t, size_t n_t, const double *c, size_t n_c,
                              size_t k, const double *xq, size_t n_x, int extrapolate,
                              double *out) noexcept nogil
    int rsci_fitpack_splev_f64(const double *t, size_t n_t, const double *c, size_t n_c,
                               size_t k, const double *xq, size_t n_x, int ext,
                               double *out) noexcept nogil
    int rsci_fitpack_splint_f64(const double *t, size_t n_t, const double *c, size_t n_c,
                                size_t k, double a, double b, double *out) noexcept nogil
    int rsci_barycentric_eval_f64(const double *xi, const double *yi, const double *wi,
                                  size_t n_nodes, const double *xq, size_t n_x,
                                  double *out) noexcept nogil
    int rsci_bary_rational_eval_f64(const double *sp, const double *sv, const double *w,
                                    size_t n_nodes, const double *zq, size_t n_z,
                                    double *out) noexcept nogil


@cython.boundscheck(False)
@cython.wraparound(False)
def ppoly_eval(const double[:, :, ::1] c, const double[::1] x, const double[::1] xp,
               int dx, bint extrapolate, double[:, ::1] out):
    cdef size_t k = c.shape[0], m = c.shape[1], n = xp.shape[0]
    cdef int status
    if (k == 0 or m == 0 or n == 0 or dx < 0 or c.shape[2] != 1
            or out.shape[0] != xp.shape[0] or out.shape[1] != 1
            or x.shape[0] != m + 1):
        return False
    with nogil:
        status = rsci_ppoly_eval_f64(&c[0, 0, 0], k, m, &x[0], &xp[0], n, dx,
                                     extrapolate, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def bpoly_eval(const double[:, :, ::1] c, const double[::1] x, const double[::1] xp,
               bint extrapolate, double[:, ::1] out):
    cdef size_t k = c.shape[0], m = c.shape[1], n = xp.shape[0]
    cdef int status
    if (k == 0 or m == 0 or n == 0 or c.shape[2] != 1
            or out.shape[0] != xp.shape[0] or out.shape[1] != 1
            or x.shape[0] != m + 1):
        return False
    with nogil:
        status = rsci_bpoly_eval_f64(&c[0, 0, 0], k, m, &x[0], &xp[0], n,
                                     extrapolate, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def bspline_eval(const double[::1] t, const double[:, ::1] c, int k,
                 const double[::1] xp, bint extrapolate, double[:, ::1] out):
    cdef size_t n_t = t.shape[0], n_c = c.shape[0], n_x = xp.shape[0]
    cdef int status
    if (k < 0 or n_t == 0 or n_c == 0 or n_x == 0 or c.shape[1] != 1
            or out.shape[0] != xp.shape[0] or out.shape[1] != 1):
        return False
    with nogil:
        status = rsci_bspline_eval_f64(&t[0], n_t, &c[0, 0], n_c, <size_t>k,
                                       &xp[0], n_x, extrapolate, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fitpack_splev(const double[::1] t, const double[::1] c, int k,
                  const double[::1] xp, int ext, double[::1] out):
    cdef size_t n_t = t.shape[0], n_c = c.shape[0], n_x = xp.shape[0]
    cdef int status
    if k < 1 or k > 5 or n_t == 0 or n_c == 0 or n_x == 0 or out.shape[0] != xp.shape[0]:
        return False
    with nogil:
        status = rsci_fitpack_splev_f64(&t[0], n_t, &c[0], n_c, <size_t>k,
                                        &xp[0], n_x, ext, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fitpack_splint(const double[::1] t, const double[::1] c, int k, double a, double b):
    cdef size_t n_t = t.shape[0], n_c = c.shape[0]
    cdef double res = 0.0
    cdef int status
    if k < 1 or k > 5 or n_t == 0 or n_c == 0:
        return None
    with nogil:
        status = rsci_fitpack_splint_f64(&t[0], n_t, &c[0], n_c, <size_t>k, a, b, &res)
    if check(status):
        return res
    return None


@cython.boundscheck(False)
@cython.wraparound(False)
def barycentric_eval(const double[::1] xi, const double[:, ::1] yi,
                     const double[::1] wi, const double[::1] xq, double[:, ::1] out):
    cdef size_t n_nodes = xi.shape[0], n_x = xq.shape[0]
    cdef int status
    if (n_nodes == 0 or n_x == 0 or yi.shape[0] != n_nodes or yi.shape[1] != 1
            or wi.shape[0] != n_nodes or out.shape[0] != n_x or out.shape[1] != 1):
        return False
    with nogil:
        status = rsci_barycentric_eval_f64(&xi[0], &yi[0, 0], &wi[0], n_nodes,
                                           &xq[0], n_x, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def bary_rational_eval(const double[::1] sp, const double[::1] sv,
                       const double[::1] w, const double[::1] zq, double[::1] out):
    cdef size_t n_nodes = sp.shape[0], n_z = zq.shape[0]
    cdef int status
    if (n_nodes == 0 or n_z == 0 or sv.shape[0] != n_nodes
            or w.shape[0] != n_nodes or out.shape[0] != n_z):
        return False
    with nogil:
        status = rsci_bary_rational_eval_f64(&sp[0], &sv[0], &w[0], n_nodes,
                                             &zq[0], n_z, &out[0])
    return check(status)
