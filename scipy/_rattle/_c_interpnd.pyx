# Cython bindings for capi/src/interpnd.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
from libc.stdint cimport int64_t
from scipy._rattle._abi cimport check

cdef extern:
    int rsci_rgi_linear_f64(const double *const *grid_ptrs, const size_t *grid_lens,
                            size_t ndim, const double *values, size_t values_len,
                            const double *xi, size_t npts, double *out) noexcept nogil
    int rsci_rgi_nearest_f64(const double *const *grid_ptrs, const size_t *grid_lens,
                             size_t ndim, const double *values, size_t values_len,
                             const double *xi, size_t npts, double *out) noexcept nogil
    int rsci_ndbspline_eval_f64(const double *xi, size_t npts, size_t ndim,
                                const double *t, size_t max_len_t,
                                const int64_t *len_t, const int64_t *k,
                                const int64_t *nu, int extrapolate,
                                const double *c1, size_t num_c1, size_t num_c_tr,
                                const int64_t *strides_c1, double *out) noexcept nogil
    int rsci_bispev_f64(const double *tx, size_t n_tx, const double *ty, size_t n_ty,
                        const double *c, size_t n_c, size_t kx, size_t ky,
                        const double *x, size_t mx, const double *y, size_t my,
                        double *out) noexcept nogil
    int rsci_bispeu_f64(const double *tx, size_t n_tx, const double *ty, size_t n_ty,
                        const double *c, size_t n_c, size_t kx, size_t ky,
                        const double *x, const double *y, size_t m,
                        double *out) noexcept nogil
    int rsci_rbf_eval_f64(const double *x, size_t q, size_t ndim,
                          const double *y, size_t p, int kernel_id, double epsilon,
                          const int64_t *powers, size_t r,
                          const double *shift, const double *scale,
                          const double *coeffs, size_t s,
                          size_t coeffs_sr, size_t coeffs_sc,
                          double *out) noexcept nogil
    int rsci_legacy_rbf_eval_f64(const double *xa, size_t ndim, size_t q,
                                 const double *xi, size_t n,
                                 const double *nodes, size_t s,
                                 size_t nodes_sr, size_t nodes_sc,
                                 int kernel_id, double epsilon,
                                 double *out) noexcept nogil


@cython.boundscheck(False)
@cython.wraparound(False)
cdef bint _rgi_dispatch(tuple grid, const double[::1] values_flat,
                        const double[:, ::1] xi, double[::1] out,
                        bint is_linear) except -1:
    cdef size_t ndim = len(grid)
    cdef size_t npts = xi.shape[0]
    cdef size_t d
    cdef const double *ptrs[8]
    cdef size_t lens[8]
    cdef const double[::1] g
    cdef size_t values_len = values_flat.shape[0]
    cdef int status

    if ndim == 0 or ndim > 8 or npts == 0 or xi.shape[1] != ndim or out.shape[0] != npts:
        return False
    if is_linear and ndim > 6:
        return False

    for d in range(ndim):
        g = grid[d]
        if g.shape[0] == 0:
            return False
        ptrs[d] = &g[0]
        lens[d] = g.shape[0]

    with nogil:
        if is_linear:
            status = rsci_rgi_linear_f64(ptrs, lens, ndim, &values_flat[0],
                                         values_len, &xi[0, 0], npts, &out[0])
        else:
            status = rsci_rgi_nearest_f64(ptrs, lens, ndim, &values_flat[0],
                                          values_len, &xi[0, 0], npts, &out[0])
    return check(status)


def rgi_linear(tuple grid, const double[::1] values_flat,
               const double[:, ::1] xi, double[::1] out):
    return _rgi_dispatch(grid, values_flat, xi, out, True)


def rgi_nearest(tuple grid, const double[::1] values_flat,
                const double[:, ::1] xi, double[::1] out):
    return _rgi_dispatch(grid, values_flat, xi, out, False)


@cython.boundscheck(False)
@cython.wraparound(False)
def ndbspline_eval(const double[:, ::1] xi, const double[:, ::1] t,
                   const int64_t[::1] len_t, const int64_t[::1] k,
                   const int64_t[::1] nu, bint extrapolate,
                   const double[::1] c1, size_t num_c_tr,
                   const int64_t[::1] strides_c1, double[:, ::1] out):
    cdef size_t npts = xi.shape[0], ndim = xi.shape[1]
    cdef size_t max_len_t = t.shape[1], num_c1 = c1.shape[0]
    cdef int status
    if (npts == 0 or ndim == 0 or ndim > 8 or num_c_tr == 0
            or t.shape[0] != ndim or len_t.shape[0] != ndim
            or k.shape[0] != ndim or nu.shape[0] != ndim
            or strides_c1.shape[0] < ndim
            or out.shape[0] != npts or out.shape[1] != num_c_tr):
        return False
    with nogil:
        status = rsci_ndbspline_eval_f64(&xi[0, 0], npts, ndim,
                                         &t[0, 0], max_len_t,
                                         &len_t[0], &k[0], &nu[0],
                                         extrapolate,
                                         &c1[0], num_c1, num_c_tr,
                                         &strides_c1[0], &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def bispev(const double[::1] tx, const double[::1] ty, const double[::1] c,
           int kx, int ky, const double[::1] x, const double[::1] y,
           double[:, ::1] out):
    cdef size_t n_tx = tx.shape[0], n_ty = ty.shape[0], n_c = c.shape[0]
    cdef size_t mx = x.shape[0], my = y.shape[0]
    cdef int status
    if (kx < 1 or kx > 5 or ky < 1 or ky > 5
            or n_tx == 0 or n_ty == 0 or n_c == 0
            or mx == 0 or my == 0
            or out.shape[0] != mx or out.shape[1] != my):
        return False
    with nogil:
        status = rsci_bispev_f64(&tx[0], n_tx, &ty[0], n_ty, &c[0], n_c,
                                 <size_t>kx, <size_t>ky,
                                 &x[0], mx, &y[0], my, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def bispeu(const double[::1] tx, const double[::1] ty, const double[::1] c,
           int kx, int ky, const double[::1] x, const double[::1] y,
           double[::1] out):
    cdef size_t n_tx = tx.shape[0], n_ty = ty.shape[0], n_c = c.shape[0]
    cdef size_t m = x.shape[0]
    cdef int status
    if (kx < 1 or kx > 5 or ky < 1 or ky > 5
            or n_tx == 0 or n_ty == 0 or n_c == 0
            or m == 0 or y.shape[0] != m or out.shape[0] != m):
        return False
    with nogil:
        status = rsci_bispeu_f64(&tx[0], n_tx, &ty[0], n_ty, &c[0], n_c,
                                 <size_t>kx, <size_t>ky,
                                 &x[0], &y[0], m, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def rbf_eval(const double[:, ::1] x, const double[:, ::1] y,
             int kernel_id, double epsilon,
             const int64_t[:, ::1] powers,
             const double[::1] shift, const double[::1] scale,
             const double[:, :] coeffs, double[:, ::1] out):
    cdef size_t q = x.shape[0], ndim = x.shape[1]
    cdef size_t p = y.shape[0], r = powers.shape[0]
    cdef size_t s = coeffs.shape[1]
    cdef Py_ssize_t sr = coeffs.strides[0], sc = coeffs.strides[1]
    cdef const int64_t *powers_ptr = NULL
    cdef int status
    if (q == 0 or ndim == 0 or p == 0 or s == 0
            or y.shape[1] != ndim or powers.shape[1] != ndim
            or shift.shape[0] != ndim or scale.shape[0] != ndim
            or coeffs.shape[0] != p + r
            or out.shape[0] != q or out.shape[1] != s):
        return False
    if sr < 0 or sc < 0 or (sr % 8) != 0 or (sc % 8) != 0:
        return False
    if r > 0:
        powers_ptr = &powers[0, 0]
    with nogil:
        status = rsci_rbf_eval_f64(&x[0, 0], q, ndim, &y[0, 0], p,
                                   kernel_id, epsilon,
                                   powers_ptr, r,
                                   &shift[0], &scale[0],
                                   &coeffs[0, 0], s,
                                   <size_t>(sr // 8), <size_t>(sc // 8),
                                   &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def legacy_rbf_eval(const double[:, ::1] xa, const double[:, ::1] xi,
                    const double[:, :] nodes, int kernel_id, double epsilon,
                    double[:, ::1] out):
    cdef size_t ndim = xa.shape[0], q = xa.shape[1]
    cdef size_t n = xi.shape[1], s = nodes.shape[1]
    cdef Py_ssize_t sr = nodes.strides[0], sc = nodes.strides[1]
    cdef int status
    if (ndim == 0 or q == 0 or n == 0 or s == 0
            or xi.shape[0] != ndim or nodes.shape[0] != n
            or out.shape[0] != q or out.shape[1] != s):
        return False
    if sr < 0 or sc < 0 or (sr % 8) != 0 or (sc % 8) != 0:
        return False
    with nogil:
        status = rsci_legacy_rbf_eval_f64(&xa[0, 0], ndim, q, &xi[0, 0], n,
                                          &nodes[0, 0], s,
                                          <size_t>(sr // 8), <size_t>(sc // 8),
                                          kernel_id, epsilon, &out[0, 0])
    return check(status)
