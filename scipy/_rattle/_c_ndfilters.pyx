# Cython bindings for capi/src/ndfilters.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
cimport numpy as cnp
from scipy._rattle._abi cimport check

cdef extern:
    int rsci_correlate1d_f64(size_t ndim, const Py_ssize_t *shape,
                             const double *input, const Py_ssize_t *in_strides,
                             double *out, const Py_ssize_t *out_strides,
                             const double *weights, size_t nw,
                             size_t axis, int mode, double cval,
                             Py_ssize_t origin) noexcept nogil
    int rsci_gaussian_filter1d_f64(size_t ndim, const Py_ssize_t *shape,
                                   const double *input, const Py_ssize_t *in_strides,
                                   double *out, const Py_ssize_t *out_strides,
                                   double sigma, size_t order,
                                   size_t axis, int mode, double cval,
                                   double truncate, int has_radius,
                                   size_t radius) noexcept nogil
    int rsci_uniform_filter1d_f64(size_t ndim, const Py_ssize_t *shape,
                                  const double *input, const Py_ssize_t *in_strides,
                                  double *out, const Py_ssize_t *out_strides,
                                  size_t size, size_t axis, int mode, double cval,
                                  Py_ssize_t origin) noexcept nogil
    int rsci_minimum_filter1d_f64(size_t ndim, const Py_ssize_t *shape,
                                  const double *input, const Py_ssize_t *in_strides,
                                  double *out, const Py_ssize_t *out_strides,
                                  size_t size, size_t axis, int mode,
                                  double cval) noexcept nogil
    int rsci_maximum_filter1d_f64(size_t ndim, const Py_ssize_t *shape,
                                  const double *input, const Py_ssize_t *in_strides,
                                  double *out, const Py_ssize_t *out_strides,
                                  size_t size, size_t axis, int mode,
                                  double cval) noexcept nogil

    int rsci_correlate_2d_f64(const double *input, double *out,
                              size_t rows, size_t cols,
                              const double *weights, size_t kr, size_t kc,
                              int mode, double cval,
                              Py_ssize_t origin_r, Py_ssize_t origin_c) noexcept nogil
    int rsci_convolve_2d_f64(const double *input, double *out,
                             size_t rows, size_t cols,
                             const double *weights, size_t kr, size_t kc,
                             int mode, double cval,
                             Py_ssize_t origin_r, Py_ssize_t origin_c) noexcept nogil
    int rsci_gaussian_filter2d_f64(const double *input, double *out,
                                   size_t rows, size_t cols,
                                   double sigma_r, double sigma_c,
                                   int mode, double cval, double truncate) noexcept nogil
    int rsci_gaussian_filter3d_f64(const double *input, double *out,
                                   size_t d, size_t h, size_t w,
                                   double sigma_d, double sigma_h, double sigma_w,
                                   int mode, double cval, double truncate) noexcept nogil
    int rsci_uniform_filter2d_f64(const double *input, double *out,
                                  size_t rows, size_t cols,
                                  size_t size_r, size_t size_c,
                                  int mode, double cval) noexcept nogil
    int rsci_uniform_filter3d_f64(const double *input, double *out,
                                  size_t d, size_t h, size_t w,
                                  size_t size_d, size_t size_h, size_t size_w,
                                  int mode, double cval) noexcept nogil
    int rsci_sobel_2d_f64(const double *input, double *out,
                          size_t rows, size_t cols, size_t axis,
                          int mode, double cval) noexcept nogil
    int rsci_prewitt_2d_f64(const double *input, double *out,
                            size_t rows, size_t cols, size_t axis,
                            int mode, double cval) noexcept nogil
    int rsci_laplace_2d_f64(const double *input, double *out,
                            size_t rows, size_t cols,
                            int mode, double cval) noexcept nogil
    int rsci_gaussian_laplace_1d_f64(const double *input, double *out, size_t n,
                                     double sigma, int mode, double cval,
                                     double truncate) noexcept nogil
    int rsci_gaussian_laplace_2d_f64(const double *input, double *out,
                                     size_t rows, size_t cols,
                                     double sigma_r, double sigma_c,
                                     int mode, double cval, double truncate) noexcept nogil
    int rsci_gaussian_laplace_3d_f64(const double *input, double *out,
                                     size_t d, size_t h, size_t w,
                                     double sigma_d, double sigma_h, double sigma_w,
                                     int mode, double cval, double truncate) noexcept nogil
    int rsci_gaussian_gradient_magnitude_1d_f64(const double *input, double *out, size_t n,
                                                double sigma, int mode, double cval,
                                                double truncate) noexcept nogil
    int rsci_gaussian_gradient_magnitude_2d_f64(const double *input, double *out,
                                                size_t rows, size_t cols,
                                                double sigma_r, double sigma_c,
                                                int mode, double cval,
                                                double truncate) noexcept nogil
    int rsci_gaussian_gradient_magnitude_3d_f64(const double *input, double *out,
                                                size_t d, size_t h, size_t w,
                                                double sigma_d, double sigma_h, double sigma_w,
                                                int mode, double cval,
                                                double truncate) noexcept nogil

    int rsci_minimum_filter2d_f64(const double *input, double *out,
                                  size_t rows, size_t cols,
                                  size_t size_r, size_t size_c,
                                  int mode, double cval) noexcept nogil
    int rsci_maximum_filter2d_f64(const double *input, double *out,
                                  size_t rows, size_t cols,
                                  size_t size_r, size_t size_c,
                                  int mode, double cval) noexcept nogil
    int rsci_median_filter1d_f64(const double *input, double *out, size_t n,
                                 size_t size, int mode, double cval) noexcept nogil
    int rsci_median_filter2d_f64(const double *input, double *out,
                                 size_t rows, size_t cols,
                                 size_t size_r, size_t size_c,
                                 int mode, double cval) noexcept nogil
    int rsci_percentile_filter1d_f64(const double *input, double *out, size_t n,
                                     double percentile, size_t size,
                                     int mode, double cval) noexcept nogil
    int rsci_rank_filter1d_f64(const double *input, double *out, size_t n,
                               Py_ssize_t rank, size_t size,
                               int mode, double cval) noexcept nogil
    int rsci_rank_filter2d_f64(const double *input, double *out,
                               size_t rows, size_t cols, Py_ssize_t rank,
                               size_t size_r, size_t size_c,
                               int mode, double cval) noexcept nogil

    int rsci_fourier_shift_1d_f64(const double *input, double *out,
                                  size_t n, double shift) noexcept nogil
    int rsci_fourier_shift_2d_f64(const double *input, double *out,
                                  size_t rows, size_t cols,
                                  double shift_r, double shift_c) noexcept nogil
    int rsci_fourier_gaussian_1d_f64(const double *input, double *out,
                                     size_t len, double sigma,
                                     Py_ssize_t n_real) noexcept nogil
    int rsci_fourier_gaussian_2d_f64(const double *input, double *out,
                                     size_t rows, size_t cols,
                                     double sigma_r, double sigma_c,
                                     Py_ssize_t n_real) noexcept nogil
    int rsci_fourier_uniform_1d_f64(const double *input, double *out,
                                    size_t len, double size,
                                    Py_ssize_t n_real) noexcept nogil
    int rsci_fourier_uniform_2d_f64(const double *input, double *out,
                                    size_t rows, size_t cols,
                                    double size_r, double size_c,
                                    Py_ssize_t n_real) noexcept nogil
    int rsci_fourier_ellipsoid_2d_f64(const double *input, double *out,
                                      size_t rows, size_t cols,
                                      double size_r, double size_c,
                                      Py_ssize_t n_real) noexcept nogil


# ============================================================================
# 1. 1D strided filters
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def correlate1d_f64(cnp.ndarray inp, const double[::1] weights, size_t axis,
                    cnp.ndarray out, int mode, double cval, Py_ssize_t origin):
    cdef size_t ndim = cnp.PyArray_NDIM(inp)
    cdef size_t nw = weights.shape[0]
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(inp)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(inp)
    cdef const Py_ssize_t *in_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(inp)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or nw == 0:
        return False
    with nogil:
        status = rsci_correlate1d_f64(ndim, shape, in_ptr, in_strides,
                                      out_ptr, out_strides, &weights[0], nw,
                                      axis, mode, cval, origin)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_filter1d_f64(cnp.ndarray inp, cnp.ndarray out, double sigma,
                          size_t order, size_t axis, int mode, double cval,
                          double truncate, int has_radius, size_t radius):
    cdef size_t ndim = cnp.PyArray_NDIM(inp)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(inp)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(inp)
    cdef const Py_ssize_t *in_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(inp)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0:
        return False
    with nogil:
        status = rsci_gaussian_filter1d_f64(ndim, shape, in_ptr, in_strides,
                                           out_ptr, out_strides, sigma, order,
                                           axis, mode, cval, truncate,
                                           has_radius, radius)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def uniform_filter1d_f64(cnp.ndarray inp, size_t size, size_t axis,
                         cnp.ndarray out, int mode, double cval,
                         Py_ssize_t origin):
    cdef size_t ndim = cnp.PyArray_NDIM(inp)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(inp)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(inp)
    cdef const Py_ssize_t *in_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(inp)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or size == 0:
        return False
    with nogil:
        status = rsci_uniform_filter1d_f64(ndim, shape, in_ptr, in_strides,
                                           out_ptr, out_strides, size,
                                           axis, mode, cval, origin)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def minimum_filter1d_f64(cnp.ndarray inp, size_t size, size_t axis,
                         cnp.ndarray out, int mode, double cval):
    cdef size_t ndim = cnp.PyArray_NDIM(inp)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(inp)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(inp)
    cdef const Py_ssize_t *in_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(inp)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or size == 0:
        return False
    with nogil:
        status = rsci_minimum_filter1d_f64(ndim, shape, in_ptr, in_strides,
                                           out_ptr, out_strides, size,
                                           axis, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def maximum_filter1d_f64(cnp.ndarray inp, size_t size, size_t axis,
                         cnp.ndarray out, int mode, double cval):
    cdef size_t ndim = cnp.PyArray_NDIM(inp)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(inp)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(inp)
    cdef const Py_ssize_t *in_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(inp)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or size == 0:
        return False
    with nogil:
        status = rsci_maximum_filter1d_f64(ndim, shape, in_ptr, in_strides,
                                           out_ptr, out_strides, size,
                                           axis, mode, cval)
    return check(status)


# ============================================================================
# 2. 2D / 3D C-contiguous linear filters
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def correlate_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                     const double[:, ::1] weights, int mode, double cval,
                     Py_ssize_t origin_r, Py_ssize_t origin_c):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t kr = weights.shape[0], kc = weights.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or kr == 0 or kc == 0:
        return False
    with nogil:
        status = rsci_correlate_2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                       &weights[0, 0], kr, kc, mode, cval,
                                       origin_r, origin_c)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def convolve_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                    const double[:, ::1] weights, int mode, double cval,
                    Py_ssize_t origin_r, Py_ssize_t origin_c):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t kr = weights.shape[0], kc = weights.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or kr == 0 or kc == 0:
        return False
    with nogil:
        status = rsci_convolve_2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                      &weights[0, 0], kr, kc, mode, cval,
                                      origin_r, origin_c)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                          double sigma_r, double sigma_c, int mode,
                          double cval, double truncate):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_gaussian_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                            sigma_r, sigma_c, mode, cval, truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_filter3d_f64(const double[:, :, ::1] inp, double[:, :, ::1] out,
                          double sigma_d, double sigma_h, double sigma_w,
                          int mode, double cval, double truncate):
    cdef size_t d = inp.shape[0], h = inp.shape[1], w = inp.shape[2]
    cdef int status
    if d == 0 or h == 0 or w == 0:
        return False
    with nogil:
        status = rsci_gaussian_filter3d_f64(&inp[0, 0, 0], &out[0, 0, 0], d, h, w,
                                            sigma_d, sigma_h, sigma_w,
                                            mode, cval, truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def uniform_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                         size_t size_r, size_t size_c, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_uniform_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                           size_r, size_c, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def uniform_filter3d_f64(const double[:, :, ::1] inp, double[:, :, ::1] out,
                         size_t size_d, size_t size_h, size_t size_w,
                         int mode, double cval):
    cdef size_t d = inp.shape[0], h = inp.shape[1], w = inp.shape[2]
    cdef int status
    if d == 0 or h == 0 or w == 0:
        return False
    with nogil:
        status = rsci_uniform_filter3d_f64(&inp[0, 0, 0], &out[0, 0, 0], d, h, w,
                                           size_d, size_h, size_w, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def sobel_2d_f64(const double[:, ::1] inp, double[:, ::1] out, size_t axis,
                 int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_sobel_2d_f64(&inp[0, 0], &out[0, 0], rows, cols, axis, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def prewitt_2d_f64(const double[:, ::1] inp, double[:, ::1] out, size_t axis,
                   int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_prewitt_2d_f64(&inp[0, 0], &out[0, 0], rows, cols, axis, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def laplace_2d_f64(const double[:, ::1] inp, double[:, ::1] out, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_laplace_2d_f64(&inp[0, 0], &out[0, 0], rows, cols, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_laplace_1d_f64(const double[::1] inp, double[::1] out, double sigma,
                            int mode, double cval, double truncate):
    cdef size_t n = inp.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_gaussian_laplace_1d_f64(&inp[0], &out[0], n, sigma,
                                              mode, cval, truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_laplace_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                            double sigma_r, double sigma_c, int mode,
                            double cval, double truncate):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_gaussian_laplace_2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                              sigma_r, sigma_c, mode, cval, truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_laplace_3d_f64(const double[:, :, ::1] inp, double[:, :, ::1] out,
                            double sigma_d, double sigma_h, double sigma_w,
                            int mode, double cval, double truncate):
    cdef size_t d = inp.shape[0], h = inp.shape[1], w = inp.shape[2]
    cdef int status
    if d == 0 or h == 0 or w == 0:
        return False
    with nogil:
        status = rsci_gaussian_laplace_3d_f64(&inp[0, 0, 0], &out[0, 0, 0], d, h, w,
                                              sigma_d, sigma_h, sigma_w,
                                              mode, cval, truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_gradient_magnitude_1d_f64(const double[::1] inp, double[::1] out,
                                       double sigma, int mode, double cval,
                                       double truncate):
    cdef size_t n = inp.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_gaussian_gradient_magnitude_1d_f64(&inp[0], &out[0], n, sigma,
                                                         mode, cval, truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_gradient_magnitude_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                                       double sigma_r, double sigma_c, int mode,
                                       double cval, double truncate):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_gaussian_gradient_magnitude_2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                                         sigma_r, sigma_c, mode, cval,
                                                         truncate)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gaussian_gradient_magnitude_3d_f64(const double[:, :, ::1] inp, double[:, :, ::1] out,
                                       double sigma_d, double sigma_h, double sigma_w,
                                       int mode, double cval, double truncate):
    cdef size_t d = inp.shape[0], h = inp.shape[1], w = inp.shape[2]
    cdef int status
    if d == 0 or h == 0 or w == 0:
        return False
    with nogil:
        status = rsci_gaussian_gradient_magnitude_3d_f64(&inp[0, 0, 0], &out[0, 0, 0],
                                                         d, h, w,
                                                         sigma_d, sigma_h, sigma_w,
                                                         mode, cval, truncate)
    return check(status)


# ============================================================================
# 3. Order-statistic / rank / median / min / max filters
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def minimum_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                         size_t size_r, size_t size_c, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_minimum_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                           size_r, size_c, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def maximum_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                         size_t size_r, size_t size_c, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_maximum_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                           size_r, size_c, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def median_filter1d_f64(const double[::1] inp, double[::1] out, size_t size,
                        int mode, double cval):
    cdef size_t n = inp.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_median_filter1d_f64(&inp[0], &out[0], n, size, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def median_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                        size_t size_r, size_t size_c, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_median_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                          size_r, size_c, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def percentile_filter1d_f64(const double[::1] inp, double[::1] out,
                            double percentile, size_t size, int mode, double cval):
    cdef size_t n = inp.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_percentile_filter1d_f64(&inp[0], &out[0], n, percentile,
                                              size, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def rank_filter1d_f64(const double[::1] inp, double[::1] out,
                      Py_ssize_t rank, size_t size, int mode, double cval):
    cdef size_t n = inp.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_rank_filter1d_f64(&inp[0], &out[0], n, rank, size, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def rank_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                      Py_ssize_t rank, size_t size_r, size_t size_c,
                      int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_rank_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                        rank, size_r, size_c, mode, cval)
    return check(status)


# ============================================================================
# 4. Fourier-domain filters (complex128 interleaved C-contiguous)
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_shift_1d_f64(const double complex[::1] inp, double complex[::1] out,
                         double shift):
    cdef size_t n = inp.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_fourier_shift_1d_f64(<const double *>&inp[0], <double *>&out[0],
                                           n, shift)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_shift_2d_f64(const double complex[:, ::1] inp, double complex[:, ::1] out,
                         double shift_r, double shift_c):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_fourier_shift_2d_f64(<const double *>&inp[0, 0], <double *>&out[0, 0],
                                           rows, cols, shift_r, shift_c)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_gaussian_1d_f64(const double complex[::1] inp, double complex[::1] out,
                            double sigma, Py_ssize_t n_real):
    cdef size_t length = inp.shape[0]
    cdef int status
    if length == 0:
        return False
    with nogil:
        status = rsci_fourier_gaussian_1d_f64(<const double *>&inp[0], <double *>&out[0],
                                              length, sigma, n_real)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_gaussian_2d_f64(const double complex[:, ::1] inp, double complex[:, ::1] out,
                            double sigma_r, double sigma_c, Py_ssize_t n_real):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_fourier_gaussian_2d_f64(<const double *>&inp[0, 0], <double *>&out[0, 0],
                                              rows, cols, sigma_r, sigma_c, n_real)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_uniform_1d_f64(const double complex[::1] inp, double complex[::1] out,
                           double size, Py_ssize_t n_real):
    cdef size_t length = inp.shape[0]
    cdef int status
    if length == 0:
        return False
    with nogil:
        status = rsci_fourier_uniform_1d_f64(<const double *>&inp[0], <double *>&out[0],
                                             length, size, n_real)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_uniform_2d_f64(const double complex[:, ::1] inp, double complex[:, ::1] out,
                           double size_r, double size_c, Py_ssize_t n_real):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_fourier_uniform_2d_f64(<const double *>&inp[0, 0], <double *>&out[0, 0],
                                             rows, cols, size_r, size_c, n_real)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fourier_ellipsoid_2d_f64(const double complex[:, ::1] inp, double complex[:, ::1] out,
                             double size_r, double size_c, Py_ssize_t n_real):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows <= 1 or cols <= 1:
        return False
    with nogil:
        status = rsci_fourier_ellipsoid_2d_f64(<const double *>&inp[0, 0],
                                               <double *>&out[0, 0],
                                               rows, cols, size_r, size_c, n_real)
    return check(status)
