# Cython bindings for capi/src/sigfilt.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
cimport numpy as cnp
import numpy as np
from scipy._rattle._abi cimport check

# A plain `extern` block makes Cython emit the C prototypes itself; there is no header.
cdef extern:
    int rsci_proved_kernels_active() noexcept nogil
    int rsci_sosfilt_f64(const double *sos, size_t n_sections, double *x, double *zi,
                         size_t n_signals, size_t n_samples) noexcept nogil
    int rsci_sosfilt_f32(const float *sos, size_t n_sections, float *x, float *zi,
                         size_t n_signals, size_t n_samples) noexcept nogil
    int rsci_lfilter_f64(const double *b, size_t nb, const double *a, size_t na,
                         const double *x, double *out, const double *zi, double *zf,
                         size_t n_signals, size_t n_samples) noexcept nogil
    int rsci_lfilter_f32(const float *b, size_t nb, const float *a, size_t na,
                         const float *x, float *out, const float *zi, float *zf,
                         size_t n_signals, size_t n_samples) noexcept nogil
    int rsci_lfilter_strided_f64(const double *b, size_t nb, const double *a, size_t na,
                                 size_t ndim, const Py_ssize_t *shape,
                                 const double *x, const Py_ssize_t *x_strides,
                                 double *out, const Py_ssize_t *out_strides,
                                 const double *zi, const Py_ssize_t *zi_strides,
                                 double *zf, const Py_ssize_t *zf_strides,
                                 size_t axis) noexcept nogil
    int rsci_lfilter_strided_f32(const float *b, size_t nb, const float *a, size_t na,
                                 size_t ndim, const Py_ssize_t *shape,
                                 const float *x, const Py_ssize_t *x_strides,
                                 float *out, const Py_ssize_t *out_strides,
                                 const float *zi, const Py_ssize_t *zi_strides,
                                 float *zf, const Py_ssize_t *zf_strides,
                                 size_t axis) noexcept nogil
    int rsci_upfirdn_f64(const double *h, size_t nh, const double *x, double *out,
                         size_t n_signals, size_t len_x, size_t len_out,
                         size_t up, size_t down) noexcept nogil
    int rsci_upfirdn_f32(const float *h, size_t nh, const float *x, float *out,
                         size_t n_signals, size_t len_x, size_t len_out,
                         size_t up, size_t down) noexcept nogil
    int rsci_upfirdn_strided_f64(const double *h, size_t nh, size_t ndim,
                                 const double *x, const Py_ssize_t *x_shape,
                                 const Py_ssize_t *x_strides,
                                 double *out, const Py_ssize_t *out_shape,
                                 const Py_ssize_t *out_strides,
                                 size_t up, size_t down, size_t axis) noexcept nogil
    int rsci_upfirdn_strided_f32(const float *h, size_t nh, size_t ndim,
                                 const float *x, const Py_ssize_t *x_shape,
                                 const Py_ssize_t *x_strides,
                                 float *out, const Py_ssize_t *out_shape,
                                 const Py_ssize_t *out_strides,
                                 size_t up, size_t down, size_t axis) noexcept nogil
    int rsci_sosfiltfilt_f64(const double *sos, size_t n_sections,
                             const double *x, double *out,
                             size_t n_signals, size_t n_samples,
                             int padtype, int has_padlen, size_t padlen) noexcept nogil
    int rsci_sepfir2d_f64(const double *input, double *out, size_t rows, size_t cols,
                          const double *hrow, size_t nhrow,
                          const double *hcol, size_t nhcol) noexcept nogil
    int rsci_symiirorder1_f64(const double *input, double *out,
                              size_t n_signals, size_t n_samples,
                              double c0, double z1, double precision) noexcept nogil
    int rsci_symiirorder2_f64(const double *input, double *out,
                              size_t n_signals, size_t n_samples,
                              double r, double omega, double precision) noexcept nogil
    int rsci_cspline1d_f64(const double *signal, size_t n, double lamb,
                           double *out) noexcept nogil
    int rsci_qspline1d_f64(const double *signal, size_t n, double lamb,
                           double *out) noexcept nogil
    int rsci_cspline1d_eval_f64(const double *cj, size_t n_cj,
                                const double *newx, size_t n_x,
                                double dx, double x0, double *out) noexcept nogil
    int rsci_qspline1d_eval_f64(const double *cj, size_t n_cj,
                                const double *newx, size_t n_x,
                                double dx, double x0, double *out) noexcept nogil
    int rsci_cspline2d_f64(const double *signal, size_t rows, size_t cols,
                           double lamb, double precision, double *out) noexcept nogil
    int rsci_qspline2d_f64(const double *signal, size_t rows, size_t cols,
                           double lamb, double precision, double *out) noexcept nogil
    int rsci_gauss_spline_f64(const double *x, size_t len, size_t n,
                              double *out) noexcept nogil


def proved_kernels_active():
    return bool(rsci_proved_kernels_active())


@cython.boundscheck(False)
@cython.wraparound(False)
def sosfilt(const cython.floating[:, ::1] sos, cython.floating[:, ::1] x,
            cython.floating[:, :, ::1] zi):
    cdef size_t n_sections = sos.shape[0], n_signals = x.shape[0], n_samples = x.shape[1]
    cdef int status
    if n_sections == 0 or n_signals == 0 or n_samples == 0:
        return False
    with nogil:
        if cython.floating is double:
            status = rsci_sosfilt_f64(&sos[0, 0], n_sections, &x[0, 0], &zi[0, 0, 0],
                                      n_signals, n_samples)
        else:
            status = rsci_sosfilt_f32(&sos[0, 0], n_sections, &x[0, 0], &zi[0, 0, 0],
                                      n_signals, n_samples)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def lfilter_contig(const cython.floating[::1] b, const cython.floating[::1] a,
                   const cython.floating[:, ::1] x, cython.floating[:, ::1] out,
                   object zi_obj, object zf_obj):
    cdef size_t nb = b.shape[0], na = a.shape[0]
    cdef size_t n_signals = x.shape[0], n_samples = x.shape[1]
    cdef const cython.floating *zi_ptr = NULL
    cdef cython.floating *zf_ptr = NULL
    cdef cnp.ndarray zi_arr, zf_arr
    cdef int status
    if nb == 0 or na == 0 or n_signals == 0 or n_samples == 0:
        return False
    if zi_obj is not None:
        zi_arr = zi_obj
        zf_arr = zf_obj
        zi_ptr = <const cython.floating *>cnp.PyArray_DATA(zi_arr)
        zf_ptr = <cython.floating *>cnp.PyArray_DATA(zf_arr)
    with nogil:
        if cython.floating is double:
            status = rsci_lfilter_f64(&b[0], nb, &a[0], na,
                                      &x[0, 0], &out[0, 0], zi_ptr, zf_ptr,
                                      n_signals, n_samples)
        else:
            status = rsci_lfilter_f32(&b[0], nb, &a[0], na,
                                      &x[0, 0], &out[0, 0], zi_ptr, zf_ptr,
                                      n_signals, n_samples)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def lfilter_strided(const cython.floating[::1] b, const cython.floating[::1] a,
                    cnp.ndarray x, cnp.ndarray out,
                    object zi_obj, object zf_obj, size_t axis):
    cdef size_t nb = b.shape[0], na = a.shape[0]
    cdef size_t ndim = cnp.PyArray_NDIM(x)
    cdef const cython.floating *x_ptr = <const cython.floating *>cnp.PyArray_DATA(x)
    cdef cython.floating *out_ptr = <cython.floating *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(x)
    cdef const Py_ssize_t *x_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(x)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef const cython.floating *zi_ptr = NULL
    cdef const Py_ssize_t *zi_strides = NULL
    cdef cython.floating *zf_ptr = NULL
    cdef const Py_ssize_t *zf_strides = NULL
    cdef cnp.ndarray zi_arr, zf_arr
    cdef int status
    if nb == 0 or na == 0 or ndim == 0 or axis >= ndim:
        return False
    if zi_obj is not None:
        zi_arr = zi_obj
        zf_arr = zf_obj
        zi_ptr = <const cython.floating *>cnp.PyArray_DATA(zi_arr)
        zi_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(zi_arr)
        zf_ptr = <cython.floating *>cnp.PyArray_DATA(zf_arr)
        zf_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(zf_arr)
    with nogil:
        if cython.floating is double:
            status = rsci_lfilter_strided_f64(
                &b[0], nb, &a[0], na, ndim, shape,
                x_ptr, x_strides, out_ptr, out_strides,
                zi_ptr, zi_strides, zf_ptr, zf_strides, axis)
        else:
            status = rsci_lfilter_strided_f32(
                &b[0], nb, &a[0], na, ndim, shape,
                x_ptr, x_strides, out_ptr, out_strides,
                zi_ptr, zi_strides, zf_ptr, zf_strides, axis)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def upfirdn_contig(const cython.floating[::1] h, const cython.floating[:, ::1] x,
                   cython.floating[:, ::1] out, size_t up, size_t down):
    cdef size_t nh = h.shape[0]
    cdef size_t n_signals = x.shape[0], len_x = x.shape[1], len_out = out.shape[1]
    cdef int status
    if nh == 0 or n_signals == 0 or len_x == 0 or len_out == 0:
        return False
    with nogil:
        if cython.floating is double:
            status = rsci_upfirdn_f64(&h[0], nh, &x[0, 0], &out[0, 0],
                                      n_signals, len_x, len_out, up, down)
        else:
            status = rsci_upfirdn_f32(&h[0], nh, &x[0, 0], &out[0, 0],
                                      n_signals, len_x, len_out, up, down)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def upfirdn_strided(const cython.floating[::1] h, cnp.ndarray x, cnp.ndarray out,
                    size_t up, size_t down, size_t axis):
    cdef size_t nh = h.shape[0]
    cdef size_t ndim = cnp.PyArray_NDIM(x)
    cdef const cython.floating *x_ptr = <const cython.floating *>cnp.PyArray_DATA(x)
    cdef cython.floating *out_ptr = <cython.floating *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *x_shape = <const Py_ssize_t *>cnp.PyArray_DIMS(x)
    cdef const Py_ssize_t *x_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(x)
    cdef const Py_ssize_t *out_shape = <const Py_ssize_t *>cnp.PyArray_DIMS(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if nh == 0 or ndim == 0 or axis >= ndim:
        return False
    with nogil:
        if cython.floating is double:
            status = rsci_upfirdn_strided_f64(
                &h[0], nh, ndim, x_ptr, x_shape, x_strides,
                out_ptr, out_shape, out_strides, up, down, axis)
        else:
            status = rsci_upfirdn_strided_f32(
                &h[0], nh, ndim, x_ptr, x_shape, x_strides,
                out_ptr, out_shape, out_strides, up, down, axis)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def sosfiltfilt_f64(const double[:, ::1] sos, const double[:, ::1] x,
                    double[:, ::1] out, int padtype, int has_padlen, size_t padlen):
    cdef size_t n_sections = sos.shape[0], n_signals = x.shape[0], n_samples = x.shape[1]
    cdef int status
    if n_sections == 0 or n_signals == 0 or n_samples == 0:
        return False
    with nogil:
        status = rsci_sosfiltfilt_f64(&sos[0, 0], n_sections, &x[0, 0], &out[0, 0],
                                      n_signals, n_samples, padtype, has_padlen, padlen)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def sepfir2d_f64(const double[:, ::1] input, double[:, ::1] out,
                 const double[::1] hrow, const double[::1] hcol):
    cdef size_t rows = input.shape[0], cols = input.shape[1]
    cdef size_t nhrow = hrow.shape[0], nhcol = hcol.shape[0]
    cdef int status
    if rows == 0 or cols == 0 or nhrow == 0 or nhcol == 0:
        return False
    with nogil:
        status = rsci_sepfir2d_f64(&input[0, 0], &out[0, 0], rows, cols,
                                   &hrow[0], nhrow, &hcol[0], nhcol)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def symiirorder1_f64(const double[:, ::1] input, double[:, ::1] out,
                     double c0, double z1, double precision):
    cdef size_t n_signals = input.shape[0], n_samples = input.shape[1]
    cdef int status
    if n_signals == 0 or n_samples == 0:
        return False
    with nogil:
        status = rsci_symiirorder1_f64(&input[0, 0], &out[0, 0], n_signals, n_samples,
                                       c0, z1, precision)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def symiirorder2_f64(const double[:, ::1] input, double[:, ::1] out,
                     double r, double omega, double precision):
    cdef size_t n_signals = input.shape[0], n_samples = input.shape[1]
    cdef int status
    if n_signals == 0 or n_samples == 0:
        return False
    with nogil:
        status = rsci_symiirorder2_f64(&input[0, 0], &out[0, 0], n_signals, n_samples,
                                       r, omega, precision)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def cspline1d_f64(const double[::1] signal, double lamb, double[::1] out):
    cdef size_t n = signal.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_cspline1d_f64(&signal[0], n, lamb, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def qspline1d_f64(const double[::1] signal, double lamb, double[::1] out):
    cdef size_t n = signal.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_qspline1d_f64(&signal[0], n, lamb, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def cspline1d_eval_f64(const double[::1] cj, const double[::1] newx,
                       double dx, double x0, double[::1] out):
    cdef size_t n_cj = cj.shape[0], n_x = newx.shape[0]
    cdef int status
    if n_cj == 0 or n_x == 0:
        return False
    with nogil:
        status = rsci_cspline1d_eval_f64(&cj[0], n_cj, &newx[0], n_x, dx, x0, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def qspline1d_eval_f64(const double[::1] cj, const double[::1] newx,
                       double dx, double x0, double[::1] out):
    cdef size_t n_cj = cj.shape[0], n_x = newx.shape[0]
    cdef int status
    if n_cj == 0 or n_x == 0:
        return False
    with nogil:
        status = rsci_qspline1d_eval_f64(&cj[0], n_cj, &newx[0], n_x, dx, x0, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def cspline2d_f64(const double[:, ::1] signal, double lamb, double precision,
                  double[:, ::1] out):
    cdef size_t rows = signal.shape[0], cols = signal.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_cspline2d_f64(&signal[0, 0], rows, cols, lamb, precision, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def qspline2d_f64(const double[:, ::1] signal, double lamb, double precision,
                  double[:, ::1] out):
    cdef size_t rows = signal.shape[0], cols = signal.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_qspline2d_f64(&signal[0, 0], rows, cols, lamb, precision, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gauss_spline_f64(const double[::1] x, size_t n, double[::1] out):
    cdef size_t length = x.shape[0]
    cdef int status
    if length == 0:
        return False
    with nogil:
        status = rsci_gauss_spline_f64(&x[0], length, n, &out[0])
    return check(status)
