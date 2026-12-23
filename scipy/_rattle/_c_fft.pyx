# Cython bindings for capi/src/fft.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
import numpy as np
cimport numpy as cnp
from scipy._rattle._abi cimport check

cnp.import_array()

cdef extern:
    int rsci_fft_c2c_1d_f64(const double *in_ptr, int in_is_complex, double *out_ptr,
                            size_t ndim, const cnp.npy_intp *shape,
                            const cnp.npy_intp *in_strides, const cnp.npy_intp *out_strides,
                            size_t axis, int forward, int inorm) noexcept nogil
    int rsci_fft_c2c_nd_f64(const double *in_ptr, int in_is_complex, double *out_ptr,
                            size_t ndim, const size_t *shape,
                            int forward, int inorm) noexcept nogil
    int rsci_fft_r2c_1d_f64(const double *in_ptr, double *out_ptr,
                            size_t ndim, const cnp.npy_intp *shape_in,
                            const cnp.npy_intp *in_strides, const cnp.npy_intp *shape_out,
                            const cnp.npy_intp *out_strides,
                            size_t axis, int forward, int inorm) noexcept nogil
    int rsci_fft_r2c_nd_f64(const double *in_ptr, double *out_ptr,
                            size_t ndim, const size_t *shape,
                            int forward, int inorm) noexcept nogil
    int rsci_fft_c2r_1d_f64(const double *in_ptr, double *out_ptr,
                            size_t ndim, const cnp.npy_intp *shape_in,
                            const cnp.npy_intp *in_strides, const cnp.npy_intp *shape_out,
                            const cnp.npy_intp *out_strides,
                            size_t axis, size_t lastsize, int forward, int inorm) noexcept nogil
    int rsci_fft_c2r_nd_f64(const double *in_ptr, double *out_ptr,
                            size_t ndim, const size_t *shape_in,
                            size_t lastsize, int forward, int inorm) noexcept nogil
    int rsci_fft_r2r_1d_f64(const double *in_ptr, double *out_ptr,
                            size_t ndim, const cnp.npy_intp *shape,
                            const cnp.npy_intp *in_strides, const cnp.npy_intp *out_strides,
                            size_t axis, int is_dst, int kind, int inorm) noexcept nogil
    int rsci_fft_r2r_nd_f64(const double *in_ptr, double *out_ptr,
                            size_t ndim, const size_t *shape,
                            int is_dst, int kind, int inorm) noexcept nogil
    int rsci_fft_fht_f64(const double *in_ptr, double *out_ptr,
                         size_t ndim, const cnp.npy_intp *shape,
                         const cnp.npy_intp *in_strides, const cnp.npy_intp *out_strides,
                         size_t axis, double dln, double mu, double offset, double bias,
                         int inverse) noexcept nogil
    int rsci_fft_fhtoffset(double dln, double mu, double initial, double bias,
                           double *out) noexcept nogil


@cython.boundscheck(False)
@cython.wraparound(False)
def c2c_1d(cnp.ndarray a, cnp.ndarray out, size_t axis, bint forward, int inorm):
    cdef int in_is_complex = (a.dtype.kind == 'c')
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *shape = cnp.PyArray_DIMS(a)
    cdef const cnp.npy_intp *in_strides = cnp.PyArray_STRIDES(a)
    cdef const cnp.npy_intp *out_strides = cnp.PyArray_STRIDES(out)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef int status
    with nogil:
        status = rsci_fft_c2c_1d_f64(in_ptr, in_is_complex, out_ptr, ndim,
                                     shape, in_strides, out_strides, axis,
                                     1 if forward else 0, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def c2c_nd(cnp.ndarray a, cnp.ndarray out, bint forward, int inorm):
    cdef int in_is_complex = (a.dtype.kind == 'c')
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *dims = cnp.PyArray_DIMS(a)
    cdef size_t shape_buf[32]
    cdef size_t i
    cdef int status
    if ndim < 2 or ndim > 32:
        return False
    for i in range(ndim):
        if dims[i] <= 0:
            return False
        shape_buf[i] = <size_t>dims[i]
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    with nogil:
        status = rsci_fft_c2c_nd_f64(in_ptr, in_is_complex, out_ptr, ndim,
                                     &shape_buf[0], 1 if forward else 0, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def r2c_1d(cnp.ndarray a, cnp.ndarray out, size_t axis, bint forward, int inorm):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *shape_in = cnp.PyArray_DIMS(a)
    cdef const cnp.npy_intp *in_strides = cnp.PyArray_STRIDES(a)
    cdef const cnp.npy_intp *shape_out = cnp.PyArray_DIMS(out)
    cdef const cnp.npy_intp *out_strides = cnp.PyArray_STRIDES(out)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef int status
    with nogil:
        status = rsci_fft_r2c_1d_f64(in_ptr, out_ptr, ndim, shape_in, in_strides,
                                     shape_out, out_strides, axis,
                                     1 if forward else 0, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def r2c_nd(cnp.ndarray a, cnp.ndarray out, bint forward, int inorm):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *dims = cnp.PyArray_DIMS(a)
    cdef size_t shape_buf[32]
    cdef size_t i
    cdef int status
    if ndim < 2 or ndim > 32:
        return False
    for i in range(ndim):
        if dims[i] <= 0:
            return False
        shape_buf[i] = <size_t>dims[i]
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    with nogil:
        status = rsci_fft_r2c_nd_f64(in_ptr, out_ptr, ndim, &shape_buf[0],
                                     1 if forward else 0, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def c2r_1d(cnp.ndarray a, cnp.ndarray out, size_t axis, size_t lastsize,
           bint forward, int inorm):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *shape_in = cnp.PyArray_DIMS(a)
    cdef const cnp.npy_intp *in_strides = cnp.PyArray_STRIDES(a)
    cdef const cnp.npy_intp *shape_out = cnp.PyArray_DIMS(out)
    cdef const cnp.npy_intp *out_strides = cnp.PyArray_STRIDES(out)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef int status
    with nogil:
        status = rsci_fft_c2r_1d_f64(in_ptr, out_ptr, ndim, shape_in, in_strides,
                                     shape_out, out_strides, axis, lastsize,
                                     1 if forward else 0, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def c2r_nd(cnp.ndarray a, cnp.ndarray out, size_t lastsize, bint forward, int inorm):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *dims = cnp.PyArray_DIMS(a)
    cdef size_t shape_buf[32]
    cdef size_t i
    cdef int status
    if ndim < 2 or ndim > 32:
        return False
    for i in range(ndim):
        if dims[i] <= 0:
            return False
        shape_buf[i] = <size_t>dims[i]
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    with nogil:
        status = rsci_fft_c2r_nd_f64(in_ptr, out_ptr, ndim, &shape_buf[0],
                                     lastsize, 1 if forward else 0, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def r2r_1d(cnp.ndarray a, cnp.ndarray out, size_t axis, bint is_dst, int kind, int inorm):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *shape = cnp.PyArray_DIMS(a)
    cdef const cnp.npy_intp *in_strides = cnp.PyArray_STRIDES(a)
    cdef const cnp.npy_intp *out_strides = cnp.PyArray_STRIDES(out)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef int status
    with nogil:
        status = rsci_fft_r2r_1d_f64(in_ptr, out_ptr, ndim, shape, in_strides,
                                     out_strides, axis, 1 if is_dst else 0, kind, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def r2r_nd(cnp.ndarray a, cnp.ndarray out, bint is_dst, int kind, int inorm):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *dims = cnp.PyArray_DIMS(a)
    cdef size_t shape_buf[32]
    cdef size_t i
    cdef int status
    if ndim < 2 or ndim > 32:
        return False
    for i in range(ndim):
        if dims[i] <= 0:
            return False
        shape_buf[i] = <size_t>dims[i]
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    with nogil:
        status = rsci_fft_r2r_nd_f64(in_ptr, out_ptr, ndim, &shape_buf[0],
                                     1 if is_dst else 0, kind, inorm)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fht(cnp.ndarray a, cnp.ndarray out, size_t axis, double dln, double mu,
        double offset, double bias, bint inverse):
    cdef size_t ndim = cnp.PyArray_NDIM(a)
    cdef const cnp.npy_intp *shape = cnp.PyArray_DIMS(a)
    cdef const cnp.npy_intp *in_strides = cnp.PyArray_STRIDES(a)
    cdef const cnp.npy_intp *out_strides = cnp.PyArray_STRIDES(out)
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(a)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef int status
    with nogil:
        status = rsci_fft_fht_f64(in_ptr, out_ptr, ndim, shape, in_strides,
                                  out_strides, axis, dln, mu, offset, bias,
                                  1 if inverse else 0)
    return check(status)


def fhtoffset(double dln, double mu, double initial, double bias):
    cdef double val = 0.0
    cdef int status
    with nogil:
        status = rsci_fft_fhtoffset(dln, mu, initial, bias, &val)
    if check(status):
        return val
    return None
