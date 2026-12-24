# Cython bindings for capi/src/ndgeom.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
cimport numpy as cnp
from libc.stdint cimport uint8_t, uint32_t, uint64_t, int32_t
from scipy._rattle._abi cimport check

cdef extern:
    int rsci_spline_filter1d_f64(size_t ndim, const Py_ssize_t *shape,
                                 const double *input, const Py_ssize_t *in_strides,
                                 double *out, const Py_ssize_t *out_strides,
                                 size_t order, size_t axis, int mode) noexcept nogil
    int rsci_spline_filter2d_f64(const double *input, double *out,
                                 size_t rows, size_t cols,
                                 size_t order, int mode) noexcept nogil
    int rsci_spline_filter3d_f64(const double *input, double *out,
                                 size_t d, size_t h, size_t w,
                                 size_t order, int mode) noexcept nogil

    int rsci_map_coordinates_2d_f64(const double *input, size_t rows, size_t cols,
                                    const double *coords_r, const double *coords_c,
                                    size_t n_pts, double *out, size_t order,
                                    int mode, double cval, int prefilter) noexcept nogil
    int rsci_map_coordinates_3d_f64(const double *input, size_t d, size_t h, size_t w,
                                    const double *cz, const double *cy, const double *cx,
                                    size_t n_pts, double *out, size_t order,
                                    int mode, double cval, int prefilter) noexcept nogil
    int rsci_shift_2d_f64(const double *input, double *out,
                          size_t rows, size_t cols,
                          double shift_r, double shift_c,
                          size_t order, int mode, double cval) noexcept nogil
    int rsci_zoom_2d_f64(const double *input, size_t rows, size_t cols,
                         double *out, size_t out_rows, size_t out_cols,
                         double zoom_r, double zoom_c,
                         size_t order, int mode, double cval) noexcept nogil
    int rsci_affine_transform_2d_f64(const double *input, size_t rows, size_t cols,
                                     double *out, size_t out_rows, size_t out_cols,
                                     double m00, double m01, double m10, double m11,
                                     double off_r, double off_c,
                                     size_t order, int mode, double cval,
                                     int prefilter) noexcept nogil
    int rsci_rotate_2d_f64(const double *input, size_t rows, size_t cols,
                           double *out, size_t out_rows, size_t out_cols,
                           double angle_deg, int reshape,
                           size_t order, int mode, double cval,
                           int prefilter) noexcept nogil

    int rsci_binary_erosion_2d(const uint8_t *input, uint8_t *out,
                               size_t rows, size_t cols,
                               const uint8_t *structure, size_t sr, size_t sc,
                               Py_ssize_t iterations, int border_value,
                               const uint8_t *mask) noexcept nogil
    int rsci_binary_dilation_2d(const uint8_t *input, uint8_t *out,
                                size_t rows, size_t cols,
                                const uint8_t *structure, size_t sr, size_t sc,
                                Py_ssize_t iterations, int border_value,
                                const uint8_t *mask) noexcept nogil
    int rsci_binary_open_close_2d(const uint8_t *input, uint8_t *out,
                                  size_t rows, size_t cols,
                                  const uint8_t *structure, size_t sr, size_t sc,
                                  Py_ssize_t iterations, int border_value,
                                  const uint8_t *mask, int op) noexcept nogil
    int rsci_binary_propagation_2d(const uint8_t *input, uint8_t *out,
                                   size_t rows, size_t cols,
                                   const uint8_t *structure, size_t sr, size_t sc,
                                   int border_value,
                                   const uint8_t *mask) noexcept nogil
    int rsci_binary_fill_holes_2d(const uint8_t *input, uint8_t *out,
                                  size_t rows, size_t cols,
                                  const uint8_t *structure, size_t sr, size_t sc) noexcept nogil
    int rsci_binary_hit_or_miss_2d(const uint8_t *input, uint8_t *out,
                                   size_t rows, size_t cols,
                                   const uint8_t *s1, size_t s1r, size_t s1c,
                                   const uint8_t *s2, size_t s2r, size_t s2c) noexcept nogil
    int rsci_grey_morph_2d_f64(const double *input, double *out,
                               size_t rows, size_t cols,
                               size_t sr, size_t sc,
                               const uint8_t *footprint,
                               const double *structure,
                               int mode, double cval, int op) noexcept nogil

    int rsci_distance_transform_edt_2d(const uint8_t *input, double *out,
                                       size_t rows, size_t cols) noexcept nogil
    int rsci_distance_transform_cdt_2d(const uint8_t *input, uint32_t *out,
                                       size_t rows, size_t cols, int metric) noexcept nogil
    int rsci_distance_transform_bf_euclid_2d(const uint8_t *input, double *out,
                                             size_t rows, size_t cols) noexcept nogil
    int rsci_distance_transform_bf_int_2d(const uint8_t *input, uint32_t *out,
                                          size_t rows, size_t cols, int metric) noexcept nogil

    int rsci_label_2d(const uint8_t *input, uint32_t *out,
                      size_t rows, size_t cols, int full_8conn,
                      uint32_t *num_features) noexcept nogil
    int rsci_watershed_ift_2d(const uint8_t *input, const int32_t *markers,
                              int32_t *out, size_t rows, size_t cols,
                              int full_8conn) noexcept nogil
    int rsci_find_objects_2d(const uint32_t *labels, size_t rows, size_t cols,
                             size_t max_label, Py_ssize_t *boxes,
                             int signed_lbl) noexcept nogil
    int rsci_labeled_stat_f64(const double *input, const uint32_t *labels,
                              size_t n, const uint32_t *index, size_t n_idx,
                              double *out, int op, int labels_signed) noexcept nogil
    int rsci_center_of_mass_2d_f64(const double *input, const uint32_t *labels,
                                   size_t rows, size_t cols,
                                   const uint32_t *index, size_t n_idx,
                                   double *out_r, double *out_c,
                                   int labels_signed) noexcept nogil
    int rsci_extrema_labels_f64(const double *input, const uint32_t *labels,
                                size_t n, const uint32_t *index, size_t n_idx,
                                double *mins, double *maxs,
                                size_t *min_pos, size_t *max_pos,
                                int labels_signed) noexcept nogil
    int rsci_histogram_labels_f64(const double *input, size_t n,
                                  double min_v, double max_v, size_t bins,
                                  const uint32_t *labels,
                                  const uint32_t *index, size_t n_idx,
                                  uint64_t *counts, uint8_t *present,
                                  int labels_signed) noexcept nogil


# ============================================================================
# 1. Spline prefilters
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def spline_filter1d_f64(cnp.ndarray inp, size_t order, size_t axis,
                        cnp.ndarray out, int mode):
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
        status = rsci_spline_filter1d_f64(ndim, shape, in_ptr, in_strides,
                                          out_ptr, out_strides,
                                          order, axis, mode)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def spline_filter2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                        size_t order, int mode):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_spline_filter2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                          order, mode)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def spline_filter3d_f64(const double[:, :, ::1] inp, double[:, :, ::1] out,
                        size_t order, int mode):
    cdef size_t d = inp.shape[0], h = inp.shape[1], w = inp.shape[2]
    cdef int status
    if d == 0 or h == 0 or w == 0:
        return False
    with nogil:
        status = rsci_spline_filter3d_f64(&inp[0, 0, 0], &out[0, 0, 0], d, h, w,
                                          order, mode)
    return check(status)


# ============================================================================
# 2. Geometric interpolation
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def map_coordinates_2d_f64(const double[:, ::1] inp,
                           const double[::1] cr, const double[::1] cc,
                           double[::1] out, size_t order, int mode,
                           double cval, int prefilter):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t n_pts = cr.shape[0]
    cdef int status
    if rows == 0 or cols == 0 or n_pts == 0:
        return False
    with nogil:
        status = rsci_map_coordinates_2d_f64(&inp[0, 0], rows, cols,
                                             &cr[0], &cc[0], n_pts,
                                             &out[0], order, mode, cval,
                                             prefilter)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def map_coordinates_3d_f64(const double[:, :, ::1] inp,
                           const double[::1] cz, const double[::1] cy,
                           const double[::1] cx, double[::1] out,
                           size_t order, int mode, double cval, int prefilter):
    cdef size_t d = inp.shape[0], h = inp.shape[1], w = inp.shape[2]
    cdef size_t n_pts = cz.shape[0]
    cdef int status
    if d == 0 or h == 0 or w == 0 or n_pts == 0:
        return False
    with nogil:
        status = rsci_map_coordinates_3d_f64(&inp[0, 0, 0], d, h, w,
                                             &cz[0], &cy[0], &cx[0], n_pts,
                                             &out[0], order, mode, cval,
                                             prefilter)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def shift_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                 double shift_r, double shift_c,
                 size_t order, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_shift_2d_f64(&inp[0, 0], &out[0, 0], rows, cols,
                                   shift_r, shift_c, order, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def zoom_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                double zoom_r, double zoom_c,
                size_t order, int mode, double cval):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t out_rows = out.shape[0], out_cols = out.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or out_rows == 0 or out_cols == 0:
        return False
    with nogil:
        status = rsci_zoom_2d_f64(&inp[0, 0], rows, cols,
                                  &out[0, 0], out_rows, out_cols,
                                  zoom_r, zoom_c, order, mode, cval)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def affine_transform_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                            double m00, double m01, double m10, double m11,
                            double off_r, double off_c,
                            size_t order, int mode, double cval, int prefilter):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t out_rows = out.shape[0], out_cols = out.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or out_rows == 0 or out_cols == 0:
        return False
    with nogil:
        status = rsci_affine_transform_2d_f64(&inp[0, 0], rows, cols,
                                              &out[0, 0], out_rows, out_cols,
                                              m00, m01, m10, m11,
                                              off_r, off_c,
                                              order, mode, cval, prefilter)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def rotate_2d_f64(const double[:, ::1] inp, double[:, ::1] out,
                  double angle_deg, int reshape,
                  size_t order, int mode, double cval, int prefilter):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t out_rows = out.shape[0], out_cols = out.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or out_rows == 0 or out_cols == 0:
        return False
    with nogil:
        status = rsci_rotate_2d_f64(&inp[0, 0], rows, cols,
                                    &out[0, 0], out_rows, out_cols,
                                    angle_deg, reshape,
                                    order, mode, cval, prefilter)
    return check(status)


# ============================================================================
# 3. Binary & greyscale morphology
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def binary_erosion_2d(cnp.ndarray inp, cnp.ndarray out, cnp.ndarray structure,
                      Py_ssize_t iterations, int border_value, object mask):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef size_t sr = cnp.PyArray_DIM(structure, 0), sc = cnp.PyArray_DIM(structure, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint8_t *out_ptr = <uint8_t *>cnp.PyArray_DATA(out)
    cdef const uint8_t *st_ptr = <const uint8_t *>cnp.PyArray_DATA(structure)
    cdef const uint8_t *mask_ptr = NULL
    cdef int status
    if mask is not None:
        mask_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>mask)
    if rows == 0 or cols == 0 or sr == 0 or sc == 0:
        return False
    with nogil:
        status = rsci_binary_erosion_2d(in_ptr, out_ptr, rows, cols,
                                        st_ptr, sr, sc, iterations,
                                        border_value, mask_ptr)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def binary_dilation_2d(cnp.ndarray inp, cnp.ndarray out, cnp.ndarray structure,
                       Py_ssize_t iterations, int border_value, object mask):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef size_t sr = cnp.PyArray_DIM(structure, 0), sc = cnp.PyArray_DIM(structure, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint8_t *out_ptr = <uint8_t *>cnp.PyArray_DATA(out)
    cdef const uint8_t *st_ptr = <const uint8_t *>cnp.PyArray_DATA(structure)
    cdef const uint8_t *mask_ptr = NULL
    cdef int status
    if mask is not None:
        mask_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>mask)
    if rows == 0 or cols == 0 or sr == 0 or sc == 0:
        return False
    with nogil:
        status = rsci_binary_dilation_2d(in_ptr, out_ptr, rows, cols,
                                         st_ptr, sr, sc, iterations,
                                         border_value, mask_ptr)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def binary_open_close_2d(cnp.ndarray inp, cnp.ndarray out, cnp.ndarray structure,
                         Py_ssize_t iterations, int border_value, object mask,
                         int op):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef size_t sr = cnp.PyArray_DIM(structure, 0), sc = cnp.PyArray_DIM(structure, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint8_t *out_ptr = <uint8_t *>cnp.PyArray_DATA(out)
    cdef const uint8_t *st_ptr = <const uint8_t *>cnp.PyArray_DATA(structure)
    cdef const uint8_t *mask_ptr = NULL
    cdef int status
    if mask is not None:
        mask_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>mask)
    if rows == 0 or cols == 0 or sr == 0 or sc == 0:
        return False
    with nogil:
        status = rsci_binary_open_close_2d(in_ptr, out_ptr, rows, cols,
                                           st_ptr, sr, sc, iterations,
                                           border_value, mask_ptr, op)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def binary_propagation_2d(cnp.ndarray inp, cnp.ndarray out, cnp.ndarray structure,
                          int border_value, object mask):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef size_t sr = cnp.PyArray_DIM(structure, 0), sc = cnp.PyArray_DIM(structure, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint8_t *out_ptr = <uint8_t *>cnp.PyArray_DATA(out)
    cdef const uint8_t *st_ptr = <const uint8_t *>cnp.PyArray_DATA(structure)
    cdef const uint8_t *mask_ptr = NULL
    cdef int status
    if mask is not None:
        mask_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>mask)
    if rows == 0 or cols == 0 or sr == 0 or sc == 0:
        return False
    with nogil:
        status = rsci_binary_propagation_2d(in_ptr, out_ptr, rows, cols,
                                            st_ptr, sr, sc, border_value,
                                            mask_ptr)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def binary_fill_holes_2d(cnp.ndarray inp, cnp.ndarray out, cnp.ndarray structure):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef size_t sr = cnp.PyArray_DIM(structure, 0), sc = cnp.PyArray_DIM(structure, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint8_t *out_ptr = <uint8_t *>cnp.PyArray_DATA(out)
    cdef const uint8_t *st_ptr = <const uint8_t *>cnp.PyArray_DATA(structure)
    cdef int status
    if rows == 0 or cols == 0 or sr == 0 or sc == 0:
        return False
    with nogil:
        status = rsci_binary_fill_holes_2d(in_ptr, out_ptr, rows, cols,
                                           st_ptr, sr, sc)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def binary_hit_or_miss_2d(cnp.ndarray inp, cnp.ndarray out,
                          cnp.ndarray s1, cnp.ndarray s2):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef size_t s1r = cnp.PyArray_DIM(s1, 0), s1c = cnp.PyArray_DIM(s1, 1)
    cdef size_t s2r = cnp.PyArray_DIM(s2, 0), s2c = cnp.PyArray_DIM(s2, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint8_t *out_ptr = <uint8_t *>cnp.PyArray_DATA(out)
    cdef const uint8_t *s1_ptr = <const uint8_t *>cnp.PyArray_DATA(s1)
    cdef const uint8_t *s2_ptr = <const uint8_t *>cnp.PyArray_DATA(s2)
    cdef int status
    if rows == 0 or cols == 0 or s1r == 0 or s1c == 0 or s2r == 0 or s2c == 0:
        return False
    with nogil:
        status = rsci_binary_hit_or_miss_2d(in_ptr, out_ptr, rows, cols,
                                            s1_ptr, s1r, s1c,
                                            s2_ptr, s2r, s2c)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def grey_morph_2d_f64(cnp.ndarray inp, cnp.ndarray out, size_t sr, size_t sc,
                      object footprint, object structure,
                      int mode, double cval, int op):
    cdef size_t rows, cols
    cdef const double *in_ptr = <const double *>cnp.PyArray_DATA(inp)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const uint8_t *fp_ptr = NULL
    cdef const double *st_ptr = NULL
    cdef int status
    if cnp.PyArray_NDIM(inp) == 1:
        rows = 1
        cols = cnp.PyArray_DIM(inp, 0)
    else:
        rows = cnp.PyArray_DIM(inp, 0)
        cols = cnp.PyArray_DIM(inp, 1)
    if footprint is not None:
        fp_ptr = <const uint8_t *>cnp.PyArray_DATA(<cnp.ndarray>footprint)
    if structure is not None:
        st_ptr = <const double *>cnp.PyArray_DATA(<cnp.ndarray>structure)
    if rows == 0 or cols == 0 or sr == 0 or sc == 0:
        return False
    with nogil:
        status = rsci_grey_morph_2d_f64(in_ptr, out_ptr, rows, cols, sr, sc,
                                        fp_ptr, st_ptr, mode, cval, op)
    return check(status)


# ============================================================================
# 4. Distance transforms
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def distance_transform_edt_2d(cnp.ndarray inp, double[:, ::1] out):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_distance_transform_edt_2d(in_ptr, &out[0, 0], rows, cols)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def distance_transform_cdt_2d(cnp.ndarray inp, cnp.ndarray out, int metric):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint32_t *out_ptr = <uint32_t *>cnp.PyArray_DATA(out)
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_distance_transform_cdt_2d(in_ptr, out_ptr, rows, cols, metric)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def distance_transform_bf_euclid_2d(cnp.ndarray inp, double[:, ::1] out):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_distance_transform_bf_euclid_2d(in_ptr, &out[0, 0], rows, cols)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def distance_transform_bf_int_2d(cnp.ndarray inp, uint32_t[:, ::1] out, int metric):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_distance_transform_bf_int_2d(in_ptr, &out[0, 0], rows, cols, metric)
    return check(status)


# ============================================================================
# 5. Labeling, watershed & labeled measurements
# ============================================================================

@cython.boundscheck(False)
@cython.wraparound(False)
def label_2d(cnp.ndarray inp, cnp.ndarray out, int full_8conn):
    cdef size_t rows = cnp.PyArray_DIM(inp, 0), cols = cnp.PyArray_DIM(inp, 1)
    cdef const uint8_t *in_ptr = <const uint8_t *>cnp.PyArray_DATA(inp)
    cdef uint32_t *out_ptr = <uint32_t *>cnp.PyArray_DATA(out)
    cdef uint32_t num_features = 0
    cdef int status
    if rows == 0 or cols == 0:
        return None
    with nogil:
        status = rsci_label_2d(in_ptr, out_ptr, rows, cols, full_8conn, &num_features)
    if check(status):
        return int(num_features)
    return None


@cython.boundscheck(False)
@cython.wraparound(False)
def watershed_ift_2d(const uint8_t[:, ::1] inp, const int32_t[:, ::1] markers,
                     int32_t[:, ::1] out, int full_8conn):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_watershed_ift_2d(&inp[0, 0], &markers[0, 0], &out[0, 0],
                                       rows, cols, full_8conn)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def find_objects_2d(cnp.ndarray labels, size_t max_label,
                    Py_ssize_t[:, ::1] boxes, int signed_lbl):
    cdef size_t rows = cnp.PyArray_DIM(labels, 0), cols = cnp.PyArray_DIM(labels, 1)
    cdef const uint32_t *lbl_ptr = <const uint32_t *>cnp.PyArray_DATA(labels)
    cdef int status
    if rows == 0 or cols == 0 or max_label == 0:
        return False
    with nogil:
        status = rsci_find_objects_2d(lbl_ptr, rows, cols, max_label,
                                      &boxes[0, 0], signed_lbl)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def labeled_stat_f64(const double[::1] inp, cnp.ndarray labels,
                     const uint32_t[::1] index, double[::1] out, int op,
                     int labels_signed):
    cdef size_t n = inp.shape[0]
    cdef size_t n_idx = index.shape[0]
    cdef const uint32_t *lbl_ptr = <const uint32_t *>cnp.PyArray_DATA(labels)
    cdef int status
    if n == 0 or n_idx == 0:
        return False
    with nogil:
        status = rsci_labeled_stat_f64(&inp[0], lbl_ptr, n,
                                       &index[0], n_idx, &out[0], op,
                                       labels_signed)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def center_of_mass_2d_f64(const double[:, ::1] inp, cnp.ndarray labels,
                          const uint32_t[::1] index,
                          double[::1] out_r, double[::1] out_c,
                          int labels_signed):
    cdef size_t rows = inp.shape[0], cols = inp.shape[1]
    cdef size_t n_idx = index.shape[0]
    cdef const uint32_t *lbl_ptr = <const uint32_t *>cnp.PyArray_DATA(labels)
    cdef int status
    if rows == 0 or cols == 0 or n_idx == 0:
        return False
    with nogil:
        status = rsci_center_of_mass_2d_f64(&inp[0, 0], lbl_ptr, rows, cols,
                                            &index[0], n_idx, &out_r[0],
                                            &out_c[0], labels_signed)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def extrema_labels_f64(const double[::1] inp, cnp.ndarray labels,
                       const uint32_t[::1] index,
                       double[::1] mins, double[::1] maxs,
                       size_t[::1] min_pos, size_t[::1] max_pos,
                       int labels_signed):
    cdef size_t n = inp.shape[0]
    cdef size_t n_idx = index.shape[0]
    cdef const uint32_t *lbl_ptr = <const uint32_t *>cnp.PyArray_DATA(labels)
    cdef int status
    if n == 0 or n_idx == 0:
        return False
    with nogil:
        status = rsci_extrema_labels_f64(&inp[0], lbl_ptr, n,
                                         &index[0], n_idx,
                                         &mins[0], &maxs[0],
                                         &min_pos[0], &max_pos[0],
                                         labels_signed)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def histogram_labels_f64(const double[::1] inp, double min_v, double max_v,
                         size_t bins, object labels, object index,
                         uint64_t[:, ::1] counts, uint8_t[::1] present,
                         int labels_signed):
    cdef size_t n = inp.shape[0]
    cdef const uint32_t *lbl_ptr = NULL
    cdef const uint32_t *idx_ptr = NULL
    cdef size_t n_idx = 0
    cdef int status
    if labels is not None:
        lbl_ptr = <const uint32_t *>cnp.PyArray_DATA(<cnp.ndarray>labels)
    if index is not None:
        idx_ptr = <const uint32_t *>cnp.PyArray_DATA(<cnp.ndarray>index)
        n_idx = cnp.PyArray_DIM(<cnp.ndarray>index, 0)
    if n == 0 or bins == 0:
        return False
    with nogil:
        status = rsci_histogram_labels_f64(&inp[0], n, min_v, max_v, bins,
                                           lbl_ptr, idx_ptr, n_idx,
                                           &counts[0, 0], &present[0],
                                           labels_signed)
    return check(status)
