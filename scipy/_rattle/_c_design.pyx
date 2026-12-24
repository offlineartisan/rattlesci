# Cython bindings for capi/src/design.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
cimport numpy as cnp
from libc.string cimport memcpy
import numpy as np
from scipy._rattle._abi cimport check

cnp.import_array()

cdef extern:
    # Frequency response & group delay
    int rsci_freqz_f64(const double *b, size_t nb, const double *a, size_t na,
                       size_t wor_n, int whole, double fs,
                       double *w_out, double *h_re_out, double *h_im_out) noexcept nogil
    int rsci_sosfreqz_f64(const double *sos, size_t n_sections,
                          size_t wor_n, int whole, double fs,
                          double *w_out, double *h_re_out, double *h_im_out) noexcept nogil
    int rsci_freqz_zpk_f64(const double *z_re, const double *z_im, size_t nz,
                           const double *p_re, const double *p_im, size_t np_len,
                           double k, size_t wor_n, int whole, double fs,
                           double *w_out, double *h_re_out, double *h_im_out) noexcept nogil
    int rsci_freqs_f64(const double *b, size_t nb, const double *a, size_t na,
                       const double *w, size_t nw,
                       double *h_re_out, double *h_im_out) noexcept nogil
    int rsci_freqs_zpk_f64(const double *z_re, const double *z_im, size_t nz,
                           const double *p_re, const double *p_im, size_t np_len,
                           double k, const double *w, size_t nw,
                           double *h_re_out, double *h_im_out) noexcept nogil
    int rsci_group_delay_f64(const double *b, size_t nb, const double *a, size_t na,
                             const double *w_in, size_t nw, int whole, double fs,
                             double *w_out, double *gd_out) noexcept nogil

    # Savitzky-Golay filter
    int rsci_savgol_filter_f64(size_t ndim, const Py_ssize_t *shape,
                               const double *x, const Py_ssize_t *x_strides,
                               double *out, const Py_ssize_t *out_strides,
                               size_t axis, size_t window_length, size_t polyorder,
                               size_t deriv, double delta, int mode, double cval) noexcept nogil

    # Waveforms
    int rsci_chirp_f64(const double *t, size_t n, double f0, double t1, double f1,
                       int method, double phi, int vertex_zero, double *out) noexcept nogil
    int rsci_chirp_complex_f64(const double *t, size_t n, double f0, double t1, double f1,
                               int method, double phi, int vertex_zero,
                               double *re_out, double *im_out) noexcept nogil
    int rsci_gausspulse_f64(const double *t, size_t n, double fc, double bw, double bwr,
                            double *yi_out, double *yq_out, double *yenv_out) noexcept nogil
    int rsci_sawtooth_f64(const double *t, size_t n, double width, double *out) noexcept nogil
    int rsci_square_f64(const double *t, size_t n, double duty, double *out) noexcept nogil
    int rsci_sweep_poly_f64(const double *t, size_t n, const double *poly, size_t np_len,
                            double phi, double *out) noexcept nogil

    # LTI & Whittaker-Henderson
    int rsci_dlsim_f64(const double *a, const double *b, const double *c, const double *d,
                       size_t n, size_t m, size_t p,
                       const double *u, size_t n_steps, const double *x0,
                       double *y_out, double *x_out) noexcept nogil
    int rsci_lsim_f64(const double *a, const double *b, const double *c, const double *d,
                      size_t n, size_t m, size_t p,
                      const double *u, const double *t, size_t n_steps, const double *x0,
                      double *y_out, double *x_out) noexcept nogil
    int rsci_whittaker_henderson_f64(const double *y, size_t n, double lamb,
                                     size_t order, const double *weights,
                                     double *out) noexcept nogil

    # Windows
    int rsci_win_hann(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_hamming(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_blackman(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_blackmanharris(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_flattop(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_nuttall(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_bartlett(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_triang(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_parzen(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_bohman(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_barthann(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_cosine(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_lanczos(size_t m, int sym, double *out) noexcept nogil
    int rsci_win_general_cosine(size_t m, const double *a, size_t na, int sym, double *out) noexcept nogil
    int rsci_win_general_hamming(size_t m, double alpha, int sym, double *out) noexcept nogil
    int rsci_win_kaiser(size_t m, double beta, int sym, double *out) noexcept nogil
    int rsci_win_kaiser_bessel_derived(size_t m, double beta, int sym, double *out) noexcept nogil
    int rsci_win_tukey(size_t m, double alpha, int sym, double *out) noexcept nogil
    int rsci_win_gaussian(size_t m, double std, int sym, double *out) noexcept nogil
    int rsci_win_general_gaussian(size_t m, double p, double sig, int sym, double *out) noexcept nogil
    int rsci_win_exponential(size_t m, int has_center, double center, double tau, int sym, double *out) noexcept nogil
    int rsci_win_taylor(size_t m, size_t nbar, double sll, int norm, int sym, double *out) noexcept nogil
    int rsci_win_chebwin(size_t m, double at, int sym, double *out) noexcept nogil
    int rsci_win_dpss(size_t m, double nw, size_t kmax, int sym, double *win_out, double *ratios_out) noexcept nogil

    # WAV file I/O
    int rsci_wav_write_path(const unsigned char *path, size_t path_len,
                            unsigned int rate, unsigned short channels, int kind,
                            const unsigned char *data, size_t n_samples) noexcept nogil
    int rsci_wav_read_path(const unsigned char *path, size_t path_len, int only_24bit,
                           unsigned int *out_rate, unsigned short *out_channels,
                           int *out_kind, size_t *out_n_samples,
                           unsigned char **out_ptr, size_t *out_byte_len,
                           size_t *out_cap) noexcept nogil
    void rsci_wav_free_buf(unsigned char *ptr, size_t byte_len, size_t cap, int kind) noexcept nogil


# ---------------------------------------------------------------------------
# Frequency response & group delay
# ---------------------------------------------------------------------------

@cython.boundscheck(False)
@cython.wraparound(False)
def freqz_f64(const double[::1] b, const double[::1] a, size_t wor_n,
              bint whole, double fs,
              double[::1] w_out, double[::1] h_re_out, double[::1] h_im_out):
    cdef size_t nb = b.shape[0], na = a.shape[0]
    cdef int status, w_flag = 1 if whole else 0
    if nb == 0 or na == 0 or wor_n == 0:
        return False
    with nogil:
        status = rsci_freqz_f64(&b[0], nb, &a[0], na, wor_n, w_flag, fs,
                                &w_out[0], &h_re_out[0], &h_im_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def sosfreqz_f64(const double[:, ::1] sos, size_t wor_n, bint whole, double fs,
                 double[::1] w_out, double[::1] h_re_out, double[::1] h_im_out):
    cdef size_t n_sections = sos.shape[0]
    cdef int status, w_flag = 1 if whole else 0
    if n_sections == 0 or wor_n == 0:
        return False
    with nogil:
        status = rsci_sosfreqz_f64(&sos[0, 0], n_sections, wor_n, w_flag, fs,
                                   &w_out[0], &h_re_out[0], &h_im_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def freqz_zpk_f64(const double[::1] z_re, const double[::1] z_im,
                  const double[::1] p_re, const double[::1] p_im,
                  double k, size_t wor_n, bint whole, double fs,
                  double[::1] w_out, double[::1] h_re_out, double[::1] h_im_out):
    cdef size_t nz = z_re.shape[0], np_len = p_re.shape[0]
    cdef const double *zrp = &z_re[0] if nz > 0 else NULL
    cdef const double *zip = &z_im[0] if nz > 0 else NULL
    cdef const double *prp = &p_re[0] if np_len > 0 else NULL
    cdef const double *pip = &p_im[0] if np_len > 0 else NULL
    cdef int status, w_flag = 1 if whole else 0
    if wor_n == 0:
        return False
    with nogil:
        status = rsci_freqz_zpk_f64(zrp, zip, nz, prp, pip, np_len, k,
                                    wor_n, w_flag, fs,
                                    &w_out[0], &h_re_out[0], &h_im_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def freqs_f64(const double[::1] b, const double[::1] a, const double[::1] w,
              double[::1] h_re_out, double[::1] h_im_out):
    cdef size_t nb = b.shape[0], na = a.shape[0], nw = w.shape[0]
    cdef int status
    if nb == 0 or na == 0 or nw == 0:
        return False
    with nogil:
        status = rsci_freqs_f64(&b[0], nb, &a[0], na, &w[0], nw,
                                &h_re_out[0], &h_im_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def freqs_zpk_f64(const double[::1] z_re, const double[::1] z_im,
                  const double[::1] p_re, const double[::1] p_im,
                  double k, const double[::1] w,
                  double[::1] h_re_out, double[::1] h_im_out):
    cdef size_t nz = z_re.shape[0], np_len = p_re.shape[0], nw = w.shape[0]
    cdef const double *zrp = &z_re[0] if nz > 0 else NULL
    cdef const double *zip = &z_im[0] if nz > 0 else NULL
    cdef const double *prp = &p_re[0] if np_len > 0 else NULL
    cdef const double *pip = &p_im[0] if np_len > 0 else NULL
    cdef int status
    if nw == 0:
        return False
    with nogil:
        status = rsci_freqs_zpk_f64(zrp, zip, nz, prp, pip, np_len, k, &w[0], nw,
                                    &h_re_out[0], &h_im_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def group_delay_f64(const double[::1] b, const double[::1] a,
                    object w_in_obj, size_t nw, bint whole, double fs,
                    double[::1] w_out, double[::1] gd_out):
    cdef size_t nb = b.shape[0], na = a.shape[0]
    cdef const double *w_ptr = NULL
    cdef cnp.ndarray w_arr
    cdef int status, w_flag = 1 if whole else 0
    if nb == 0 or na == 0 or nw == 0:
        return False
    if w_in_obj is not None:
        w_arr = w_in_obj
        w_ptr = <const double *>cnp.PyArray_DATA(w_arr)
    with nogil:
        status = rsci_group_delay_f64(&b[0], nb, &a[0], na, w_ptr, nw, w_flag, fs,
                                      &w_out[0], &gd_out[0])
    return check(status)


# ---------------------------------------------------------------------------
# Savitzky-Golay filter
# ---------------------------------------------------------------------------

@cython.boundscheck(False)
@cython.wraparound(False)
def savgol_filter_f64(cnp.ndarray x, cnp.ndarray out, size_t axis,
                      size_t window_length, size_t polyorder, size_t deriv,
                      double delta, int mode, double cval):
    cdef size_t ndim = cnp.PyArray_NDIM(x)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(x)
    cdef const double *x_ptr = <const double *>cnp.PyArray_DATA(x)
    cdef const Py_ssize_t *x_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(x)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or axis >= ndim:
        return False
    with nogil:
        status = rsci_savgol_filter_f64(ndim, shape, x_ptr, x_strides,
                                        out_ptr, out_strides, axis,
                                        window_length, polyorder, deriv,
                                        delta, mode, cval)
    return check(status)


# ---------------------------------------------------------------------------
# Waveforms
# ---------------------------------------------------------------------------

@cython.boundscheck(False)
@cython.wraparound(False)
def chirp_f64(const double[::1] t, double f0, double t1, double f1,
              int method, double phi, bint vertex_zero, double[::1] out):
    cdef size_t n = t.shape[0]
    cdef int status, vz = 1 if vertex_zero else 0
    if n == 0:
        return False
    with nogil:
        status = rsci_chirp_f64(&t[0], n, f0, t1, f1, method, phi, vz, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def chirp_complex_f64(const double[::1] t, double f0, double t1, double f1,
                      int method, double phi, bint vertex_zero,
                      double[::1] re_out, double[::1] im_out):
    cdef size_t n = t.shape[0]
    cdef int status, vz = 1 if vertex_zero else 0
    if n == 0:
        return False
    with nogil:
        status = rsci_chirp_complex_f64(&t[0], n, f0, t1, f1, method, phi, vz,
                                        &re_out[0], &im_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def gausspulse_f64(const double[::1] t, double fc, double bw, double bwr,
                   double[::1] yi_out, object yq_obj, object yenv_obj):
    cdef size_t n = t.shape[0]
    cdef double *yq_ptr = NULL
    cdef double *yenv_ptr = NULL
    cdef cnp.ndarray yq_arr, yenv_arr
    cdef int status
    if n == 0:
        return False
    if yq_obj is not None:
        yq_arr = yq_obj
        yq_ptr = <double *>cnp.PyArray_DATA(yq_arr)
    if yenv_obj is not None:
        yenv_arr = yenv_obj
        yenv_ptr = <double *>cnp.PyArray_DATA(yenv_arr)
    with nogil:
        status = rsci_gausspulse_f64(&t[0], n, fc, bw, bwr,
                                     &yi_out[0], yq_ptr, yenv_ptr)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def sawtooth_f64(const double[::1] t, double width, double[::1] out):
    cdef size_t n = t.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_sawtooth_f64(&t[0], n, width, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def square_f64(const double[::1] t, double duty, double[::1] out):
    cdef size_t n = t.shape[0]
    cdef int status
    if n == 0:
        return False
    with nogil:
        status = rsci_square_f64(&t[0], n, duty, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def sweep_poly_f64(const double[::1] t, const double[::1] poly,
                   double phi, double[::1] out):
    cdef size_t n = t.shape[0], np_len = poly.shape[0]
    cdef int status
    if n == 0 or np_len == 0:
        return False
    with nogil:
        status = rsci_sweep_poly_f64(&t[0], n, &poly[0], np_len, phi, &out[0])
    return check(status)


# ---------------------------------------------------------------------------
# LTI & Whittaker-Henderson
# ---------------------------------------------------------------------------

@cython.boundscheck(False)
@cython.wraparound(False)
def dlsim_f64(const double[:, ::1] a, const double[:, ::1] b,
              const double[:, ::1] c, const double[:, ::1] d,
              const double[:, ::1] u, object x0_obj,
              double[:, ::1] y_out, double[:, ::1] x_out):
    cdef size_t n = a.shape[0], m = b.shape[1], p = c.shape[0]
    cdef size_t n_steps = u.shape[0]
    cdef const double *x0_ptr = NULL
    cdef cnp.ndarray x0_arr
    cdef int status
    if n == 0 or m == 0 or p == 0 or n_steps == 0:
        return False
    if x0_obj is not None:
        x0_arr = x0_obj
        x0_ptr = <const double *>cnp.PyArray_DATA(x0_arr)
    with nogil:
        status = rsci_dlsim_f64(&a[0, 0], &b[0, 0], &c[0, 0], &d[0, 0],
                                n, m, p, &u[0, 0], n_steps, x0_ptr,
                                &y_out[0, 0], &x_out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def lsim_f64(const double[:, ::1] a, const double[:, ::1] b,
             const double[:, ::1] c, const double[:, ::1] d,
             object u_obj, const double[::1] t, object x0_obj,
             double[:, ::1] y_out, double[:, ::1] x_out):
    cdef size_t n = a.shape[0], m = b.shape[1], p = c.shape[0]
    cdef size_t n_steps = t.shape[0]
    cdef const double *u_ptr = NULL
    cdef const double *x0_ptr = NULL
    cdef cnp.ndarray u_arr, x0_arr
    cdef int status
    if n == 0 or m == 0 or p == 0 or n_steps < 2:
        return False
    if u_obj is not None:
        u_arr = u_obj
        u_ptr = <const double *>cnp.PyArray_DATA(u_arr)
    if x0_obj is not None:
        x0_arr = x0_obj
        x0_ptr = <const double *>cnp.PyArray_DATA(x0_arr)
    with nogil:
        status = rsci_lsim_f64(&a[0, 0], &b[0, 0], &c[0, 0], &d[0, 0],
                               n, m, p, u_ptr, &t[0], n_steps, x0_ptr,
                               &y_out[0, 0], &x_out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def whittaker_henderson_f64(const double[::1] y, double lamb, size_t order,
                            object weights_obj, double[::1] out):
    cdef size_t n = y.shape[0]
    cdef const double *w_ptr = NULL
    cdef cnp.ndarray w_arr
    cdef int status
    if n == 0:
        return False
    if weights_obj is not None:
        w_arr = weights_obj
        w_ptr = <const double *>cnp.PyArray_DATA(w_arr)
    with nogil:
        status = rsci_whittaker_henderson_f64(&y[0], n, lamb, order, w_ptr, &out[0])
    return check(status)


# ---------------------------------------------------------------------------
# Window functions
# ---------------------------------------------------------------------------

@cython.boundscheck(False)
@cython.wraparound(False)
def win_no_arg(int kind, size_t m, bint sym, double[::1] out):
    cdef int status = 1, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        if kind == 0:
            status = rsci_win_hann(m, s, &out[0])
        elif kind == 1:
            status = rsci_win_hamming(m, s, &out[0])
        elif kind == 2:
            status = rsci_win_blackman(m, s, &out[0])
        elif kind == 3:
            status = rsci_win_blackmanharris(m, s, &out[0])
        elif kind == 4:
            status = rsci_win_flattop(m, s, &out[0])
        elif kind == 5:
            status = rsci_win_nuttall(m, s, &out[0])
        elif kind == 6:
            status = rsci_win_bartlett(m, s, &out[0])
        elif kind == 7:
            status = rsci_win_triang(m, s, &out[0])
        elif kind == 8:
            status = rsci_win_parzen(m, s, &out[0])
        elif kind == 9:
            status = rsci_win_bohman(m, s, &out[0])
        elif kind == 10:
            status = rsci_win_barthann(m, s, &out[0])
        elif kind == 11:
            status = rsci_win_cosine(m, s, &out[0])
        elif kind == 12:
            status = rsci_win_lanczos(m, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_general_cosine(size_t m, const double[::1] a, bint sym, double[::1] out):
    cdef size_t na = a.shape[0]
    cdef int status, s = 1 if sym else 0
    if m < 2 or na == 0:
        return False
    with nogil:
        status = rsci_win_general_cosine(m, &a[0], na, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_general_hamming(size_t m, double alpha, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_general_hamming(m, alpha, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_kaiser(size_t m, double beta, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_kaiser(m, beta, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_kaiser_bessel_derived(size_t m, double beta, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_kaiser_bessel_derived(m, beta, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_tukey(size_t m, double alpha, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_tukey(m, alpha, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_gaussian(size_t m, double std, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_gaussian(m, std, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_general_gaussian(size_t m, double p, double sig, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_general_gaussian(m, p, sig, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_exponential(size_t m, bint has_center, double center, double tau,
                    bint sym, double[::1] out):
    cdef int status, hc = 1 if has_center else 0, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_exponential(m, hc, center, tau, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_taylor(size_t m, size_t nbar, double sll, bint norm, bint sym,
               double[::1] out):
    cdef int status, n_flag = 1 if norm else 0, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_taylor(m, nbar, sll, n_flag, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_chebwin(size_t m, double at, bint sym, double[::1] out):
    cdef int status, s = 1 if sym else 0
    if m < 2:
        return False
    with nogil:
        status = rsci_win_chebwin(m, at, s, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def win_dpss(size_t m, double nw, size_t kmax, bint sym,
             double[:, ::1] win_out, object ratios_obj):
    cdef int status, s = 1 if sym else 0
    cdef double *r_ptr = NULL
    cdef cnp.ndarray r_arr
    if m < 2 or kmax == 0:
        return False
    if ratios_obj is not None:
        r_arr = ratios_obj
        r_ptr = <double *>cnp.PyArray_DATA(r_arr)
    with nogil:
        status = rsci_win_dpss(m, nw, kmax, s, &win_out[0, 0], r_ptr)
    return check(status)


# ---------------------------------------------------------------------------
# WAV file I/O
# ---------------------------------------------------------------------------

def wav_write_path(bytes path_b, unsigned int rate, unsigned short channels,
                   int kind, cnp.ndarray data):
    cdef const unsigned char *p_ptr = <const unsigned char *>path_b
    cdef size_t p_len = len(path_b)
    cdef const unsigned char *d_ptr = <const unsigned char *>cnp.PyArray_DATA(data)
    cdef size_t n_samples = <size_t>cnp.PyArray_SIZE(data)
    cdef int status
    with nogil:
        status = rsci_wav_write_path(p_ptr, p_len, rate, channels, kind, d_ptr, n_samples)
    return check(status)


def wav_read_path(bytes path_b, bint only_24bit=False):
    cdef const unsigned char *p_ptr = <const unsigned char *>path_b
    cdef size_t p_len = len(path_b)
    cdef int o24 = 1 if only_24bit else 0
    cdef unsigned int rate = 0
    cdef unsigned short channels = 0
    cdef int kind = 0
    cdef size_t n_samples = 0, byte_len = 0, cap = 0
    cdef unsigned char *buf = NULL
    cdef int status
    cdef object dtype, arr
    with nogil:
        status = rsci_wav_read_path(p_ptr, p_len, o24, &rate, &channels, &kind,
                                    &n_samples, &buf, &byte_len, &cap)
    if not check(status):
        return None
    try:
        if kind == 0:
            dtype = np.uint8
        elif kind == 1:
            dtype = np.int16
        elif kind == 2:
            dtype = np.int32
        elif kind == 3:
            dtype = np.float32
        else:
            dtype = np.float64
        arr = np.empty(n_samples, dtype=dtype)
        if byte_len > 0:
            memcpy(cnp.PyArray_DATA(arr), buf, byte_len)
    finally:
        rsci_wav_free_buf(buf, byte_len, cap, kind)
    if channels > 1:
        arr = arr.reshape(-1, channels)
    return int(rate), arr
