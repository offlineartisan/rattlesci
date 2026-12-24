# Cython bindings for capi/src/sigconv.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
cimport numpy as cnp
import numpy as np
from scipy._rattle._abi cimport check

cdef extern:
    int rsci_convolve2d_f64(const double *in1, size_t h, size_t w,
                            const double *in2, size_t kh, size_t kw,
                            int convolve, int mode, int boundary, double fillvalue,
                            double *out, size_t out_h, size_t out_w) noexcept nogil
    int rsci_convolve2d_f32(const float *in1, size_t h, size_t w,
                            const float *in2, size_t kh, size_t kw,
                            int convolve, int mode, int boundary, float fillvalue,
                            float *out, size_t out_h, size_t out_w) noexcept nogil
    int rsci_convolve_1d_f64(const double *in1, size_t n1, const double *in2, size_t n2,
                             int mode, int method, double *out, size_t out_len) noexcept nogil
    int rsci_correlate_1d_f64(const double *in1, size_t n1, const double *in2, size_t n2,
                              int mode, int method, double *out, size_t out_len) noexcept nogil
    int rsci_fftconvolve_1d_f64(const double *in1, size_t n1, const double *in2, size_t n2,
                                int mode, double *out, size_t out_len) noexcept nogil
    int rsci_fftconvolve_2d_f64(const double *in1, size_t ah, size_t aw,
                                const double *in2, size_t bh, size_t bw,
                                int mode, double *out, size_t out_h, size_t out_w) noexcept nogil
    int rsci_oaconvolve_1d_f64(const double *in1, size_t n1, const double *in2, size_t n2,
                               int mode, double *out, size_t out_len) noexcept nogil
    int rsci_detrend_strided_f64(size_t ndim, const Py_ssize_t *shape,
                                 const double *x, const Py_ssize_t *x_strides,
                                 double *out, const Py_ssize_t *out_strides,
                                 size_t axis, int dtype_mode) noexcept nogil
    int rsci_hilbert_strided_f64(size_t ndim, const Py_ssize_t *shape,
                                 const double *x, const Py_ssize_t *x_strides,
                                 void *out, const Py_ssize_t *out_strides,
                                 size_t axis) noexcept nogil
    int rsci_hilbert2_f64(const double *x, size_t rows, size_t cols, void *out) noexcept nogil
    int rsci_envelope_f64(const double *z, size_t n, size_t bp0, int has_bp1, size_t bp1,
                          size_t n_out, int residual_all,
                          double *env_out, double *res_out) noexcept nogil
    int rsci_resample_strided_f64(size_t ndim,
                                  const double *x, const Py_ssize_t *x_shape,
                                  const Py_ssize_t *x_strides,
                                  double *out, const Py_ssize_t *out_shape,
                                  const Py_ssize_t *out_strides,
                                  size_t axis) noexcept nogil
    int rsci_wiener_1d_f64(const double *im, size_t n, size_t mysize,
                           int has_noise, double noise, double *out) noexcept nogil
    int rsci_wiener_2d_f64(const double *im, size_t rows, size_t cols,
                           size_t mr, size_t mc, int has_noise, double noise,
                           double *out) noexcept nogil
    int rsci_medfilt_1d_f64(const double *x, size_t n, size_t k, double *out) noexcept nogil
    int rsci_medfilt2d_f64(const double *x, size_t rows, size_t cols,
                           size_t kr, size_t kc, double *out) noexcept nogil
    int rsci_deconvolve_f64(const double *sig, size_t ns, const double *div, size_t nd,
                            double *quot_out, double *rem_out) noexcept nogil
    int rsci_filtfilt_f64(const double *b, size_t nb, const double *a, size_t na,
                          const double *zi_unit,
                          const double *x, double *out, size_t n_signals, size_t n_samples,
                          int padtype, int has_padlen, size_t padlen) noexcept nogil
    int rsci_welch_strided_f64(size_t ndim,
                               const double *x, const Py_ssize_t *x_shape,
                               const Py_ssize_t *x_strides,
                               double *out, const Py_ssize_t *out_shape,
                               const Py_ssize_t *out_strides,
                               size_t axis, double fs, const double *win,
                               size_t nperseg, size_t noverlap, size_t nfft,
                               int detrend, int scaling, double *freqs_out) noexcept nogil
    int rsci_czt_c128(const void *x, size_t n_signals, size_t n, size_t m,
                      int has_w, double w_re, double w_im,
                      int has_a, double a_re, double a_im, void *out) noexcept nogil
    int rsci_zoom_fft_c128(const void *x, size_t n_signals, size_t n, size_t m,
                           double f1, double f2, double fs, int endpoint,
                           void *out) noexcept nogil
    int rsci_welch_f64(const double *x, size_t n, double fs, int win_id, double win_p1,
                       size_t nperseg, int has_noverlap, size_t noverlap,
                       int has_nfft, size_t nfft, int detrend, int scaling,
                       double *freqs_out, double *pxx_out, size_t n_bins) noexcept nogil
    int rsci_csd_f64(const double *x, const double *y, size_t n, double fs,
                     int win_id, double win_p1, size_t nperseg,
                     int has_noverlap, size_t noverlap, int has_nfft, size_t nfft,
                     int detrend, int scaling,
                     double *freqs_out, void *pxy_out, size_t n_bins) noexcept nogil
    int rsci_coherence_f64(const double *x, const double *y, size_t n, double fs,
                           int win_id, double win_p1, size_t nperseg,
                           int has_noverlap, size_t noverlap, int has_nfft, size_t nfft,
                           int detrend, double *freqs_out, double *cxy_out,
                           size_t n_bins) noexcept nogil
    int rsci_spectrogram_f64(const double *x, size_t n, double fs,
                             int win_id, double win_p1, size_t nperseg,
                             size_t noverlap, size_t nfft, int detrend, int scaling,
                             double *freqs_out, double *times_out, double *sxx_out,
                             size_t n_freq, size_t n_frames) noexcept nogil
    int rsci_stft_f64(const double *x, size_t n, double fs, int win_id, double win_p1,
                      size_t nperseg, size_t noverlap, size_t nfft,
                      int detrend, int boundary, int padded,
                      double *freqs_out, double *times_out, void *z_out,
                      size_t n_freq, size_t n_frames) noexcept nogil
    int rsci_istft_ola_f64(const double *xsubs, size_t nperseg, size_t n_frames,
                           Py_ssize_t s_samp, Py_ssize_t s_seg,
                           const double *win, size_t nstep, double scale,
                           int boundary, double *x_out, size_t out_len,
                           int *nola_ok) noexcept nogil
    int rsci_istft_f64(const void *z, size_t n_freq, size_t n_frames,
                       Py_ssize_t s_freq, Py_ssize_t s_time, double fs,
                       int win_id, double win_p1, size_t nperseg,
                       size_t noverlap, size_t nfft, int boundary,
                       double *times_out, double *x_out, size_t out_len,
                       int *nola_ok) noexcept nogil
    int rsci_max_len_seq_inner(const Py_ssize_t *taps, size_t n_taps,
                               signed char *state, size_t nbits, size_t length,
                               signed char *seq) noexcept nogil
    int rsci_argrel_f64(const double *x, size_t n, int is_max, size_t order, int mode,
                        Py_ssize_t *out_idx, size_t *out_count) noexcept nogil
    int rsci_find_peaks_cwt_f64(const double *x, size_t n, const double *widths, size_t nw,
                                double min_snr, double noise_perc,
                                Py_ssize_t *out_idx, size_t *out_count) noexcept nogil


@cython.boundscheck(False)
@cython.wraparound(False)
def convolve2d(const cython.floating[:, ::1] in1, const cython.floating[:, ::1] in2,
               int convolve, int mode, int boundary, double fillvalue,
               cython.floating[:, ::1] out):
    cdef size_t h = in1.shape[0], w = in1.shape[1]
    cdef size_t kh = in2.shape[0], kw = in2.shape[1]
    cdef size_t out_h = out.shape[0], out_w = out.shape[1]
    cdef int status
    if h == 0 or w == 0 or kh == 0 or kw == 0 or out_h == 0 or out_w == 0:
        return False
    with nogil:
        if cython.floating is double:
            status = rsci_convolve2d_f64(&in1[0, 0], h, w, &in2[0, 0], kh, kw,
                                         convolve, mode, boundary, fillvalue,
                                         &out[0, 0], out_h, out_w)
        else:
            status = rsci_convolve2d_f32(&in1[0, 0], h, w, &in2[0, 0], kh, kw,
                                         convolve, mode, boundary, <float>fillvalue,
                                         &out[0, 0], out_h, out_w)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def convolve_1d_f64(const double[::1] in1, const double[::1] in2,
                    int mode, int method, double[::1] out):
    cdef size_t n1 = in1.shape[0], n2 = in2.shape[0], out_len = out.shape[0]
    cdef int status
    if n1 == 0 or n2 == 0 or out_len == 0:
        return False
    with nogil:
        status = rsci_convolve_1d_f64(&in1[0], n1, &in2[0], n2, mode, method, &out[0], out_len)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def correlate_1d_f64(const double[::1] in1, const double[::1] in2,
                     int mode, int method, double[::1] out):
    cdef size_t n1 = in1.shape[0], n2 = in2.shape[0], out_len = out.shape[0]
    cdef int status
    if n1 == 0 or n2 == 0 or out_len == 0:
        return False
    with nogil:
        status = rsci_correlate_1d_f64(&in1[0], n1, &in2[0], n2, mode, method, &out[0], out_len)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fftconvolve_1d_f64(const double[::1] in1, const double[::1] in2,
                       int mode, double[::1] out):
    cdef size_t n1 = in1.shape[0], n2 = in2.shape[0], out_len = out.shape[0]
    cdef int status
    if n1 == 0 or n2 == 0 or out_len == 0:
        return False
    with nogil:
        status = rsci_fftconvolve_1d_f64(&in1[0], n1, &in2[0], n2, mode, &out[0], out_len)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def fftconvolve_2d_f64(const double[:, ::1] in1, const double[:, ::1] in2,
                       int mode, double[:, ::1] out):
    cdef size_t ah = in1.shape[0], aw = in1.shape[1]
    cdef size_t bh = in2.shape[0], bw = in2.shape[1]
    cdef size_t out_h = out.shape[0], out_w = out.shape[1]
    cdef int status
    if ah == 0 or aw == 0 or bh == 0 or bw == 0 or out_h == 0 or out_w == 0:
        return False
    with nogil:
        status = rsci_fftconvolve_2d_f64(&in1[0, 0], ah, aw, &in2[0, 0], bh, bw,
                                         mode, &out[0, 0], out_h, out_w)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def oaconvolve_1d_f64(const double[::1] in1, const double[::1] in2,
                      int mode, double[::1] out):
    cdef size_t n1 = in1.shape[0], n2 = in2.shape[0], out_len = out.shape[0]
    cdef int status
    if n1 == 0 or n2 == 0 or out_len == 0:
        return False
    with nogil:
        status = rsci_oaconvolve_1d_f64(&in1[0], n1, &in2[0], n2, mode, &out[0], out_len)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def detrend_strided_f64(cnp.ndarray x, cnp.ndarray out, size_t axis, int dtype_mode):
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
        status = rsci_detrend_strided_f64(ndim, shape, x_ptr, x_strides,
                                          out_ptr, out_strides, axis, dtype_mode)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def hilbert_strided_f64(cnp.ndarray x, cnp.ndarray out, size_t axis):
    cdef size_t ndim = cnp.PyArray_NDIM(x)
    cdef const Py_ssize_t *shape = <const Py_ssize_t *>cnp.PyArray_DIMS(x)
    cdef const double *x_ptr = <const double *>cnp.PyArray_DATA(x)
    cdef const Py_ssize_t *x_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(x)
    cdef void *out_ptr = cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or axis >= ndim:
        return False
    with nogil:
        status = rsci_hilbert_strided_f64(ndim, shape, x_ptr, x_strides,
                                          out_ptr, out_strides, axis)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def hilbert2_f64(const double[:, ::1] x, double complex[:, ::1] out):
    cdef size_t rows = x.shape[0], cols = x.shape[1]
    cdef int status
    if rows == 0 or cols == 0:
        return False
    with nogil:
        status = rsci_hilbert2_f64(&x[0, 0], rows, cols, <void *>&out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def envelope_f64(const double[::1] z, size_t bp0, int has_bp1, size_t bp1,
                 size_t n_out, int residual_all, double[::1] env_out, double[::1] res_out):
    cdef size_t n = z.shape[0]
    cdef int status
    if n == 0 or n_out == 0:
        return False
    with nogil:
        status = rsci_envelope_f64(&z[0], n, bp0, has_bp1, bp1, n_out, residual_all,
                                   &env_out[0], &res_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def resample_strided_f64(cnp.ndarray x, cnp.ndarray out, size_t axis):
    cdef size_t ndim = cnp.PyArray_NDIM(x)
    cdef const double *x_ptr = <const double *>cnp.PyArray_DATA(x)
    cdef const Py_ssize_t *x_shape = <const Py_ssize_t *>cnp.PyArray_DIMS(x)
    cdef const Py_ssize_t *x_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(x)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_shape = <const Py_ssize_t *>cnp.PyArray_DIMS(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef int status
    if ndim == 0 or axis >= ndim:
        return False
    with nogil:
        status = rsci_resample_strided_f64(ndim, x_ptr, x_shape, x_strides,
                                           out_ptr, out_shape, out_strides, axis)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def wiener_1d_f64(const double[::1] im, size_t mysize, int has_noise, double noise,
                  double[::1] out):
    cdef size_t n = im.shape[0]
    cdef int status
    if n == 0 or mysize == 0:
        return False
    with nogil:
        status = rsci_wiener_1d_f64(&im[0], n, mysize, has_noise, noise, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def wiener_2d_f64(const double[:, ::1] im, size_t mr, size_t mc, int has_noise, double noise,
                  double[:, ::1] out):
    cdef size_t rows = im.shape[0], cols = im.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or mr == 0 or mc == 0:
        return False
    with nogil:
        status = rsci_wiener_2d_f64(&im[0, 0], rows, cols, mr, mc, has_noise, noise, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def medfilt_1d_f64(const double[::1] x, size_t k, double[::1] out):
    cdef size_t n = x.shape[0]
    cdef int status
    if n == 0 or k == 0:
        return False
    with nogil:
        status = rsci_medfilt_1d_f64(&x[0], n, k, &out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def medfilt2d_f64(const double[:, ::1] x, size_t kr, size_t kc, double[:, ::1] out):
    cdef size_t rows = x.shape[0], cols = x.shape[1]
    cdef int status
    if rows == 0 or cols == 0 or kr == 0 or kc == 0:
        return False
    with nogil:
        status = rsci_medfilt2d_f64(&x[0, 0], rows, cols, kr, kc, &out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def deconvolve_f64(const double[::1] sig, const double[::1] div,
                   double[::1] quot_out, double[::1] rem_out):
    cdef size_t ns = sig.shape[0], nd = div.shape[0]
    cdef int status
    if ns == 0 or nd == 0 or nd > ns:
        return False
    with nogil:
        status = rsci_deconvolve_f64(&sig[0], ns, &div[0], nd, &quot_out[0], &rem_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def filtfilt_f64(const double[::1] b, const double[::1] a, const double[::1] zi_unit,
                 const double[:, ::1] x, double[:, ::1] out,
                 int padtype, int has_padlen, size_t padlen):
    cdef size_t nb = b.shape[0], na = a.shape[0]
    cdef size_t n_signals = x.shape[0], n_samples = x.shape[1]
    cdef int status
    if nb == 0 or na == 0 or n_signals == 0 or n_samples == 0 or zi_unit.shape[0] == 0:
        return False
    with nogil:
        status = rsci_filtfilt_f64(&b[0], nb, &a[0], na, &zi_unit[0],
                                   &x[0, 0], &out[0, 0],
                                   n_signals, n_samples, padtype, has_padlen, padlen)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def czt_c128(const double complex[:, ::1] x, size_t m,
             int has_w, double w_re, double w_im,
             int has_a, double a_re, double a_im,
             double complex[:, ::1] out):
    cdef size_t n_signals = x.shape[0], n = x.shape[1]
    cdef int status
    if n_signals == 0 or n == 0 or m == 0:
        return False
    with nogil:
        status = rsci_czt_c128(<const void *>&x[0, 0], n_signals, n, m,
                               has_w, w_re, w_im, has_a, a_re, a_im,
                               <void *>&out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def zoom_fft_c128(const double complex[:, ::1] x, size_t m,
                  double f1, double f2, double fs, int endpoint,
                  double complex[:, ::1] out):
    cdef size_t n_signals = x.shape[0], n = x.shape[1]
    cdef int status
    if n_signals == 0 or n == 0 or m == 0:
        return False
    with nogil:
        status = rsci_zoom_fft_c128(<const void *>&x[0, 0], n_signals, n, m,
                                    f1, f2, fs, endpoint, <void *>&out[0, 0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def welch_strided_f64(cnp.ndarray x, cnp.ndarray out, size_t axis, double fs,
                      const double[::1] win, size_t noverlap, size_t nfft,
                      int detrend, int scaling, double[::1] freqs_out):
    cdef size_t ndim = cnp.PyArray_NDIM(x)
    cdef const double *x_ptr = <const double *>cnp.PyArray_DATA(x)
    cdef const Py_ssize_t *x_shape = <const Py_ssize_t *>cnp.PyArray_DIMS(x)
    cdef const Py_ssize_t *x_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(x)
    cdef double *out_ptr = <double *>cnp.PyArray_DATA(out)
    cdef const Py_ssize_t *out_shape = <const Py_ssize_t *>cnp.PyArray_DIMS(out)
    cdef const Py_ssize_t *out_strides = <const Py_ssize_t *>cnp.PyArray_STRIDES(out)
    cdef size_t nperseg = win.shape[0]
    cdef int status
    if ndim == 0 or axis >= ndim or nperseg == 0:
        return False
    with nogil:
        status = rsci_welch_strided_f64(
            ndim, x_ptr, x_shape, x_strides, out_ptr, out_shape, out_strides,
            axis, fs, &win[0], nperseg, noverlap, nfft, detrend, scaling,
            &freqs_out[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def welch_f64(const double[::1] x, double fs, int win_id, double win_p1,
              size_t nperseg, int has_noverlap, size_t noverlap,
              int has_nfft, size_t nfft, int detrend, int scaling,
              double[::1] freqs_out, double[::1] pxx_out):
    cdef size_t n = x.shape[0], n_bins = freqs_out.shape[0]
    cdef int status
    if n == 0 or n_bins == 0:
        return False
    with nogil:
        status = rsci_welch_f64(&x[0], n, fs, win_id, win_p1, nperseg,
                                has_noverlap, noverlap, has_nfft, nfft,
                                detrend, scaling, &freqs_out[0], &pxx_out[0], n_bins)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def csd_f64(const double[::1] x, const double[::1] y, double fs,
            int win_id, double win_p1, size_t nperseg,
            int has_noverlap, size_t noverlap, int has_nfft, size_t nfft,
            int detrend, int scaling,
            double[::1] freqs_out, double complex[::1] pxy_out):
    cdef size_t n = x.shape[0], n_bins = freqs_out.shape[0]
    cdef int status
    if n == 0 or n_bins == 0 or y.shape[0] != n:
        return False
    with nogil:
        status = rsci_csd_f64(&x[0], &y[0], n, fs, win_id, win_p1, nperseg,
                              has_noverlap, noverlap, has_nfft, nfft,
                              detrend, scaling, &freqs_out[0],
                              <void *>&pxy_out[0], n_bins)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def coherence_f64(const double[::1] x, const double[::1] y, double fs,
                  int win_id, double win_p1, size_t nperseg,
                  int has_noverlap, size_t noverlap, int has_nfft, size_t nfft,
                  int detrend, double[::1] freqs_out, double[::1] cxy_out):
    cdef size_t n = x.shape[0], n_bins = freqs_out.shape[0]
    cdef int status
    if n == 0 or n_bins == 0 or y.shape[0] != n:
        return False
    with nogil:
        status = rsci_coherence_f64(&x[0], &y[0], n, fs, win_id, win_p1, nperseg,
                                    has_noverlap, noverlap, has_nfft, nfft,
                                    detrend, &freqs_out[0], &cxy_out[0], n_bins)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def spectrogram_f64(const double[::1] x, double fs, int win_id, double win_p1,
                    size_t nperseg, size_t noverlap, size_t nfft,
                    int detrend, int scaling,
                    double[::1] freqs_out, double[::1] times_out,
                    double[:, ::1] sxx_out):
    cdef size_t n = x.shape[0]
    cdef size_t n_freq = freqs_out.shape[0], n_frames = times_out.shape[0]
    cdef int status
    if n == 0 or n_freq == 0 or n_frames == 0:
        return False
    with nogil:
        status = rsci_spectrogram_f64(&x[0], n, fs, win_id, win_p1, nperseg,
                                      noverlap, nfft, detrend, scaling,
                                      &freqs_out[0], &times_out[0],
                                      &sxx_out[0, 0], n_freq, n_frames)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def stft_f64(const double[::1] x, double fs, int win_id, double win_p1,
             size_t nperseg, size_t noverlap, size_t nfft,
             int detrend, int boundary, int padded,
             double[::1] freqs_out, double[::1] times_out,
             double complex[:, ::1] z_out):
    cdef size_t n = x.shape[0]
    cdef size_t n_freq = freqs_out.shape[0], n_frames = times_out.shape[0]
    cdef int status
    if n == 0 or n_freq == 0 or n_frames == 0:
        return False
    with nogil:
        status = rsci_stft_f64(&x[0], n, fs, win_id, win_p1, nperseg,
                               noverlap, nfft, detrend, boundary, padded,
                               &freqs_out[0], &times_out[0],
                               <void *>&z_out[0, 0], n_freq, n_frames)
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def istft_ola_f64(cnp.ndarray xsubs, size_t nperseg, size_t n_frames,
                  Py_ssize_t s_samp, Py_ssize_t s_seg,
                  const double[::1] win, size_t nstep, double scale,
                  int boundary, double[::1] x_out):
    cdef const double *x_ptr = <const double *>cnp.PyArray_DATA(xsubs)
    cdef size_t out_len = x_out.shape[0]
    cdef int status, nola_ok = 1
    if nperseg == 0 or n_frames == 0 or out_len == 0:
        return None
    with nogil:
        status = rsci_istft_ola_f64(x_ptr, nperseg, n_frames, s_samp, s_seg,
                                    &win[0], nstep, scale, boundary,
                                    &x_out[0], out_len, &nola_ok)
    if not check(status):
        return None
    return bool(nola_ok)


@cython.boundscheck(False)
@cython.wraparound(False)
def istft_f64(cnp.ndarray z, size_t n_freq, size_t n_frames,
              Py_ssize_t s_freq, Py_ssize_t s_time,
              double fs, int win_id, double win_p1,
              size_t nperseg, size_t noverlap, size_t nfft, int boundary,
              double[::1] times_out, double[::1] x_out):
    cdef const void *z_ptr = cnp.PyArray_DATA(z)
    cdef size_t out_len = x_out.shape[0]
    cdef int status, nola_ok = 1
    if n_freq == 0 or n_frames == 0 or out_len == 0:
        return None
    with nogil:
        status = rsci_istft_f64(z_ptr, n_freq, n_frames, s_freq, s_time, fs,
                                win_id, win_p1, nperseg, noverlap, nfft, boundary,
                                &times_out[0], &x_out[0], out_len, &nola_ok)
    if not check(status):
        return None
    return bool(nola_ok)


@cython.boundscheck(False)
@cython.wraparound(False)
def max_len_seq_inner(const Py_ssize_t[::1] taps, signed char[::1] state,
                      size_t nbits, size_t length, signed char[::1] seq):
    cdef size_t n_taps = taps.shape[0]
    cdef int status
    if n_taps == 0 or nbits == 0:
        return False
    with nogil:
        status = rsci_max_len_seq_inner(&taps[0], n_taps, &state[0], nbits, length, &seq[0])
    return check(status)


@cython.boundscheck(False)
@cython.wraparound(False)
def argrel_f64(const double[::1] x, int is_max, size_t order, int mode,
               Py_ssize_t[::1] out_idx):
    cdef size_t n = x.shape[0], count = 0
    cdef int status
    if n == 0 or order == 0:
        return None
    with nogil:
        status = rsci_argrel_f64(&x[0], n, is_max, order, mode, &out_idx[0], &count)
    if not check(status):
        return None
    return count


@cython.boundscheck(False)
@cython.wraparound(False)
def find_peaks_cwt_f64(const double[::1] x, const double[::1] widths,
                       double min_snr, double noise_perc,
                       Py_ssize_t[::1] out_idx):
    cdef size_t n = x.shape[0], nw = widths.shape[0], count = 0
    cdef int status
    if n == 0 or nw == 0:
        return None
    with nogil:
        status = rsci_find_peaks_cwt_f64(&x[0], n, &widths[0], nw,
                                         min_snr, noise_perc, &out_idx[0], &count)
    if not check(status):
        return None
    return count
