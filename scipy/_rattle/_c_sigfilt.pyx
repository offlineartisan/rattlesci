# Cython bindings for capi/src/sigfilt.rs. Functions return True when the crate served the
# call and False when it declined, in which case no argument was modified.
cimport cython
from scipy._rattle._abi cimport check

# A plain `extern` block makes Cython emit the C prototypes itself; there is no header.
cdef extern:
    int rsci_proved_kernels_active() noexcept nogil
    int rsci_sosfilt_f64(const double *sos, size_t n_sections, double *x, double *zi,
                         size_t n_signals, size_t n_samples) noexcept nogil
    int rsci_sosfilt_f32(const float *sos, size_t n_sections, float *x, float *zi,
                         size_t n_signals, size_t n_samples) noexcept nogil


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
