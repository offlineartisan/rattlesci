//! C ABI for the `sigconv` area. Cython side: `scipy/_rattle/_c_sigconv.pyx`.

use rattle_signal::{
    C64, ConvBoundary, ConvMethod, ConvMode, DetrendType, ExtremaMode, PadType, SpectralScaling,
    WindowType,
};

use crate::abi::{DECLINED, OK, all_finite, guard, slice, slice_mut};
use crate::nd::{Strided, map_lines};

/// Channels filtered per call for tiled `filtfilt` passes.
const BANK: usize = 8;

fn parse_mode(mode: i32) -> Option<ConvMode> {
    match mode {
        0 => Some(ConvMode::Full),
        1 => Some(ConvMode::Same),
        2 => Some(ConvMode::Valid),
        _ => None,
    }
}

fn parse_method(method: i32) -> Option<ConvMethod> {
    match method {
        0 => Some(ConvMethod::Auto),
        1 => Some(ConvMethod::Direct),
        2 => Some(ConvMethod::Fft),
        _ => None,
    }
}

fn parse_boundary(boundary: i32) -> Option<ConvBoundary> {
    match boundary {
        0 => Some(ConvBoundary::Fill),
        1 => Some(ConvBoundary::Symm),
        2 => Some(ConvBoundary::Wrap),
        _ => None,
    }
}

fn parse_padtype(padtype: i32) -> Option<PadType> {
    match padtype {
        0 => Some(PadType::Odd),
        1 => Some(PadType::Even),
        2 => Some(PadType::Constant),
        3 => Some(PadType::None),
        _ => None,
    }
}

fn parse_window(win_id: i32, p1: f64) -> Option<WindowType> {
    match win_id {
        0 => Some(WindowType::Boxcar),
        1 => Some(WindowType::Hann),
        2 => Some(WindowType::Hamming),
        3 => Some(WindowType::Blackman),
        4 => Some(WindowType::BlackmanHarris),
        5 => Some(WindowType::Bartlett),
        6 => Some(WindowType::Flattop),
        7 if p1.is_finite() => Some(WindowType::Kaiser(p1)),
        8 if p1.is_finite() => Some(WindowType::Tukey(p1)),
        9 if p1.is_finite() => Some(WindowType::Gaussian(p1)),
        10 => Some(WindowType::Triang),
        11 => Some(WindowType::Parzen),
        12 => Some(WindowType::Bohman),
        13 => Some(WindowType::Barthann),
        14 => Some(WindowType::Nuttall),
        15 => Some(WindowType::Cosine),
        16 if p1.is_finite() => Some(WindowType::GeneralHamming(p1)),
        17 => Some(WindowType::Lanczos),
        18 if p1.is_finite() => Some(WindowType::Chebwin(p1)),
        19 if p1.is_finite() => Some(WindowType::Dpss(p1)),
        _ => None,
    }
}

fn conv_out_len_1d(n1: usize, n2: usize, mode: ConvMode) -> Option<usize> {
    if n1 == 0 || n2 == 0 {
        return None;
    }
    match mode {
        ConvMode::Full => n1.checked_add(n2)?.checked_sub(1),
        ConvMode::Same => Some(n1),
        ConvMode::Valid => Some(n1.abs_diff(n2) + 1),
    }
}

fn conv2d_out_shape(
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    mode: ConvMode,
) -> Option<(usize, usize)> {
    if h == 0 || w == 0 || kh == 0 || kw == 0 {
        return None;
    }
    match mode {
        ConvMode::Full => Some((h.checked_add(kh)? - 1, w.checked_add(kw)? - 1)),
        ConvMode::Same => Some((h, w)),
        ConvMode::Valid => {
            if h >= kh && w >= kw {
                Some((h - kh + 1, w - kw + 1))
            } else {
                None
            }
        }
    }
}

// ============================================================================
// 2D direct convolution / correlation
// ============================================================================

/// Direct 2-D convolution/correlation (`f64`).
/// `convolve`: 1=convolve, 0=correlate. `mode`: 0=Full, 1=Same, 2=Valid.
/// `boundary`: 0=Fill, 1=Symm, 2=Wrap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_convolve2d_f64(
    in1: *const f64,
    h: usize,
    w: usize,
    in2: *const f64,
    kh: usize,
    kw: usize,
    convolve: i32,
    mode: i32,
    boundary: i32,
    fillvalue: f64,
    out: *mut f64,
    out_h: usize,
    out_w: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        let Some(b) = parse_boundary(boundary) else {
            return DECLINED;
        };
        let Some((eh, ew)) = conv2d_out_shape(h, w, kh, kw, m) else {
            return DECLINED;
        };
        if eh != out_h || ew != out_w {
            return DECLINED;
        }
        let img = slice(in1, h * w);
        let ker = slice(in2, kh * kw);
        if !all_finite(img) || !all_finite(ker) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_h * out_w);
        if convolve != 0 && m == ConvMode::Same && b == ConvBoundary::Fill && fillvalue == 0.0 {
            let y = rattle_signal::convolve2d_same_f64(img, h, w, ker, kh, kw);
            dst.copy_from_slice(&y);
        } else if convolve != 0 {
            let (y, rh, rw) =
                rattle_signal::convolve2d_f64(img, h, w, ker, kh, kw, m, b, fillvalue);
            debug_assert_eq!((rh, rw), (out_h, out_w));
            dst.copy_from_slice(&y);
        } else {
            let (y, rh, rw) =
                rattle_signal::correlate2d_f64(img, h, w, ker, kh, kw, m, b, fillvalue);
            debug_assert_eq!((rh, rw), (out_h, out_w));
            dst.copy_from_slice(&y);
        }
        OK
    })
}

/// Single-precision [`rsci_convolve2d_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_convolve2d_f32(
    in1: *const f32,
    h: usize,
    w: usize,
    in2: *const f32,
    kh: usize,
    kw: usize,
    convolve: i32,
    mode: i32,
    boundary: i32,
    fillvalue: f32,
    out: *mut f32,
    out_h: usize,
    out_w: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        let Some(b) = parse_boundary(boundary) else {
            return DECLINED;
        };
        let Some((eh, ew)) = conv2d_out_shape(h, w, kh, kw, m) else {
            return DECLINED;
        };
        if eh != out_h || ew != out_w {
            return DECLINED;
        }
        let img = slice(in1, h * w);
        let ker = slice(in2, kh * kw);
        if !all_finite(img) || !all_finite(ker) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_h * out_w);
        if convolve != 0 && m == ConvMode::Same && b == ConvBoundary::Fill && fillvalue == 0.0 {
            let y = rattle_signal::convolve2d_same_f32(img, h, w, ker, kh, kw);
            dst.copy_from_slice(&y);
        } else if convolve != 0 {
            let (y, rh, rw) =
                rattle_signal::convolve2d_f32(img, h, w, ker, kh, kw, m, b, fillvalue);
            debug_assert_eq!((rh, rw), (out_h, out_w));
            dst.copy_from_slice(&y);
        } else {
            let (y, rh, rw) =
                rattle_signal::correlate2d_f32(img, h, w, ker, kh, kw, m, b, fillvalue);
            debug_assert_eq!((rh, rw), (out_h, out_w));
            dst.copy_from_slice(&y);
        }
        OK
    })
}

// ============================================================================
// 1D convolution / correlation / FFT convolution / overlap-add
// ============================================================================

/// 1-D convolution (`f64`). `mode`: 0=Full, 1=Same, 2=Valid. `method`: 0=Auto, 1=Direct, 2=Fft.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_convolve_1d_f64(
    in1: *const f64,
    n1: usize,
    in2: *const f64,
    n2: usize,
    mode: i32,
    method: i32,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        let Some(meth) = parse_method(method) else {
            return DECLINED;
        };
        let Some(expected) = conv_out_len_1d(n1, n2, m) else {
            return DECLINED;
        };
        if expected != out_len {
            return DECLINED;
        }
        let a = slice(in1, n1);
        let b = slice(in2, n2);
        if !all_finite(a) || !all_finite(b) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_len);
        let y = rattle_signal::convolve_1d_f64(a, b, m, meth);
        dst.copy_from_slice(&y);
        OK
    })
}

/// 1-D cross-correlation (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_correlate_1d_f64(
    in1: *const f64,
    n1: usize,
    in2: *const f64,
    n2: usize,
    mode: i32,
    method: i32,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        let Some(meth) = parse_method(method) else {
            return DECLINED;
        };
        let Some(expected) = conv_out_len_1d(n1, n2, m) else {
            return DECLINED;
        };
        if expected != out_len {
            return DECLINED;
        }
        let a = slice(in1, n1);
        let b = slice(in2, n2);
        if !all_finite(a) || !all_finite(b) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_len);
        let y = rattle_signal::correlate_1d_f64(a, b, m, meth);
        dst.copy_from_slice(&y);
        OK
    })
}

/// 1-D FFT convolution (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fftconvolve_1d_f64(
    in1: *const f64,
    n1: usize,
    in2: *const f64,
    n2: usize,
    mode: i32,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        let Some(expected) = conv_out_len_1d(n1, n2, m) else {
            return DECLINED;
        };
        if expected != out_len {
            return DECLINED;
        }
        let a = slice(in1, n1);
        let b = slice(in2, n2);
        if !all_finite(a) || !all_finite(b) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_len);
        let y = rattle_signal::fftconvolve_1d_f64(a, b, m);
        dst.copy_from_slice(&y);
        OK
    })
}

/// 2-D FFT convolution (`f64`, C-contiguous).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fftconvolve_2d_f64(
    in1: *const f64,
    ah: usize,
    aw: usize,
    in2: *const f64,
    bh: usize,
    bw: usize,
    mode: i32,
    out: *mut f64,
    out_h: usize,
    out_w: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        if ah == 0 || aw == 0 || bh == 0 || bw == 0 {
            return DECLINED;
        }
        let (eh, ew) = match m {
            ConvMode::Full => (ah + bh - 1, aw + bw - 1),
            ConvMode::Same => (ah, aw),
            ConvMode::Valid => {
                let ok1 = ah >= bh && aw >= bw;
                let ok2 = bh >= ah && bw >= aw;
                if !(ok1 || ok2) {
                    return DECLINED;
                }
                (ah.abs_diff(bh) + 1, aw.abs_diff(bw) + 1)
            }
        };
        if eh != out_h || ew != out_w {
            return DECLINED;
        }
        let a = slice(in1, ah * aw);
        let b = slice(in2, bh * bw);
        if !all_finite(a) || !all_finite(b) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_h * out_w);
        let (y, rh, rw) = rattle_signal::fftconvolve_2d_f64(a, ah, aw, b, bh, bw, m);
        debug_assert_eq!((rh, rw), (out_h, out_w));
        dst.copy_from_slice(&y);
        OK
    })
}

/// 1-D overlap-add convolution (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_oaconvolve_1d_f64(
    in1: *const f64,
    n1: usize,
    in2: *const f64,
    n2: usize,
    mode: i32,
    out: *mut f64,
    out_len: usize,
) -> i32 {
    guard(|| unsafe {
        let Some(m) = parse_mode(mode) else {
            return DECLINED;
        };
        let Some(expected) = conv_out_len_1d(n1, n2, m) else {
            return DECLINED;
        };
        if expected != out_len {
            return DECLINED;
        }
        let a = slice(in1, n1);
        let b = slice(in2, n2);
        if !all_finite(a) || !all_finite(b) {
            return DECLINED;
        }
        let dst = slice_mut(out, out_len);
        let y = rattle_signal::oaconvolve_1d_f64(a, b, m);
        dst.copy_from_slice(&y);
        OK
    })
}

// ============================================================================
// Detrend, Hilbert, Envelope, Resample
// ============================================================================

/// Strided N-D `detrend` (`f64`) along `axis`. `dtype_mode`: 0=Constant, 1=Linear.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_detrend_strided_f64(
    ndim: usize,
    shape: *const isize,
    x: *const f64,
    x_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    axis: usize,
    dtype_mode: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim {
            return DECLINED;
        }
        let dt = match dtype_mode {
            0 => DetrendType::Constant,
            1 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let sh = slice(shape, ndim);
        for &len in sh {
            if len <= 0 {
                return DECLINED;
            }
        }
        let in_view = Strided::new(x as *mut f64, ndim, shape, x_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::detrend_f64(line_in, dt);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

/// Strided N-D analytic signal (`hilbert`, `f64` -> interleaved `complex128`) along `axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_hilbert_strided_f64(
    ndim: usize,
    shape: *const isize,
    x: *const f64,
    x_strides: *const isize,
    out: *mut [f64; 2],
    out_strides: *const isize,
    axis: usize,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim {
            return DECLINED;
        }
        let sh = slice(shape, ndim);
        for &len in sh {
            if len <= 0 {
                return DECLINED;
            }
        }
        let in_view = Strided::new(x as *mut f64, ndim, shape, x_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let (re, im) = rattle_signal::hilbert_f64(line_in);
            for ((dst, &r), &i) in line_out.iter_mut().zip(&re).zip(&im) {
                *dst = [r, i];
            }
        });
        OK
    })
}

/// 2-D analytic signal (`hilbert2`, `f64` -> interleaved `complex128`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_hilbert2_f64(
    x: *const f64,
    rows: usize,
    cols: usize,
    out: *mut [f64; 2],
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let src = slice(x, rows * cols);
        let dst = slice_mut(out, rows * cols);
        let (re, im) = rattle_signal::hilbert2_f64(src, rows, cols);
        for ((d, &r), &i) in dst.iter_mut().zip(&re).zip(&im) {
            *d = [r, i];
        }
        OK
    })
}

/// 1-D `envelope` (`f64`, `squared=False`). Writes `n_out` samples into `env` and `res`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_envelope_f64(
    z: *const f64,
    n: usize,
    bp0: usize,
    has_bp1: i32,
    bp1: usize,
    n_out: usize,
    residual_all: i32,
    env_out: *mut f64,
    res_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || n_out == 0 {
            return DECLINED;
        }
        let half = n.div_ceil(2);
        let stop = if has_bp1 != 0 { bp1 } else { half };
        if !(bp0 < stop && stop <= half) {
            return DECLINED;
        }
        let src = slice(z, n);
        let (env, res) = rattle_signal::envelope_f64(
            src,
            (bp0, if has_bp1 != 0 { Some(bp1) } else { None }),
            Some(n_out),
            residual_all != 0,
        );
        slice_mut(env_out, n_out).copy_from_slice(&env);
        slice_mut(res_out, n_out).copy_from_slice(&res);
        OK
    })
}

/// Strided N-D Fourier `resample` (`f64`) along `axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_resample_strided_f64(
    ndim: usize,
    x: *const f64,
    x_shape: *const isize,
    x_strides: *const isize,
    out: *mut f64,
    out_shape: *const isize,
    out_strides: *const isize,
    axis: usize,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim {
            return DECLINED;
        }
        let xs = slice(x_shape, ndim);
        let os = slice(out_shape, ndim);
        for d in 0..ndim {
            if xs[d] <= 0 || os[d] <= 0 || (d != axis && xs[d] != os[d]) {
                return DECLINED;
            }
        }
        let num = os[axis] as usize;
        let in_view = Strided::new(x as *mut f64, ndim, x_shape, x_strides);
        let out_view = Strided::new(out, ndim, out_shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::resample_f64(line_in, num);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

// ============================================================================
// Wiener, Median, Deconvolve, Filtfilt
// ============================================================================

/// 1-D Wiener filter (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_wiener_1d_f64(
    im: *const f64,
    n: usize,
    mysize: usize,
    has_noise: i32,
    noise: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || mysize == 0 {
            return DECLINED;
        }
        let src = slice(im, n);
        let nopt = if has_noise != 0 { Some(noise) } else { None };
        let y = rattle_signal::wiener_1d_f64(src, mysize, nopt);
        slice_mut(out, n).copy_from_slice(&y);
        OK
    })
}

/// 2-D Wiener filter (`f64`, C-contiguous).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_wiener_2d_f64(
    im: *const f64,
    rows: usize,
    cols: usize,
    mr: usize,
    mc: usize,
    has_noise: i32,
    noise: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || mr == 0 || mc == 0 {
            return DECLINED;
        }
        let src = slice(im, rows * cols);
        let nopt = if has_noise != 0 { Some(noise) } else { None };
        let y = rattle_signal::wiener_2d_f64(src, rows, cols, (mr, mc), nopt);
        slice_mut(out, rows * cols).copy_from_slice(&y);
        OK
    })
}

/// 1-D median filter (`f64`). Declines if input contains NaN (different ordering vs SciPy).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_medfilt_1d_f64(
    x: *const f64,
    n: usize,
    k: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || k == 0 || k.is_multiple_of(2) {
            return DECLINED;
        }
        let src = slice(x, n);
        if src.iter().any(|v| v.is_nan()) {
            return DECLINED;
        }
        let y = rattle_signal::medfilt_1d_f64(src, k);
        slice_mut(out, n).copy_from_slice(&y);
        OK
    })
}

/// 2-D median filter (`f64`). Declines if input contains NaN (different ordering vs SciPy).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_medfilt2d_f64(
    x: *const f64,
    rows: usize,
    cols: usize,
    kr: usize,
    kc: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || kr == 0
            || kc == 0
            || kr.is_multiple_of(2)
            || kc.is_multiple_of(2)
        {
            return DECLINED;
        }
        let src = slice(x, rows * cols);
        if src.iter().any(|v| v.is_nan()) {
            return DECLINED;
        }
        let y = rattle_signal::medfilt2d_f64(src, rows, cols, (kr, kc));
        slice_mut(out, rows * cols).copy_from_slice(&y);
        OK
    })
}

/// 1-D polynomial deconvolution (`f64`). Requires `1 <= nd <= ns` and `divisor[0] != 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_deconvolve_f64(
    sig: *const f64,
    ns: usize,
    div: *const f64,
    nd: usize,
    quot_out: *mut f64,
    rem_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if ns == 0 || nd == 0 || nd > ns {
            return DECLINED;
        }
        let s = slice(sig, ns);
        let d = slice(div, nd);
        if d[0] == 0.0 || !d[0].is_finite() {
            return DECLINED;
        }
        let (q, r) = rattle_signal::deconvolve_f64(s, d);
        slice_mut(quot_out, ns - nd + 1).copy_from_slice(&q);
        slice_mut(rem_out, ns).copy_from_slice(&r);
        OK
    })
}

/// Samples per kernel call in `filtfilt_bank`, over all channels.
const FILTFILT_TILE: usize = 4096;

/// `filtfilt` for a few C-contiguous channels. Both passes run in tiles, and the forward pass's
/// output is kept in `out`, so nothing the length of the signal is allocated.
///
/// `filter(x, y, z, channels, samples)` is the causal filter. It updates the state `z`, which has
/// `zi_unit.len()` values per channel. `zi_unit` is the steady state for a step of height 1.
#[allow(clippy::too_many_arguments)]
pub(crate) fn filtfilt_bank(
    filter: impl Fn(&[f64], &mut [f64], &mut [f64], usize, usize),
    zi_unit: &[f64],
    x: &[f64],
    out: &mut [f64],
    n_samples: usize,
    edge: usize,
    pad: PadType,
) {
    let sigs = x.len() / n_samples;
    let zlen = zi_unit.len();
    let ext_len = n_samples + 2 * edge;
    let tile = (FILTFILT_TILE / sigs).min(ext_len);
    let mut buf_in = vec![0.0_f64; sigs * tile];
    let mut buf_out = vec![0.0_f64; sigs * tile];
    // The forward output that falls in the two extensions: left then right, per channel.
    let mut ends = vec![0.0_f64; sigs * 2 * edge];
    let mut z = vec![0.0_f64; sigs * zlen];

    // Copies extended samples `start..start + dst.len()` of one channel.
    let extended = |src: &[f64], start: usize, dst: &mut [f64]| {
        let (first, last) = (src[0], src[n_samples - 1]);
        let stop = start + dst.len();
        let (lo, hi) = (
            start.clamp(edge, edge + n_samples),
            stop.clamp(edge, edge + n_samples),
        );
        for k in start..stop.min(edge) {
            dst[k - start] = match pad {
                PadType::Odd => 2.0 * first - src[edge - k],
                PadType::Even => src[edge - k],
                _ => first,
            };
        }
        if lo < hi {
            dst[lo - start..hi - start].copy_from_slice(&src[lo - edge..hi - edge]);
        }
        for k in start.max(edge + n_samples)..stop {
            let mirror = n_samples - 2 - (k - edge - n_samples);
            dst[k - start] = match pad {
                PadType::Odd => 2.0 * last - src[mirror],
                PadType::Even => src[mirror],
                _ => last,
            };
        }
    };

    for (src, z) in x.chunks_exact(n_samples).zip(z.chunks_exact_mut(zlen)) {
        let mut x0 = [0.0];
        extended(src, 0, &mut x0);
        for (z, unit) in z.iter_mut().zip(zi_unit) {
            *z = unit * x0[0];
        }
    }
    for start in (0..ext_len).step_by(tile) {
        let len = tile.min(ext_len - start);
        for (src, dst) in x.chunks_exact(n_samples).zip(buf_in.chunks_exact_mut(len)) {
            extended(src, start, dst);
        }
        let (inp, res) = (&buf_in[..sigs * len], &mut buf_out[..sigs * len]);
        filter(inp, res, &mut z, sigs, len);
        for (sig, res) in res.chunks_exact(len).enumerate() {
            let ends = &mut ends[sig * 2 * edge..(sig + 1) * 2 * edge];
            let out = &mut out[sig * n_samples..(sig + 1) * n_samples];
            let (lo, hi) = (
                start.clamp(edge, edge + n_samples),
                (start + len).clamp(edge, edge + n_samples),
            );
            if start < edge {
                let stop = (start + len).min(edge);
                ends[start..stop].copy_from_slice(&res[..stop - start]);
            }
            if lo < hi {
                out[lo - edge..hi - edge].copy_from_slice(&res[lo - start..hi - start]);
            }
            let tail = start.max(edge + n_samples);
            if tail < start + len {
                ends[tail - n_samples..start + len - n_samples]
                    .copy_from_slice(&res[tail - start..]);
            }
        }
    }

    for (sig, z) in z.chunks_exact_mut(zlen).enumerate() {
        let y0 = if edge > 0 {
            ends[(sig + 1) * 2 * edge - 1]
        } else {
            out[(sig + 1) * n_samples - 1]
        };
        for (z, unit) in z.iter_mut().zip(zi_unit) {
            *z = unit * y0;
        }
    }
    // Backward from the end of the extension. The last `edge` outputs would be dropped.
    let needed = ext_len - edge;
    for start in (0..needed).step_by(tile) {
        let len = tile.min(needed - start);
        let stop = ext_len - start;
        // This tile covers extended samples `stop - len..stop`, highest first.
        let (lo, hi) = (
            (stop - len).clamp(edge, edge + n_samples),
            stop.clamp(edge, edge + n_samples),
        );
        for (sig, dst) in buf_in[..sigs * len].chunks_exact_mut(len).enumerate() {
            let ends = &ends[sig * 2 * edge..(sig + 1) * 2 * edge];
            let out = &out[sig * n_samples..(sig + 1) * n_samples];
            for k in (stop - len).max(edge + n_samples)..stop {
                dst[stop - 1 - k] = ends[k - n_samples];
            }
            if lo < hi {
                for (d, v) in dst[stop - hi..stop - lo]
                    .iter_mut()
                    .zip(out[lo - edge..hi - edge].iter().rev())
                {
                    *d = *v;
                }
            }
        }
        let (inp, res) = (&buf_in[..sigs * len], &mut buf_out[..sigs * len]);
        filter(inp, res, &mut z, sigs, len);
        if lo < hi {
            for (sig, res) in res.chunks_exact(len).enumerate() {
                let out = &mut out[sig * n_samples..(sig + 1) * n_samples];
                for (o, v) in out[lo - edge..hi - edge]
                    .iter_mut()
                    .rev()
                    .zip(&res[stop - hi..stop - lo])
                {
                    *o = *v;
                }
            }
        }
    }
}

/// C-contiguous last-axis zero-phase `filtfilt` (`f64`, `method='pad'`).
/// Takes `zi_unit` (length `max(nb, na) - 1`) computed by SciPy's `lfilter_zi(b, a)` so results
/// match SciPy bit-for-bit even on high-order steep filters, and delegates both passes to
/// `rattle_signal::lfilter_f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_filtfilt_f64(
    b: *const f64,
    nb: usize,
    a: *const f64,
    na: usize,
    zi_unit: *const f64,
    x: *const f64,
    out: *mut f64,
    n_signals: usize,
    n_samples: usize,
    padtype: i32,
    has_padlen: i32,
    padlen: usize,
) -> i32 {
    guard(|| unsafe {
        if nb == 0 || na == 0 || n_signals == 0 || n_samples == 0 {
            return DECLINED;
        }
        let nfilt = nb.max(na);
        if nfilt < 2 {
            return DECLINED;
        }
        let Some(pad) = parse_padtype(padtype) else {
            return DECLINED;
        };
        let b_s = slice(b, nb);
        let a_s = slice(a, na);
        let a0 = a_s[0];
        if a0 == 0.0 || !a0.is_finite() {
            return DECLINED;
        }
        let zlen = nfilt - 1;
        let zi_u = slice(zi_unit, zlen);
        let edge = match pad {
            PadType::None => 0,
            _ => {
                if has_padlen != 0 {
                    padlen
                } else {
                    3 * nfilt
                }
            }
        };
        if edge > 0 && n_samples <= edge {
            return DECLINED;
        }

        let x_s = slice(x, n_signals * n_samples);
        let out_s = slice_mut(out, n_signals * n_samples);
        for (xc, oc) in x_s
            .chunks(BANK * n_samples)
            .zip(out_s.chunks_mut(BANK * n_samples))
        {
            filtfilt_bank(
                |x, y, z, sigs, len| rattle_signal::lfilter_f64(b_s, a_s, x, y, z, sigs, len),
                zi_u,
                xc,
                oc,
                n_samples,
                edge,
                pad,
            );
        }
        OK
    })
}

// ============================================================================
// Chirp Z-transform & Zoom FFT
// ============================================================================

/// 1-D / batched complex128 CZT (`C-contiguous` last axis).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_czt_c128(
    x: *const [f64; 2],
    n_signals: usize,
    n: usize,
    m: usize,
    has_w: i32,
    w_re: f64,
    w_im: f64,
    has_a: i32,
    a_re: f64,
    a_im: f64,
    out: *mut [f64; 2],
) -> i32 {
    guard(|| unsafe {
        if n_signals == 0 || n == 0 || m == 0 {
            return DECLINED;
        }
        let w = if has_w != 0 {
            if !w_re.is_finite() || !w_im.is_finite() || (w_re == 0.0 && w_im == 0.0) {
                return DECLINED;
            }
            Some(C64::new(w_re, w_im))
        } else {
            None
        };
        let a = if has_a != 0 {
            if !a_re.is_finite() || !a_im.is_finite() || (a_re == 0.0 && a_im == 0.0) {
                return DECLINED;
            }
            Some(C64::new(a_re, a_im))
        } else {
            None
        };
        let plan = rattle_signal::CztPlan::new(n, Some(m), w, a);
        let src = slice(x, n_signals * n);
        let dst = slice_mut(out, n_signals * m);
        let mut xr = vec![0.0_f64; n];
        let mut xi = vec![0.0_f64; n];
        for (sc, dc) in src.chunks_exact(n).zip(dst.chunks_exact_mut(m)) {
            for (k, &[re, im]) in sc.iter().enumerate() {
                xr[k] = re;
                xi[k] = im;
            }
            let (yr, yi) = plan.transform(&xr, &xi);
            for ((d, &r), &i) in dc.iter_mut().zip(&yr).zip(&yi) {
                *d = [r, i];
            }
        }
        OK
    })
}

/// 1-D / batched complex128 Zoom FFT (`C-contiguous` last axis).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_zoom_fft_c128(
    x: *const [f64; 2],
    n_signals: usize,
    n: usize,
    m: usize,
    f1: f64,
    f2: f64,
    fs: f64,
    endpoint: i32,
    out: *mut [f64; 2],
) -> i32 {
    guard(|| unsafe {
        if n_signals == 0 || n == 0 || m == 0 || !fs.is_finite() || fs == 0.0 {
            return DECLINED;
        }
        if !f1.is_finite() || !f2.is_finite() || (endpoint != 0 && m <= 1) {
            return DECLINED;
        }
        let plan = rattle_signal::ZoomFftPlan::new(n, (f1, f2), Some(m), fs, endpoint != 0);
        let src = slice(x, n_signals * n);
        let dst = slice_mut(out, n_signals * m);
        let mut xr = vec![0.0_f64; n];
        let mut xi = vec![0.0_f64; n];
        for (sc, dc) in src.chunks_exact(n).zip(dst.chunks_exact_mut(m)) {
            for (k, &[re, im]) in sc.iter().enumerate() {
                xr[k] = re;
                xi[k] = im;
            }
            let (yr, yi) = plan.transform(&xr, &xi);
            for ((d, &r), &i) in dc.iter_mut().zip(&yr).zip(&yi) {
                *d = [r, i];
            }
        }
        OK
    })
}

// ============================================================================
// Spectral analysis: welch, csd, coherence, spectrogram, stft, istft
// ============================================================================

/// Strided N-D real `f64` Welch PSD estimate (one-sided, `average='mean'`) with caller window.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_welch_strided_f64(
    ndim: usize,
    x: *const f64,
    x_shape: *const isize,
    x_strides: *const isize,
    out: *mut f64,
    out_shape: *const isize,
    out_strides: *const isize,
    axis: usize,
    fs: f64,
    win: *const f64,
    nperseg: usize,
    noverlap: usize,
    nfft: usize,
    detrend: i32,
    scaling: i32,
    freqs_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || nperseg == 0 || noverlap >= nperseg || nfft < nperseg {
            return DECLINED;
        }
        if !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let dt = match detrend {
            0 => DetrendType::None,
            1 => DetrendType::Constant,
            2 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let sc = match scaling {
            0 => SpectralScaling::Density,
            1 => SpectralScaling::Spectrum,
            _ => return DECLINED,
        };
        let xs = slice(x_shape, ndim);
        let os = slice(out_shape, ndim);
        let n_bins = nfft / 2 + 1;
        for d in 0..ndim {
            if xs[d] <= 0 || os[d] <= 0 || (d != axis && xs[d] != os[d]) {
                return DECLINED;
            }
        }
        let n = xs[axis] as usize;
        if nperseg > n || os[axis] as usize != n_bins {
            return DECLINED;
        }
        let w = slice(win, nperseg);
        let scale = match sc {
            SpectralScaling::Density => {
                let s2: f64 = w.iter().map(|&v| v * v).sum();
                if s2 == 0.0 || !s2.is_finite() {
                    return DECLINED;
                }
                1.0 / (fs * s2)
            }
            SpectralScaling::Spectrum => {
                let s1: f64 = w.iter().sum();
                if s1 == 0.0 || !s1.is_finite() {
                    return DECLINED;
                }
                1.0 / (s1 * s1)
            }
        };
        let step = nperseg - noverlap;
        let last_double = if nfft.is_multiple_of(2) {
            n_bins.saturating_sub(1)
        } else {
            n_bins
        };
        let freqs = rattle_signal::rfftfreq(nfft, 1.0 / fs);
        slice_mut(freqs_out, n_bins).copy_from_slice(&freqs);

        let mut seg_buf = vec![0.0_f64; nfft];
        let in_view = Strided::new(x as *mut f64, ndim, x_shape, x_strides);
        let out_view = Strided::new(out, ndim, out_shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            line_out.fill(0.0);
            let mut n_segs = 0usize;
            let mut start = 0usize;
            while start + nperseg <= line_in.len() {
                let seg = &line_in[start..start + nperseg];
                match dt {
                    DetrendType::None => {
                        rattle_signal::window_mul_f64(seg, w, &mut seg_buf[..nperseg]);
                    }
                    DetrendType::Constant => {
                        let mean = seg.iter().sum::<f64>() / (nperseg as f64);
                        rattle_signal::window_sub_mul_f64(seg, mean, w, &mut seg_buf[..nperseg]);
                    }
                    DetrendType::Linear => {
                        let nf = nperseg as f64;
                        let mean_y = seg.iter().sum::<f64>() / nf;
                        if nperseg <= 1 {
                            seg_buf[0] = 0.0;
                        } else {
                            let t_mid = 0.5 * ((nperseg - 1) as f64);
                            let mut sum_ty = 0.0_f64;
                            for (i, &v) in seg.iter().enumerate() {
                                sum_ty += ((i as f64) - t_mid) * (v - mean_y);
                            }
                            let slope = sum_ty / (nf * (nf * nf - 1.0) / 12.0);
                            let intercept = mean_y - slope * t_mid;
                            for i in 0..nperseg {
                                seg_buf[i] = (seg[i] - (slope * (i as f64) + intercept)) * w[i];
                            }
                        }
                    }
                }
                if nfft > nperseg {
                    seg_buf[nperseg..].fill(0.0);
                }
                let (fr, fi) = rattle_signal::rfft_f64(&seg_buf);
                rattle_signal::psd_accum_f64(&fr, &fi, line_out);
                n_segs += 1;
                start += step;
            }
            let inv_segs = if n_segs > 0 {
                scale / (n_segs as f64)
            } else {
                0.0
            };
            for (k, val) in line_out.iter_mut().enumerate() {
                let factor = if k > 0 && k < last_double { 2.0 } else { 1.0 };
                *val *= factor * inv_segs;
            }
        });
        OK
    })
}

/// 1-D real `f64` Welch PSD estimate (one-sided, `average='mean'`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_welch_f64(
    x: *const f64,
    n: usize,
    fs: f64,
    win_id: i32,
    win_p1: f64,
    nperseg: usize,
    has_noverlap: i32,
    noverlap: usize,
    has_nfft: i32,
    nfft: usize,
    detrend: i32,
    scaling: i32,
    freqs_out: *mut f64,
    pxx_out: *mut f64,
    n_bins: usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || nperseg == 0 || nperseg > n || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let Some(win) = parse_window(win_id, win_p1) else {
            return DECLINED;
        };
        let dt = match detrend {
            0 => DetrendType::None,
            1 => DetrendType::Constant,
            2 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let sc = match scaling {
            0 => SpectralScaling::Density,
            1 => SpectralScaling::Spectrum,
            _ => return DECLINED,
        };
        let nov = if has_noverlap != 0 {
            if noverlap >= nperseg {
                return DECLINED;
            }
            Some(noverlap)
        } else {
            None
        };
        let nf = if has_nfft != 0 {
            if nfft < nperseg {
                return DECLINED;
            }
            nfft
        } else {
            nperseg
        };
        if nf / 2 + 1 != n_bins {
            return DECLINED;
        }
        let (f, pxx) =
            rattle_signal::welch_f64(slice(x, n), fs, win, nperseg, nov, Some(nf), dt, sc);
        slice_mut(freqs_out, n_bins).copy_from_slice(&f);
        slice_mut(pxx_out, n_bins).copy_from_slice(&pxx);
        OK
    })
}

/// 1-D real `f64` cross spectral density (`csd`, one-sided, `average='mean'`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_csd_f64(
    x: *const f64,
    y: *const f64,
    n: usize,
    fs: f64,
    win_id: i32,
    win_p1: f64,
    nperseg: usize,
    has_noverlap: i32,
    noverlap: usize,
    has_nfft: i32,
    nfft: usize,
    detrend: i32,
    scaling: i32,
    freqs_out: *mut f64,
    pxy_out: *mut [f64; 2],
    n_bins: usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || nperseg == 0 || nperseg > n || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let Some(win) = parse_window(win_id, win_p1) else {
            return DECLINED;
        };
        let dt = match detrend {
            0 => DetrendType::None,
            1 => DetrendType::Constant,
            2 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let sc = match scaling {
            0 => SpectralScaling::Density,
            1 => SpectralScaling::Spectrum,
            _ => return DECLINED,
        };
        let nov = if has_noverlap != 0 {
            if noverlap >= nperseg {
                return DECLINED;
            }
            Some(noverlap)
        } else {
            None
        };
        let nf = if has_nfft != 0 {
            if nfft < nperseg {
                return DECLINED;
            }
            nfft
        } else {
            nperseg
        };
        if nf / 2 + 1 != n_bins {
            return DECLINED;
        }
        let (f, pr, pi) = rattle_signal::csd_f64(
            slice(x, n),
            slice(y, n),
            fs,
            win,
            nperseg,
            nov,
            Some(nf),
            dt,
            sc,
        );
        slice_mut(freqs_out, n_bins).copy_from_slice(&f);
        for ((d, &r), &i) in slice_mut(pxy_out, n_bins).iter_mut().zip(&pr).zip(&pi) {
            *d = [r, i];
        }
        OK
    })
}

/// 1-D real `f64` magnitude-squared coherence (`coherence`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_coherence_f64(
    x: *const f64,
    y: *const f64,
    n: usize,
    fs: f64,
    win_id: i32,
    win_p1: f64,
    nperseg: usize,
    has_noverlap: i32,
    noverlap: usize,
    has_nfft: i32,
    nfft: usize,
    detrend: i32,
    freqs_out: *mut f64,
    cxy_out: *mut f64,
    n_bins: usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || nperseg == 0 || nperseg > n || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let Some(win) = parse_window(win_id, win_p1) else {
            return DECLINED;
        };
        let dt = match detrend {
            0 => DetrendType::None,
            1 => DetrendType::Constant,
            2 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let nov = if has_noverlap != 0 {
            if noverlap >= nperseg {
                return DECLINED;
            }
            Some(noverlap)
        } else {
            None
        };
        let nf = if has_nfft != 0 {
            if nfft < nperseg {
                return DECLINED;
            }
            nfft
        } else {
            nperseg
        };
        if nf / 2 + 1 != n_bins {
            return DECLINED;
        }
        let (f, cxy) = rattle_signal::coherence_f64(
            slice(x, n),
            slice(y, n),
            fs,
            win,
            nperseg,
            nov,
            Some(nf),
            dt,
        );
        slice_mut(freqs_out, n_bins).copy_from_slice(&f);
        slice_mut(cxy_out, n_bins).copy_from_slice(&cxy);
        OK
    })
}

/// 1-D real `f64` spectrogram (`mode='psd'`, one-sided).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_spectrogram_f64(
    x: *const f64,
    n: usize,
    fs: f64,
    win_id: i32,
    win_p1: f64,
    nperseg: usize,
    noverlap: usize,
    nfft: usize,
    detrend: i32,
    scaling: i32,
    freqs_out: *mut f64,
    times_out: *mut f64,
    sxx_out: *mut f64,
    n_freq: usize,
    n_frames: usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || nperseg == 0 || nperseg > n || noverlap >= nperseg || nfft < nperseg {
            return DECLINED;
        }
        if !fs.is_finite() || fs <= 0.0 || nfft / 2 + 1 != n_freq {
            return DECLINED;
        }
        let step = nperseg - noverlap;
        let expected_frames = (n - nperseg) / step + 1;
        if expected_frames != n_frames {
            return DECLINED;
        }
        let Some(win) = parse_window(win_id, win_p1) else {
            return DECLINED;
        };
        let dt = match detrend {
            0 => DetrendType::None,
            1 => DetrendType::Constant,
            2 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let sc = match scaling {
            0 => SpectralScaling::Density,
            1 => SpectralScaling::Spectrum,
            _ => return DECLINED,
        };
        let (f, t, rf, rt, sxx) = rattle_signal::spectrogram_f64(
            slice(x, n),
            fs,
            win,
            nperseg,
            Some(noverlap),
            Some(nfft),
            dt,
            sc,
        );
        debug_assert_eq!((rf, rt), (n_freq, n_frames));
        slice_mut(freqs_out, n_freq).copy_from_slice(&f);
        slice_mut(times_out, n_frames).copy_from_slice(&t);
        slice_mut(sxx_out, n_freq * n_frames).copy_from_slice(&sxx);
        OK
    })
}

/// 1-D real `f64` STFT (one-sided, `scaling='spectrum'`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_stft_f64(
    x: *const f64,
    n: usize,
    fs: f64,
    win_id: i32,
    win_p1: f64,
    nperseg: usize,
    noverlap: usize,
    nfft: usize,
    detrend: i32,
    boundary: i32,
    padded: i32,
    freqs_out: *mut f64,
    times_out: *mut f64,
    z_out: *mut [f64; 2],
    n_freq: usize,
    n_frames: usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || nperseg == 0 || nperseg > n || !nperseg.is_multiple_of(2) {
            return DECLINED;
        }
        if noverlap >= nperseg || nfft < nperseg || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        if nfft / 2 + 1 != n_freq {
            return DECLINED;
        }
        let Some(win) = parse_window(win_id, win_p1) else {
            return DECLINED;
        };
        let dt = match detrend {
            0 => DetrendType::None,
            1 => DetrendType::Constant,
            2 => DetrendType::Linear,
            _ => return DECLINED,
        };
        let bnd = boundary != 0;
        let pad = padded != 0;
        let step = nperseg - noverlap;
        let mut ext_len = n + if bnd { nperseg } else { 0 };
        if pad {
            ext_len += (-(ext_len as isize - nperseg as isize)).rem_euclid(step as isize) as usize;
        }
        let expected_frames = if ext_len >= nperseg {
            (ext_len - nperseg) / step + 1
        } else {
            0
        };
        if expected_frames != n_frames {
            return DECLINED;
        }
        let out = rattle_signal::stft_f64(
            slice(x, n),
            fs,
            win,
            nperseg,
            Some(noverlap),
            Some(nfft),
            dt,
            bnd,
            pad,
        );
        debug_assert_eq!((out.n_freq, out.n_frames), (n_freq, n_frames));
        slice_mut(freqs_out, n_freq).copy_from_slice(&out.freqs);
        slice_mut(times_out, n_frames).copy_from_slice(&out.times);
        for ((d, &r), &i) in slice_mut(z_out, n_freq * n_frames)
            .iter_mut()
            .zip(&out.z_re)
            .zip(&out.z_im)
        {
            *d = [r, i];
        }
        OK
    })
}

/// Overlap-add + NOLA normalization for `istft` (`f64`), using `rattle_signal::window_accum_f64`
/// and `rattle_signal::gradmag_sq_accum_f64` on arbitrary 2-D strides `(s_samp, s_seg)`.
/// Accepts `xsubs` already transformed by `scipy.fft.irfft` so output matches SciPy bit-for-bit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_istft_ola_f64(
    xsubs: *const f64,
    nperseg: usize,
    n_frames: usize,
    s_samp: isize,
    s_seg: isize,
    win: *const f64,
    nstep: usize,
    scale: f64,
    boundary: i32,
    x_out: *mut f64,
    out_len: usize,
    nola_ok: *mut i32,
) -> i32 {
    guard(|| unsafe {
        if nperseg == 0 || n_frames == 0 || nstep == 0 || nstep > nperseg || !scale.is_finite() {
            return DECLINED;
        }
        let full_len = nperseg + n_frames.saturating_sub(1) * nstep;
        let bnd = boundary != 0;
        let pad = if bnd { nperseg / 2 } else { 0 };
        let expected_len = if bnd {
            if full_len < 2 * pad {
                return DECLINED;
            }
            full_len - 2 * pad
        } else {
            full_len
        };
        if expected_len == 0 || expected_len != out_len {
            return DECLINED;
        }
        let w = slice(win, nperseg);
        let mut x = vec![0.0_f64; full_len];
        let mut norm = vec![0.0_f64; full_len];
        let direct_col = s_samp == 8;
        let mut col_buf = vec![0.0_f64; if direct_col { 0 } else { nperseg }];
        for frame in 0..n_frames {
            let start = frame * nstep;
            let col_ptr = xsubs.byte_offset(frame as isize * s_seg);
            let seg = if direct_col {
                slice(col_ptr, nperseg)
            } else {
                for (i, v) in col_buf.iter_mut().enumerate() {
                    *v = *col_ptr.byte_offset(i as isize * s_samp);
                }
                &col_buf
            };
            rattle_signal::window_accum_f64(seg, w, &mut x[start..start + nperseg]);
            rattle_signal::gradmag_sq_accum_f64(w, &mut norm[start..start + nperseg]);
        }
        let x_sl = &x[pad..pad + out_len];
        let n_sl = &norm[pad..pad + out_len];
        let mut ok = 1;
        let dst = slice_mut(x_out, out_len);
        for ((d, &xv), &nv) in dst.iter_mut().zip(x_sl).zip(n_sl) {
            if nv > 1e-10 {
                *d = (xv * scale) / nv;
            } else {
                ok = 0;
                *d = xv * scale;
            }
        }
        *nola_ok = ok;
        OK
    })
}

/// 1-D inverse STFT (one-sided, `scaling='spectrum'`, strided `complex128` input -> real `f64`).
/// Accepts arbitrary byte strides `(s_freq, s_time)` so SciPy's F-contiguous `stft()` output
/// is served without a Python-side copy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_istft_f64(
    z: *const [f64; 2],
    n_freq: usize,
    n_frames: usize,
    s_freq: isize,
    s_time: isize,
    fs: f64,
    win_id: i32,
    win_p1: f64,
    nperseg: usize,
    noverlap: usize,
    nfft: usize,
    boundary: i32,
    times_out: *mut f64,
    x_out: *mut f64,
    out_len: usize,
    nola_ok: *mut i32,
) -> i32 {
    guard(|| unsafe {
        if n_freq == 0 || n_frames == 0 || nperseg == 0 || !nperseg.is_multiple_of(2) {
            return DECLINED;
        }
        if noverlap >= nperseg || nfft < nperseg || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let Some(win) = parse_window(win_id, win_p1) else {
            return DECLINED;
        };
        let step = nperseg - noverlap;
        let full_len = nperseg + n_frames.saturating_sub(1) * step;
        let bnd = boundary != 0;
        let expected_len = if bnd {
            if full_len < nperseg {
                return DECLINED;
            }
            full_len - nperseg
        } else {
            full_len
        };
        if expected_len != out_len {
            return DECLINED;
        }
        let win_vals = rattle_signal::get_window(win, nperseg, true);
        let mut norm = vec![0.0_f64; full_len];
        for frame in 0..n_frames {
            let start = frame * step;
            for (j, &wv) in win_vals.iter().enumerate() {
                norm[start + j] += wv * wv;
            }
        }
        let norm_slice = if bnd {
            let pad = nperseg / 2;
            &norm[pad..full_len - pad]
        } else {
            &norm[..]
        };
        *nola_ok = i32::from(norm_slice.iter().all(|&v| v > 1e-10));
        let total = n_freq * n_frames;
        let mut zr = Vec::with_capacity(total);
        let mut zi = Vec::with_capacity(total);
        if s_freq == (n_frames as isize) * 16 && s_time == 16 {
            for &[r, i] in slice(z, total) {
                zr.push(r);
                zi.push(i);
            }
        } else {
            for f in 0..n_freq {
                let row = z.byte_offset(f as isize * s_freq);
                for t in 0..n_frames {
                    let [r, i] = *row.byte_offset(t as isize * s_time);
                    zr.push(r);
                    zi.push(i);
                }
            }
        }
        let (times, x) = rattle_signal::istft_f64(
            &zr,
            &zi,
            n_freq,
            n_frames,
            fs,
            win,
            Some(nperseg),
            Some(noverlap),
            Some(nfft),
            bnd,
        );
        slice_mut(times_out, out_len).copy_from_slice(&times);
        slice_mut(x_out, out_len).copy_from_slice(&x);
        OK
    })
}

// ============================================================================
// Maximum-length sequence & relative extrema / CWT peaks
// ============================================================================

/// Inner LFSR loop matching `scipy.signal._max_len_seq_inner`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_max_len_seq_inner(
    taps: *const isize,
    n_taps: usize,
    state: *mut i8,
    nbits: usize,
    length: usize,
    seq: *mut i8,
) -> i32 {
    guard(|| unsafe {
        if n_taps == 0 || nbits == 0 {
            return DECLINED;
        }
        let taps_s = slice(taps, n_taps);
        let state_s = slice_mut(state, nbits);
        let seq_s = slice_mut(seq, length);
        for &t in taps_s {
            if t < 0 || (t as usize) > nbits {
                return DECLINED;
            }
        }
        let mut idx = 0usize;
        for out in seq_s.iter_mut() {
            let mut feedback = state_s[idx];
            *out = feedback;
            for &tap in taps_s {
                feedback ^= state_s[(tap as usize + idx) % nbits];
            }
            state_s[idx] = feedback;
            idx = (idx + 1) % nbits;
        }
        state_s.rotate_left(idx);
        OK
    })
}

/// 1-D relative extrema (`argrelmin` / `argrelmax`, `f64`).
/// Writes up to `n` indices into `out_idx` and stores the count in `out_count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_argrel_f64(
    x: *const f64,
    n: usize,
    is_max: i32,
    order: usize,
    mode: i32,
    out_idx: *mut isize,
    out_count: *mut usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || order == 0 {
            return DECLINED;
        }
        let m = match mode {
            0 => ExtremaMode::Clip,
            1 => ExtremaMode::Wrap,
            _ => return DECLINED,
        };
        let data = slice(x, n);
        let res = if is_max != 0 {
            rattle_signal::argrelmax_f64(data, order, m)
        } else {
            rattle_signal::argrelmin_f64(data, order, m)
        };
        let dst = slice_mut(out_idx, n);
        for (d, &idx) in dst.iter_mut().zip(&res) {
            *d = idx as isize;
        }
        *out_count = res.len();
        OK
    })
}

/// 1-D `find_peaks_cwt` (`f64`, default wavelet/distances/gap/min_length/window_size).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_find_peaks_cwt_f64(
    x: *const f64,
    n: usize,
    widths: *const f64,
    nw: usize,
    min_snr: f64,
    noise_perc: f64,
    out_idx: *mut isize,
    out_count: *mut usize,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || nw == 0 || !(0.0..=100.0).contains(&noise_perc) || !min_snr.is_finite() {
            return DECLINED;
        }
        let ws = slice(widths, nw);
        if ws.iter().any(|&w| !w.is_finite() || w <= 0.0) {
            return DECLINED;
        }
        let data = slice(x, n);
        let res = rattle_signal::find_peaks_cwt_f64(data, ws, min_snr, noise_perc);
        let dst = slice_mut(out_idx, n);
        for (d, &idx) in dst.iter_mut().zip(&res) {
            *d = idx as isize;
        }
        *out_count = res.len();
        OK
    })
}
