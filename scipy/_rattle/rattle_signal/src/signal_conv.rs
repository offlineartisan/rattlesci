//! 1D convolution/correlation dispatch, overlap-add, chirp-Z / zoom FFT, decimation,
//! deconvolution, 2D analytic signal, envelopes, Wiener / rank filters, separable 2D FIR and
//! mirror-symmetric IIR smoothing, matching `scipy.signal` 1.18.1
//! (pure Rust, zero external crates, zero `unsafe`).
//!
//! Invalid arguments that raise in SciPy panic here, following the convention of the other
//! modules in this crate.

use std::f64::consts::{E, PI};

use crate::design::{C64, FilterType, cheby1_sos, firwin};
use crate::dsp::{ConvBoundary, ConvMode, upfirdn_out_len};
use crate::fft::{
    fft_f64, fft2_f64, ifft_f64, ifft_inplace_f64, ifft2_f64, irfft_f64, next_fast_len, rfft_f64,
};
use crate::ndimage::NdMode;
use crate::ndimage_ext::{median_filter1d_f64, median_filter2d_f64};
use crate::rattle_ffi::{
    add_slice_f64, cmul_split_f64, convolve2d_f64, lfilter_f64, sosfilt_f64, sosfiltfilt_f64,
    spline_causal_f64, upfirdn_f64,
};
use crate::spectral::fftconvolve_1d_f64;
use crate::windows::WindowType;

// ============================================================================
// 1D convolution, correlation & overlap-add
// ============================================================================

/// Algorithm selector for [`convolve_1d_f64`] / [`correlate_1d_f64`], matching the `method`
/// argument of `scipy.signal.convolve`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvMethod {
    /// Pick [`ConvMethod::Direct`] or [`ConvMethod::Fft`] with [`choose_conv_method_1d`].
    Auto,
    /// Sum of products.
    Direct,
    /// Real FFT product via [`fftconvolve_1d_f64`].
    Fft,
}

/// Slice of the full convolution that `mode` keeps, as `(start, len)`.
///
/// `Same` is sized and centered on `in1` even when `in2` is longer, as in SciPy (NumPy's
/// `same` uses the longer input instead).
fn conv_mode_range(n1: usize, n2: usize, mode: ConvMode) -> (usize, usize) {
    match mode {
        ConvMode::Full => (0, n1 + n2 - 1),
        ConvMode::Same => ((n2 - 1) / 2, n1),
        ConvMode::Valid => (n1.min(n2) - 1, n1.abs_diff(n2) + 1),
    }
}

fn convolve_direct(in1: &[f64], in2: &[f64], mode: ConvMode) -> Vec<f64> {
    // Convolution commutes: run the longer input as the signal so the FIR kernel stays short.
    let (long, short) = if in1.len() >= in2.len() {
        (in1, in2)
    } else {
        (in2, in1)
    };
    let run = |m| {
        convolve2d_f64(
            long,
            1,
            long.len(),
            short,
            1,
            short.len(),
            m,
            ConvBoundary::Fill,
            0.0,
        )
        .0
    };
    match mode {
        ConvMode::Full | ConvMode::Valid => run(mode),
        ConvMode::Same => {
            let (start, len) = conv_mode_range(in1.len(), in2.len(), mode);
            run(ConvMode::Full)[start..start + len].to_vec()
        }
    }
}

/// Choose between direct and FFT convolution with SciPy's calibrated operation-count model
/// (`scipy.signal.choose_conv_method`, `_conv_ops` / `_fftconv_faster`) for 1D float inputs.
pub fn choose_conv_method_1d(in1_len: usize, in2_len: usize, mode: ConvMode) -> ConvMethod {
    if in1_len == 0 || in2_len == 0 {
        return ConvMethod::Direct;
    }
    let (s1, s2) = (in1_len, in2_len);
    let direct_ops = match mode {
        ConvMode::Full => s1 * s2,
        ConvMode::Valid => (s1.abs_diff(s2) + 1) * s1.min(s2),
        ConvMode::Same if s1 < s2 => s1 * s2,
        ConvMode::Same => s1 * s2 - (s2 / 2) * s2.div_ceil(2),
    } as f64;
    let n = (s1 + s2 - 1) as f64;
    let fft_ops = 3.0 * n * n.ln();
    let (o_fft, o_direct, o_offset) = match mode {
        ConvMode::Valid => (1.89095737e-9, 2.1364985e-10, -1e-3),
        ConvMode::Full => (1.7649070e-9, 2.1414831e-10, -1e-3),
        ConvMode::Same if s2 <= s1 => (3.2646654e-9, 2.8478277e-10, -1e-3),
        ConvMode::Same => (3.21635404e-9, 1.1773253e-8, -1e-5),
    };
    if o_fft * fft_ops < o_direct * direct_ops + o_offset {
        ConvMethod::Fft
    } else {
        ConvMethod::Direct
    }
}

/// 1D convolution matching `scipy.signal.convolve`. Returns an empty vector when either input
/// is empty.
pub fn convolve_1d_f64(in1: &[f64], in2: &[f64], mode: ConvMode, method: ConvMethod) -> Vec<f64> {
    if in1.is_empty() || in2.is_empty() {
        return Vec::new();
    }
    let method = match method {
        ConvMethod::Auto => choose_conv_method_1d(in1.len(), in2.len(), mode),
        m => m,
    };
    match method {
        ConvMethod::Fft => fftconvolve_1d_f64(in1, in2, mode),
        _ => convolve_direct(in1, in2, mode),
    }
}

/// 1D cross-correlation matching `scipy.signal.correlate`, including `Same` mode with
/// `in1.len() < in2.len()`. [`correlation_lags`] gives the matching lag axis.
pub fn correlate_1d_f64(in1: &[f64], in2: &[f64], mode: ConvMode, method: ConvMethod) -> Vec<f64> {
    let rev: Vec<f64> = in2.iter().rev().copied().collect();
    convolve_1d_f64(in1, &rev, mode, method)
}

/// Lag indices of a 1D cross-correlation (`scipy.signal.correlation_lags`).
///
/// For `Same` with odd `in1_len` and even `in2_len`, SciPy's lag axis starts one sample later
/// than the output of `correlate` does; that behavior is reproduced.
pub fn correlation_lags(in1_len: usize, in2_len: usize, mode: ConvMode) -> Vec<isize> {
    assert!(
        in1_len > 0 && in2_len > 0,
        "correlation_lags requires non-empty inputs"
    );
    let (n1, n2) = (in1_len as isize, in2_len as isize);
    match mode {
        ConvMode::Full => (1 - n2..n1).collect(),
        ConvMode::Same => {
            let start = 1 - n2 + (n1 + n2 - 1) / 2 - n1 / 2;
            (start..start + n1).collect()
        }
        ConvMode::Valid => {
            let bound = n1 - n2;
            (bound.min(0)..=bound.max(0)).collect()
        }
    }
}

/// Real branch `k = -1` of the Lambert W function for `y` in `(-1/e, 0)`: the solution
/// `w < -1` of `w * exp(w) = y`, by Halley iteration from the asymptotic expansion at `0-`.
fn lambert_w_m1(y: f64) -> f64 {
    debug_assert!(y > -1.0 / E && y < 0.0);
    let l1 = (-y).ln();
    let mut w = l1 - (-l1).ln();
    for _ in 0..32 {
        let ew = w.exp();
        let f = w * ew - y;
        let wp1 = w + 1.0;
        let step = f / (ew * wp1 - (w + 2.0) * f / (2.0 * wp1));
        w -= step;
        if step.abs() <= 4.0 * f64::EPSILON * w.abs() {
            break;
        }
    }
    w
}

/// FFT block size that minimizes overlap-add cost (`scipy.signal._signaltools._calc_oa_lens`),
/// or `None` when a single FFT convolution should be used instead.
///
/// SciPy rounds the optimum up to an 11-smooth length; this rounds up to an even 5-smooth one,
/// which this crate's real FFT handles fastest. The block size does not affect the result
/// beyond rounding.
fn oa_block_size(long: usize, short: usize) -> Option<usize> {
    if long == short || short == 1 || 2 * short >= long {
        return None;
    }
    let overlap = (short - 1) as f64;
    let opt = -overlap * lambert_w_m1(-1.0 / (2.0 * E * overlap));
    let block = 2 * next_fast_len((opt.ceil() as usize).div_ceil(2));
    (block < long).then_some(block)
}

/// 1D overlap-add convolution matching `scipy.signal.oaconvolve`. Falls back to
/// [`fftconvolve_1d_f64`] when splitting would not produce more than one block.
pub fn oaconvolve_1d_f64(in1: &[f64], in2: &[f64], mode: ConvMode) -> Vec<f64> {
    if in1.is_empty() || in2.is_empty() {
        return Vec::new();
    }
    let (long, short) = if in1.len() >= in2.len() {
        (in1, in2)
    } else {
        (in2, in1)
    };
    if short.len() == 1 {
        // SciPy broadcasts length-1 axes instead of transforming them.
        return convolve_direct(in1, in2, mode);
    }
    let Some(block) = oa_block_size(long.len(), short.len()) else {
        return fftconvolve_1d_f64(in1, in2, mode);
    };

    let step = block - short.len() + 1;
    let mut buf = vec![0.0_f64; block];
    buf[..short.len()].copy_from_slice(short);
    let (hr, hi) = rfft_f64(&buf);
    let mut cr = vec![0.0_f64; hr.len()];
    let mut ci = vec![0.0_f64; hr.len()];
    let mut full = vec![0.0_f64; long.len() + short.len() - 1];
    for (i, chunk) in long.chunks(step).enumerate() {
        buf[..chunk.len()].copy_from_slice(chunk);
        buf[chunk.len()..].fill(0.0);
        let (xr, xi) = rfft_f64(&buf);
        cmul_split_f64(&xr, &xi, &hr, &hi, &mut cr, &mut ci);
        let y = irfft_f64(&cr, &ci, Some(block));
        let start = i * step;
        let n_copy = (full.len() - start).min(y.len());
        add_slice_f64(&y[..n_copy], &mut full[start..start + n_copy]);
    }
    let (start, len) = conv_mode_range(in1.len(), in2.len(), mode);
    full[start..start + len].to_vec()
}

// ============================================================================
// Chirp Z-transform & zoom FFT
// ============================================================================

const C_ONE: C64 = C64::new(1.0, 0.0);

/// Principal-branch complex power `z^p` for real `p`, in polar form.
fn cpow_real(z: C64, p: f64) -> C64 {
    if p == 0.0 {
        return C_ONE;
    }
    C64::exp_i(z.im.atan2(z.re) * p).scale(z.abs().powf(p))
}

/// Precomputed Bluestein chirps shared by [`CztPlan`] and [`ZoomFftPlan`].
#[derive(Debug, Clone)]
struct Chirp {
    n: usize,
    nfft: usize,
    /// `a^-k * w^(k^2/2)` for `k < n`.
    awk2: (Vec<f64>, Vec<f64>),
    /// FFT of the reciprocal chirp.
    fwk2: (Vec<f64>, Vec<f64>),
    /// `w^(k^2/2)` for `k < m`.
    wk2: (Vec<f64>, Vec<f64>),
}

fn split(z: impl Iterator<Item = C64>) -> (Vec<f64>, Vec<f64>) {
    z.map(|c| (c.re, c.im)).unzip()
}

impl Chirp {
    /// `wk2(k)` is `w^(k^2/2)`, `inv_wk2(k)` its reciprocal and `a_pow(k)` is `a^-k`.
    fn new(
        n: usize,
        m: usize,
        wk2: impl Fn(usize) -> C64,
        inv_wk2: impl Fn(usize) -> C64,
        a_pow: impl Fn(usize) -> C64,
    ) -> Self {
        let nfft = next_fast_len(n + m - 1);
        let (mut br, mut bi) = split((1..n).rev().chain(0..m).map(inv_wk2));
        br.resize(nfft, 0.0);
        bi.resize(nfft, 0.0);
        Self {
            n,
            nfft,
            awk2: split((0..n).map(|k| a_pow(k).mul(wk2(k)))),
            fwk2: fft_f64(&br, &bi),
            wk2: split((0..m).map(wk2)),
        }
    }

    fn transform(&self, x_re: &[f64], x_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = self.n;
        assert!(
            x_re.len() == n && x_im.len() == n,
            "transform defined for length {n}, not ({}, {})",
            x_re.len(),
            x_im.len()
        );
        let m = self.wk2.0.len();
        let mut re = vec![0.0_f64; self.nfft];
        let mut im = vec![0.0_f64; self.nfft];
        cmul_split_f64(
            x_re,
            x_im,
            &self.awk2.0,
            &self.awk2.1,
            &mut re[..n],
            &mut im[..n],
        );
        let (fr, fi) = fft_f64(&re, &im);
        cmul_split_f64(&fr, &fi, &self.fwk2.0, &self.fwk2.1, &mut re, &mut im);
        let (yr, yi) = ifft_f64(&re, &im);
        let mut out_re = vec![0.0_f64; m];
        let mut out_im = vec![0.0_f64; m];
        cmul_split_f64(
            &yr[n - 1..n + m - 1],
            &yi[n - 1..n + m - 1],
            &self.wk2.0,
            &self.wk2.1,
            &mut out_re,
            &mut out_im,
        );
        (out_re, out_im)
    }
}

fn validate_czt_sizes(n: usize, m: Option<usize>) -> usize {
    let m = m.unwrap_or(n);
    assert!(n >= 1, "number of CZT data points must be positive");
    assert!(m >= 1, "number of CZT output points must be positive");
    m
}

/// Reusable chirp Z-transform (`scipy.signal.CZT`).
#[derive(Debug, Clone)]
pub struct CztPlan {
    chirp: Chirp,
}

impl CztPlan {
    /// Plan a transform of `n` samples to `m` points `a * w^-k` (default `m = n`).
    ///
    /// The defaults `w = exp(-2j*pi/m)`, `a = 1` make the transform equal to an `m`-point DFT.
    ///
    /// Off the unit circle the chirp `w^(k^2/2)` grows or decays with `max(n, m)^2`, and accuracy
    /// drops in proportion to its dynamic range. SciPy's algorithm has the same limit.
    pub fn new(n: usize, m: Option<usize>, w: Option<C64>, a: Option<C64>) -> Self {
        let m = validate_czt_sizes(n, m);
        let a_pow = |k: usize| match a {
            Some(a) => cpow_real(a, -(k as f64)),
            None => C_ONE,
        };
        let chirp = match w {
            None => {
                // `w` has period `2m` in `k^2`, so reduce exactly in integers.
                let (m2, inv_m) = (2 * m as u64, 1.0 / m as f64);
                let theta = |k: usize| PI * ((k as u64 * k as u64) % m2) as f64 * inv_m;
                Chirp::new(
                    n,
                    m,
                    |k| C64::exp_i(-theta(k)),
                    |k| C64::exp_i(theta(k)),
                    a_pow,
                )
            }
            Some(w) => {
                let half_sq = |k: usize| (k as f64) * (k as f64) / 2.0;
                Chirp::new(
                    n,
                    m,
                    |k| cpow_real(w, half_sq(k)),
                    |k| cpow_real(w, -half_sq(k)),
                    a_pow,
                )
            }
        };
        Self { chirp }
    }

    /// Transform `n` complex samples to `m` complex points.
    pub fn transform(&self, x_re: &[f64], x_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
        self.chirp.transform(x_re, x_im)
    }
}

/// One-shot chirp Z-transform (`scipy.signal.czt`).
pub fn czt_f64(
    x_re: &[f64],
    x_im: &[f64],
    m: Option<usize>,
    w: Option<C64>,
    a: Option<C64>,
) -> (Vec<f64>, Vec<f64>) {
    CztPlan::new(x_re.len(), m, w, a).transform(x_re, x_im)
}

/// Points `a * w^-k`, `k < m`, at which the chirp Z-transform is evaluated
/// (`scipy.signal.czt_points`).
pub fn czt_points(m: usize, w: Option<C64>, a: Option<C64>) -> Vec<C64> {
    assert!(m >= 1, "number of CZT output points must be positive");
    let a = a.unwrap_or(C_ONE);
    (0..m)
        .map(|k| {
            a.mul(match w {
                None => C64::exp_i(2.0 * PI * k as f64 / m as f64),
                Some(w) => cpow_real(w, -(k as f64)),
            })
        })
        .collect()
}

/// Reusable zoom FFT over a band of the unit circle (`scipy.signal.ZoomFFT`).
#[derive(Debug, Clone)]
pub struct ZoomFftPlan {
    chirp: Chirp,
}

impl ZoomFftPlan {
    /// Plan a transform of `n` samples to `m` frequencies spanning `fn_range = (f1, f2)`
    /// (default `m = n`). `f2` is included only when `endpoint` is set.
    pub fn new(n: usize, fn_range: (f64, f64), m: Option<usize>, fs: f64, endpoint: bool) -> Self {
        let m = validate_czt_sizes(n, m);
        let (f1, f2) = fn_range;
        let mf = m as f64;
        let scale = if endpoint {
            assert!(m > 1, "endpoint requires at least two output points");
            ((f2 - f1) * mf) / (fs * (mf - 1.0))
        } else {
            (f2 - f1) / fs
        };
        let inv_m = 1.0 / mf;
        let theta = |k: usize| PI * scale * ((k as f64) * (k as f64)) * inv_m;
        let phi = 2.0 * PI * f1 / fs;
        let chirp = Chirp::new(
            n,
            m,
            |k| C64::exp_i(-theta(k)),
            |k| C64::exp_i(theta(k)),
            |k| C64::exp_i(-(phi * k as f64)),
        );
        Self { chirp }
    }

    /// Transform `n` complex samples to `m` complex frequency bins.
    pub fn transform(&self, x_re: &[f64], x_im: &[f64]) -> (Vec<f64>, Vec<f64>) {
        self.chirp.transform(x_re, x_im)
    }
}

/// One-shot zoom FFT (`scipy.signal.zoom_fft`).
pub fn zoom_fft_f64(
    x_re: &[f64],
    x_im: &[f64],
    fn_range: (f64, f64),
    m: Option<usize>,
    fs: f64,
    endpoint: bool,
) -> (Vec<f64>, Vec<f64>) {
    ZoomFftPlan::new(x_re.len(), fn_range, m, fs, endpoint).transform(x_re, x_im)
}

// ============================================================================
// Decimation, deconvolution & filter initial conditions
// ============================================================================

/// Anti-aliasing filter family for [`decimate_f64`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecimateType {
    /// Chebyshev type I lowpass (order 8 by default).
    Iir,
    /// Hamming-windowed FIR lowpass (order `20 * q` by default).
    Fir,
}

/// Downsample by `q` after anti-alias filtering (`scipy.signal.decimate`).
///
/// `n` is the filter order. With `zero_phase`, the IIR path filters forward and backward (and,
/// like SciPy, requires `x` to be longer than the `sosfiltfilt` pad length) and the FIR path
/// removes its group delay.
pub fn decimate_f64(
    x: &[f64],
    q: usize,
    n: Option<usize>,
    ftype: DecimateType,
    zero_phase: bool,
) -> Vec<f64> {
    assert!(q >= 1, "q must be a positive integer");
    if x.is_empty() {
        return Vec::new();
    }
    let len = x.len();
    match ftype {
        DecimateType::Iir => {
            let sos = cheby1_sos(n.unwrap_or(8), 0.05, &[0.8 / q as f64], FilterType::Lowpass);
            let y = if zero_phase {
                sosfiltfilt_f64(&sos, x, 1, len, None)
            } else {
                let mut y = vec![0.0_f64; len];
                let mut zi = vec![0.0_f64; 2 * sos.len()];
                sosfilt_f64(&sos, x, &mut y, &mut zi, 1, len);
                y
            };
            y.into_iter().step_by(q).collect()
        }
        DecimateType::Fir => {
            assert!(q >= 2, "FIR decimation requires a cutoff 1/q below Nyquist");
            let b = firwin(
                n.unwrap_or(20 * q) + 1,
                &[1.0 / q as f64],
                WindowType::Hamming,
                FilterType::Lowpass,
            );
            let n_out = len.div_ceil(q);
            if !zero_phase {
                let mut y = upfirdn_f64(&b, x, 1, len, 1, q);
                y.truncate(n_out);
                return y;
            }
            // `resample_poly(x, 1, q, window=b)`: pad the filter so that output samples land
            // on its center.
            let half_len = (b.len() - 1) / 2;
            let n_pre_pad = q - half_len % q;
            let n_pre_remove = (half_len + n_pre_pad) / q;
            let mut h = vec![0.0_f64; n_pre_pad];
            h.extend_from_slice(&b);
            while upfirdn_out_len(len, h.len(), 1, q) < n_out + n_pre_remove {
                h.push(0.0);
            }
            upfirdn_f64(&h, x, 1, len, 1, q)[n_pre_remove..n_pre_remove + n_out].to_vec()
        }
    }
}

/// Polynomial division of `signal` by `divisor` (`scipy.signal.deconvolve`), returning
/// `(quotient, remainder)` with `signal = convolve(divisor, quotient) + remainder`.
///
/// The quotient is empty when `divisor` is longer than `signal`.
pub fn deconvolve_f64(signal: &[f64], divisor: &[f64]) -> (Vec<f64>, Vec<f64>) {
    assert!(!signal.is_empty(), "signal must be non-empty");
    assert!(!divisor.is_empty(), "divisor must be non-empty");
    if divisor.len() > signal.len() {
        return (Vec::new(), signal.to_vec());
    }
    assert!(divisor[0] != 0.0, "divisor[0] must be non-zero");
    let nq = signal.len() - divisor.len() + 1;
    let mut impulse = vec![0.0_f64; nq];
    impulse[0] = 1.0;
    // Coefficients past `nq` cannot reach the first `nq` impulse-response samples.
    let b = &signal[..nq];
    let a = &divisor[..divisor.len().min(nq)];
    let mut quot = vec![0.0_f64; nq];
    let mut z = vec![0.0_f64; nq - 1];
    lfilter_f64(b, a, &impulse, &mut quot, &mut z, 1, nq);

    let prod = convolve_1d_f64(divisor, &quot, ConvMode::Full, ConvMethod::Auto);
    let rem = signal.iter().zip(&prod).map(|(&s, &p)| s - p).collect();
    (quot, rem)
}

/// Initial `lfilter` state from past outputs `y` and inputs `x`, most recent first
/// (`scipy.signal.lfiltic`). Missing history is taken as zero.
pub fn lfiltic_f64(b: &[f64], a: &[f64], y: &[f64], x: Option<&[f64]>) -> Vec<f64> {
    assert!(!b.is_empty(), "b must be non-empty");
    assert!(!a.is_empty() && a[0] != 0.0, "a[0] must be non-zero");
    let dot = |c: &[f64], hist: &[f64]| c.iter().zip(hist).fold(0.0, |s, (&u, &v)| s + u * v);
    let x = x.unwrap_or(&[]);
    let mut zi = vec![0.0_f64; a.len().max(b.len()) - 1];
    for (m, z) in zi.iter_mut().enumerate() {
        if m + 1 < b.len() {
            *z = dot(&b[m + 1..], x);
        }
        if m + 1 < a.len() {
            *z -= dot(&a[m + 1..], y);
        }
        if a[0] != 1.0 {
            *z /= a[0];
        }
    }
    zi
}

// ============================================================================
// 2D analytic signal & envelope
// ============================================================================

/// 2D analytic signal of a row-major real image (`scipy.signal.hilbert2`), returned as
/// `(real, imag)`.
///
/// Only the quadrant of non-negative frequencies is kept, so unlike [`crate::hilbert_f64`] the
/// real part does not equal the input. As in SciPy, Nyquist rows and columns are zeroed.
pub fn hilbert2_f64(x: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(x.len(), rows * cols);
    if x.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (mut fr, mut fi) = fft2_f64(x, &vec![0.0_f64; x.len()], rows, cols);
    let gain = |k: usize, n: usize| match k {
        0 => 1.0,
        k if k < n.div_ceil(2) => 2.0,
        _ => 0.0,
    };
    for r in 0..rows {
        let gr = gain(r, rows);
        for c in 0..cols {
            let g = gr * gain(c, cols);
            fr[r * cols + c] *= g;
            fi[r * cols + c] *= g;
        }
    }
    ifft2_f64(&fr, &fi, rows, cols)
}

/// Envelope and residual of a real signal bandpassed to FFT bins `bp_in.0..bp_in.1`
/// (`scipy.signal.envelope`), returned as `(envelope, residual)`.
///
/// `bp_in.1 = None` means `(n + 1) / 2`; SciPy's default band is `(1, None)`. `n_out` resamples
/// both outputs. The residual holds the bins below the band, plus the bins above it when
/// `residual_all` is set (`residual='all'` rather than `'lowpass'`). As in SciPy 1.18.1, the
/// residual is all zeros when `bp_in.0 == 0`.
pub fn envelope_f64(
    z: &[f64],
    bp_in: (usize, Option<usize>),
    n_out: Option<usize>,
    residual_all: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = z.len();
    assert!(n > 0, "z must be non-empty");
    let n_out = n_out.unwrap_or(n);
    assert!(n_out > 0, "n_out must be positive");
    let fak = n_out as f64 / n as f64;
    let half = n.div_ceil(2);
    let (start, stop) = (bp_in.0, bp_in.1.unwrap_or(half));
    assert!(
        start < stop && stop <= half,
        "bp_in must satisfy bp_in[0] < bp_in[1] <= (n+1)//2"
    );

    let (mut zr, mut zi) = rfft_f64(z);
    let mut br = vec![0.0_f64; n_out];
    let mut bi = vec![0.0_f64; n_out];
    for (i, k) in (start..stop).take(n_out).enumerate() {
        let g = if k == 0 { 1.0 } else { 2.0 };
        br[i] = g * zr[k];
        bi[i] = g * zi[k];
    }
    ifft_inplace_f64(&mut br, &mut bi);
    let env = br
        .iter()
        .zip(&bi)
        .map(|(&re, &im)| (re * fak).hypot(im * fak))
        .collect();

    if start == 0 {
        return (env, vec![0.0_f64; n_out]);
    }
    // The low-pass residual clears bins up to `(n+1)//2` exclusive: for even `n` SciPy keeps
    // the Nyquist bin.
    let clear_to = if residual_all { stop } else { half };
    zr[start..clear_to].fill(0.0);
    zi[start..clear_to].fill(0.0);
    let m = n.min(n_out);
    if n_out != n && m.is_multiple_of(2) {
        let g = if n_out < n { 2.0 } else { 0.5 };
        zr[m / 2] *= g;
        zi[m / 2] *= g;
    }
    zr.resize(n_out / 2 + 1, 0.0);
    zi.resize(n_out / 2 + 1, 0.0);
    let mut res = irfft_f64(&zr, &zi, Some(n_out));
    for v in &mut res {
        *v *= fak;
    }
    (env, res)
}

// ============================================================================
// Wiener, median & order-statistic filters
// ============================================================================

fn wiener_from_sums(
    im: &[f64],
    sums: &[f64],
    sq_sums: &[f64],
    size: usize,
    noise: Option<f64>,
) -> Vec<f64> {
    let lsize = size as f64;
    let mean: Vec<f64> = sums.iter().map(|&s| s / lsize).collect();
    let var: Vec<f64> = sq_sums
        .iter()
        .zip(&mean)
        .map(|(&s, &m)| s / lsize - m * m)
        .collect();
    let noise = noise.unwrap_or_else(|| var.iter().sum::<f64>() / var.len() as f64);
    im.iter()
        .zip(mean.iter().zip(&var))
        .map(|(&x, (&m, &v))| {
            if v < noise {
                m
            } else {
                (x - m) * (1.0 - noise / v) + m
            }
        })
        .collect()
}

/// 1D adaptive Wiener filter over a zero-padded window (`scipy.signal.wiener`).
///
/// `noise = None` estimates the noise power as the mean local variance. As in SciPy, samples
/// where local variance and noise are both exactly zero produce NaN.
pub fn wiener_1d_f64(im: &[f64], mysize: usize, noise: Option<f64>) -> Vec<f64> {
    assert!(mysize >= 1, "mysize must be positive");
    let ones = vec![1.0_f64; mysize];
    let sq: Vec<f64> = im.iter().map(|&v| v * v).collect();
    let sum = |x: &[f64]| correlate_1d_f64(x, &ones, ConvMode::Same, ConvMethod::Auto);
    wiener_from_sums(im, &sum(im), &sum(&sq), mysize, noise)
}

/// Zero-padded `kr x kc` box sum, centered like `scipy.signal.correlate(x, ones, 'same')`.
fn box_sum_2d(x: &[f64], rows: usize, cols: usize, (kr, kc): (usize, usize)) -> Vec<f64> {
    let ones = vec![1.0_f64; kc];
    let mut tmp = Vec::with_capacity(rows * cols);
    for row in x.chunks_exact(cols) {
        tmp.extend(correlate_1d_f64(
            row,
            &ones,
            ConvMode::Same,
            ConvMethod::Auto,
        ));
    }
    // Output row `r` sums input rows `r - back ..= r + ahead`.
    let ahead = (kr - 1) / 2;
    let back = kr - 1 - ahead;
    let mut out = vec![0.0_f64; rows * cols];
    for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
        for s in r.saturating_sub(back)..(r + ahead + 1).min(rows) {
            for (d, &v) in dst.iter_mut().zip(&tmp[s * cols..(s + 1) * cols]) {
                *d += v;
            }
        }
    }
    out
}

/// 2D adaptive Wiener filter of a row-major image over a zero-padded `mysize` window
/// (`scipy.signal.wiener`). See [`wiener_1d_f64`] for `noise`.
pub fn wiener_2d_f64(
    im: &[f64],
    rows: usize,
    cols: usize,
    mysize: (usize, usize),
    noise: Option<f64>,
) -> Vec<f64> {
    assert_eq!(im.len(), rows * cols);
    assert!(mysize.0 >= 1 && mysize.1 >= 1, "mysize must be positive");
    if im.is_empty() {
        return Vec::new();
    }
    let sq: Vec<f64> = im.iter().map(|&v| v * v).collect();
    let sums = box_sum_2d(im, rows, cols, mysize);
    let sq_sums = box_sum_2d(&sq, rows, cols, mysize);
    wiener_from_sums(im, &sums, &sq_sums, mysize.0 * mysize.1, noise)
}

/// 1D median filter with zero padding and odd `kernel_size` (`scipy.signal.medfilt`).
pub fn medfilt_1d_f64(x: &[f64], kernel_size: usize) -> Vec<f64> {
    assert!(kernel_size % 2 == 1, "kernel_size must be odd");
    median_filter1d_f64(x, kernel_size, NdMode::Constant(0.0))
}

/// 2D median filter of a row-major image with zero padding and odd kernel sizes
/// (`scipy.signal.medfilt2d`).
pub fn medfilt2d_f64(x: &[f64], rows: usize, cols: usize, kernel_size: (usize, usize)) -> Vec<f64> {
    let (kr, kc) = kernel_size;
    assert!(
        kr % 2 == 1 && kc % 2 == 1,
        "each element of kernel_size must be odd"
    );
    median_filter2d_f64(x, rows, cols, kr, kc, NdMode::Constant(0.0))
}

/// 1D order-statistic filter with zero padding (`scipy.signal.order_filter`): element `rank`
/// (ascending, from 0) of the samples selected by the odd-length mask `domain`.
///
/// # SciPy 1.18.1 compatibility
/// SciPy's 1D rank filter honors the holes of `domain` only for the minimum and maximum ranks,
/// or when `a.len() < (domain.len() - 1) / 2`. For any rank in between it ranks the *whole*
/// window as if `domain` were all `true`. This function reproduces that output. It makes no
/// difference when `domain` has no holes.
pub fn order_filter_1d_f64(a: &[f64], domain: &[bool], rank: usize) -> Vec<f64> {
    let size = domain.len();
    assert!(size % 2 == 1, "domain must have an odd number of elements");
    let count = domain.iter().filter(|&&d| d).count();
    assert!(rank < count, "rank not within filter footprint size");
    let n = a.len();
    let half = size / 2;
    let ignores_holes = rank != 0 && rank != count - 1 && (n >= half || n == 1);
    let offsets: Vec<usize> = (0..size).filter(|&i| ignores_holes || domain[i]).collect();

    let mut padded = vec![0.0_f64; n + 2 * half];
    padded[half..half + n].copy_from_slice(a);
    let mut win = vec![0.0_f64; offsets.len()];
    (0..n)
        .map(|i| {
            for (w, &o) in win.iter_mut().zip(&offsets) {
                *w = padded[i + o];
            }
            *win.select_nth_unstable_by(rank, |p, q| p.total_cmp(q)).1
        })
        .collect()
}

// ============================================================================
// Separable 2D FIR & mirror-symmetric IIR smoothing
// ============================================================================

/// Half-sample symmetric extension index (`c b a | a b c | c b a`).
fn reflect_index(i: isize, n: usize) -> usize {
    let k = i.rem_euclid(2 * n as isize) as usize;
    if k < n { k } else { 2 * n - 1 - k }
}

/// Convolve a row-major image with odd-length `hrow` along rows, then `hcol` along columns
/// (`scipy.signal.sepfir2d`).
///
/// SciPy documents mirror-symmetric boundaries; the edge sample is repeated
/// (`c b a | a b c | c b a`, `ndimage` mode `reflect`). For images shorter than
/// `filter length - 1` along an axis SciPy 1.18.1 reads out of bounds, whereas this function
/// keeps reflecting.
pub fn sepfir2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    hrow: &[f64],
    hcol: &[f64],
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    assert!(
        hrow.len() % 2 == 1 && hcol.len() % 2 == 1,
        "hrow and hcol must be odd length"
    );
    if input.is_empty() {
        return Vec::new();
    }
    let axpy = |out: &mut [f64], h: f64, x: &[f64]| {
        for (o, &v) in out.iter_mut().zip(x) {
            *o += h * v;
        }
    };

    // Both passes accumulate taps in SciPy's order, so results are bit-identical to it.
    let half = hrow.len() / 2;
    let mut tmp = vec![0.0_f64; rows * cols];
    let mut padded = vec![0.0_f64; cols + 2 * half];
    for (src, dst) in input.chunks_exact(cols).zip(tmp.chunks_exact_mut(cols)) {
        for (i, p) in padded.iter_mut().enumerate() {
            *p = src[reflect_index(i as isize - half as isize, cols)];
        }
        for (j, &h) in hrow.iter().enumerate() {
            axpy(dst, h, &padded[2 * half - j..]);
        }
    }

    let half = hcol.len() / 2;
    let mut out = vec![0.0_f64; rows * cols];
    for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
        for (j, &h) in hcol.iter().enumerate() {
            let s = reflect_index((r + half) as isize - j as isize, rows);
            axpy(dst, h, &tmp[s * cols..(s + 1) * cols]);
        }
    }
    out
}

/// Out-of-range `precision` selects SciPy's `f64` default.
fn symiir_precision(precision: f64) -> f64 {
    if precision <= 0.0 || precision > 1.0 {
        1e-11
    } else {
        precision
    }
}

/// `init + sum(coef(k) * x(k))`, stopping after the first `coef(k)^2 <= tol`.
///
/// SciPy rejects the sum when it uses all `n` samples, even if the last one met the tolerance.
fn symiir_series(
    init: f64,
    n: usize,
    tol: f64,
    mut coef: impl FnMut(usize) -> f64,
    x: impl Fn(usize) -> f64,
) -> f64 {
    let mut acc = init;
    for k in 0..n {
        let c = coef(k);
        acc += c * x(k);
        if c * c <= tol && k + 1 < n {
            return acc;
        }
    }
    panic!("sum to find symmetric boundary conditions did not converge");
}

/// Smoothing filter `c0 / ((1 - z1/z) (1 - z1 z))` with mirror-symmetric boundaries
/// (`scipy.signal.symiirorder1`). Requires `|z1| < 1`.
///
/// `precision` bounds the truncation of the initial-condition series; pass a non-positive value
/// for SciPy's default. Panics if the series needs the whole signal to converge.
pub fn symiirorder1_f64(signal: &[f64], c0: f64, z1: f64, precision: f64) -> Vec<f64> {
    assert!(z1.abs() < 1.0, "|z1| must be less than 1.0");
    let n = signal.len();
    assert!(n > 0, "signal must be non-empty");
    let precision = symiir_precision(precision);
    let mut pow = 1.0_f64;
    let y0 = symiir_series(
        signal[0],
        n,
        precision * precision,
        |_| {
            pow *= z1;
            pow
        },
        |k| signal[k],
    );

    let mut out = signal.to_vec();
    out[0] = y0;
    spline_causal_f64(z1, &mut out);
    let mut prev = out[n - 1] * (-c0 / (z1 - 1.0));
    out[n - 1] = prev;
    for o in out[..n - 1].iter_mut().rev() {
        prev = prev * z1 + c0 * *o;
        *o = prev;
    }
    out
}

/// Impulse response of the causal section of [`symiirorder2_f64`].
fn symiir2_hc(k: usize, cs: f64, r: f64, omega: f64) -> f64 {
    let kf = k as f64;
    let base = cs * r.powf(kf);
    if omega == 0.0 {
        base * (kf + 1.0)
    } else if omega == PI {
        base * (kf + 1.0) * (1.0 - 2.0 * (k % 2) as f64)
    } else {
        base * (omega * (kf + 1.0)).sin() / omega.sin()
    }
}

/// Impulse response (even in `k`) of the full cascade of [`symiirorder2_f64`].
fn symiir2_hs(k: isize, cs: f64, rsq: f64, omega: f64) -> f64 {
    let k = k.unsigned_abs();
    let kf = k as f64;
    let cssq = cs * cs;
    let rsupk = rsq.powf(kf / 2.0);
    if omega == 0.0 || omega == PI {
        let d = 1.0 - rsq;
        let c0 = (1.0 + rsq) / (d * d * d) * cssq;
        let sign = if omega == 0.0 {
            1.0
        } else {
            1.0 - 2.0 * (k % 2) as f64
        };
        let gamma = (1.0 - rsq) / (1.0 + rsq) * sign;
        return c0 * rsupk * (1.0 + gamma * kf);
    }
    let c0 = cssq * (1.0 + rsq) / (1.0 - rsq) / (1.0 - 2.0 * rsq * (2.0 * omega).cos() + rsq * rsq);
    let gamma = (1.0 - rsq) / (1.0 + rsq) / omega.tan();
    c0 * rsupk * ((omega * kf).cos() + gamma * (omega * kf).sin())
}

/// Smoothing filter `cs^2 / ((1 - a2/z - a3/z^2) (1 - a2 z - a3 z^2))` with
/// `a2 = 2 r cos(omega)`, `a3 = -r^2`, `cs = 1 - a2 + r^2` and mirror-symmetric boundaries
/// (`scipy.signal.symiirorder2`). Requires `r < 1` and at least three samples.
///
/// `precision` bounds the truncation of the initial-condition series; pass a non-positive value
/// for SciPy's default. Panics if a series needs the whole signal to converge.
pub fn symiirorder2_f64(input: &[f64], r: f64, omega: f64, precision: f64) -> Vec<f64> {
    assert!(r < 1.0, "r must be less than 1.0");
    let n = input.len();
    assert!(n >= 3, "input must have at least three samples");
    let rsq = r * r;
    let a2 = 2.0 * r * omega.cos();
    let a3 = -rsq;
    let cs = 1.0 - a2 + rsq;
    let precision = symiir_precision(precision);
    // SciPy squares `precision` for the forward series only.
    let (tol_fwd, tol_bwd) = (precision * precision, precision);

    let hc = |k: usize| symiir2_hc(k, cs, r, omega);
    let hs = |k: isize| symiir2_hs(k, cs, rsq, omega);
    let fwd = |k: usize| input[k];
    let bwd = |k: usize| input[n - 1 - k];
    let f0 = symiir_series(hc(0) * input[0], n, tol_fwd, |k| hc(k + 1), fwd);
    let f1 = symiir_series(
        hc(0) * input[1] + hc(1) * input[0],
        n,
        tol_fwd,
        |k| hc(k + 2),
        fwd,
    );
    let b0 = symiir_series(
        0.0,
        n,
        tol_bwd,
        |k| hs(k as isize) + hs(k as isize + 1),
        bwd,
    );
    let b1 = symiir_series(
        0.0,
        n,
        tol_bwd,
        |k| hs(k as isize - 1) + hs(k as isize + 2),
        bwd,
    );

    let sos = [[cs, 0.0, 0.0, 1.0, -a2, -a3]];
    let mut y_fwd = vec![0.0_f64; n];
    y_fwd[0] = f0;
    y_fwd[1] = f1;
    let mut zi = [a3 * f0 + a2 * f1, a3 * f1];
    sosfilt_f64(&sos, &input[2..], &mut y_fwd[2..], &mut zi, 1, n - 2);

    y_fwd.reverse();
    let mut out = vec![0.0_f64; n];
    out[0] = b0;
    out[1] = b1;
    let mut zi = [a3 * b0 + a2 * b1, a3 * b1];
    sosfilt_f64(&sos, &y_fwd[2..], &mut out[2..], &mut zi, 1, n - 2);
    out.reverse();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lambert_w_m1_solves_defining_equation() {
        for overlap in [1.0_f64, 2.0, 3.0, 10.0, 299.0, 1e4, 1e7] {
            let y = -1.0 / (2.0 * E * overlap);
            let w = lambert_w_m1(y);
            assert!(w < -1.0);
            assert!((w * w.exp() / y - 1.0).abs() < 1e-13, "overlap={overlap}");
        }
        // scipy.special.lambertw(-1 / (2 * e), k=-1).real
        assert!((lambert_w_m1(-1.0 / (2.0 * E)) + 2.678_346_990_016_660_5).abs() < 1e-14);
    }

    #[test]
    fn oa_block_size_fallbacks() {
        assert_eq!(oa_block_size(100, 100), None);
        assert_eq!(oa_block_size(100, 1), None);
        assert_eq!(oa_block_size(100, 50), None);
        assert_eq!(oa_block_size(100, 49), None);
        // The unrounded optimum is 2888.87 upstream.
        assert_eq!(oa_block_size(100_000, 300), Some(2916));
    }
}
