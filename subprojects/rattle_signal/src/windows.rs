//! Window functions matching `scipy.signal.windows` (pure Rust, zero external crates).
//!
//! Every window supports both symmetric (`sym = true`, for filter design) and periodic
//! (`sym = false`, DFT-even for spectral analysis / STFT / Welch) generation matching
//! SciPy 1.18.1.

use std::f64::consts::PI;

use crate::windows_ext::{
    barthann, bohman, chebwin, cosine_window, dpss, exponential_window, general_gaussian,
    general_hamming, kaiser_bessel_derived, lanczos, nuttall, parzen, taylor, triang,
};

/// Supported window shapes for `get_window`, `firwin`, `welch`, `stft`, etc.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowType {
    Boxcar,
    Hann,
    Hamming,
    Blackman,
    BlackmanHarris,
    Bartlett,
    Flattop,
    Kaiser(f64),
    Tukey(f64),
    Gaussian(f64),
    GeneralHamming(f64),
    GeneralGaussian(f64, f64),
    Triang,
    Parzen,
    Bohman,
    Barthann,
    Nuttall,
    Cosine,
    Exponential(Option<f64>, f64),
    Lanczos,
    KaiserBesselDerived(f64),
    Taylor(usize, f64, bool),
    Chebwin(f64),
    Dpss(f64),
}

/// Generate a window of length `m` matching `scipy.signal.windows.get_window`.
/// Set `fftbins = true` for periodic (`sym = false`) spectral windows, or `false`
/// for symmetric (`sym = true`) filter-design windows.
pub fn get_window(window: WindowType, m: usize, fftbins: bool) -> Vec<f64> {
    let sym = !fftbins;
    match window {
        WindowType::Boxcar => boxcar(m),
        WindowType::Hann => hann(m, sym),
        WindowType::Hamming => hamming(m, sym),
        WindowType::Blackman => blackman(m, sym),
        WindowType::BlackmanHarris => blackmanharris(m, sym),
        WindowType::Bartlett => bartlett(m, sym),
        WindowType::Flattop => flattop(m, sym),
        WindowType::Kaiser(beta) => kaiser(m, beta, sym),
        WindowType::Tukey(alpha) => tukey(m, alpha, sym),
        WindowType::Gaussian(std) => gaussian_window(m, std, sym),
        WindowType::GeneralHamming(alpha) => general_hamming(m, alpha, sym),
        WindowType::GeneralGaussian(p, sig) => general_gaussian(m, p, sig, sym),
        WindowType::Triang => triang(m, sym),
        WindowType::Parzen => parzen(m, sym),
        WindowType::Bohman => bohman(m, sym),
        WindowType::Barthann => barthann(m, sym),
        WindowType::Nuttall => nuttall(m, sym),
        WindowType::Cosine => cosine_window(m, sym),
        WindowType::Exponential(center, tau) => exponential_window(m, center, tau, sym),
        WindowType::Lanczos => lanczos(m, sym),
        WindowType::KaiserBesselDerived(beta) => kaiser_bessel_derived(m, beta, sym),
        WindowType::Taylor(nbar, sll, norm) => taylor(m, nbar, sll, norm, sym),
        WindowType::Chebwin(at) => chebwin(m, at, sym),
        WindowType::Dpss(nw) => dpss(m, nw, 1, sym).0.into_iter().next().unwrap_or_default(),
    }
}

/// Rectangular (boxcar) window of length `m` (all ones).
pub fn boxcar(m: usize) -> Vec<f64> {
    vec![1.0; m]
}

#[inline]
fn extend_len(m: usize, sym: bool) -> (usize, bool) {
    if !sym { (m + 1, true) } else { (m, false) }
}

/// Generalized cosine window: `sum_{k} a[k] * cos(2*pi*k*n / (M - 1))` centered at `-pi..pi`.
fn general_cosine(m: usize, a: &[f64], sym: bool) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let (ext_m, truncate) = extend_len(m, sym);
    let denom = (ext_m - 1) as f64;
    let mut w = vec![0.0_f64; ext_m];
    for (i, slot) in w.iter_mut().enumerate() {
        // SciPy `general_cosine` uses `fac = linspace(-pi, pi, M)` and `sum a[k] * cos(k * fac)`.
        let fac = -PI + (2.0 * PI) * (i as f64) / denom;
        let mut val = 0.0_f64;
        for (k, &ak) in a.iter().enumerate() {
            val += ak * ((k as f64) * fac).cos();
        }
        *slot = val;
    }
    if truncate {
        w.truncate(m);
    }
    w
}

/// Hann window (`scipy.signal.windows.hann`).
pub fn hann(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.5, 0.5], sym)
}

/// Hamming window (`scipy.signal.windows.hamming`).
pub fn hamming(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.54, 0.46], sym)
}

/// Blackman window (`scipy.signal.windows.blackman`).
pub fn blackman(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.42, 0.50, 0.08], sym)
}

/// Minimum 4-term Blackman-Harris window (`scipy.signal.windows.blackmanharris`).
pub fn blackmanharris(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.35875, 0.48829, 0.14128, 0.01168], sym)
}

/// Flat-top window (`scipy.signal.windows.flattop`).
pub fn flattop(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(
        m,
        &[
            0.21557895,
            0.41663158,
            0.277263158,
            0.083578947,
            0.006947368,
        ],
        sym,
    )
}

/// Bartlett (triangular) window (`scipy.signal.windows.bartlett`).
pub fn bartlett(m: usize, sym: bool) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let (ext_m, truncate) = extend_len(m, sym);
    let denom = (ext_m - 1) as f64;
    let half = (ext_m - 1) / 2;
    let mut w = Vec::with_capacity(ext_m);
    for i in 0..ext_m {
        let val = if i <= half {
            2.0 * (i as f64) / denom
        } else {
            2.0 - 2.0 * (i as f64) / denom
        };
        w.push(val);
    }
    if truncate {
        w.truncate(m);
    }
    w
}

/// Modified Bessel function of the first kind, order 0: `I_0(x)` (full IEEE-754 f64 accuracy).
///
/// Every term in the power series is non-negative, so there is no cancellation and the sum stays
/// accurate to full 53-bit precision up until `I_0(x)` overflows near `x = 713`.
pub(crate) fn bessel_i0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let mut k = 1.0_f64;
    while term > sum * 1e-17 && sum.is_finite() {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Kaiser window (`scipy.signal.windows.kaiser`).
pub fn kaiser(m: usize, beta: f64, sym: bool) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let (ext_m, truncate) = extend_len(m, sym);
    let alpha = (ext_m - 1) as f64 * 0.5;
    // Use high-precision power series for I_0 when beta < 25 so parity is < 1e-15.
    let i0_exact = |z: f64| -> f64 {
        let az = z.abs();
        if az < 25.0 {
            let half_z2 = 0.25 * az * az;
            let mut sum = 1.0_f64;
            let mut term = 1.0_f64;
            for k in 1..80 {
                let kf = k as f64;
                term *= half_z2 / (kf * kf);
                sum += term;
                if term <= sum * 1e-17 {
                    break;
                }
            }
            sum
        } else {
            bessel_i0(az)
        }
    };
    let denom = i0_exact(beta);
    let mut w = Vec::with_capacity(ext_m);
    for i in 0..ext_m {
        let r = ((i as f64) - alpha) / alpha;
        let arg = (1.0 - r * r).max(0.0).sqrt();
        w.push(i0_exact(beta * arg) / denom);
    }
    if truncate {
        w.truncate(m);
    }
    w
}

/// Tukey (tapered cosine) window (`scipy.signal.windows.tukey`).
pub fn tukey(m: usize, alpha: f64, sym: bool) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 || alpha <= 0.0 {
        return vec![1.0; m];
    }
    if alpha >= 1.0 {
        return hann(m, sym);
    }
    let (ext_m, truncate) = extend_len(m, sym);
    let width = ((alpha * (ext_m - 1) as f64) / 2.0).floor() as usize;
    let denom = (ext_m - 1) as f64;
    let mut w = Vec::with_capacity(ext_m);
    for i in 0..ext_m {
        let val = if i < width + 1 {
            0.5 * (1.0 + (PI * (-1.0 + 2.0 * (i as f64) / (alpha * denom))).cos())
        } else if i < ext_m - width - 1 {
            1.0
        } else {
            0.5 * (1.0 + (PI * (-2.0 / alpha + 1.0 + 2.0 * (i as f64) / (alpha * denom))).cos())
        };
        w.push(val);
    }
    if truncate {
        w.truncate(m);
    }
    w
}

/// Gaussian window (`scipy.signal.windows.gaussian`).
pub fn gaussian_window(m: usize, std: f64, sym: bool) -> Vec<f64> {
    if m == 0 {
        return Vec::new();
    }
    if m == 1 {
        return vec![1.0];
    }
    let (ext_m, truncate) = extend_len(m, sym);
    let center = (ext_m - 1) as f64 * 0.5;
    let sig2 = 2.0 * std * std;
    let mut w = Vec::with_capacity(ext_m);
    for i in 0..ext_m {
        let d = (i as f64) - center;
        w.push((-d * d / sig2).exp());
    }
    if truncate {
        w.truncate(m);
    }
    w
}
