//! The `scipy.signal.windows` functions that [`crate::windows`] does not cover (pure Rust,
//! zero external crates).
//!
//! `sym = true` gives the symmetric (filter-design) window and `sym = false` the periodic
//! (DFT-even) one, matching SciPy 1.18.1. Like SciPy, lengths `0` and `1` always return all ones.

use std::f64::consts::PI;

use crate::fft::{fft_f64, irfft_f64, next_fast_len, rfft_f64};

/// Shared length guard and periodic extension: `f` builds the symmetric window of the length it
/// is given, and the extra trailing sample is dropped when `sym` is false.
fn extended(m: usize, sym: bool, f: impl FnOnce(usize) -> Vec<f64>) -> Vec<f64> {
    if m <= 1 {
        return vec![1.0; m];
    }
    let mut w = f(if sym { m } else { m + 1 });
    w.truncate(m);
    w
}

/// `numpy.linspace(start, stop, num)` for `num >= 2`, including the exact final endpoint.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let step = (stop - start) / (num - 1) as f64;
    let mut out: Vec<f64> = (0..num).map(|i| (i as f64) * step + start).collect();
    out[num - 1] = stop;
    out
}

/// Normalized `sinc(x) = sin(pi x) / (pi x)` with `sinc(0) = 1`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let y = PI * x;
        y.sin() / y
    }
}

/// Inverse hyperbolic cosine for `x >= 1`.
///
/// `f64::acosh` evaluates `ln` of a number near one and loses relative accuracy as `x -> 1`,
/// which `chebwin` then amplifies by the window length. `ln_1p` keeps full relative accuracy.
fn acosh(x: f64) -> f64 {
    let t = x - 1.0;
    if x < 2.0 {
        (t + (2.0 * t + t * t).sqrt()).ln_1p()
    } else {
        x.acosh()
    }
}

/// Modified Bessel function `I_0(x)` by its power series. Every term is positive, so the sum
/// has no cancellation and stays accurate until `I_0` itself overflows near `x = 713`.
fn bessel_i0(x: f64) -> f64 {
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

/// Weighted sum of cosines (`scipy.signal.windows.general_cosine`):
/// `sum_k a[k] * cos(k * theta)` with `theta` spanning `-pi..=pi`.
pub fn general_cosine(m: usize, a: &[f64], sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        linspace(-PI, PI, n)
            .into_iter()
            .map(|fac| {
                a.iter()
                    .enumerate()
                    .fold(0.0, |acc, (k, &ak)| acc + ak * ((k as f64) * fac).cos())
            })
            .collect()
    })
}

/// Generalized Hamming window (`scipy.signal.windows.general_hamming`).
pub fn general_hamming(m: usize, alpha: f64, sym: bool) -> Vec<f64> {
    general_cosine(m, &[alpha, 1.0 - alpha], sym)
}

/// Generalized Gaussian window (`scipy.signal.windows.general_gaussian`):
/// `exp(-0.5 * |n / sig|^(2p))`.
pub fn general_gaussian(m: usize, p: f64, sig: f64, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        let center = (n as f64 - 1.0) / 2.0;
        (0..n)
            .map(|i| (-0.5 * ((i as f64 - center) / sig).abs().powf(2.0 * p)).exp())
            .collect()
    })
}

/// Triangular window with non-zero end points (`scipy.signal.windows.triang`).
pub fn triang(m: usize, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        let nf = n as f64;
        (0..n)
            .map(|i| {
                let k = (i.min(n - 1 - i) + 1) as f64;
                if n.is_multiple_of(2) {
                    (2.0 * k - 1.0) / nf
                } else {
                    2.0 * k / (nf + 1.0)
                }
            })
            .collect()
    })
}

/// Parzen window (`scipy.signal.windows.parzen`).
pub fn parzen(m: usize, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        let nm1 = (n - 1) as f64;
        let half = n as f64 / 2.0;
        (0..n)
            .map(|i| {
                let k = (i as f64 - nm1 / 2.0).abs();
                let r = k / half;
                if k <= nm1 / 4.0 {
                    1.0 - 6.0 * (r * r) + 6.0 * r.powf(3.0)
                } else {
                    2.0 * (1.0 - r).powf(3.0)
                }
            })
            .collect()
    })
}

/// Bohman window (`scipy.signal.windows.bohman`).
pub fn bohman(m: usize, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        let mut w: Vec<f64> = linspace(-1.0, 1.0, n)
            .into_iter()
            .map(|x| {
                let fac = x.abs();
                (1.0 - fac) * (PI * fac).cos() + 1.0 / PI * (PI * fac).sin()
            })
            .collect();
        w[0] = 0.0;
        w[n - 1] = 0.0;
        w
    })
}

/// Modified Bartlett-Hann window (`scipy.signal.windows.barthann`).
pub fn barthann(m: usize, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        (0..n)
            .map(|i| {
                let fac = (i as f64 / (n as f64 - 1.0) - 0.5).abs();
                0.62 - 0.48 * fac + 0.38 * (2.0 * PI * fac).cos()
            })
            .collect()
    })
}

/// Minimum 4-term Blackman-Harris window according to Nuttall (`scipy.signal.windows.nuttall`).
pub fn nuttall(m: usize, sym: bool) -> Vec<f64> {
    general_cosine(m, &[0.3635819, 0.4891775, 0.1365995, 0.0106411], sym)
}

/// Half-cosine window (`scipy.signal.windows.cosine`).
pub fn cosine_window(m: usize, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        (0..n)
            .map(|i| (PI / n as f64 * (i as f64 + 0.5)).sin())
            .collect()
    })
}

/// Exponential (Poisson) window (`scipy.signal.windows.exponential`).
///
/// # Panics
/// If `sym` is true and `center` is given: only the default center is symmetric.
pub fn exponential_window(m: usize, center: Option<f64>, tau: f64, sym: bool) -> Vec<f64> {
    assert!(
        !(sym && center.is_some()),
        "center must be None when sym is true"
    );
    extended(m, sym, |n| {
        let center = center.unwrap_or((n - 1) as f64 / 2.0);
        (0..n)
            .map(|i| (-(i as f64 - center).abs() / tau).exp())
            .collect()
    })
}

/// Lanczos (sinc) window (`scipy.signal.windows.lanczos`).
pub fn lanczos(m: usize, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        (0..n)
            .map(|i| {
                // Evaluate the right half and mirror it, so the result is exactly symmetric.
                let j = i.max(n - 1 - i);
                sinc(2.0 * j as f64 / (n - 1) as f64 - 1.0)
            })
            .collect()
    })
}

/// Kaiser-Bessel derived window (`scipy.signal.windows.kaiser_bessel_derived`), used by the MDCT.
///
/// # Panics
/// If `sym` is false or `m` is odd. SciPy defines this window only for symmetric, even lengths.
pub fn kaiser_bessel_derived(m: usize, beta: f64, sym: bool) -> Vec<f64> {
    assert!(
        sym,
        "Kaiser-Bessel derived windows are only defined for sym = true"
    );
    if m == 0 {
        return Vec::new();
    }
    assert!(
        m.is_multiple_of(2),
        "Kaiser-Bessel derived windows are only defined for even lengths"
    );
    let half = m / 2;
    let alpha = half as f64 / 2.0;
    let i0_beta = bessel_i0(beta);
    let mut total = 0.0_f64;
    let csum: Vec<f64> = (0..=half)
        .map(|i| {
            let r = (i as f64 - alpha) / alpha;
            total += bessel_i0(beta * (1.0 - r * r).sqrt()) / i0_beta;
            total
        })
        .collect();
    (0..m)
        .map(|i| (csum[i.min(m - 1 - i)] / total).sqrt())
        .collect()
}

/// Taylor window (`scipy.signal.windows.taylor`) with `nbar` nearly constant sidelobes at
/// `sll` dB below the main lobe. `norm` scales the peak to one.
///
/// # Panics
/// If `nbar` is zero.
pub fn taylor(m: usize, nbar: usize, sll: f64, norm: bool, sym: bool) -> Vec<f64> {
    assert!(nbar >= 1, "nbar must be at least 1");
    extended(m, sym, |n| {
        let nf = n as f64;
        let nb = nbar as f64;
        let a = acosh(10.0_f64.powf(sll / 20.0)) / PI;
        let a2 = a * a;
        let s2 = nb * nb / (a2 + (nb - 0.5) * (nb - 0.5));
        let coeffs: Vec<f64> = (1..nbar)
            .map(|mi| {
                let m2 = (mi * mi) as f64;
                let sign = if mi % 2 == 1 { 1.0 } else { -1.0 };
                let mut numer = 1.0_f64;
                let mut below = 1.0_f64;
                let mut above = 1.0_f64;
                for mj in 1..nbar {
                    let c = mj as f64 - 0.5;
                    numer *= 1.0 - m2 / s2 / (a2 + c * c);
                    let ratio = 1.0 - m2 / (mj * mj) as f64;
                    match mj.cmp(&mi) {
                        std::cmp::Ordering::Less => below *= ratio,
                        std::cmp::Ordering::Equal => {}
                        std::cmp::Ordering::Greater => above *= ratio,
                    }
                }
                sign * numer / (2.0 * below * above)
            })
            .collect();
        let eval = |x: f64| -> f64 {
            let sum: f64 = coeffs
                .iter()
                .enumerate()
                .map(|(i, &f)| f * (2.0 * PI * (i + 1) as f64 * (x - nf / 2.0 + 0.5) / nf).cos())
                .sum();
            1.0 + 2.0 * sum
        };
        let scale = if norm {
            1.0 / eval((nf - 1.0) / 2.0)
        } else {
            1.0
        };
        (0..n).map(|i| eval(i as f64) * scale).collect()
    })
}

/// Dolph-Chebyshev window (`scipy.signal.windows.chebwin`) with `at` dB of sidelobe attenuation,
/// synthesized from its Chebyshev-polynomial spectrum with [`fft_f64`].
pub fn chebwin(m: usize, at: f64, sym: bool) -> Vec<f64> {
    extended(m, sym, |n| {
        let nf = n as f64;
        let order = nf - 1.0;
        let odd = !n.is_multiple_of(2);
        let beta = (1.0 / order * acosh(10.0_f64.powf(at.abs() / 20.0))).cosh();
        let mut re = Vec::with_capacity(n);
        let mut im = vec![0.0_f64; n];
        for (k, im_k) in im.iter_mut().enumerate() {
            let x = beta * (PI * k as f64 / nf).cos();
            let p = if x > 1.0 {
                (order * acosh(x)).cosh()
            } else if x < -1.0 {
                let v = (order * acosh(-x)).cosh();
                if odd { v } else { -v }
            } else {
                (order * x.acos()).cos()
            };
            if odd {
                re.push(p);
            } else {
                // Even lengths need a half-sample shift to centre the window.
                let (s, c) = (PI / nf * k as f64).sin_cos();
                re.push(p * c);
                *im_k = p * s;
            }
        }
        let (w, _) = fft_f64(&re, &im);
        let mut out: Vec<f64> = if odd {
            let half = n.div_ceil(2);
            w[1..half].iter().rev().chain(&w[..half]).copied().collect()
        } else {
            let half = n / 2 + 1;
            w[1..half]
                .iter()
                .rev()
                .chain(&w[1..half])
                .copied()
                .collect()
        };
        let peak = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        out.iter_mut().for_each(|v| *v /= peak);
        out
    })
}

/// Discrete prolate spheroidal (Slepian) sequences, matching
/// `scipy.signal.windows.dpss(m, nw, Kmax=kmax, sym=sym, return_ratios=True)`.
///
/// Returns `kmax` windows ordered by decreasing energy concentration, and their concentration
/// ratios. Each window has unit L2 norm, which is SciPy's default when `Kmax` is given; with
/// `sym = false` SciPy normalizes before it drops the last sample, and so does this function.
///
/// The sequences are the leading eigenvectors of a symmetric tridiagonal matrix. Eigenvalues come
/// from Sturm-count bisection and eigenvectors from inverse iteration.
///
/// # Panics
/// For `m >= 2`, if `kmax` is not in `1..=m` or `nw` is not in `(0, m / 2)`.
pub fn dpss(m: usize, nw: f64, kmax: usize, sym: bool) -> (Vec<Vec<f64>>, Vec<f64>) {
    if m <= 1 {
        return (vec![vec![1.0; m]], vec![1.0]);
    }
    assert!(0 < kmax && kmax <= m, "kmax must be in 1..=m");
    assert!(
        nw > 0.0 && nw < m as f64 / 2.0,
        "nw must be positive and less than m / 2"
    );
    let n = if sym { m } else { m + 1 };
    let nf = n as f64;
    let w = nw / nf;
    let cos_w = (2.0 * PI * w).cos();
    let diag: Vec<f64> = (0..n)
        .map(|i| {
            let c = (nf - 1.0 - 2.0 * i as f64) / 2.0;
            c * c * cos_w
        })
        .collect();
    let off: Vec<f64> = (1..n).map(|i| i as f64 * (nf - i as f64) / 2.0).collect();
    let tri = SymTridiag::new(diag, off);

    // Sinc kernel whose inner product with a window's autocorrelation is its energy in [-W, W].
    let kernel: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 {
                2.0 * w
            } else {
                4.0 * w * sinc(2.0 * w * i as f64)
            }
        })
        .collect();

    let thresh = (1.0 / nf).max(1e-7);
    let mut windows = Vec::with_capacity(kmax);
    let mut ratios = Vec::with_capacity(kmax);
    for k in 0..kmax {
        let mut v = tri.eigenvector_from_top(k);
        // SciPy sign convention: symmetric windows have a positive sum, antisymmetric windows
        // start with a positive lobe.
        let negative = if k.is_multiple_of(2) {
            v.iter().sum::<f64>() < 0.0
        } else {
            v.iter()
                .find(|&&x| x * x > thresh)
                .or(v.first())
                .is_some_and(|&x| x < 0.0)
        };
        if negative {
            v.iter_mut().for_each(|x| *x = -*x);
        }
        let rxx = autocorrelation(&v);
        ratios.push(rxx.iter().zip(&kernel).map(|(a, b)| a * b).sum());
        v.truncate(m);
        windows.push(v);
    }
    (windows, ratios)
}

/// Non-negative lags of the linear autocorrelation of `x`, computed with a zero-padded real FFT.
fn autocorrelation(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let size = next_fast_len(2 * n - 1);
    let mut padded = x.to_vec();
    padded.resize(size, 0.0);
    let (re, im) = rfft_f64(&padded);
    let power: Vec<f64> = re.iter().zip(&im).map(|(r, i)| r * r + i * i).collect();
    let mut out = irfft_f64(&power, &vec![0.0; power.len()], Some(size));
    out.truncate(n);
    out
}

/// Symmetric tridiagonal matrix that is also symmetric about its anti-diagonal, with positive
/// off-diagonal entries. Under those conditions every eigenvalue is simple and the `k`-th
/// eigenvector from the top is even for even `k` and odd for odd `k`.
struct SymTridiag {
    diag: Vec<f64>,
    off: Vec<f64>,
    /// Gershgorin bounds on the spectrum.
    bounds: (f64, f64),
    /// Smallest pivot magnitude allowed before it is replaced.
    pivot_min: f64,
}

impl SymTridiag {
    fn new(diag: Vec<f64>, off: Vec<f64>) -> Self {
        let n = diag.len();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for i in 0..n {
            let left = if i > 0 { off[i - 1] } else { 0.0 };
            let right = if i + 1 < n { off[i] } else { 0.0 };
            lo = lo.min(diag[i] - left - right);
            hi = hi.max(diag[i] + left + right);
        }
        let norm = lo.abs().max(hi.abs());
        let slack = norm * 1e-12;
        Self {
            diag,
            off,
            bounds: (lo - slack, hi + slack),
            pivot_min: norm * f64::EPSILON * f64::EPSILON,
        }
    }

    /// Number of eigenvalues below `x` (Sturm sequence count).
    fn count_below(&self, x: f64) -> usize {
        let mut count = 0;
        let mut q = f64::INFINITY;
        for (i, &d) in self.diag.iter().enumerate() {
            let coupling = if i > 0 {
                self.off[i - 1] * self.off[i - 1] / q
            } else {
                0.0
            };
            q = d - x - coupling;
            if q.abs() < self.pivot_min {
                q = -self.pivot_min;
            }
            count += usize::from(q < 0.0);
        }
        count
    }

    /// The `k`-th largest eigenvalue (`k = 0` is the largest), bisected to adjacent floats.
    fn eigenvalue_from_top(&self, k: usize) -> f64 {
        let ascending = self.diag.len() - 1 - k;
        let (mut lo, mut hi) = self.bounds;
        loop {
            let mid = lo + (hi - lo) / 2.0;
            if mid <= lo || mid >= hi {
                return mid;
            }
            if self.count_below(mid) > ascending {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }

    /// Unit eigenvector of the `k`-th largest eigenvalue, by inverse iteration.
    fn eigenvector_from_top(&self, k: usize) -> Vec<f64> {
        let n = self.diag.len();
        let lambda = self.eigenvalue_from_top(k);
        // Neighbouring eigenvectors have opposite parity, so projecting onto the known parity
        // removes the component that converges slowest.
        let sign = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
        let project = |v: &mut [f64]| {
            for i in 0..n.div_ceil(2) {
                let j = n - 1 - i;
                let half = 0.5 * (v[i] + sign * v[j]);
                v[i] = half;
                v[j] = sign * half;
            }
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
        };
        // A fixed pseudo-random start vector overlaps every eigenvector.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut v: Vec<f64> = (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 + 0.1
            })
            .collect();
        project(&mut v);
        for _ in 0..4 {
            self.solve_shifted(lambda, &mut v);
            project(&mut v);
        }
        v
    }

    /// Solve `(T - lambda I) x = b` in place by Gaussian elimination with partial pivoting.
    fn solve_shifted(&self, lambda: f64, b: &mut [f64]) {
        let n = self.diag.len();
        let guard = |p: f64| {
            if p.abs() < self.pivot_min {
                self.pivot_min
            } else {
                p
            }
        };
        // Rows of the upper factor: diagonal and the two superdiagonals that pivoting can fill.
        let mut upper = Vec::with_capacity(n);
        let mut diag = self.diag[0] - lambda;
        let mut sup = self.off[0];
        for i in 0..n - 1 {
            let below = self.off[i];
            let next_diag = self.diag[i + 1] - lambda;
            let next_sup = self.off.get(i + 1).copied().unwrap_or(0.0);
            if diag.abs() >= below.abs() {
                let pivot = guard(diag);
                let l = below / pivot;
                upper.push((pivot, sup, 0.0));
                b[i + 1] -= l * b[i];
                diag = next_diag - l * sup;
                sup = next_sup;
            } else {
                let l = diag / below;
                upper.push((below, next_diag, next_sup));
                b.swap(i, i + 1);
                b[i + 1] -= l * b[i];
                diag = sup - l * next_diag;
                sup = -l * next_sup;
            }
        }
        upper.push((guard(diag), 0.0, 0.0));
        for i in (0..n).rev() {
            let (u0, u1, u2) = upper[i];
            let x1 = b.get(i + 1).copied().unwrap_or(0.0);
            let x2 = b.get(i + 2).copied().unwrap_or(0.0);
            b[i] = (b[i] - u1 * x1 - u2 * x2) / u0;
        }
    }
}
