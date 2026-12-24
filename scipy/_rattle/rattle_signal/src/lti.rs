//! Signal B-splines, Whittaker-Henderson smoothing, and LTI/control systems
//! matching `scipy.signal` (pure Rust, zero external crates, zero `unsafe`).
//!
//! Provides:
//! - Signal B-splines & smoothing: [`gauss_spline`], [`cspline1d`], [`qspline1d`],
//!   [`cspline1d_eval`], [`qspline1d_eval`], [`cspline2d`], [`qspline2d`],
//!   [`whittaker_henderson`].
//! - LTI & control systems: [`StateSpace`], [`abcd_normalize`], [`tf2ss`], [`zpk2ss`],
//!   [`ss2tf`], [`DiscretizeMethod`], [`cont2discrete_ss`], [`dlsim`], [`dimpulse`],
//!   [`dstep`], [`dfreqresp`], [`dbode`], [`lsim`], [`impulse`], [`step`],
//!   [`freqresp`], [`bode`].

use std::f64::consts::PI;

use crate::design::{C64, Zpk, zpk2tf};
use crate::rattle_ffi::{spline_anticausal_f64, spline_causal_f64};

// ============================================================================
// Signal B-splines & Whittaker-Henderson smoothing
// ============================================================================

/// Gaussian approximation to the B-spline basis function of order `n`,
/// matching `scipy.signal.gauss_spline`.
pub fn gauss_spline(x: &[f64], n: usize) -> Vec<f64> {
    let signsq = (n + 1) as f64 / 12.0;
    let pref = 1.0 / (2.0 * PI * signsq).sqrt();
    let inv_2s = 0.5 / signsq;
    x.iter()
        .map(|&xi| pref * (-(xi * xi) * inv_2s).exp())
        .collect()
}

/// Centered cubic B-spline basis function supported on `[-2, 2]`.
#[inline]
fn cubic_basis(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0 {
        (2.0 / 3.0) - a * a * (1.0 - 0.5 * a)
    } else if a < 2.0 {
        let t = 2.0 - a;
        t * t * t / 6.0
    } else {
        0.0
    }
}

/// Centered quadratic B-spline basis function supported on `[-1.5, 1.5]`.
#[inline]
fn quadratic_basis(u: f64) -> f64 {
    let a = u.abs();
    if a < 0.5 {
        0.75 - a * a
    } else if a < 1.5 {
        let t = 1.5 - a;
        0.5 * t * t
    } else {
        0.0
    }
}

#[inline]
fn coeff_smooth(lamb: f64) -> (f64, f64) {
    let tmp = (3.0 + 144.0 * lamb).sqrt();
    let xi = 1.0 - 96.0 * lamb + 24.0 * lamb * tmp;
    let sqrt_xi = xi.sqrt();
    let omega = (144.0 * lamb - 1.0).sqrt().atan2(sqrt_xi);
    let rho = ((24.0 * lamb - 1.0 - sqrt_xi) / (24.0 * lamb))
        * ((48.0 * lamb + 24.0 * lamb * tmp) / xi).sqrt();
    (rho, omega)
}

#[inline]
fn hc_impulse(k: isize, cs: f64, rho: f64, omega: f64) -> f64 {
    if k < 0 {
        return 0.0;
    }
    let ku = k as i32;
    (cs / omega.sin()) * rho.powi(ku) * (omega * (k + 1) as f64).sin()
}

#[inline]
fn hs_impulse(k: isize, cs: f64, rho: f64, omega: f64) -> f64 {
    let r2 = rho * rho;
    let r4 = r2 * r2;
    let c0 = (cs * cs * (1.0 + r2)) / ((1.0 - r2) * (1.0 - 2.0 * r2 * (2.0 * omega).cos() + r4));
    let gamma = (1.0 - r2) / ((1.0 + r2) * omega.tan());
    let ak = k.unsigned_abs();
    let akf = ak as f64;
    c0 * rho.powi(ak as i32) * ((omega * akf).cos() + gamma * (omega * akf).sin())
}

fn mirror_iir_order1(signal: &[f64], zi: f64, gain: f64) -> Vec<f64> {
    let k_len = signal.len();
    if k_len == 0 {
        return Vec::new();
    }
    let mut sum = 0.0_f64;
    let mut p = 1.0_f64;
    for &s in signal {
        sum += p * s;
        p *= zi;
    }
    if k_len == 1 {
        let yplus = signal[0] + zi * sum;
        return vec![(zi / (zi - 1.0)) * yplus * gain];
    }
    let mut out = signal.to_vec();
    out[0] = signal[0] + zi * sum;
    spline_causal_f64(zi, &mut out);
    out[k_len - 1] *= zi / (zi - 1.0);
    spline_anticausal_f64(zi, &mut out);
    for v in &mut out {
        *v *= gain;
    }
    out
}

/// Compute 1D cubic B-spline coefficients assuming mirror-symmetric boundaries,
/// matching `scipy.signal.cspline1d` for both `lamb == 0.0` and `lamb > 0.0`.
pub fn cspline1d(signal: &[f64], lamb: f64) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    if lamb == 0.0 {
        let zi = -2.0 + 3.0_f64.sqrt();
        return mirror_iir_order1(signal, zi, 6.0);
    }
    assert!(
        lamb > 1.0 / 144.0,
        "cspline1d: smoothing lamb must be 0.0 or > 1/144"
    );
    assert!(
        n >= 3,
        "cspline1d: smoothing mode requires at least 3 samples"
    );

    let (rho, omega) = coeff_smooth(lamb);
    let r2 = rho * rho;
    let a1 = 2.0 * rho * omega.cos();
    let cs = 1.0 - a1 + r2;

    let mut sum_zi2 = 0.0_f64;
    let mut sum_zi1 = 0.0_f64;
    for (k, &sk) in signal.iter().enumerate() {
        let ki = k as isize;
        sum_zi2 += hc_impulse(ki + 1, cs, rho, omega) * sk;
        sum_zi1 += hc_impulse(ki + 2, cs, rho, omega) * sk;
    }
    let zi_2 = hc_impulse(0, cs, rho, omega) * signal[0] + sum_zi2;
    let zi_1 = hc_impulse(0, cs, rho, omega) * signal[0]
        + hc_impulse(1, cs, rho, omega) * signal[1]
        + sum_zi1;

    let mut yp = vec![0.0_f64; n];
    yp[0] = zi_2;
    yp[1] = zi_1;
    for i in 2..n {
        yp[i] = cs * signal[i] + a1 * yp[i - 1] - r2 * yp[i - 2];
    }

    let mut b_zi2 = 0.0_f64;
    let mut b_zi1 = 0.0_f64;
    for k in 0..n {
        let ki = k as isize;
        let sr = signal[n - 1 - k];
        b_zi2 += (hs_impulse(ki, cs, rho, omega) + hs_impulse(ki + 1, cs, rho, omega)) * sr;
        b_zi1 += (hs_impulse(ki - 1, cs, rho, omega) + hs_impulse(ki + 2, cs, rho, omega)) * sr;
    }

    let mut y = vec![0.0_f64; n];
    y[n - 1] = b_zi2;
    y[n - 2] = b_zi1;
    for i in (0..n - 2).rev() {
        y[i] = cs * yp[i] + a1 * y[i + 1] - r2 * y[i + 2];
    }
    y
}

/// Compute 1D quadratic B-spline coefficients assuming mirror-symmetric boundaries,
/// matching `scipy.signal.qspline1d` for `lamb == 0.0` and solving the regularized
/// quadratic spline smoothing system `(B^T B + lamb * D2^T D2) c = B^T y` for `lamb > 0.0`.
pub fn qspline1d(signal: &[f64], lamb: f64) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    if lamb == 0.0 {
        let zi = -3.0 + 2.0 * 2.0_f64.sqrt();
        return mirror_iir_order1(signal, zi, 8.0);
    }
    assert!(lamb > 0.0, "qspline1d: lamb must be non-negative");
    if n < 3 {
        return qspline1d(signal, 0.0);
    }
    // Regularized mirror-symmetric quadratic spline:
    // B maps c -> signal via mirror-symmetric [1, 6, 1] / 8 stencil.
    // Solve (B^T B + lamb * D2^T D2) c = B^T y via banded SPD Cholesky (bw = 2).
    let bw = 2usize;
    let mut band = vec![0.0_f64; n * (bw + 1)];
    let mut rhs = vec![0.0_f64; n];
    // Build B^T B and B^T y from each row i of B
    for (i, &si) in signal.iter().enumerate().take(n) {
        let idxs = [
            if i == 0 { 0 } else { i - 1 },
            i,
            if i + 1 == n { n - 1 } else { i + 1 },
        ];
        let w = [0.125_f64, 0.75, 0.125];
        for a in 0..3 {
            rhs[idxs[a]] += w[a] * si;
            for b in 0..3 {
                if idxs[a] >= idxs[b] {
                    let row = idxs[a];
                    let col = idxs[b];
                    let diff = row - col;
                    if diff <= bw {
                        band[row * (bw + 1) + diff] += w[a] * w[b];
                    }
                }
            }
        }
    }
    // Add lamb * D2^T D2 where D2 row r has [1, -2, 1] on cols (r, r+1, r+2)
    let d2 = [1.0_f64, -2.0, 1.0];
    for r in 0..(n - 2) {
        for a in 0..3 {
            for b in 0..=a {
                let row = r + a;
                let col = r + b;
                band[row * (bw + 1) + (row - col)] += lamb * d2[a] * d2[b];
            }
        }
    }
    solve_banded_spd(&mut band, n, bw, &rhs)
}

#[inline]
fn mirror_coord(mut x: f64, max_x: f64) -> f64 {
    if max_x <= 0.0 {
        return 0.0;
    }
    while x < 0.0 || x > max_x {
        if x < 0.0 {
            x = -x;
        }
        if x > max_x {
            x = 2.0 * max_x - x;
        }
    }
    x
}

/// Evaluate a 1D cubic B-spline at query points `newx` given uniform knot spacing `dx`
/// and origin `x0`, matching `scipy.signal.cspline1d_eval`.
pub fn cspline1d_eval(cj: &[f64], newx: &[f64], dx: f64, x0: f64) -> Vec<f64> {
    assert!(!cj.is_empty(), "cspline1d_eval: cj must not be empty");
    let n = cj.len();
    let max_x = (n - 1) as f64;
    let max_idx = (n - 1) as isize;
    let mut out = Vec::with_capacity(newx.len());
    for &xv in newx {
        let u = mirror_coord((xv - x0) / dx, max_x);
        let jlower = (u - 2.0).floor() as isize + 1;
        let mut acc = 0.0_f64;
        for i in 0..4isize {
            let thisj = jlower + i;
            let indj = thisj.clamp(0, max_idx) as usize;
            acc += cj[indj] * cubic_basis(u - thisj as f64);
        }
        out.push(acc);
    }
    out
}

/// Evaluate a 1D quadratic B-spline at query points `newx` given uniform knot spacing `dx`
/// and origin `x0`, matching `scipy.signal.qspline1d_eval`.
pub fn qspline1d_eval(cj: &[f64], newx: &[f64], dx: f64, x0: f64) -> Vec<f64> {
    assert!(!cj.is_empty(), "qspline1d_eval: cj must not be empty");
    let n = cj.len();
    let max_x = (n - 1) as f64;
    let max_idx = (n - 1) as isize;
    let mut out = Vec::with_capacity(newx.len());
    for &xv in newx {
        let u = mirror_coord((xv - x0) / dx, max_x);
        let jlower = (u - 1.5).floor() as isize + 1;
        let mut acc = 0.0_f64;
        for i in 0..3isize {
            let thisj = jlower + i;
            let indj = thisj.clamp(0, max_idx) as usize;
            acc += cj[indj] * quadratic_basis(u - thisj as f64);
        }
        out.push(acc);
    }
    out
}

fn symiirorder1_1d(signal: &[f64], c0: f64, z1: f64, precision: f64) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let y0 = signal[0] / (1.0 - z1);
        return vec![(-c0 / (z1 - 1.0)) * y0];
    }
    // Mirror-symmetric initial condition matching `scipy.signal.symiirorder1_ic`
    let m = (precision.ln() / z1.abs().ln()).ceil().max(1.0) as usize;
    let k_lim = m.min(n);
    let mut pow_z = z1;
    let mut y0 = signal[0];
    for &s in signal.iter().take(k_lim) {
        y0 += s * pow_z;
        pow_z *= z1;
    }

    let mut y1 = signal.to_vec();
    y1[0] = y0;
    spline_causal_f64(z1, &mut y1);

    let mut out = vec![0.0_f64; n];
    out[n - 1] = (-c0 / (z1 - 1.0)) * y1[n - 1];
    for i in (0..n - 1).rev() {
        out[i] = c0 * y1[i] + z1 * out[i + 1];
    }
    out
}

fn symiirorder2_1d(signal: &[f64], r: f64, omega: f64, precision: f64) -> Vec<f64> {
    let n = signal.len();
    if n == 0 {
        return Vec::new();
    }
    assert!(n >= 2, "symiirorder2 requires length >= 2");
    let r2 = r * r;
    let a2 = 2.0 * r * omega.cos();
    let cs = 1.0 - a2 + r2;

    // Forward initial conditions matching `scipy.signal.symiirorder2_ic_fwd`
    let mut yf0 = hc_impulse(0, cs, r, omega) * signal[0];
    for (k, &sk) in signal.iter().enumerate() {
        let d = hc_impulse(k as isize + 1, cs, r, omega);
        yf0 += d * sk;
        if d.abs() <= precision {
            break;
        }
    }
    let mut yf1 = hc_impulse(0, cs, r, omega) * signal[1] + hc_impulse(1, cs, r, omega) * signal[0];
    for (k, &sk) in signal.iter().enumerate() {
        let d = hc_impulse(k as isize + 2, cs, r, omega);
        yf1 += d * sk;
        if d.abs() <= precision {
            break;
        }
    }

    let mut y_fwd = vec![0.0_f64; n];
    y_fwd[0] = yf0;
    y_fwd[1] = yf1;
    for i in 2..n {
        y_fwd[i] = cs * signal[i] + a2 * y_fwd[i - 1] - r2 * y_fwd[i - 2];
    }

    // Backward initial conditions matching `scipy.signal.symiirorder2_ic_bwd`
    let mut yb0 = 0.0_f64;
    for k in 0..n {
        let ki = k as isize;
        let d = hs_impulse(ki, cs, r, omega) + hs_impulse(ki + 1, cs, r, omega);
        yb0 += d * signal[n - 1 - k];
        if d * d <= precision {
            break;
        }
    }
    let mut yb1 = 0.0_f64;
    for k in 0..n {
        let ki = k as isize;
        let d = hs_impulse(ki - 1, cs, r, omega) + hs_impulse(ki + 2, cs, r, omega);
        yb1 += d * signal[n - 1 - k];
        if d * d <= precision {
            break;
        }
    }

    let mut out = vec![0.0_f64; n];
    out[n - 1] = yb0;
    out[n - 2] = yb1;
    for i in (0..n - 2).rev() {
        out[i] = cs * y_fwd[i] + a2 * out[i + 1] - r2 * out[i + 2];
    }
    out
}

fn apply_separable_2d<F: Fn(&[f64]) -> Vec<f64>>(
    signal: &[f64],
    rows: usize,
    cols: usize,
    f: F,
) -> Vec<f64> {
    assert_eq!(signal.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let mut tmp = vec![0.0_f64; rows * cols];
    // Pass 1: along rows (axis = -1)
    for r in 0..rows {
        let row_out = f(&signal[r * cols..(r + 1) * cols]);
        tmp[r * cols..(r + 1) * cols].copy_from_slice(&row_out);
    }
    // Pass 2: along columns (axis = 0)
    let mut out = vec![0.0_f64; rows * cols];
    let mut col_buf = vec![0.0_f64; rows];
    for c in 0..cols {
        for r in 0..rows {
            col_buf[r] = tmp[r * cols + c];
        }
        let col_out = f(&col_buf);
        for r in 0..rows {
            out[r * cols + c] = col_out[r];
        }
    }
    out
}

/// Compute 2D cubic B-spline coefficients for a row-major `rows x cols` signal,
/// matching `scipy.signal.cspline2d`.
pub fn cspline2d(signal: &[f64], rows: usize, cols: usize, lamb: f64, precision: f64) -> Vec<f64> {
    let prec = if precision < 0.0 || precision >= 1.0 {
        1e-6
    } else {
        precision
    };
    if lamb <= 1.0 / 144.0 {
        let r = -2.0 + 3.0_f64.sqrt();
        let c0 = -r * 6.0;
        apply_separable_2d(signal, rows, cols, |s| symiirorder1_1d(s, c0, r, prec))
    } else {
        let (r, omega) = coeff_smooth(lamb);
        apply_separable_2d(signal, rows, cols, |s| symiirorder2_1d(s, r, omega, prec))
    }
}

/// Compute 2D quadratic B-spline coefficients for a row-major `rows x cols` signal,
/// matching `scipy.signal.qspline2d`.
pub fn qspline2d(signal: &[f64], rows: usize, cols: usize, lamb: f64, precision: f64) -> Vec<f64> {
    assert!(lamb <= 0.0, "qspline2d: lamb must be <= 0.0");
    let prec = if precision < 0.0 || precision >= 1.0 {
        1e-6
    } else {
        precision
    };
    let r = -3.0 + 2.0 * 2.0_f64.sqrt();
    let c0 = -r * 8.0;
    apply_separable_2d(signal, rows, cols, |s| symiirorder1_1d(s, c0, r, prec))
}

/// Solve symmetric positive-definite banded system `A x = b` via lower banded Cholesky.
/// `band` stores the lower triangle in row-major `(n, bw + 1)` where
/// `band[i * (bw + 1) + d] = A[i, i - d]` for `0 <= d <= bw.min(i)`.
fn solve_banded_spd(band: &mut [f64], n: usize, bw: usize, rhs: &[f64]) -> Vec<f64> {
    let stride = bw + 1;
    // Cholesky factorization A = L L^T in place
    for j in 0..n {
        let mut diag = band[j * stride];
        let k_start = j.saturating_sub(bw);
        for k in k_start..j {
            let l_jk = band[j * stride + (j - k)];
            diag -= l_jk * l_jk;
        }
        assert!(diag > 0.0, "banded SPD matrix is not positive definite");
        let l_jj = diag.sqrt();
        band[j * stride] = l_jj;

        let i_end = (j + bw + 1).min(n);
        for i in (j + 1)..i_end {
            let mut sum = band[i * stride + (i - j)];
            let ks = i.saturating_sub(bw);
            for k in ks..j {
                sum -= band[i * stride + (i - k)] * band[j * stride + (j - k)];
            }
            band[i * stride + (i - j)] = sum / l_jj;
        }
    }

    // Forward substitution L y = rhs
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = rhs[i];
        let k_start = i.saturating_sub(bw);
        for k in k_start..i {
            sum -= band[i * stride + (i - k)] * y[k];
        }
        y[i] = sum / band[i * stride];
    }

    // Backward substitution L^T x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        let k_end = (i + bw + 1).min(n);
        for k in (i + 1)..k_end {
            sum -= band[k * stride + (k - i)] * x[k];
        }
        x[i] = sum / band[i * stride];
    }
    x
}

/// Whittaker-Henderson penalized least-squares smoother solving
/// `(W + lamb * D^T D) z = W y` via `O(n * order^2)` banded SPD Cholesky,
/// where `D` is the `order`-th finite-difference operator.
pub fn whittaker_henderson(
    y: &[f64],
    lamb: f64,
    order: usize,
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    assert!(lamb >= 0.0, "whittaker_henderson: lamb must be >= 0");
    if let Some(w) = weights {
        assert_eq!(w.len(), n, "whittaker_henderson: weights length mismatch");
    }
    if order == 0 {
        return (0..n)
            .map(|i| {
                let wi = weights.map_or(1.0, |w| w[i]);
                (wi * y[i]) / (wi + lamb)
            })
            .collect();
    }
    if order >= n || lamb == 0.0 {
        return y.to_vec();
    }

    // Build difference stencil coefficients of length `order + 1` via Pascal's triangle:
    // d[j] = (-1)^(order - j) * C(order, j)
    let mut diff_c = vec![0.0_f64; order + 1];
    diff_c[0] = 1.0;
    for _ in 0..order {
        let mut next = vec![0.0_f64; order + 1];
        for j in 0..order {
            next[j] -= diff_c[j];
            next[j + 1] += diff_c[j];
        }
        diff_c = next;
    }

    let bw = order;
    let stride = bw + 1;
    let mut band = vec![0.0_f64; n * stride];
    let mut rhs = vec![0.0_f64; n];
    for i in 0..n {
        let wi = weights.map_or(1.0, |w| w[i]);
        band[i * stride] = wi;
        rhs[i] = wi * y[i];
    }
    // Accumulate lamb * D^T D into lower band
    for r in 0..(n - order) {
        for (a, &ca) in diff_c.iter().enumerate() {
            for (b, &cb) in diff_c.iter().enumerate().take(a + 1) {
                let row = r + a;
                let col = r + b;
                band[row * stride + (row - col)] += lamb * ca * cb;
            }
        }
    }
    solve_banded_spd(&mut band, n, bw, &rhs)
}

// ============================================================================
// Dense small-matrix linear algebra helpers (pure Rust, no mul_add)
// ============================================================================

fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * n];
    for i in 0..m {
        for p in 0..k {
            let aip = a[i * k + p];
            if aip != 0.0 {
                for j in 0..n {
                    out[i * n + j] += aip * b[p * n + j];
                }
            }
        }
    }
    out
}

fn matvec(a: &[f64], x: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m];
    for i in 0..m {
        let mut sum = 0.0_f64;
        for j in 0..n {
            sum += a[i * n + j] * x[j];
        }
        out[i] = sum;
    }
    out
}

fn mat_eye(n: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    out
}

fn mat_transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Solve `A X = B` for `A` (`n x n`) and `B` (`n x nrhs`) using LU with partial pivoting.
fn solve_dense_multi(a: &[f64], b: &[f64], n: usize, nrhs: usize) -> Vec<f64> {
    if n == 0 || nrhs == 0 {
        return vec![0.0_f64; n * nrhs];
    }
    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();
    for k in 0..n {
        // Partial pivot
        let mut piv = k;
        let mut max_val = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv = i;
            }
        }
        assert!(max_val > 0.0, "solve_dense_multi: singular matrix");
        if piv != k {
            for j in k..n {
                lu.swap(k * n + j, piv * n + j);
            }
            for j in 0..nrhs {
                rhs.swap(k * nrhs + j, piv * nrhs + j);
            }
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            lu[i * n + k] = 0.0;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
            for j in 0..nrhs {
                rhs[i * nrhs + j] -= factor * rhs[k * nrhs + j];
            }
        }
    }
    // Back substitution
    let mut x = vec![0.0_f64; n * nrhs];
    for i in (0..n).rev() {
        let diag = lu[i * n + i];
        for j in 0..nrhs {
            let mut sum = rhs[i * nrhs + j];
            for k in (i + 1)..n {
                sum -= lu[i * n + k] * x[k * nrhs + j];
            }
            x[i * nrhs + j] = sum / diag;
        }
    }
    x
}

/// Matrix 1-norm: max column sum of absolute values.
fn mat_norm1(a: &[f64], n: usize) -> f64 {
    let mut max_s = 0.0_f64;
    for j in 0..n {
        let mut s = 0.0_f64;
        for i in 0..n {
            s += a[i * n + j].abs();
        }
        if s > max_s {
            max_s = s;
        }
    }
    max_s
}

/// Higham (2005/2009) Padé [13/13] scaling-and-squaring matrix exponential `expm(A)`.
fn expm(a: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let norm1 = mat_norm1(a, n);
    if norm1 == 0.0 {
        return mat_eye(n);
    }

    const THETA_13: f64 = 5.371920351148152;
    let s = if norm1 > THETA_13 {
        (norm1 / THETA_13).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    let scale = 2.0_f64.powi(-(s as i32));
    let a_s: Vec<f64> = a.iter().map(|&v| v * scale).collect();

    // Padé [13/13] coefficients b_0..=b_13
    const B: [f64; 14] = [
        64764752532480000.0,
        32382376266240000.0,
        7771770303897600.0,
        1187353796428800.0,
        129060195264000.0,
        10559470521600.0,
        670442572800.0,
        33522128640.0,
        1323241920.0,
        40840800.0,
        960960.0,
        16380.0,
        182.0,
        1.0,
    ];

    let a2 = matmul(&a_s, &a_s, n, n, n);
    let a4 = matmul(&a2, &a2, n, n, n);
    let a6 = matmul(&a2, &a4, n, n, n);

    let nn = n * n;
    let mut u_inner = vec![0.0_f64; nn];
    let mut v_inner = vec![0.0_f64; nn];
    for idx in 0..nn {
        u_inner[idx] = B[13] * a6[idx] + B[11] * a4[idx] + B[9] * a2[idx];
        v_inner[idx] = B[12] * a6[idx] + B[10] * a4[idx] + B[8] * a2[idx];
    }
    let mut u_poly = matmul(&a6, &u_inner, n, n, n);
    let mut v = matmul(&a6, &v_inner, n, n, n);
    for idx in 0..nn {
        u_poly[idx] += B[7] * a6[idx] + B[5] * a4[idx] + B[3] * a2[idx];
        v[idx] += B[6] * a6[idx] + B[4] * a4[idx] + B[2] * a2[idx];
    }
    for i in 0..n {
        u_poly[i * n + i] += B[1];
        v[i * n + i] += B[0];
    }
    let u = matmul(&a_s, &u_poly, n, n, n);

    let mut lhs = vec![0.0_f64; nn];
    let mut rhs = vec![0.0_f64; nn];
    for idx in 0..nn {
        lhs[idx] = v[idx] - u[idx];
        rhs[idx] = v[idx] + u[idx];
    }
    let mut r = solve_dense_multi(&lhs, &rhs, n, n);
    for _ in 0..s {
        r = matmul(&r, &r, n, n, n);
    }
    r
}

/// Compute characteristic polynomial `det(sI - M)` in descending powers of `s`
/// (length `n + 1`, monic) via Householder upper-Hessenberg reduction + La Budde's recurrence.
fn char_poly(m: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return vec![1.0];
    }
    if n == 1 {
        return vec![1.0, -m[0]];
    }
    // 1. Orthogonal Householder reduction to upper Hessenberg H = Q^T M Q
    let mut h = m.to_vec();
    for k in 0..n.saturating_sub(2) {
        let len = n - (k + 1);
        let mut x = vec![0.0_f64; len];
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let v = h[(k + 1 + i) * n + k];
            x[i] = v;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if x[0] >= 0.0 { -norm } else { norm };
        x[0] -= alpha;
        let mut v_norm_sq = 0.0_f64;
        for &vi in &x {
            v_norm_sq += vi * vi;
        }
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        // Left multiply: H[k+1.., k..] -= beta * x * (x^T H[k+1.., k..])
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += x[i] * h[(k + 1 + i) * n + j];
            }
            let s = beta * dot;
            for i in 0..len {
                h[(k + 1 + i) * n + j] -= s * x[i];
            }
        }
        // Right multiply: H[0.., k+1..] -= beta * (H[0.., k+1..] * x) * x^T
        for i in 0..n {
            let mut dot = 0.0_f64;
            for j in 0..len {
                dot += h[i * n + (k + 1 + j)] * x[j];
            }
            let s = beta * dot;
            for j in 0..len {
                h[i * n + (k + 1 + j)] -= s * x[j];
            }
        }
        // Zero strict subdiagonals explicitly
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }

    // 2. La Budde's recurrence for characteristic polynomial of upper Hessenberg H.
    // p[i] stores coefficients of p_i(s) in ascending power order (degree i, length i + 1).
    let mut p: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    p.push(vec![1.0]);
    for i in 1..=n {
        let mut pi = vec![0.0_f64; i + 1];
        let h_diag = h[(i - 1) * n + (i - 1)];
        // (s - h_diag) * p_{i-1}(s)
        for deg in 0..i {
            pi[deg + 1] += p[i - 1][deg];
            pi[deg] -= h_diag * p[i - 1][deg];
        }
        let mut sub_prod = 1.0_f64;
        for j in 1..i {
            let row = i - j; // subdiagonal H[row, row - 1]
            sub_prod *= h[row * n + (row - 1)];
            let factor = h[(row - 1) * n + (i - 1)] * sub_prod;
            let prev = &p[row - 1];
            for (deg, &c) in prev.iter().enumerate() {
                pi[deg] -= factor * c;
            }
        }
        p.push(pi);
    }
    let mut res = p.pop().unwrap();
    res.reverse();
    res
}

// ============================================================================
// LTI & Control Systems
// ============================================================================

/// Linear time-invariant state-space system `(A, B, C, D)` stored in row-major order:
/// - `a`: `n x n`
/// - `b`: `n x m`
/// - `c`: `p x n`
/// - `d`: `p x m`
#[derive(Clone, Debug, PartialEq)]
pub struct StateSpace {
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub d: Vec<f64>,
    pub n: usize,
    pub m: usize,
    pub p: usize,
}

/// Validate and normalize state-space matrix dimensions, filling any empty matrices with zeros
/// of compatible dimensions, matching `scipy.signal.abcd_normalize`.
pub fn abcd_normalize(ss: &StateSpace) -> StateSpace {
    let n = ss.n;
    let m = ss.m;
    let p = ss.p;
    let a = if ss.a.is_empty() {
        vec![0.0_f64; n * n]
    } else {
        assert_eq!(ss.a.len(), n * n, "abcd_normalize: A length must be n*n");
        ss.a.clone()
    };
    let b = if ss.b.is_empty() {
        vec![0.0_f64; n * m]
    } else {
        assert_eq!(ss.b.len(), n * m, "abcd_normalize: B length must be n*m");
        ss.b.clone()
    };
    let c = if ss.c.is_empty() {
        vec![0.0_f64; p * n]
    } else {
        assert_eq!(ss.c.len(), p * n, "abcd_normalize: C length must be p*n");
        ss.c.clone()
    };
    let d = if ss.d.is_empty() {
        vec![0.0_f64; p * m]
    } else {
        assert_eq!(ss.d.len(), p * m, "abcd_normalize: D length must be p*m");
        ss.d.clone()
    };
    StateSpace {
        a,
        b,
        c,
        d,
        n,
        m,
        p,
    }
}

/// Normalize `(b, a)` transfer-function polynomials by stripping leading zeros and dividing by `a[0]`.
fn normalize_tf(b: &[f64], a: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let a_start = a
        .iter()
        .position(|&v| v != 0.0)
        .expect("tf: denominator is all zeros");
    let a_trim = &a[a_start..];
    let a0 = a_trim[0];
    let den: Vec<f64> = a_trim.iter().map(|&v| v / a0).collect();

    let b_start = b
        .iter()
        .position(|&v| v != 0.0)
        .unwrap_or(b.len().saturating_sub(1));
    let num: Vec<f64> = if b.is_empty() {
        vec![0.0]
    } else {
        b[b_start..].iter().map(|&v| v / a0).collect()
    };
    (num, den)
}

/// Convert transfer function `(b, a)` to controller canonical state-space form,
/// matching `scipy.signal.tf2ss`.
pub fn tf2ss(b: &[f64], a: &[f64]) -> StateSpace {
    let (num_raw, den) = normalize_tf(b, a);
    let k = den.len();
    let m_len = num_raw.len();
    assert!(
        m_len <= k,
        "tf2ss: improper transfer function (numerator longer than denominator)"
    );

    let mut num = vec![0.0_f64; k];
    num[(k - m_len)..].copy_from_slice(&num_raw);

    if k == 1 {
        return StateSpace {
            a: vec![0.0],
            b: vec![0.0],
            c: vec![0.0],
            d: vec![num[0]],
            n: 1,
            m: 1,
            p: 1,
        };
    }

    let n = k - 1;
    let mut a_mat = vec![0.0_f64; n * n];
    for j in 0..n {
        a_mat[j] = -den[j + 1];
    }
    for i in 1..n {
        a_mat[i * n + (i - 1)] = 1.0;
    }

    let mut b_mat = vec![0.0_f64; n];
    b_mat[0] = 1.0;

    let mut c_mat = vec![0.0_f64; n];
    for j in 0..n {
        c_mat[j] = num[j + 1] - num[0] * den[j + 1];
    }

    let d_mat = vec![num[0]];
    StateSpace {
        a: a_mat,
        b: b_mat,
        c: c_mat,
        d: d_mat,
        n,
        m: 1,
        p: 1,
    }
}

/// Convert zero-pole-gain representation [`Zpk`] to controller canonical [`StateSpace`],
/// matching `scipy.signal.zpk2ss`.
pub fn zpk2ss(zpk: &Zpk) -> StateSpace {
    let (b, a) = zpk2tf(zpk);
    tf2ss(&b, &a)
}

/// Convert state-space representation to transfer function `(num, den)` for input `input_idx`,
/// matching `scipy.signal.ss2tf`. For multi-output systems (`p > 1`), `num` is row-major
/// with `p` rows of length `n + 1`.
pub fn ss2tf(ss: &StateSpace, input_idx: usize) -> (Vec<f64>, Vec<f64>) {
    let ss = abcd_normalize(ss);
    assert!(
        input_idx < ss.m,
        "ss2tf: input_idx {} out of range for m = {}",
        input_idx,
        ss.m
    );
    let n = ss.n;
    let p = ss.p;
    if n == 0 {
        let mut num = Vec::with_capacity(p);
        for k in 0..p {
            num.push(ss.d[k * ss.m + input_idx]);
        }
        return (num, vec![1.0]);
    }
    let den = char_poly(&ss.a, n);
    let mut b_col = vec![0.0_f64; n];
    for i in 0..n {
        b_col[i] = ss.b[i * ss.m + input_idx];
    }
    let mut num = vec![0.0_f64; p * (n + 1)];
    let mut a_mod = vec![0.0_f64; n * n];
    for k in 0..p {
        for i in 0..n {
            for j in 0..n {
                a_mod[i * n + j] = ss.a[i * n + j] - b_col[i] * ss.c[k * n + j];
            }
        }
        let poly_mod = char_poly(&a_mod, n);
        let d_k = ss.d[k * ss.m + input_idx];
        for j in 0..=n {
            num[k * (n + 1) + j] = poly_mod[j] + (d_k - 1.0) * den[j];
        }
    }
    (num, den)
}

/// Discretization method for [`cont2discrete_ss`], matching `scipy.signal.cont2discrete`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiscretizeMethod {
    /// Zero-order hold via augmented Padé [13/13] matrix exponential.
    Zoh,
    /// Bilinear (Tustin / trapezoidal, GBT `alpha = 0.5`).
    Bilinear,
    /// Forward Euler (forward difference, GBT `alpha = 0.0`).
    Euler,
    /// Backward Euler (backward difference, GBT `alpha = 1.0`).
    BackwardDiff,
}

/// Convert a continuous-time [`StateSpace`] system to discrete-time with step `dt`,
/// matching `scipy.signal.cont2discrete`.
pub fn cont2discrete_ss(ss: &StateSpace, dt: f64, method: DiscretizeMethod) -> StateSpace {
    let ss = abcd_normalize(ss);
    let n = ss.n;
    let m = ss.m;
    let p = ss.p;

    match method {
        DiscretizeMethod::Zoh => {
            let dim = n + m;
            let mut em = vec![0.0_f64; dim * dim];
            for i in 0..n {
                for j in 0..n {
                    em[i * dim + j] = ss.a[i * n + j] * dt;
                }
                for j in 0..m {
                    em[i * dim + (n + j)] = ss.b[i * m + j] * dt;
                }
            }
            let ms = expm(&em, dim);
            let mut ad = vec![0.0_f64; n * n];
            let mut bd = vec![0.0_f64; n * m];
            for i in 0..n {
                for j in 0..n {
                    ad[i * n + j] = ms[i * dim + j];
                }
                for j in 0..m {
                    bd[i * m + j] = ms[i * dim + (n + j)];
                }
            }
            StateSpace {
                a: ad,
                b: bd,
                c: ss.c,
                d: ss.d,
                n,
                m,
                p,
            }
        }
        DiscretizeMethod::Bilinear | DiscretizeMethod::Euler | DiscretizeMethod::BackwardDiff => {
            let alpha = match method {
                DiscretizeMethod::Bilinear => 0.5,
                DiscretizeMethod::Euler => 0.0,
                DiscretizeMethod::BackwardDiff => 1.0,
                DiscretizeMethod::Zoh => unreachable!(),
            };
            let mut ima = mat_eye(n);
            let mut ipa = mat_eye(n);
            for idx in 0..(n * n) {
                ima[idx] -= alpha * dt * ss.a[idx];
                ipa[idx] += (1.0 - alpha) * dt * ss.a[idx];
            }
            let ad = solve_dense_multi(&ima, &ipa, n, n);
            let dt_b: Vec<f64> = ss.b.iter().map(|&v| dt * v).collect();
            let bd = solve_dense_multi(&ima, &dt_b, n, m);
            let ima_t = mat_transpose(&ima, n, n);
            let c_t = mat_transpose(&ss.c, p, n);
            let cd_t = solve_dense_multi(&ima_t, &c_t, n, p);
            let cd = mat_transpose(&cd_t, n, p);
            let c_bd = matmul(&ss.c, &bd, p, n, m);
            let mut dd = ss.d.clone();
            for idx in 0..(p * m) {
                dd[idx] += alpha * c_bd[idx];
            }
            StateSpace {
                a: ad,
                b: bd,
                c: cd,
                d: dd,
                n,
                m,
                p,
            }
        }
    }
}

/// Simulate a discrete-time [`StateSpace`] system driven by input `u` (row-major `n_steps x m`).
/// Returns `(y_out, x_out)` in row-major `(n_steps x p, n_steps x n)`,
/// matching `scipy.signal.dlsim`.
pub fn dlsim(ss: &StateSpace, u: &[f64], x0: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let ss = abcd_normalize(ss);
    let n = ss.n;
    let m = ss.m;
    let p = ss.p;
    assert!(m > 0, "dlsim: system must have at least 1 input");
    assert_eq!(u.len() % m, 0, "dlsim: u length must be a multiple of m");
    let n_steps = u.len() / m;
    if n_steps == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut x_out = vec![0.0_f64; n_steps * n];
    let mut y_out = vec![0.0_f64; n_steps * p];
    if let Some(init) = x0 {
        assert_eq!(init.len(), n, "dlsim: x0 length must equal n");
        x_out[..n].copy_from_slice(init);
    }

    for i in 0..n_steps {
        let xi = &x_out[i * n..(i + 1) * n];
        let ui = &u[i * m..(i + 1) * m];
        for r in 0..p {
            let mut sum = 0.0_f64;
            for j in 0..n {
                sum += ss.c[r * n + j] * xi[j];
            }
            for j in 0..m {
                sum += ss.d[r * m + j] * ui[j];
            }
            y_out[i * p + r] = sum;
        }
        if i + 1 < n_steps {
            let mut x_next = vec![0.0_f64; n];
            for r in 0..n {
                let mut sum = 0.0_f64;
                for j in 0..n {
                    sum += ss.a[r * n + j] * xi[j];
                }
                for j in 0..m {
                    sum += ss.b[r * m + j] * ui[j];
                }
                x_next[r] = sum;
            }
            x_out[(i + 1) * n..(i + 2) * n].copy_from_slice(&x_next);
        }
    }
    (y_out, x_out)
}

/// Impulse response of a discrete-time [`StateSpace`] system over `n` samples,
/// matching `scipy.signal.dimpulse`.
pub fn dimpulse(ss: &StateSpace, n: usize) -> Vec<f64> {
    let ss = abcd_normalize(ss);
    if n == 0 {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; n * ss.m];
    if ss.m > 0 {
        u[0] = 1.0;
    }
    dlsim(&ss, &u, None).0
}

/// Unit step response of a discrete-time [`StateSpace`] system over `n` samples,
/// matching `scipy.signal.dstep`.
pub fn dstep(ss: &StateSpace, n: usize) -> Vec<f64> {
    let ss = abcd_normalize(ss);
    if n == 0 {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; n * ss.m];
    if ss.m > 0 {
        for i in 0..n {
            u[i * ss.m] = 1.0;
        }
    }
    dlsim(&ss, &u, None).0
}

#[inline]
fn polyval_c64(coeffs: &[f64], z: C64) -> C64 {
    let mut acc = C64::new(0.0, 0.0);
    for &c in coeffs {
        acc = acc.mul(z).add(C64::from_real(c));
    }
    acc
}

fn unwrap_rad(phases: &mut [f64]) {
    if phases.len() < 2 {
        return;
    }
    let two_pi = 2.0 * PI;
    let mut offset = 0.0_f64;
    let mut prev = phases[0];
    for p in phases.iter_mut().skip(1) {
        let cur = *p;
        let diff = cur - prev;
        let dd_mod = ((diff + PI).rem_euclid(two_pi)) - PI;
        let dd_adj = if dd_mod == -PI && diff > 0.0 {
            PI
        } else {
            dd_mod
        };
        offset += dd_adj - diff;
        *p = cur + offset;
        prev = cur;
    }
}

/// Frequency response `(re, im)` of discrete-time transfer function `(b, a)` (in descending
/// powers of `z`) evaluated at digital frequencies `w` (rad/sample),
/// matching `scipy.signal.dfreqresp`.
pub fn dfreqresp(b: &[f64], a: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut re = Vec::with_capacity(w.len());
    let mut im = Vec::with_capacity(w.len());
    for &wi in w {
        let z = C64::exp_i(wi);
        let h = polyval_c64(b, z).div(polyval_c64(a, z));
        re.push(h.re);
        im.push(h.im);
    }
    (re, im)
}

/// Bode magnitude and phase data `(w_rad_per_sec, mag_db, phase_deg)` of discrete-time
/// transfer function `(b, a)` with sample period `dt` at digital frequencies `w` (rad/sample),
/// matching `scipy.signal.dbode`.
pub fn dbode(b: &[f64], a: &[f64], dt: f64, w: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (re, im) = dfreqresp(b, a, w);
    let w_out: Vec<f64> = w.iter().map(|&wi| wi / dt).collect();
    let mag_db: Vec<f64> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| 20.0 * r.hypot(i).log10())
        .collect();
    let mut phase: Vec<f64> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| i.atan2(r))
        .collect();
    unwrap_rad(&mut phase);
    let phase_deg: Vec<f64> = phase.into_iter().map(|p| p * (180.0 / PI)).collect();
    (w_out, mag_db, phase_deg)
}

/// Simulate a continuous-time [`StateSpace`] system using first-order hold (FOH) discretization
/// via augmented matrix exponential on uniformly spaced times `t`, matching `scipy.signal.lsim`.
/// Returns `(y_out, x_out)` in row-major `(n_steps x p, n_steps x n)`.
pub fn lsim(ss: &StateSpace, u: &[f64], t: &[f64], x0: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let ss = abcd_normalize(ss);
    let n = ss.n;
    let m = ss.m;
    let p = ss.p;
    let n_steps = t.len();
    if n_steps == 0 {
        return (Vec::new(), Vec::new());
    }
    assert!(t[0] >= 0.0, "lsim: initial time must be non-negative");
    let has_input = !u.is_empty() && u.iter().any(|&v| v != 0.0);
    if !u.is_empty() {
        assert_eq!(
            u.len(),
            n_steps * m,
            "lsim: u length must equal t.len() * m"
        );
    }

    let mut x_out = vec![0.0_f64; n_steps * n];
    let x_init = match x0 {
        Some(v) => {
            assert_eq!(v.len(), n, "lsim: x0 length must equal n");
            v.to_vec()
        }
        None => vec![0.0_f64; n],
    };

    if t[0] == 0.0 {
        x_out[..n].copy_from_slice(&x_init);
    } else {
        let a_t0: Vec<f64> = ss.a.iter().map(|&v| v * t[0]).collect();
        let e_t0 = expm(&a_t0, n);
        let x0_shifted = matvec(&e_t0, &x_init, n, n);
        x_out[..n].copy_from_slice(&x0_shifted);
    }

    if n_steps > 1 {
        let dt = t[1] - t[0];
        if !has_input {
            let a_dt: Vec<f64> = ss.a.iter().map(|&v| v * dt).collect();
            let e_dt = expm(&a_dt, n);
            for i in 1..n_steps {
                let prev = &x_out[(i - 1) * n..i * n];
                let next = matvec(&e_dt, prev, n, n);
                x_out[i * n..(i + 1) * n].copy_from_slice(&next);
            }
        } else {
            // Augmented FOH matrix M of size (n + 2*m) x (n + 2*m):
            // [ A*dt   B*dt   0 ]
            // [  0      0     I ]
            // [  0      0     0 ]
            let dim = n + 2 * m;
            let mut m_aug = vec![0.0_f64; dim * dim];
            for i in 0..n {
                for j in 0..n {
                    m_aug[i * dim + j] = ss.a[i * n + j] * dt;
                }
                for j in 0..m {
                    m_aug[i * dim + (n + j)] = ss.b[i * m + j] * dt;
                }
            }
            for j in 0..m {
                m_aug[(n + j) * dim + (n + m + j)] = 1.0;
            }
            let e_aug = expm(&m_aug, dim);
            let mut ad = vec![0.0_f64; n * n];
            let mut bd0 = vec![0.0_f64; n * m];
            let mut bd1 = vec![0.0_f64; n * m];
            for i in 0..n {
                for j in 0..n {
                    ad[i * n + j] = e_aug[i * dim + j];
                }
                for j in 0..m {
                    let b1 = e_aug[i * dim + (n + m + j)];
                    let b0 = e_aug[i * dim + (n + j)] - b1;
                    bd1[i * m + j] = b1;
                    bd0[i * m + j] = b0;
                }
            }
            for i in 1..n_steps {
                let prev = &x_out[(i - 1) * n..i * n];
                let u_prev = &u[(i - 1) * m..i * m];
                let u_cur = &u[i * m..(i + 1) * m];
                let mut next = vec![0.0_f64; n];
                for r in 0..n {
                    let mut sum = 0.0_f64;
                    for j in 0..n {
                        sum += ad[r * n + j] * prev[j];
                    }
                    for j in 0..m {
                        sum += bd0[r * m + j] * u_prev[j] + bd1[r * m + j] * u_cur[j];
                    }
                    next[r] = sum;
                }
                x_out[i * n..(i + 1) * n].copy_from_slice(&next);
            }
        }
    }

    let mut y_out = vec![0.0_f64; n_steps * p];
    for i in 0..n_steps {
        let xi = &x_out[i * n..(i + 1) * n];
        for r in 0..p {
            let mut sum = 0.0_f64;
            for j in 0..n {
                sum += ss.c[r * n + j] * xi[j];
            }
            if has_input {
                let ui = &u[i * m..(i + 1) * m];
                for j in 0..m {
                    sum += ss.d[r * m + j] * ui[j];
                }
            }
            y_out[i * p + r] = sum;
        }
    }
    (y_out, x_out)
}

/// Impulse response of a continuous-time [`StateSpace`] system at times `t`,
/// matching `scipy.signal.impulse`.
pub fn impulse(ss: &StateSpace, t: &[f64]) -> Vec<f64> {
    let ss = abcd_normalize(ss);
    if t.is_empty() {
        return Vec::new();
    }
    let mut x0 = vec![0.0_f64; ss.n];
    if ss.m > 0 {
        for i in 0..ss.n {
            x0[i] = ss.b[i * ss.m];
        }
    }
    lsim(&ss, &[], t, Some(&x0)).0
}

/// Step response of a continuous-time [`StateSpace`] system at times `t`,
/// matching `scipy.signal.step`.
pub fn step(ss: &StateSpace, t: &[f64]) -> Vec<f64> {
    let ss = abcd_normalize(ss);
    if t.is_empty() {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; t.len() * ss.m];
    if ss.m > 0 {
        for i in 0..t.len() {
            u[i * ss.m] = 1.0;
        }
    }
    lsim(&ss, &u, t, None).0
}

/// Frequency response `(re, im)` of continuous-time transfer function `(b, a)` evaluated at
/// angular frequencies `w` (rad/s), matching `scipy.signal.freqresp`.
pub fn freqresp(b: &[f64], a: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut re = Vec::with_capacity(w.len());
    let mut im = Vec::with_capacity(w.len());
    for &wi in w {
        let s = C64::new(0.0, wi);
        let h = polyval_c64(b, s).div(polyval_c64(a, s));
        re.push(h.re);
        im.push(h.im);
    }
    (re, im)
}

/// Bode magnitude and phase data `(w, mag_db, phase_deg)` of continuous-time transfer function
/// `(b, a)` at angular frequencies `w` (rad/s), matching `scipy.signal.bode`.
pub fn bode(b: &[f64], a: &[f64], w: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (re, im) = freqresp(b, a, w);
    let mag_db: Vec<f64> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| 20.0 * r.hypot(i).log10())
        .collect();
    let mut phase: Vec<f64> = re
        .iter()
        .zip(im.iter())
        .map(|(&r, &i)| i.atan2(r))
        .collect();
    unwrap_rad(&mut phase);
    let phase_deg: Vec<f64> = phase.into_iter().map(|p| p * (180.0 / PI)).collect();
    (w.to_vec(), mag_db, phase_deg)
}
