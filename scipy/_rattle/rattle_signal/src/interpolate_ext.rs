//! Extended 1D piecewise, B-spline, rational, N-D grid, bivariate, and RBF interpolation
//! matching `scipy.interpolate` (pure Rust, zero external crates, zero `unsafe`).
//!
//! Provides:
//! - 1D piecewise & splines: [`CubicHermiteSpline`], [`AkimaMethod`], [`Akima1DInterpolator`],
//!   [`BPoly`], [`bspline_derivative`], [`bspline_antiderivative`], [`bspline_integrate`],
//!   [`bspline_basis_element`], [`make_interp_spline`], [`make_lsq_spline`],
//!   [`make_smoothing_spline`].
//! - Global polynomial & rational: [`BarycentricInterpolator`], [`FloaterHormannInterpolator`],
//!   [`KroghInterpolator`], [`lagrange_poly`], [`pade_approx`], [`AaaInterpolator`],
//!   [`approximate_taylor_polynomial`].
//! - N-D grid, bivariate & scattered/RBF: [`RgiMethod`], [`RegularGridInterpolator`],
//!   [`interpn`], [`NdPPoly`], [`NdBSpline`], [`RectBivariateSpline`], [`RbfKernel`],
//!   [`RbfInterpolator`], [`NearestNdInterpolator`].

use std::f64::consts::PI;

use crate::interpolate::{BSpline, PPoly};
use crate::rattle_ffi::{sqdist_accum_f64, trilinear_interp_f64};

// ============================================================================
// Internal linear-algebra & basis helpers (no mul_add, zero unsafe)
// ============================================================================

#[inline]
fn find_interval(x: &[f64], xq: f64) -> usize {
    let m = x.len() - 1;
    if xq <= x[0] {
        return 0;
    }
    if xq >= x[m] {
        return m - 1;
    }
    let mut lo = 0usize;
    let mut hi = m;
    while lo + 1 < hi {
        let mid = lo + ((hi - lo) >> 1);
        if x[mid] <= xq {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.min(m - 1)
}

/// Evaluate all `k + 1` non-zero B-spline basis functions of degree `k` at point `x`
/// for knot vector `t` (`len = n + k + 1`). Returns `(start_idx, values)` where
/// `values[j] = B_{start_idx + j, k}(x)` for `j = 0..=k`.
fn bspline_basis_at(t: &[f64], k: usize, x: f64) -> (usize, Vec<f64>) {
    let n = t.len() - k - 1;
    let t_lo = t[k];
    let t_hi = t[n];
    // Find knot span `i` in `k..n`
    let mut i = if x < t_lo {
        let mut idx = k;
        while idx + 1 < n && t[idx + 1] == t[idx] {
            idx += 1;
        }
        idx
    } else if x >= t_hi {
        let mut idx = n - 1;
        while idx > k && t[idx] == t_hi {
            idx -= 1;
        }
        idx
    } else {
        let mut lo = k;
        let mut hi = n;
        while lo + 1 < hi {
            let mid = lo + ((hi - lo) >> 1);
            if t[mid] <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    if i >= n {
        i = n - 1;
    }

    let mut b = vec![0.0_f64; k + 1];
    b[0] = 1.0;
    let mut left = vec![0.0_f64; k + 1];
    let mut right = vec![0.0_f64; k + 1];
    for j in 1..=k {
        left[j] = x - t[i + 1 - j];
        right[j] = t[i + j] - x;
        let mut saved = 0.0_f64;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom != 0.0 { b[r] / denom } else { 0.0 };
            b[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        b[j] = saved;
    }
    (i - k, b)
}

/// Dense LU solve `A x = b` with partial pivoting (`n x n`).
fn solve_dense(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut lu = a.to_vec();
    let mut rhs = b.to_vec();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = lu[k * n + k].abs();
        for i in (k + 1)..n {
            let v = lu[i * n + k].abs();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        assert!(max_v > 0.0, "solve_dense: singular linear system");
        if piv != k {
            for j in k..n {
                lu.swap(k * n + j, piv * n + j);
            }
            rhs.swap(k, piv);
        }
        let diag = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / diag;
            lu[i * n + k] = 0.0;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
            rhs[i] -= factor * rhs[k];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= lu[i * n + j] * x[j];
        }
        x[i] = sum / lu[i * n + i];
    }
    x
}

/// Banded LU solve `A x = b` with partial pivoting for a matrix with `kl` subdiagonals and
/// `ku` superdiagonals stored in LAPACK banded format `ab` of shape `(kl + ku + 1, n)`
/// where `ab[(ku + i - j) * n + j] = A[i, j]`.
fn solve_banded(kl: usize, ku: usize, ab: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    // Work array with extra `kl` fill-in rows on top: row offset `kl + ku + i - j`
    let ldab = 2 * kl + ku + 1;
    let mut m = vec![0.0_f64; ldab * n];
    let src_rows = kl + ku + 1;
    for r in 0..src_rows {
        for c in 0..n {
            m[(kl + r) * n + c] = ab[r * n + c];
        }
    }
    let mut rhs = b.to_vec();
    let diag_row = kl + ku;

    for k in 0..n {
        let i_end = (k + kl + 1).min(n);
        let mut piv = k;
        let mut max_v = m[diag_row * n + k].abs();
        for i in (k + 1)..i_end {
            let v = m[(diag_row + i - k) * n + k].abs();
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        assert!(max_v > 0.0, "solve_banded: singular banded matrix");
        let j_end = (k + kl + ku + 1).min(n);
        if piv != k {
            for j in k..j_end {
                let r1 = (diag_row + k) - j;
                let r2 = (diag_row + piv) - j;
                m.swap(r1 * n + j, r2 * n + j);
            }
            rhs.swap(k, piv);
        }
        let pivot_val = m[diag_row * n + k];
        for i in (k + 1)..i_end {
            let factor = m[(diag_row + i - k) * n + k] / pivot_val;
            m[(diag_row + i - k) * n + k] = 0.0;
            for j in (k + 1)..j_end {
                let rk = (diag_row + k) - j;
                let ri = (diag_row + i) - j;
                m[ri * n + j] -= factor * m[rk * n + j];
            }
            rhs[i] -= factor * rhs[k];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        let j_end = (i + kl + ku + 1).min(n);
        for j in (i + 1)..j_end {
            let r = (diag_row + i) - j;
            sum -= m[r * n + j] * x[j];
        }
        x[i] = sum / m[diag_row * n + i];
    }
    x
}

/// Householder QR least-squares solver for overdetermined `A x ≈ b` (`m >= n`, row-major `m x n`).
fn solve_qr_lsq(a: &[f64], b: &[f64], m: usize, n: usize) -> Vec<f64> {
    assert!(m >= n, "solve_qr_lsq: need m >= n");
    let mut r = a.to_vec();
    let mut rhs = b.to_vec();

    for k in 0..n {
        let len = m - k;
        let mut norm_sq = 0.0_f64;
        for i in 0..len {
            let v = r[(k + i) * n + k];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }
        let x0 = r[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let mut v = vec![0.0_f64; len];
        v[0] = x0 - alpha;
        for i in 1..len {
            v[i] = r[(k + i) * n + k];
        }
        let mut v_norm_sq = 0.0_f64;
        for &vi in &v {
            v_norm_sq += vi * vi;
        }
        if v_norm_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;
        for j in k..n {
            let mut dot = 0.0_f64;
            for i in 0..len {
                dot += v[i] * r[(k + i) * n + j];
            }
            let s = beta * dot;
            for i in 0..len {
                r[(k + i) * n + j] -= s * v[i];
            }
        }
        let mut dot_b = 0.0_f64;
        for i in 0..len {
            dot_b += v[i] * rhs[k + i];
        }
        let sb = beta * dot_b;
        for i in 0..len {
            rhs[k + i] -= sb * v[i];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= r[i * n + j] * x[j];
        }
        x[i] = sum / r[i * n + i];
    }
    x
}

// ============================================================================
// 1. CubicHermiteSpline & Akima1DInterpolator
// ============================================================================

fn build_cubic_hermite_ppoly(x: &[f64], y: &[f64], dydx: &[f64], extrapolate: bool) -> PPoly {
    let n = x.len();
    assert_eq!(y.len(), n);
    assert_eq!(dydx.len(), n);
    assert!(n >= 2);
    for w in x.windows(2) {
        assert!(w[1] > w[0], "x must be strictly increasing");
    }
    let m = n - 1;
    let mut c0 = Vec::with_capacity(m);
    let mut c1 = Vec::with_capacity(m);
    let mut c2 = Vec::with_capacity(m);
    let mut c3 = Vec::with_capacity(m);
    for i in 0..m {
        let dx = x[i + 1] - x[i];
        let slope = (y[i + 1] - y[i]) / dx;
        let t = (dydx[i] + dydx[i + 1] - 2.0 * slope) / dx;
        c0.push(t / dx);
        c1.push((slope - dydx[i]) / dx - t);
        c2.push(dydx[i]);
        c3.push(y[i]);
    }
    PPoly::new(vec![c0, c1, c2, c3], x.to_vec(), extrapolate)
}

/// Piecewise cubic Hermite polynomial builder matching `scipy.interpolate.CubicHermiteSpline`.
pub struct CubicHermiteSpline;

impl CubicHermiteSpline {
    /// Construct a `C^1` cubic Hermite [`PPoly`] matching values `y` and derivatives `dydx` at `x`.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(x: &[f64], y: &[f64], dydx: &[f64]) -> PPoly {
        build_cubic_hermite_ppoly(x, y, dydx, true)
    }
}

/// Variant selector for [`Akima1DInterpolator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AkimaMethod {
    /// Classic Akima 1970 piecewise cubic interpolation.
    Akima,
    /// Modified Akima (Makima) interpolation reducing overshoot.
    Makima,
}

/// Piecewise cubic Akima / Makima interpolator matching `scipy.interpolate.Akima1DInterpolator`.
pub struct Akima1DInterpolator;

impl Akima1DInterpolator {
    /// Fit an Akima or Makima cubic spline returning a [`PPoly`] (`extrapolate = false`).
    #[allow(clippy::new_ret_no_self)]
    pub fn new(x: &[f64], y: &[f64], method: AkimaMethod) -> PPoly {
        let n = x.len();
        assert_eq!(
            y.len(),
            n,
            "Akima1DInterpolator: x and y lengths must match"
        );
        assert!(n >= 2, "Akima1DInterpolator requires at least 2 points");
        for w in x.windows(2) {
            assert!(
                w[1] > w[0],
                "Akima1DInterpolator: x must be strictly increasing"
            );
        }
        if n == 2 {
            let slope = (y[1] - y[0]) / (x[1] - x[0]);
            return build_cubic_hermite_ppoly(x, y, &[slope, slope], false);
        }

        // Extended slopes `m` of length `n + 3`
        let mut m = vec![0.0_f64; n + 3];
        for i in 0..(n - 1) {
            m[i + 2] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
        }
        m[1] = 2.0 * m[2] - m[3];
        m[0] = 2.0 * m[1] - m[2];
        m[n + 1] = 2.0 * m[n] - m[n - 1];
        m[n + 2] = 2.0 * m[n + 1] - m[n];

        let mut dm = vec![0.0_f64; n + 2];
        for i in 0..(n + 2) {
            dm[i] = (m[i + 1] - m[i]).abs();
        }
        let mut f1 = vec![0.0_f64; n];
        let mut f2 = vec![0.0_f64; n];
        match method {
            AkimaMethod::Akima => {
                f1[..n].copy_from_slice(&dm[2..(n + 2)]);
                f2[..n].copy_from_slice(&dm[..n]);
            }
            AkimaMethod::Makima => {
                let mut pm = vec![0.0_f64; n + 2];
                for i in 0..(n + 2) {
                    pm[i] = (m[i + 1] + m[i]).abs();
                }
                for i in 0..n {
                    f1[i] = dm[i + 2] + 0.5 * pm[i + 2];
                    f2[i] = dm[i] + 0.5 * pm[i];
                }
            }
        }

        let mut f12 = vec![0.0_f64; n];
        let mut mmax = f64::NEG_INFINITY;
        for i in 0..n {
            f12[i] = f1[i] + f2[i];
            if f12[i] > mmax {
                mmax = f12[i];
            }
        }

        const BREAK_MULT: f64 = 1e-9;
        let mut t = vec![0.0_f64; n];
        for i in 0..n {
            if f12[i] > BREAK_MULT * mmax {
                t[i] = m[i + 1] + (f2[i] / f12[i]) * (m[i + 2] - m[i + 1]);
            } else {
                t[i] = 0.5 * (m[i + 3] + m[i]);
            }
        }
        build_cubic_hermite_ppoly(x, y, &t, false)
    }
}

// ============================================================================
// 2. BPoly (Piecewise polynomial in Bernstein basis)
// ============================================================================

fn comb_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut res = 1.0_f64;
    for i in 0..k {
        res = (res * (n - i) as f64) / ((i + 1) as f64);
    }
    res
}

fn poch_f64(a: usize, m: usize) -> f64 {
    let mut res = 1.0_f64;
    for i in 0..m {
        res *= (a + i) as f64;
    }
    res
}

fn bernstein_raise_degree(mut c: Vec<f64>, extra: usize) -> Vec<f64> {
    for _ in 0..extra {
        let m = c.len();
        let mut next = vec![0.0_f64; m + 1];
        next[0] = c[0];
        next[m] = c[m - 1];
        let mf = m as f64;
        for j in 1..m {
            next[j] = ((j as f64) * c[j - 1] + ((m - j) as f64) * c[j]) / mf;
        }
        c = next;
    }
    c
}

/// Piecewise polynomial in the Bernstein basis matching `scipy.interpolate.BPoly`.
#[derive(Clone, Debug)]
pub struct BPoly {
    /// Strictly ascending breakpoints of length `m + 1`.
    pub x: Vec<f64>,
    /// Bernstein coefficients of shape `(order, m)`.
    pub c: Vec<Vec<f64>>,
    /// Whether to extrapolate out-of-bounds queries (`false` -> `NaN`).
    pub extrapolate: bool,
}

impl BPoly {
    /// Construct a new `BPoly` from Bernstein coefficients `c` (shape `(k, m)`) and breakpoints `x`.
    pub fn new(c: Vec<Vec<f64>>, x: Vec<f64>, extrapolate: bool) -> Self {
        assert!(x.len() >= 2, "BPoly requires at least 2 breakpoints");
        let m = x.len() - 1;
        for w in x.windows(2) {
            assert!(w[1] > w[0], "BPoly breakpoints must be strictly ascending");
        }
        assert!(!c.is_empty(), "BPoly requires non-empty coefficients");
        for row in &c {
            assert_eq!(row.len(), m, "BPoly coefficient row length must equal m");
        }
        Self { x, c, extrapolate }
    }

    fn eval_scalar(&self, xv: f64) -> f64 {
        let x_min = self.x[0];
        let x_max = self.x[self.x.len() - 1];
        if xv.is_nan() || (!self.extrapolate && (xv < x_min || xv > x_max)) {
            return f64::NAN;
        }
        let idx = find_interval(&self.x, xv);
        let dx = self.x[idx + 1] - self.x[idx];
        let s = (xv - self.x[idx]) / dx;
        let t = 1.0 - s;
        let k = self.c.len();
        let mut b = vec![0.0_f64; k];
        for j in 0..k {
            b[j] = self.c[j][idx];
        }
        for r in 1..k {
            for j in 0..(k - r) {
                b[j] = t * b[j] + s * b[j + 1];
            }
        }
        b[0]
    }

    /// Evaluate the Bernstein piecewise polynomial at query points `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        xq.iter().map(|&xv| self.eval_scalar(xv)).collect()
    }

    /// Construct the `nu`-th derivative `BPoly`, matching `scipy.interpolate.BPoly.derivative`.
    pub fn derivative(&self, nu: usize) -> Self {
        if nu == 0 {
            return self.clone();
        }
        let m = self.x.len() - 1;
        let mut cur = self.c.clone();
        for _ in 0..nu {
            if cur.len() <= 1 {
                return Self {
                    x: self.x.clone(),
                    c: vec![vec![0.0_f64; m]],
                    extrapolate: self.extrapolate,
                };
            }
            let deg = cur.len() - 1;
            let deg_f = deg as f64;
            let mut next = vec![vec![0.0_f64; m]; deg];
            for j in 0..deg {
                for i in 0..m {
                    let dx = self.x[i + 1] - self.x[i];
                    next[j][i] = deg_f * (cur[j + 1][i] - cur[j][i]) / dx;
                }
            }
            cur = next;
        }
        Self {
            x: self.x.clone(),
            c: cur,
            extrapolate: self.extrapolate,
        }
    }

    /// Construct the `nu`-th antiderivative `BPoly`.
    pub fn antiderivative(&self, nu: usize) -> Self {
        if nu == 0 {
            return self.clone();
        }
        let m = self.x.len() - 1;
        let mut cur = self.c.clone();
        for _ in 0..nu {
            let order = cur.len();
            let order_f = order as f64;
            let mut next = vec![vec![0.0_f64; m]; order + 1];
            let mut offset = 0.0_f64;
            for i in 0..m {
                let dx = self.x[i + 1] - self.x[i];
                let scale = dx / order_f;
                next[0][i] = offset;
                for j in 0..order {
                    next[j + 1][i] = next[j][i] + cur[j][i] * scale;
                }
                offset = next[order][i];
            }
            cur = next;
        }
        Self {
            x: self.x.clone(),
            c: cur,
            extrapolate: self.extrapolate,
        }
    }

    /// Definite integral over `[a, b]` matching `scipy.interpolate.BPoly.integrate`.
    pub fn integrate(&self, a: f64, b: f64) -> f64 {
        let anti = self.antiderivative(1);
        anti.eval_scalar(b) - anti.eval_scalar(a)
    }

    /// Construct a `BPoly` passing through breakpoints `xi` with value and derivatives `yi[i]`,
    /// matching `scipy.interpolate.BPoly.from_derivatives`.
    pub fn from_derivatives(xi: &[f64], yi: &[Vec<f64>], extrapolate: bool) -> Self {
        let n_pts = xi.len();
        assert_eq!(
            yi.len(),
            n_pts,
            "BPoly::from_derivatives: xi and yi lengths must match"
        );
        assert!(
            n_pts >= 2,
            "BPoly::from_derivatives requires at least 2 points"
        );
        for w in xi.windows(2) {
            assert!(
                w[1] > w[0],
                "BPoly::from_derivatives: xi must be strictly increasing"
            );
        }
        let m = n_pts - 1;
        let mut max_order = 0usize;
        for i in 0..m {
            let ord = yi[i].len() + yi[i + 1].len();
            if ord > max_order {
                max_order = ord;
            }
        }
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(m);
        for i in 0..m {
            let xa = xi[i];
            let xb = xi[i + 1];
            let dx = xb - xa;
            let ya = &yi[i];
            let yb = &yi[i + 1];
            let na = ya.len();
            let nb = yb.len();
            let n = na + nb;
            let mut c = vec![0.0_f64; n];

            // Walk left-to-right
            for q in 0..na {
                let mut val = (ya[q] / poch_f64(n - q, q)) * dx.powi(q as i32);
                for (j, &cj) in c.iter().enumerate().take(q) {
                    let sign = if (j + q) % 2 == 0 { 1.0 } else { -1.0 };
                    val -= sign * comb_f64(q, j) * cj;
                }
                c[q] = val;
            }
            // Walk right-to-left
            for q in 0..nb {
                let sign_q = if q % 2 == 0 { 1.0 } else { -1.0 };
                let mut val = (yb[q] / poch_f64(n - q, q)) * sign_q * dx.powi(q as i32);
                for j in 0..q {
                    let sign = if (j + 1) % 2 == 0 { 1.0 } else { -1.0 };
                    val -= sign * comb_f64(q, j + 1) * c[n - q + j];
                }
                c[n - 1 - q] = val;
            }

            if c.len() < max_order {
                let extra = max_order - c.len();
                c = bernstein_raise_degree(c, extra);
            }
            cols.push(c);
        }

        let mut c_rows = vec![vec![0.0_f64; m]; max_order];
        for i in 0..m {
            for r in 0..max_order {
                c_rows[r][i] = cols[i][r];
            }
        }
        Self::new(c_rows, xi.to_vec(), extrapolate)
    }
}

// ============================================================================
// 3. B-Spline Extensions (derivative, antiderivative, integrate, basis_element,
//    make_interp_spline, make_lsq_spline, make_smoothing_spline)
// ============================================================================

/// Differentiate a [`BSpline`] `nu` times, matching `scipy.interpolate.BSpline.derivative`.
pub fn bspline_derivative(s: &BSpline, nu: usize) -> BSpline {
    if nu == 0 {
        return s.clone();
    }
    let mut k = s.k;
    let mut t = s.t.clone();
    let n_active = t.len() - k - 1;
    let mut c = s.c[..n_active].to_vec();

    if nu > k {
        let new_t = t[k..(t.len() - k)].to_vec();
        let new_n = new_t.len().saturating_sub(1);
        return BSpline::new(new_t, vec![0.0_f64; new_n], 0, s.extrapolate);
    }

    for _ in 0..nu {
        let n = c.len();
        let kf = k as f64;
        let mut next_c = Vec::with_capacity(n - 1);
        for i in 0..(n - 1) {
            let dt = t[i + k + 1] - t[i + 1];
            let val = if dt != 0.0 {
                (c[i + 1] - c[i]) * kf / dt
            } else {
                0.0
            };
            next_c.push(val);
        }
        t = t[1..(t.len() - 1)].to_vec();
        c = next_c;
        k -= 1;
    }
    BSpline::new(t, c, k, s.extrapolate)
}

/// Antidifferentiate a [`BSpline`] `nu` times, matching `scipy.interpolate.BSpline.antiderivative`.
pub fn bspline_antiderivative(s: &BSpline, nu: usize) -> BSpline {
    if nu == 0 {
        return s.clone();
    }
    let mut k = s.k;
    let mut t = s.t.clone();
    let n_active = t.len() - k - 1;
    let mut c = s.c[..n_active].to_vec();

    for _ in 0..nu {
        let n = c.len();
        let inv_kp1 = 1.0 / ((k + 1) as f64);
        let mut next_c = vec![0.0_f64; n + 1];
        for i in 0..n {
            let dt = t[i + k + 1] - t[i];
            next_c[i + 1] = next_c[i] + c[i] * dt * inv_kp1;
        }
        let mut next_t = Vec::with_capacity(t.len() + 2);
        next_t.push(t[0]);
        next_t.extend_from_slice(&t);
        next_t.push(*t.last().unwrap());
        t = next_t;
        c = next_c;
        k += 1;
    }
    BSpline::new(t, c, k, s.extrapolate)
}

/// Definite integral of a [`BSpline`] over `[a, b]`, matching `scipy.interpolate.BSpline.integrate`.
pub fn bspline_integrate(s: &BSpline, a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    let sign = if b < a { -1.0 } else { 1.0 };
    let (mut lo, mut hi) = if a < b { (a, b) } else { (b, a) };
    let t_lo = s.t[s.k];
    let t_hi = s.t[s.t.len() - s.k - 1];
    if !s.extrapolate {
        lo = lo.max(t_lo);
        hi = hi.min(t_hi);
        if hi <= lo {
            return 0.0;
        }
    }
    let anti = bspline_antiderivative(s, 1);
    sign * (anti.eval_scalar(hi) - anti.eval_scalar(lo))
}

/// Construct a single B-spline basis element supported on knots `t` (length `k + 2`),
/// matching `scipy.interpolate.BSpline.basis_element`.
pub fn bspline_basis_element(t: &[f64], extrapolate: bool) -> BSpline {
    assert!(
        t.len() >= 2,
        "bspline_basis_element requires at least 2 knots"
    );
    for w in t.windows(2) {
        assert!(
            w[1] >= w[0],
            "bspline_basis_element: knots must be non-decreasing"
        );
    }
    let k = t.len() - 2;
    let t_first = t[0];
    let t_last = *t.last().unwrap();
    let mut t_ext = Vec::with_capacity(t.len() + 2 * k);
    for _ in 0..k {
        t_ext.push(t_first);
    }
    t_ext.extend_from_slice(t);
    for _ in 0..k {
        t_ext.push(t_last);
    }
    let n = t_ext.len() - k - 1;
    let mut c = vec![0.0_f64; n];
    c[k] = 1.0;
    BSpline::new(t_ext, c, k, extrapolate)
}

fn not_a_knot_vector(x: &[f64], k: usize) -> Vec<f64> {
    let n = x.len();
    let interior: Vec<f64> = if k % 2 == 1 {
        let k2 = k.div_ceil(2);
        if n > 2 * k2 {
            x[k2..(n - k2)].to_vec()
        } else {
            Vec::new()
        }
    } else {
        let k2 = k / 2;
        let mids: Vec<f64> = x.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
        if mids.len() > 2 * k2 {
            mids[k2..(mids.len() - k2)].to_vec()
        } else {
            Vec::new()
        }
    };
    let mut t = Vec::with_capacity(interior.len() + 2 * (k + 1));
    for _ in 0..=k {
        t.push(x[0]);
    }
    t.extend_from_slice(&interior);
    for _ in 0..=k {
        t.push(x[n - 1]);
    }
    t
}

/// Construct an interpolating [`BSpline`] of degree `k` through `(x, y)` using SciPy's default
/// not-a-knot boundary conditions (`k = 0, 1, 2, 3, 5, ...`), matching
/// `scipy.interpolate.make_interp_spline`.
pub fn make_interp_spline(x: &[f64], y: &[f64], k: usize) -> BSpline {
    let n = x.len();
    assert_eq!(y.len(), n, "make_interp_spline: x and y lengths must match");
    assert!(n > k, "make_interp_spline: need at least k + 1 points");
    for w in x.windows(2) {
        assert!(
            w[1] > w[0],
            "make_interp_spline: x must be strictly increasing"
        );
    }
    if k == 0 {
        let mut t = x.to_vec();
        t.push(x[n - 1]);
        return BSpline::new(t, y.to_vec(), 0, true);
    }
    if k == 1 {
        let mut t = Vec::with_capacity(n + 2);
        t.push(x[0]);
        t.extend_from_slice(x);
        t.push(x[n - 1]);
        return BSpline::new(t, y.to_vec(), 1, true);
    }

    let t = not_a_knot_vector(x, k);
    assert_eq!(t.len(), n + k + 1);

    // Collocation matrix A[i, j] = B_{j, k}(x[i]) is banded with kl = k, ku = k.
    let kl = k;
    let ku = k;
    let mut ab = vec![0.0_f64; (kl + ku + 1) * n];
    for (i, &xi) in x.iter().enumerate() {
        let (start, vals) = bspline_basis_at(&t, k, xi);
        for (offset, &val) in vals.iter().enumerate() {
            let j = start + offset;
            if j < n && i <= j + kl && j <= i + ku {
                ab[(ku + i - j) * n + j] = val;
            }
        }
    }
    let c = solve_banded(kl, ku, &ab, y, n);
    BSpline::new(t, c, k, true)
}

/// Construct a least-squares [`BSpline`] of degree `k` on knot vector `t` with optional
/// weights `w` via Householder QR collocation, matching `scipy.interpolate.make_lsq_spline`.
pub fn make_lsq_spline(x: &[f64], y: &[f64], t: &[f64], k: usize, w: Option<&[f64]>) -> BSpline {
    let m = x.len();
    assert_eq!(y.len(), m, "make_lsq_spline: x and y lengths must match");
    assert!(t.len() > k + 1, "make_lsq_spline: knot vector too short");
    let n = t.len() - k - 1;
    assert!(
        m >= n,
        "make_lsq_spline: need at least as many points as basis functions"
    );
    if let Some(wv) = w {
        assert_eq!(wv.len(), m, "make_lsq_spline: weights length mismatch");
    }

    let mut a = vec![0.0_f64; m * n];
    let mut rhs = vec![0.0_f64; m];
    for i in 0..m {
        let wi = w.map_or(1.0, |wv| wv[i]);
        let (start, vals) = bspline_basis_at(t, k, x[i]);
        for (offset, &val) in vals.iter().enumerate() {
            let j = start + offset;
            if j < n {
                a[i * n + j] = wi * val;
            }
        }
        rhs[i] = wi * y[i];
    }
    let c = solve_qr_lsq(&a, &rhs, m, n);
    BSpline::new(t.to_vec(), c, k, true)
}

fn coeff_of_divided_diff(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut res = vec![0.0_f64; n];
    for i in 0..n {
        let mut pp = 1.0_f64;
        for k in 0..n {
            if k != i {
                pp *= x[i] - x[k];
            }
        }
        res[i] = 1.0 / pp;
    }
    res
}

fn compute_banded_symmetric_xt_w_y(x_ab: &[f64], w: &[f64], y_ab: &[f64], n: usize) -> Vec<f64> {
    // x_ab and y_ab have shape (5, n) in LAPACK banded storage (kl=2, ku=2).
    // Returns shape (4, n) upper symmetric banded storage.
    let mut wy = y_ab.to_vec();
    for j in 0..n {
        wy[2 * n + j] *= w[j];
    }
    for i in 0..2 {
        let shift = 2 - i;
        for j in shift..n {
            wy[i * n + j] *= w[j - shift];
        }
        let lim = n - 1 - i;
        for j in 0..lim {
            wy[(3 + i) * n + j] *= w[j + 1 + i];
        }
    }
    let mut res = vec![0.0_f64; 4 * n];
    for i in 0..n {
        let j_lim = (n - i).min(4);
        for j in 0..j_lim {
            let mut s = 0.0_f64;
            for r in 0..(5 - j) {
                s += x_ab[(j + r) * n + i] * wy[r * n + (i + j)];
            }
            res[(3 - j) * n + (i + j)] = s;
        }
    }
    res
}

/// Upper banded Cholesky factorization (`A = U^T U`) for symmetric positive definite matrix
/// stored in upper LAPACK banded format `(4, n)` (`bw = 3`).
fn cholesky_banded_upper4(a: &[f64], n: usize) -> Option<Vec<f64>> {
    // a[(3 - d) * n + col] = A[col - d, col] for d = 0..=3
    let mut u = vec![0.0_f64; 4 * n];
    for j in 0..n {
        let i_start = j.saturating_sub(3);
        for i in i_start..=j {
            let mut sum = a[(3 + i - j) * n + j];
            let k_start = j.saturating_sub(3);
            for k in k_start..i {
                sum -= u[(3 + k - i) * n + i] * u[(3 + k - j) * n + j];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return None;
                }
                u[3 * n + j] = sum.sqrt();
            } else {
                u[(3 + i - j) * n + j] = sum / u[3 * n + i];
            }
        }
    }
    Some(u)
}

/// Hutchinson-de Hoog (1985) central-bands inverse matching SciPy's `compute_b_inv`.
fn compute_b_inv_upper4(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut u = cholesky_banded_upper4(a, n)?;
    let mut d = vec![0.0_f64; n];
    for j in 0..n {
        let diag = u[3 * n + j];
        d[j] = 1.0 / (diag * diag);
    }
    for band in 2..=4 {
        let row = 4 - band;
        for col in (band - 1)..n {
            u[row * n + col] /= u[3 * n + (col + 1 - band)];
        }
    }
    for j in 0..n {
        u[3 * n + j] = 1.0;
    }

    let mut b = vec![0.0_f64; 4 * n];
    for i in (0..n).rev() {
        let rng = 3usize.min(n - 1 - i);
        for j in (0..=rng).rev() {
            let mut rng_sum = 0.0_f64;
            if j == 0 {
                for k in 1..=rng {
                    rng_sum -= u[(3 - k) * n + (i + k)] * b[(3 - k) * n + (i + k)];
                }
                rng_sum += d[i];
                b[3 * n + i] = rng_sum;
            } else {
                for k in 1..=rng {
                    let diag = k.abs_diff(j);
                    let ind = i + k.min(j);
                    rng_sum -= u[(3 - k) * n + (i + k)] * b[(3 - diag) * n + (ind + diag)];
                }
                b[(3 - j) * n + (i + j)] = rng_sum;
            }
        }
    }
    for slot in b.iter_mut().take(n) {
        *slot = 0.0;
    }
    Some(b)
}

/// Brent's bounded 1D minimization on `[a, b]` matching `scipy.optimize.minimize_scalar(method='Bounded')`.
fn brent_bounded<F: Fn(f64) -> f64>(
    f: F,
    mut a: f64,
    mut b: f64,
    xatol: f64,
    maxiter: usize,
) -> f64 {
    let sqrt_eps = f64::EPSILON.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut xf = a + golden_mean * (b - a);
    let mut x = xf;
    let mut w = xf;
    let mut v = xf;
    let mut fx = f(xf);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..maxiter {
        let xm = 0.5 * (a + b);
        let tol1 = sqrt_eps * x.abs() + xatol / 3.0;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= (tol2 - 0.5 * (b - a)) {
            break;
        }
        let mut golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                golden = false;
            }
        }
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = golden_mean * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
            xf = x;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    xf
}

/// Construct a cubic smoothing [`BSpline`] with optional weights `w` and regularization parameter
/// `lam` (selected automatically via Generalized Cross-Validation when `lam` is `None`),
/// matching `scipy.interpolate.make_smoothing_spline`.
pub fn make_smoothing_spline(x: &[f64], y: &[f64], w: Option<&[f64]>, lam: Option<f64>) -> BSpline {
    let n = x.len();
    assert_eq!(
        y.len(),
        n,
        "make_smoothing_spline: x and y lengths must match"
    );
    assert!(n >= 5, "make_smoothing_spline: requires at least 5 points");
    for win in x.windows(2) {
        assert!(
            win[1] > win[0],
            "make_smoothing_spline: x must be strictly ascending"
        );
    }
    let w_vec: Vec<f64> = match w {
        Some(wv) => {
            assert_eq!(
                wv.len(),
                n,
                "make_smoothing_spline: weights length mismatch"
            );
            for &val in wv {
                assert!(
                    val > 0.0,
                    "make_smoothing_spline: weights must be strictly positive"
                );
            }
            wv.to_vec()
        }
        None => vec![1.0_f64; n],
    };

    // Knot vector: [x[0]; 3] ++ x ++ [x[n-1]; 3]
    let mut t = Vec::with_capacity(n + 6);
    t.push(x[0]);
    t.push(x[0]);
    t.push(x[0]);
    t.extend_from_slice(x);
    t.push(x[n - 1]);
    t.push(x[n - 1]);
    t.push(x[n - 1]);

    // Evaluate B-spline design matrix rows at x[0..n] (each row has at most 4 nonzeros out of n + 2)
    let m_cols = n + 2;
    let x_bspl_diag = |row: usize, col: usize| -> f64 {
        let (start, vals) = bspline_basis_at(&t, 3, x[row]);
        if col >= start && col <= start + 3 && col < m_cols {
            vals[col - start]
        } else {
            0.0
        }
    };

    // Build 5-banded natural spline design matrix X of shape (5, n)
    let mut x_ab = vec![0.0_f64; 5 * n];
    for j in 2..(n - 2) {
        x_ab[n + j] = x_bspl_diag(j - 1, j + 1);
        x_ab[2 * n + j] = x_bspl_diag(j, j + 1);
        x_ab[3 * n + j] = x_bspl_diag(j + 1, j + 1);
    }
    // First elements
    let b00 = x_bspl_diag(0, 0);
    let b11 = x_bspl_diag(1, 1);
    let b12 = x_bspl_diag(1, 2);
    let b22 = x_bspl_diag(2, 2);
    x_ab[n + 1] = b00;
    x_ab[2 * n] = (x[2] + x[1] - 2.0 * x[0]) * b00;
    x_ab[2 * n + 1] = b11 + b12;
    x_ab[3 * n] = (x[2] - x[0]) * b11;
    x_ab[3 * n + 1] = b22;

    // Last elements
    let bm3_m3 = x_bspl_diag(n - 3, m_cols - 3);
    let bm2_m3 = x_bspl_diag(n - 2, m_cols - 3);
    let bm2_m2 = x_bspl_diag(n - 2, m_cols - 2);
    let bm1_m1 = x_bspl_diag(n - 1, m_cols - 1);
    x_ab[n + (n - 2)] = bm3_m3;
    x_ab[n + (n - 1)] = (x[n - 1] - x[n - 3]) * bm2_m2;
    x_ab[2 * n + (n - 2)] = bm2_m3 + bm2_m2;
    x_ab[2 * n + (n - 1)] = (2.0 * x[n - 1] - x[n - 2] - x[n - 3]) * bm1_m1;
    x_ab[3 * n + (n - 2)] = bm1_m1;

    // Build 5-banded penalty matrix wE = 6 * W^{-1} E of shape (5, n)
    let mut we_ab = vec![0.0_f64; 5 * n];
    let dd0 = coeff_of_divided_diff(&x[..3]);
    for r in 0..3 {
        we_ab[(2 + r) * n] = dd0[r] / w_vec[r];
    }
    let dd1 = coeff_of_divided_diff(&x[..4]);
    for r in 0..4 {
        we_ab[(1 + r) * n + 1] = dd1[r] / w_vec[r];
    }
    for j in 2..(n - 2) {
        let dd = coeff_of_divided_diff(&x[(j - 2)..(j + 3)]);
        let span = x[j + 2] - x[j - 2];
        for r in 0..5 {
            we_ab[r * n + j] = span * dd[r] / w_vec[j - 2 + r];
        }
    }
    let ddm2 = coeff_of_divided_diff(&x[(n - 4)..]);
    for r in 0..4 {
        we_ab[r * n + (n - 2)] = -ddm2[r] / w_vec[n - 4 + r];
    }
    let ddm1 = coeff_of_divided_diff(&x[(n - 3)..]);
    for r in 0..3 {
        we_ab[r * n + (n - 1)] = ddm1[r] / w_vec[n - 3 + r];
    }
    for v in &mut we_ab {
        *v *= 6.0;
    }

    let lam_val = match lam {
        Some(l) => {
            assert!(l >= 0.0, "make_smoothing_spline: lam must be >= 0");
            l
        }
        None => {
            let xtwx = compute_banded_symmetric_xt_w_y(&x_ab, &w_vec, &x_ab, n);
            let xte = compute_banded_symmetric_xt_w_y(&x_ab, &w_vec, &we_ab, n);
            let nf = n as f64;
            let gcv = |l: f64| -> f64 {
                let mut ab = vec![0.0_f64; 5 * n];
                for idx in 0..(5 * n) {
                    ab[idx] = x_ab[idx] + l * we_ab[idx];
                }
                let c = solve_banded(2, 2, &ab, y, n);
                let mut numer_sum = 0.0_f64;
                for i in 0..n {
                    let j_lo = (i + 3).saturating_sub(n);
                    let j_hi = 5usize.min(i + 3);
                    let mut ri = 0.0_f64;
                    for j in j_lo..j_hi {
                        let col = i + 2 - j;
                        ri += we_ab[j * n + col] * c[col];
                    }
                    let term = l * ri;
                    numer_sum += term * term;
                }
                let numer = numer_sum / nf;

                let mut lhs = vec![0.0_f64; 4 * n];
                for idx in 0..(4 * n) {
                    lhs[idx] = xtwx[idx] + l * xte[idx];
                }
                let Some(b_inv) = compute_b_inv_upper4(&lhs, n) else {
                    return f64::INFINITY;
                };
                let mut tr_sum = 0.0_f64;
                for r in 0..3 {
                    for col in 0..n {
                        tr_sum += 2.0 * b_inv[r * n + col] * xtwx[r * n + col];
                    }
                }
                for col in 0..n {
                    tr_sum += b_inv[3 * n + col] * xtwx[3 * n + col];
                }
                let denom = 1.0 - tr_sum / nf;
                numer / (denom * denom)
            };
            brent_bounded(gcv, 0.0, nf, 1e-5, 500)
        }
    };

    let mut ab = vec![0.0_f64; 5 * n];
    for idx in 0..(5 * n) {
        ab[idx] = x_ab[idx] + lam_val * we_ab[idx];
    }
    let c = solve_banded(2, 2, &ab, y, n);

    // Map back from natural spline basis to full B-spline basis (length n + 2)
    let mut c_full = Vec::with_capacity(n + 2);
    let c0 = c[0];
    let c1 = c[1];
    let cm0 = c[n - 1];
    let cm1 = c[n - 2];
    let tn = t.len();
    c_full.push(c0 * (t[5] + t[4] - 2.0 * t[3]) + c1);
    c_full.push(c0 * (t[5] - t[3]) + c1);
    c_full.extend_from_slice(&c[1..(n - 1)]);
    c_full.push(cm0 * (t[tn - 4] - t[tn - 6]) + cm1);
    c_full.push(cm0 * (2.0 * t[tn - 4] - t[tn - 5] - t[tn - 6]) + cm1);

    BSpline::new(t, c_full, 3, true)
}

// ============================================================================
// 4. Barycentric, Floater-Hormann, Krogh, Lagrange, Padé, AAA, Taylor
// ============================================================================

fn eval_barycentric(xi: &[f64], yi: &[f64], wi: &[f64], xq: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(xq.len());
    for &x in xq {
        let mut exact = None;
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        for j in 0..xi.len() {
            let diff = x - xi[j];
            if diff == 0.0 {
                exact = Some(yi[j]);
                break;
            }
            let term = wi[j] / diff;
            num += term * yi[j];
            den += term;
        }
        out.push(match exact {
            Some(v) => v,
            None => num / den,
        });
    }
    out
}

/// Barycentric Lagrange polynomial interpolator matching
/// `scipy.interpolate.BarycentricInterpolator`.
#[derive(Clone, Debug)]
pub struct BarycentricInterpolator {
    pub xi: Vec<f64>,
    pub yi: Vec<f64>,
    pub wi: Vec<f64>,
}

impl BarycentricInterpolator {
    /// Construct a `BarycentricInterpolator` from distinct nodes `xi` and values `yi`.
    pub fn new(xi: &[f64], yi: &[f64]) -> Self {
        let n = xi.len();
        assert_eq!(
            yi.len(),
            n,
            "BarycentricInterpolator: xi and yi lengths must match"
        );
        assert!(n >= 1, "BarycentricInterpolator requires at least 1 point");
        if n == 1 {
            return Self {
                xi: xi.to_vec(),
                yi: yi.to_vec(),
                wi: vec![1.0],
            };
        }
        let mut xmin = xi[0];
        let mut xmax = xi[0];
        for &v in xi {
            if v < xmin {
                xmin = v;
            }
            if v > xmax {
                xmax = v;
            }
        }
        let inv_cap = 4.0 / (xmax - xmin);
        let mut wi = vec![0.0_f64; n];
        for i in 0..n {
            let mut prod = 1.0_f64;
            for j in 0..n {
                if i != j {
                    prod *= inv_cap * (xi[i] - xi[j]);
                }
            }
            assert!(
                prod != 0.0,
                "BarycentricInterpolator: xi points must be distinct"
            );
            wi[i] = 1.0 / prod;
        }
        Self {
            xi: xi.to_vec(),
            yi: yi.to_vec(),
            wi,
        }
    }

    /// Evaluate the interpolant at query points `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        eval_barycentric(&self.xi, &self.yi, &self.wi, xq)
    }
}

/// Pole-free Floater-Hormann barycentric rational interpolator matching
/// `scipy.interpolate.FloaterHormannInterpolator`.
#[derive(Clone, Debug)]
pub struct FloaterHormannInterpolator {
    pub xi: Vec<f64>,
    pub yi: Vec<f64>,
    pub wi: Vec<f64>,
    pub d: usize,
}

impl FloaterHormannInterpolator {
    /// Construct a Floater-Hormann interpolator of blending order `d` (`0 <= d < x.len()`).
    pub fn new(x: &[f64], y: &[f64], d: usize) -> Self {
        let n = x.len();
        assert_eq!(
            y.len(),
            n,
            "FloaterHormannInterpolator: x and y lengths must match"
        );
        assert!(d < n, "FloaterHormannInterpolator: need 0 <= d < n");
        let mut wi = vec![0.0_f64; n];
        for k in 0..n {
            let i_lo = k.saturating_sub(d);
            let i_hi = (k + 1).min(n - d);
            let mut sum = 0.0_f64;
            for i in i_lo..i_hi {
                let mut prod = 1.0_f64;
                for j in i..=(i + d) {
                    if j != k {
                        prod *= (x[k] - x[j]).abs();
                    }
                }
                sum += 1.0 / prod;
            }
            let sign = if k.abs_diff(d) % 2 == 0 { 1.0 } else { -1.0 };
            wi[k] = sign * sum;
        }
        Self {
            xi: x.to_vec(),
            yi: y.to_vec(),
            wi,
            d,
        }
    }

    /// Evaluate the Floater-Hormann rational interpolant at query points `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        eval_barycentric(&self.xi, &self.yi, &self.wi, xq)
    }
}

fn factorial_f64(n: usize) -> f64 {
    let mut f = 1.0_f64;
    for i in 2..=n {
        f *= i as f64;
    }
    f
}

/// Newton-form Hermite/Krogh polynomial interpolator matching
/// `scipy.interpolate.KroghInterpolator`.
#[derive(Clone, Debug)]
pub struct KroghInterpolator {
    pub xi: Vec<f64>,
    pub c: Vec<f64>,
}

impl KroghInterpolator {
    /// Construct a `KroghInterpolator` from nodes `xi` (consecutive duplicates specify
    /// consecutive derivatives) and values `yi`.
    pub fn new(xi: &[f64], yi: &[f64]) -> Self {
        let n = xi.len();
        assert_eq!(
            yi.len(),
            n,
            "KroghInterpolator: xi and yi lengths must match"
        );
        assert!(n >= 1, "KroghInterpolator requires at least 1 point");

        let mut c = vec![0.0_f64; n];
        c[0] = yi[0];
        let mut vk = vec![0.0_f64; n];
        for k in 1..n {
            let mut s = 0usize;
            while s <= k && xi[k - s] == xi[k] {
                s += 1;
            }
            s -= 1;
            vk[0] = yi[k] / factorial_f64(s);
            for i in 0..(k - s) {
                assert!(
                    xi[i] != xi[k],
                    "KroghInterpolator: non-consecutive duplicate xi"
                );
                if s == 0 {
                    vk[i + 1] = (c[i] - vk[i]) / (xi[i] - xi[k]);
                } else {
                    vk[i + 1] = (vk[i + 1] - vk[i]) / (xi[i] - xi[k]);
                }
            }
            c[k] = vk[k - s];
        }
        Self { xi: xi.to_vec(), c }
    }

    /// Evaluate the interpolating polynomial at query points `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        let n = self.c.len();
        xq.iter()
            .map(|&x| {
                let mut acc = self.c[n - 1];
                for k in (0..(n - 1)).rev() {
                    acc = acc * (x - self.xi[k]) + self.c[k];
                }
                acc
            })
            .collect()
    }

    /// Evaluate derivatives `0..der` at scalar point `x`, matching `KroghInterpolator.derivatives`.
    pub fn derivatives(&self, x: f64, der: usize) -> Vec<f64> {
        let n = self.c.len();
        // Expand Newton polynomial in power basis around `x`:
        // p(t) = sum_{j=0}^{n-1} coeff[j] * (t - x)^j
        // Start from highest term c[n-1] and multiply by (u + (x - xi[k])) where u = t - x.
        let mut poly = vec![0.0_f64; n];
        poly[0] = self.c[n - 1];
        for k in (0..(n - 1)).rev() {
            let shift = x - self.xi[k];
            let deg = n - 1 - k;
            for j in (1..=deg).rev() {
                poly[j] = poly[j - 1] + shift * poly[j];
            }
            poly[0] = shift * poly[0] + self.c[k];
        }
        let mut out = vec![0.0_f64; der];
        for (d, slot) in out.iter_mut().enumerate() {
            if d < n {
                *slot = poly[d] * factorial_f64(d);
            }
        }
        out
    }
}

/// Compute Lagrange interpolating polynomial coefficients in descending power order,
/// matching `scipy.interpolate.lagrange(x, y).coeffs`.
pub fn lagrange_poly(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    assert_eq!(y.len(), n, "lagrange_poly: x and y lengths must match");
    assert!(n >= 1, "lagrange_poly requires at least 1 point");
    // Accumulate in ascending powers then reverse to descending
    let mut total = vec![0.0_f64; n];
    for j in 0..n {
        let mut basis = vec![0.0_f64; n];
        basis[0] = 1.0;
        let mut denom = 1.0_f64;
        let mut deg = 0usize;
        for i in 0..n {
            if i == j {
                continue;
            }
            denom *= x[j] - x[i];
            for k in (1..=(deg + 1)).rev() {
                basis[k] = basis[k - 1] - x[i] * basis[k];
            }
            basis[0] *= -x[i];
            deg += 1;
        }
        let scale = y[j] / denom;
        for k in 0..n {
            total[k] += scale * basis[k];
        }
    }
    total.reverse();
    total
}

/// Compute `[n / m]` Padé rational approximation `(p, q)` from Taylor series coefficients `an`
/// (in ascending powers `an[0] + an[1]*x + ...`), returning `(p_desc, q_desc)` in descending
/// power order matching `scipy.interpolate.pade(an, m, n)`.
pub fn pade_approx(an: &[f64], m: usize, n: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let n_ord = match n {
        Some(v) => v,
        None => {
            assert!(an.len() > m, "pade_approx: order m must be < len(an)");
            an.len() - 1 - m
        }
    };
    let total = m + n_ord;
    assert!(total < an.len(), "pade_approx: m + n must be < len(an)");
    let dim = total + 1;
    let mut c_mat = vec![0.0_f64; dim * dim];
    // Left block: I_{dim, n_ord + 1}
    for i in 0..=n_ord {
        c_mat[i * dim + i] = 1.0;
    }
    // Right block: B_{dim, m}
    for row in 1..=m {
        for col in 0..row {
            c_mat[row * dim + (n_ord + 1 + col)] = -an[row - 1 - col];
        }
    }
    for row in (m + 1)..dim {
        for col in 0..m {
            c_mat[row * dim + (n_ord + 1 + col)] = -an[row - 1 - col];
        }
    }
    let pq = solve_dense(&c_mat, &an[..dim], dim);
    let mut p = pq[..(n_ord + 1)].to_vec();
    p.reverse();
    let mut q = Vec::with_capacity(m + 1);
    q.push(1.0);
    q.extend_from_slice(&pq[(n_ord + 1)..]);
    q.reverse();
    (p, q)
}

/// One-sided Jacobi thin SVD returning `(singular_values, v_cols)` where `v_cols[j]` is the
/// `j`-th right singular vector of `a` (`rows x cols`, column-major input `cols_data`),
/// accurate even for tiny singular values without forming `A^T A`.
fn jacobi_right_singular_vectors(cols_data: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = cols_data.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let m = cols_data[0].len();
    let mut a: Vec<Vec<f64>> = cols_data.to_vec();
    let mut v: Vec<Vec<f64>> = (0..n)
        .map(|j| {
            let mut e = vec![0.0_f64; n];
            e[j] = 1.0;
            e
        })
        .collect();

    const MAX_SWEEPS: usize = 60;
    let tol = 1e-15;

    for _ in 0..MAX_SWEEPS {
        let mut converged = true;
        for p in 0..n {
            for q in (p + 1)..n {
                let mut alpha = 0.0_f64;
                let mut beta = 0.0_f64;
                let mut gamma = 0.0_f64;
                for i in 0..m {
                    let ap = a[p][i];
                    let aq = a[q][i];
                    alpha += ap * ap;
                    beta += aq * aq;
                    gamma += ap * aq;
                }
                if gamma.abs() <= tol * (alpha * beta).sqrt() {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = if zeta >= 0.0 {
                    1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
                } else {
                    -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                for i in 0..m {
                    let ap = a[p][i];
                    let aq = a[q][i];
                    a[p][i] = c * ap - s * aq;
                    a[q][i] = s * ap + c * aq;
                }
                for i in 0..n {
                    let vp = v[p][i];
                    let vq = v[q][i];
                    v[p][i] = c * vp - s * vq;
                    v[q][i] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let sigmas: Vec<f64> = a
        .iter()
        .map(|col| col.iter().map(|&x| x * x).sum::<f64>().sqrt())
        .collect();
    (sigmas, v)
}

/// Greedy AAA (Adaptive Antoulas-Anderson) rational interpolator in barycentric form,
/// matching `scipy.interpolate.AAA`.
#[derive(Clone, Debug)]
pub struct AaaInterpolator {
    pub support_points: Vec<f64>,
    pub support_values: Vec<f64>,
    pub weights: Vec<f64>,
}

impl AaaInterpolator {
    /// Construct an `AaaInterpolator` on sample points `z` and values `values` with relative
    /// tolerance `rtol` and maximum support points `max_terms`.
    pub fn new(z: &[f64], values: &[f64], rtol: f64, max_terms: usize) -> Self {
        let m_len = z.len();
        assert_eq!(
            values.len(),
            m_len,
            "AaaInterpolator: z and values lengths must match"
        );
        assert!(m_len >= 1, "AaaInterpolator requires at least 1 point");
        assert!(max_terms >= 1, "AaaInterpolator: max_terms must be >= 1");

        let f_inf = values.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let atol = rtol * f_inf;
        let f_mean = values.iter().sum::<f64>() / (m_len as f64);

        let mut mask = vec![true; m_len];
        let mut r_val = vec![f_mean; m_len];
        let mut zj: Vec<f64> = Vec::with_capacity(max_terms);
        let mut fj: Vec<f64> = Vec::with_capacity(max_terms);
        let mut wj: Vec<f64> = Vec::new();
        let mut c_cols: Vec<Vec<f64>> = Vec::with_capacity(max_terms);
        let mut a_cols: Vec<Vec<f64>> = Vec::with_capacity(max_terms);

        let max_iter = max_terms.min(m_len);
        let mut ill_conditioned = false;
        let ill_cond_tol = 1.0 / (3.0 * f64::EPSILON);

        for m in 0..max_iter {
            // Greedy selection of support point with largest residual on unmasked indices
            let mut best_idx = None;
            let mut best_err = -1.0_f64;
            for i in 0..m_len {
                if mask[i] {
                    let err = (values[i] - r_val[i]).abs();
                    if err > best_err {
                        best_err = err;
                        best_idx = Some(i);
                    }
                }
            }
            let Some(pick) = best_idx else {
                break;
            };
            let zp = z[pick];
            let fp = values[pick];
            zj.push(zp);
            fj.push(fp);
            mask[pick] = false;

            let mut c_col = vec![0.0_f64; m_len];
            let mut a_col = vec![0.0_f64; m_len];
            for i in 0..m_len {
                let d = z[i] - zp;
                if d != 0.0 {
                    let inv = 1.0 / d;
                    c_col[i] = inv;
                    a_col[i] = (values[i] - fp) * inv;
                }
            }
            c_cols.push(c_col);
            a_cols.push(a_col);

            let active_rows: Vec<usize> = (0..m_len).filter(|&i| mask[i]).collect();
            let k_cols = m + 1;

            if active_rows.is_empty() {
                wj = vec![1.0 / (k_cols as f64).sqrt(); k_cols];
                break;
            }

            // Assemble masked Loewner matrix columns
            let mut sub_cols: Vec<Vec<f64>> = Vec::with_capacity(k_cols);
            for a_col in a_cols.iter().take(k_cols) {
                let col: Vec<f64> = active_rows.iter().map(|&r| a_col[r]).collect();
                sub_cols.push(col);
            }

            // Compute smallest right singular vector via one-sided Jacobi SVD
            let (mut sigmas, mut v_vecs) = if !ill_conditioned {
                let (s, v) = jacobi_right_singular_vectors(&sub_cols);
                let s_max = s.iter().copied().fold(0.0_f64, f64::max);
                let s_min = s.iter().copied().fold(f64::INFINITY, f64::min);
                if s_min == 0.0 || s_max / s_min > ill_cond_tol {
                    ill_conditioned = true;
                }
                (s, v)
            } else {
                (Vec::new(), Vec::new())
            };

            let col_norms: Vec<f64> = if ill_conditioned {
                let norms: Vec<f64> = sub_cols
                    .iter()
                    .map(|col| {
                        let nrm = col.iter().map(|&x| x * x).sum::<f64>().sqrt();
                        if nrm > 0.0 { nrm } else { 1.0 }
                    })
                    .collect();
                let scaled: Vec<Vec<f64>> = sub_cols
                    .iter()
                    .zip(norms.iter())
                    .map(|(col, &nrm)| col.iter().map(|&x| x / nrm).collect())
                    .collect();
                let (s, v) = jacobi_right_singular_vectors(&scaled);
                sigmas = s;
                v_vecs = v;
                norms
            } else {
                Vec::new()
            };

            // Pick right singular vector(s) corresponding to minimum singular value
            let s_min = sigmas.iter().copied().fold(f64::INFINITY, f64::min);
            let mut w_new = vec![0.0_f64; k_cols];
            let mut min_count = 0usize;
            for (idx, &sv) in sigmas.iter().enumerate() {
                if sv == s_min {
                    min_count += 1;
                    for j in 0..k_cols {
                        w_new[j] += v_vecs[idx][j];
                    }
                }
            }
            let norm_cnt = (min_count.max(1) as f64).sqrt();
            for j in 0..k_cols {
                w_new[j] /= norm_cnt;
                if ill_conditioned {
                    w_new[j] /= col_norms[j];
                }
            }
            wj = w_new;

            // Evaluate rational approximant on all z
            let mut max_err = 0.0_f64;
            for i in 0..m_len {
                if !mask[i] {
                    r_val[i] = values[i];
                    continue;
                }
                let mut num = 0.0_f64;
                let mut den = 0.0_f64;
                for j in 0..k_cols {
                    if wj[j] != 0.0 {
                        let term = c_cols[j][i] * wj[j];
                        num += term * fj[j];
                        den += term;
                    }
                }
                r_val[i] = num / den;
                let err = (values[i] - r_val[i]).abs();
                if err > max_err {
                    max_err = err;
                }
            }
            if max_err <= atol {
                break;
            }
        }

        Self {
            support_points: zj,
            support_values: fj,
            weights: wj,
        }
    }

    /// Evaluate the AAA rational approximant at query points `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        eval_barycentric(
            &self.support_points,
            &self.support_values,
            &self.weights,
            xq,
        )
    }
}

/// Approximate Taylor polynomial of `f` around `x` of degree `degree` using Chebyshev nodes
/// over `[x - scale, x + scale]`, returning coefficients in descending power order
/// matching `scipy.interpolate.approximate_taylor_polynomial(f, x, degree, scale).coeffs`.
pub fn approximate_taylor_polynomial<F: Fn(f64) -> f64>(
    f: F,
    x: f64,
    degree: usize,
    scale: f64,
) -> Vec<f64> {
    let n = degree + 1;
    let xs: Vec<f64> = (0..n)
        .map(|i| scale * (PI * (i as f64) / (n as f64)).cos() + x)
        .collect();
    let ys: Vec<f64> = xs.iter().map(|&xi| f(xi)).collect();
    let krogh = KroghInterpolator::new(&xs, &ys);
    let derivs = krogh.derivatives(x, n);
    let mut coeffs: Vec<f64> = (0..n).map(|k| derivs[k] / factorial_f64(k)).collect();
    coeffs.reverse();
    coeffs
}

// ============================================================================
// 5. RegularGridInterpolator & interpn
// ============================================================================

/// Interpolation method for [`RegularGridInterpolator`] and [`interpn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RgiMethod {
    Linear,
    Nearest,
}

/// N-D rectilinear grid interpolator matching `scipy.interpolate.RegularGridInterpolator`.
#[derive(Clone, Debug)]
pub struct RegularGridInterpolator {
    pub points: Vec<Vec<f64>>,
    pub values: Vec<f64>,
    pub method: RgiMethod,
    pub bounds_error: bool,
    pub fill_value: Option<f64>,
}

impl RegularGridInterpolator {
    /// Construct a `RegularGridInterpolator` on strictly ascending axis grids `points` and
    /// C-order flattened `values`.
    pub fn new(
        points: Vec<Vec<f64>>,
        values: Vec<f64>,
        method: RgiMethod,
        bounds_error: bool,
        fill_value: Option<f64>,
    ) -> Self {
        assert!(
            !points.is_empty(),
            "RegularGridInterpolator: points must not be empty"
        );
        let mut expected = 1usize;
        for ax in &points {
            assert!(
                !ax.is_empty(),
                "RegularGridInterpolator: axis must not be empty"
            );
            for w in ax.windows(2) {
                assert!(
                    w[1] > w[0],
                    "RegularGridInterpolator: axis points must be strictly ascending"
                );
            }
            expected *= ax.len();
        }
        assert_eq!(
            values.len(),
            expected,
            "RegularGridInterpolator: values length must match product of grid axis lengths"
        );
        Self {
            points,
            values,
            method,
            bounds_error,
            fill_value,
        }
    }

    fn strides(&self) -> Vec<usize> {
        let ndim = self.points.len();
        let mut st = vec![1usize; ndim];
        for d in (0..ndim.saturating_sub(1)).rev() {
            st[d] = st[d + 1] * self.points[d + 1].len();
        }
        st
    }

    /// Evaluate the interpolator at a list of N-D points `xi` (each slice of length `ndim`).
    pub fn eval(&self, xi: &[&[f64]]) -> Vec<f64> {
        let ndim = self.points.len();
        let strides = self.strides();

        // Specialized tiled 3D linear path dispatching through proved `trilinear_interp_f64`.
        if ndim == 3
            && self.method == RgiMethod::Linear
            && self.points[0].len() >= 2
            && self.points[1].len() >= 2
            && self.points[2].len() >= 2
        {
            return self.eval_3d_linear(xi, strides[0], strides[1]);
        }

        let mut out = Vec::with_capacity(xi.len());

        let mut indices = vec![0usize; ndim];
        let mut norm_dist = vec![0.0_f64; ndim];

        for &pt in xi {
            assert_eq!(
                pt.len(),
                ndim,
                "RegularGridInterpolator: query dimension mismatch"
            );
            let mut oob = false;
            let mut has_nan = false;
            for d in 0..ndim {
                let v = pt[d];
                if v.is_nan() {
                    has_nan = true;
                    break;
                }
                let ax = &self.points[d];
                if v < ax[0] || v > ax[ax.len() - 1] {
                    if self.bounds_error {
                        panic!("RegularGridInterpolator: query point out of bounds");
                    }
                    oob = true;
                }
            }
            if has_nan {
                out.push(f64::NAN);
                continue;
            }
            if oob && let Some(fv) = self.fill_value {
                out.push(fv);
                continue;
            }

            match self.method {
                RgiMethod::Nearest => {
                    let mut flat = 0usize;
                    for d in 0..ndim {
                        let ax = &self.points[d];
                        let idx = if ax.len() == 1 {
                            0
                        } else {
                            let i = find_interval(ax, pt[d]);
                            let dist_lo = (pt[d] - ax[i]).abs();
                            let dist_hi = (ax[i + 1] - pt[d]).abs();
                            if dist_hi < dist_lo { i + 1 } else { i }
                        };
                        flat += idx * strides[d];
                    }
                    out.push(self.values[flat]);
                }
                RgiMethod::Linear => {
                    for d in 0..ndim {
                        let ax = &self.points[d];
                        if ax.len() == 1 {
                            indices[d] = 0;
                            norm_dist[d] = 0.0;
                        } else {
                            let i = find_interval(ax, pt[d]);
                            indices[d] = i;
                            norm_dist[d] = (pt[d] - ax[i]) / (ax[i + 1] - ax[i]);
                        }
                    }
                    let n_corners = 1usize << ndim;
                    let mut acc = 0.0_f64;
                    for mask in 0..n_corners {
                        let mut flat = 0usize;
                        let mut weight = 1.0_f64;
                        for d in 0..ndim {
                            let ax_len = self.points[d].len();
                            if (mask >> d) & 1 == 0 {
                                flat += indices[d] * strides[d];
                                weight *= 1.0 - norm_dist[d];
                            } else {
                                let hi = if ax_len == 1 { 0 } else { indices[d] + 1 };
                                flat += hi * strides[d];
                                weight *= norm_dist[d];
                            }
                        }
                        acc += self.values[flat] * weight;
                    }
                    out.push(acc);
                }
            }
        }
        out
    }

    fn eval_3d_linear(&self, xi: &[&[f64]], s0: usize, s1: usize) -> Vec<f64> {
        const TILE: usize = 256;
        let ax0 = &self.points[0];
        let ax1 = &self.points[1];
        let ax2 = &self.points[2];
        let (lo0, hi0) = (ax0[0], ax0[ax0.len() - 1]);
        let (lo1, hi1) = (ax1[0], ax1[ax1.len() - 1]);
        let (lo2, hi2) = (ax2[0], ax2[ax2.len() - 1]);
        let vals = &self.values;

        let mut out = vec![0.0_f64; xi.len()];
        let mut v000 = [0.0_f64; TILE];
        let mut v001 = [0.0_f64; TILE];
        let mut v010 = [0.0_f64; TILE];
        let mut v011 = [0.0_f64; TILE];
        let mut v100 = [0.0_f64; TILE];
        let mut v101 = [0.0_f64; TILE];
        let mut v110 = [0.0_f64; TILE];
        let mut v111 = [0.0_f64; TILE];
        let mut tx = [0.0_f64; TILE];
        let mut ty = [0.0_f64; TILE];
        let mut tz = [0.0_f64; TILE];
        let mut tile_out = [0.0_f64; TILE];
        let mut tile_dst = [0usize; TILE];

        let mut tlen = 0usize;
        let flush = |len: usize,
                     v000: &[f64],
                     v001: &[f64],
                     v010: &[f64],
                     v011: &[f64],
                     v100: &[f64],
                     v101: &[f64],
                     v110: &[f64],
                     v111: &[f64],
                     tx: &[f64],
                     ty: &[f64],
                     tz: &[f64],
                     tile_out: &mut [f64],
                     tile_dst: &[usize],
                     out: &mut [f64]| {
            if len == 0 {
                return;
            }
            trilinear_interp_f64(
                &v000[..len],
                &v001[..len],
                &v010[..len],
                &v011[..len],
                &v100[..len],
                &v101[..len],
                &v110[..len],
                &v111[..len],
                &tx[..len],
                &ty[..len],
                &tz[..len],
                &mut tile_out[..len],
            );
            for k in 0..len {
                out[tile_dst[k]] = tile_out[k];
            }
        };

        for (q_idx, &pt) in xi.iter().enumerate() {
            assert_eq!(
                pt.len(),
                3,
                "RegularGridInterpolator: query dimension mismatch"
            );
            let (p0, p1, p2) = (pt[0], pt[1], pt[2]);
            if p0.is_nan() || p1.is_nan() || p2.is_nan() {
                out[q_idx] = f64::NAN;
                continue;
            }
            let oob = p0 < lo0 || p0 > hi0 || p1 < lo1 || p1 > hi1 || p2 < lo2 || p2 > hi2;
            if oob {
                if self.bounds_error {
                    panic!("RegularGridInterpolator: query point out of bounds");
                }
                if let Some(fv) = self.fill_value {
                    out[q_idx] = fv;
                    continue;
                }
            }
            let i0 = find_interval(ax0, p0);
            let i1 = find_interval(ax1, p1);
            let i2 = find_interval(ax2, p2);
            let b00 = i0 * s0 + i1 * s1 + i2;
            let b01 = b00 + s1;
            let b10 = b00 + s0;
            let b11 = b10 + s1;
            v000[tlen] = vals[b00];
            v001[tlen] = vals[b00 + 1];
            v010[tlen] = vals[b01];
            v011[tlen] = vals[b01 + 1];
            v100[tlen] = vals[b10];
            v101[tlen] = vals[b10 + 1];
            v110[tlen] = vals[b11];
            v111[tlen] = vals[b11 + 1];
            tx[tlen] = (p0 - ax0[i0]) / (ax0[i0 + 1] - ax0[i0]);
            ty[tlen] = (p1 - ax1[i1]) / (ax1[i1 + 1] - ax1[i1]);
            tz[tlen] = (p2 - ax2[i2]) / (ax2[i2 + 1] - ax2[i2]);
            tile_dst[tlen] = q_idx;
            tlen += 1;
            if tlen == TILE {
                flush(
                    tlen,
                    &v000,
                    &v001,
                    &v010,
                    &v011,
                    &v100,
                    &v101,
                    &v110,
                    &v111,
                    &tx,
                    &ty,
                    &tz,
                    &mut tile_out,
                    &tile_dst,
                    &mut out,
                );
                tlen = 0;
            }
        }
        flush(
            tlen,
            &v000,
            &v001,
            &v010,
            &v011,
            &v100,
            &v101,
            &v110,
            &v111,
            &tx,
            &ty,
            &tz,
            &mut tile_out,
            &tile_dst,
            &mut out,
        );
        out
    }
}

/// Convenience wrapper for N-D rectilinear grid interpolation matching `scipy.interpolate.interpn`.
pub fn interpn(
    points: &[Vec<f64>],
    values: &[f64],
    xi: &[&[f64]],
    method: RgiMethod,
    bounds_error: bool,
    fill_value: Option<f64>,
) -> Vec<f64> {
    let rgi = RegularGridInterpolator::new(
        points.to_vec(),
        values.to_vec(),
        method,
        bounds_error,
        fill_value,
    );
    rgi.eval(xi)
}

// ============================================================================
// 6. NdPPoly, NdBSpline, RectBivariateSpline
// ============================================================================

/// N-D tensor-product piecewise polynomial in local power basis, matching
/// `scipy.interpolate.NdPPoly`.
///
/// `c` is flattened in C-order with shape `(orders[0], ..., orders[d-1], m_0, ..., m_{d-1})`
/// where `m_r = x[r].len() - 1`.
#[derive(Clone, Debug)]
pub struct NdPPoly {
    pub x: Vec<Vec<f64>>,
    pub c: Vec<f64>,
    pub orders: Vec<usize>,
    pub extrapolate: bool,
}

impl NdPPoly {
    /// Construct an `NdPPoly` from C-order coefficients `c`, polynomial orders `orders`,
    /// axis breakpoints `x`, and `extrapolate` flag.
    pub fn new(c: Vec<f64>, orders: Vec<usize>, x: Vec<Vec<f64>>, extrapolate: bool) -> Self {
        let ndim = x.len();
        assert!(ndim >= 1, "NdPPoly requires at least 1 dimension");
        assert_eq!(orders.len(), ndim, "NdPPoly: orders length must match ndim");
        let mut expected = 1usize;
        for d in 0..ndim {
            assert!(x[d].len() >= 2, "NdPPoly: each axis needs >= 2 breakpoints");
            for w in x[d].windows(2) {
                assert!(
                    w[1] > w[0],
                    "NdPPoly: breakpoints must be strictly ascending"
                );
            }
            assert!(orders[d] >= 1, "NdPPoly: order must be >= 1");
            expected *= orders[d] * (x[d].len() - 1);
        }
        assert_eq!(c.len(), expected, "NdPPoly: c length mismatch");
        Self {
            x,
            c,
            orders,
            extrapolate,
        }
    }

    /// Evaluate the N-D piecewise polynomial at query points `xi`.
    pub fn eval(&self, xi: &[&[f64]]) -> Vec<f64> {
        let ndim = self.x.len();
        let ms: Vec<usize> = self.x.iter().map(|ax| ax.len() - 1).collect();
        // Build strides for shape (orders[0..ndim], ms[0..ndim])
        let total_axes = 2 * ndim;
        let mut dims = Vec::with_capacity(total_axes);
        dims.extend_from_slice(&self.orders);
        dims.extend_from_slice(&ms);
        let mut strides = vec![1usize; total_axes];
        for d in (0..(total_axes - 1)).rev() {
            strides[d] = strides[d + 1] * dims[d + 1];
        }
        let n_terms: usize = self.orders.iter().product();

        let mut out = Vec::with_capacity(xi.len());
        let mut idx = vec![0usize; ndim];
        let mut dt_pows: Vec<Vec<f64>> =
            self.orders.iter().map(|&ord| vec![0.0_f64; ord]).collect();

        for &pt in xi {
            assert_eq!(pt.len(), ndim, "NdPPoly: query dimension mismatch");
            let mut oob = false;
            for d in 0..ndim {
                let v = pt[d];
                let ax = &self.x[d];
                if v.is_nan() || (!self.extrapolate && (v < ax[0] || v > ax[ax.len() - 1])) {
                    oob = true;
                    break;
                }
                let iv = find_interval(ax, v);
                idx[d] = iv;
                let dt = v - ax[iv];
                let ord = self.orders[d];
                // Descending powers: dt^(ord - 1 - p)
                let mut p = 1.0_f64;
                for r in (0..ord).rev() {
                    dt_pows[d][r] = p;
                    p *= dt;
                }
            }
            if oob {
                out.push(f64::NAN);
                continue;
            }
            let mut base_off = 0usize;
            for d in 0..ndim {
                base_off += idx[d] * strides[ndim + d];
            }
            let mut acc = 0.0_f64;
            for flat_p in 0..n_terms {
                let mut rem = flat_p;
                let mut off = base_off;
                let mut prod = 1.0_f64;
                for d in (0..ndim).rev() {
                    let pd = rem % self.orders[d];
                    rem /= self.orders[d];
                    off += pd * strides[d];
                    prod *= dt_pows[d][pd];
                }
                acc += self.c[off] * prod;
            }
            out.push(acc);
        }
        out
    }
}

/// N-D tensor-product B-spline matching `scipy.interpolate.NdBSpline`.
///
/// `c` is flattened in C-order with shape `(n_0, ..., n_{d-1})` where `n_r = t[r].len() - k[r] - 1`.
#[derive(Clone, Debug)]
pub struct NdBSpline {
    pub t: Vec<Vec<f64>>,
    pub c: Vec<f64>,
    pub k: Vec<usize>,
    pub extrapolate: bool,
}

impl NdBSpline {
    /// Construct an `NdBSpline` from per-axis knot vectors `t`, C-order coefficients `c`,
    /// per-axis degrees `k`, and `extrapolate` flag.
    pub fn new(t: Vec<Vec<f64>>, c: Vec<f64>, k: Vec<usize>, extrapolate: bool) -> Self {
        let ndim = t.len();
        assert!(ndim >= 1, "NdBSpline requires at least 1 dimension");
        assert_eq!(k.len(), ndim, "NdBSpline: k length must match ndim");
        let mut expected = 1usize;
        for d in 0..ndim {
            assert!(t[d].len() > k[d] + 1, "NdBSpline: knot vector too short");
            for w in t[d].windows(2) {
                assert!(w[1] >= w[0], "NdBSpline: knots must be non-decreasing");
            }
            expected *= t[d].len() - k[d] - 1;
        }
        assert_eq!(c.len(), expected, "NdBSpline: c length mismatch");
        Self {
            t,
            c,
            k,
            extrapolate,
        }
    }

    /// Evaluate the tensor-product B-spline at query points `xi`.
    pub fn eval(&self, xi: &[&[f64]]) -> Vec<f64> {
        let ndim = self.t.len();
        let ns: Vec<usize> = (0..ndim).map(|d| self.t[d].len() - self.k[d] - 1).collect();
        let mut strides = vec![1usize; ndim];
        for d in (0..(ndim - 1)).rev() {
            strides[d] = strides[d + 1] * ns[d + 1];
        }
        let kp1: Vec<usize> = self.k.iter().map(|&kd| kd + 1).collect();
        let n_box: usize = kp1.iter().product();

        let mut out = Vec::with_capacity(xi.len());
        let mut starts = vec![0usize; ndim];
        let mut bases: Vec<Vec<f64>> = Vec::with_capacity(ndim);

        for &pt in xi {
            assert_eq!(pt.len(), ndim, "NdBSpline: query dimension mismatch");
            let mut oob = false;
            bases.clear();
            for d in 0..ndim {
                let v = pt[d];
                let td = &self.t[d];
                let kd = self.k[d];
                let t_lo = td[kd];
                let t_hi = td[ns[d]];
                if v.is_nan() || (!self.extrapolate && (v < t_lo || v > t_hi)) {
                    oob = true;
                    break;
                }
                let (st, vals) = bspline_basis_at(td, kd, v);
                starts[d] = st;
                bases.push(vals);
            }
            if oob {
                out.push(f64::NAN);
                continue;
            }
            let mut acc = 0.0_f64;
            for flat in 0..n_box {
                let mut rem = flat;
                let mut c_off = 0usize;
                let mut prod = 1.0_f64;
                for d in (0..ndim).rev() {
                    let ld = rem % kp1[d];
                    rem /= kp1[d];
                    c_off += (starts[d] + ld) * strides[d];
                    prod *= bases[d][ld];
                }
                acc += self.c[c_off] * prod;
            }
            out.push(acc);
        }
        out
    }
}

/// 2D tensor-product B-spline interpolant on a rectilinear grid `(x, y, z)`,
/// matching `scipy.interpolate.RectBivariateSpline(..., s=0)`.
#[derive(Clone, Debug)]
pub struct RectBivariateSpline {
    pub inner: NdBSpline,
}

impl RectBivariateSpline {
    /// Fit a 2D tensor-product B-spline of degrees `(kx, ky)` to row-major `z` of shape
    /// `(x.len(), y.len())`.
    pub fn new(x: &[f64], y: &[f64], z: &[f64], kx: usize, ky: usize) -> Self {
        let nx = x.len();
        let ny = y.len();
        assert_eq!(
            z.len(),
            nx * ny,
            "RectBivariateSpline: z length must equal x.len() * y.len()"
        );
        assert!(
            nx > kx && ny > ky,
            "RectBivariateSpline: grid too small for spline degree"
        );

        // Pass 1: fit along y for each row of z
        let mut cy = vec![0.0_f64; nx * ny];
        let mut ty = Vec::new();
        for i in 0..nx {
            let sp = make_interp_spline(y, &z[i * ny..(i + 1) * ny], ky);
            if i == 0 {
                ty = sp.t;
            }
            cy[i * ny..(i + 1) * ny].copy_from_slice(&sp.c);
        }

        // Pass 2: fit along x for each column of cy
        let mut cxy = vec![0.0_f64; nx * ny];
        let mut tx = Vec::new();
        let mut col_buf = vec![0.0_f64; nx];
        for j in 0..ny {
            for i in 0..nx {
                col_buf[i] = cy[i * ny + j];
            }
            let sp = make_interp_spline(x, &col_buf, kx);
            if j == 0 {
                tx = sp.t;
            }
            for i in 0..nx {
                cxy[i * ny + j] = sp.c[i];
            }
        }

        let inner = NdBSpline::new(vec![tx, ty], cxy, vec![kx, ky], true);
        Self { inner }
    }

    /// Evaluate at paired query coordinates `(xi[i], yi[i])` (matching `RectBivariateSpline.ev`).
    pub fn eval(&self, xi: &[f64], yi: &[f64]) -> Vec<f64> {
        assert_eq!(
            xi.len(),
            yi.len(),
            "RectBivariateSpline::eval: xi and yi lengths must match"
        );
        let pts_owned: Vec<[f64; 2]> = xi.iter().zip(yi.iter()).map(|(&a, &b)| [a, b]).collect();
        let pts_refs: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        self.inner.eval(&pts_refs)
    }

    /// Evaluate on the outer rectilinear grid `xq x yq` returning row-major `(xq.len(), yq.len())`
    /// (matching `RectBivariateSpline.__call__(xq, yq, grid=True)`).
    pub fn eval_grid(&self, xq: &[f64], yq: &[f64]) -> Vec<f64> {
        let mut pts_owned = Vec::with_capacity(xq.len() * yq.len());
        for &xv in xq {
            for &yv in yq {
                pts_owned.push([xv, yv]);
            }
        }
        let pts_refs: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        self.inner.eval(&pts_refs)
    }
}

// ============================================================================
// 7. RbfInterpolator & NearestNdInterpolator
// ============================================================================

/// Radial basis kernel matching `scipy.interpolate.RBFInterpolator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RbfKernel {
    ThinPlateSpline,
    Multiquadric,
    InverseMultiquadric,
    Gaussian,
    Linear,
    Cubic,
    Quintic,
}

impl RbfKernel {
    #[inline]
    fn eval(self, r: f64) -> f64 {
        match self {
            RbfKernel::ThinPlateSpline => {
                if r == 0.0 {
                    0.0
                } else {
                    r * r * r.ln()
                }
            }
            RbfKernel::Multiquadric => -(1.0 + r * r).sqrt(),
            RbfKernel::InverseMultiquadric => 1.0 / (1.0 + r * r).sqrt(),
            RbfKernel::Gaussian => (-(r * r)).exp(),
            RbfKernel::Linear => -r,
            RbfKernel::Cubic => r * r * r,
            RbfKernel::Quintic => {
                let r2 = r * r;
                -(r2 * r2 * r)
            }
        }
    }

    #[inline]
    fn default_degree(self) -> usize {
        match self {
            RbfKernel::ThinPlateSpline | RbfKernel::Cubic => 1,
            RbfKernel::Quintic => 2,
            RbfKernel::Multiquadric
            | RbfKernel::InverseMultiquadric
            | RbfKernel::Gaussian
            | RbfKernel::Linear => 0,
        }
    }
}

fn generate_monomial_powers(ndim: usize, max_degree: usize) -> Vec<Vec<usize>> {
    fn rec(
        ndim: usize,
        dim: usize,
        remaining: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if dim + 1 == ndim {
            cur.push(remaining);
            out.push(cur.clone());
            cur.pop();
            return;
        }
        for p in (0..=remaining).rev() {
            cur.push(p);
            rec(ndim, dim + 1, remaining - p, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(ndim);
    for deg in 0..=max_degree {
        rec(ndim, 0, deg, &mut cur, &mut out);
    }
    out
}

#[inline]
fn eval_monomial(x: &[f64], shift: &[f64], scale: &[f64], power: &[usize]) -> f64 {
    let mut prod = 1.0_f64;
    for d in 0..x.len() {
        let p = power[d];
        if p > 0 {
            let z = (x[d] - shift[d]) / scale[d];
            prod *= z.powi(p as i32);
        }
    }
    prod
}

#[inline]
fn euclidean_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s.sqrt()
}

/// Radial Basis Function interpolator solving the exact augmented saddle-point linear system
/// matching `scipy.interpolate.RBFInterpolator`.
#[derive(Clone, Debug)]
pub struct RbfInterpolator {
    pub y: Vec<Vec<f64>>,
    pub kernel: RbfKernel,
    pub epsilon: f64,
    pub powers: Vec<Vec<usize>>,
    pub shift: Vec<f64>,
    pub scale: Vec<f64>,
    pub coeffs: Vec<f64>,
}

impl RbfInterpolator {
    /// Fit an `RbfInterpolator` on scattered N-D points `y` and scalar targets `d`.
    pub fn new(
        y: &[Vec<f64>],
        d: &[f64],
        kernel: RbfKernel,
        epsilon: f64,
        smoothing: f64,
        degree: Option<usize>,
    ) -> Self {
        let ny = y.len();
        assert_eq!(d.len(), ny, "RbfInterpolator: y and d lengths must match");
        assert!(ny >= 1, "RbfInterpolator requires at least 1 data point");
        let ndim = y[0].len();
        assert!(ndim >= 1, "RbfInterpolator: point dimension must be >= 1");
        for pt in y {
            assert_eq!(
                pt.len(),
                ndim,
                "RbfInterpolator: inconsistent point dimensions"
            );
        }

        let deg = degree.unwrap_or_else(|| kernel.default_degree());
        let powers = generate_monomial_powers(ndim, deg);
        let r = powers.len();
        assert!(
            ny >= r,
            "RbfInterpolator: need at least {r} data points for degree {deg} in {ndim}D"
        );

        let mut shift = vec![0.0_f64; ndim];
        let mut scale = vec![1.0_f64; ndim];
        for j in 0..ndim {
            let mut mn = y[0][j];
            let mut mx = y[0][j];
            for pt in y {
                if pt[j] < mn {
                    mn = pt[j];
                }
                if pt[j] > mx {
                    mx = pt[j];
                }
            }
            shift[j] = 0.5 * (mx + mn);
            let sc = 0.5 * (mx - mn);
            scale[j] = if sc == 0.0 { 1.0 } else { sc };
        }

        let dim = ny + r;
        let mut lhs = vec![0.0_f64; dim * dim];
        let mut rhs = vec![0.0_f64; dim];
        for i in 0..ny {
            rhs[i] = d[i];
            lhs[i * dim + i] = kernel.eval(0.0) + smoothing;
            for j in (i + 1)..ny {
                let val = kernel.eval(epsilon * euclidean_dist(&y[i], &y[j]));
                lhs[i * dim + j] = val;
                lhs[j * dim + i] = val;
            }
            for p_idx in 0..r {
                let mv = eval_monomial(&y[i], &shift, &scale, &powers[p_idx]);
                lhs[i * dim + (ny + p_idx)] = mv;
                lhs[(ny + p_idx) * dim + i] = mv;
            }
        }

        let coeffs = solve_dense(&lhs, &rhs, dim);
        Self {
            y: y.to_vec(),
            kernel,
            epsilon,
            powers,
            shift,
            scale,
            coeffs,
        }
    }

    /// Evaluate the RBF interpolant at query points `x`.
    pub fn eval(&self, x: &[Vec<f64>]) -> Vec<f64> {
        const TILE: usize = 256;
        let ny = self.y.len();
        let r = self.powers.len();
        let ndim = self.shift.len();
        let nx = x.len();
        for pt in x {
            assert_eq!(pt.len(), ndim, "RbfInterpolator: query dimension mismatch");
        }
        let mut out = vec![0.0_f64; nx];
        let mut coords = vec![0.0_f64; ndim * TILE];
        let mut sqdist = [0.0_f64; TILE];

        let mut base = 0usize;
        while base < nx {
            let len = (nx - base).min(TILE);
            for d in 0..ndim {
                let row = &mut coords[d * TILE..d * TILE + len];
                for q in 0..len {
                    row[q] = x[base + q][d];
                }
            }
            let dst = &mut out[base..base + len];
            for i in 0..ny {
                let yi = &self.y[i];
                let ci = self.coeffs[i];
                sqdist[..len].fill(0.0);
                for d in 0..ndim {
                    sqdist_accum_f64(&coords[d * TILE..d * TILE + len], yi[d], &mut sqdist[..len]);
                }
                for q in 0..len {
                    dst[q] += self.kernel.eval(self.epsilon * sqdist[q].sqrt()) * ci;
                }
            }
            for q in 0..len {
                let pt = &x[base + q];
                for p_idx in 0..r {
                    let mv = eval_monomial(pt, &self.shift, &self.scale, &self.powers[p_idx]);
                    dst[q] += mv * self.coeffs[ny + p_idx];
                }
            }
            base += len;
        }
        out
    }
}

/// Scattered N-D Euclidean nearest-neighbor interpolator matching
/// `scipy.interpolate.NearestNDInterpolator`.
#[derive(Clone, Debug)]
pub struct NearestNdInterpolator {
    pub points: Vec<Vec<f64>>,
    pub values: Vec<f64>,
}

impl NearestNdInterpolator {
    /// Construct a `NearestNdInterpolator` from scattered points `points` and values `values`.
    pub fn new(points: &[Vec<f64>], values: &[f64]) -> Self {
        assert_eq!(
            points.len(),
            values.len(),
            "NearestNdInterpolator: points and values lengths must match"
        );
        assert!(
            !points.is_empty(),
            "NearestNdInterpolator requires at least 1 point"
        );
        let ndim = points[0].len();
        for pt in points {
            assert_eq!(
                pt.len(),
                ndim,
                "NearestNdInterpolator: inconsistent point dimensions"
            );
        }
        Self {
            points: points.to_vec(),
            values: values.to_vec(),
        }
    }

    /// Evaluate nearest-neighbor values at query points `xi`.
    pub fn eval(&self, xi: &[Vec<f64>]) -> Vec<f64> {
        let ndim = self.points[0].len();
        let mut out = Vec::with_capacity(xi.len());
        for q in xi {
            assert_eq!(
                q.len(),
                ndim,
                "NearestNdInterpolator: query dimension mismatch"
            );
            let mut best_idx = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (i, pt) in self.points.iter().enumerate() {
                let mut d2 = 0.0_f64;
                for d in 0..ndim {
                    let diff = q[d] - pt[d];
                    d2 += diff * diff;
                }
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_idx = i;
                }
            }
            out.push(self.values[best_idx]);
        }
        out
    }
}
