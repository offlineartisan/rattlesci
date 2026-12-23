//! Pure-Rust, zero-dependency, zero-`unsafe` alternative to hot `scipy.interpolate` routines.
//!
//! Provides piecewise polynomial evaluation & differentiation ([`PPoly`]), [`CubicSpline`]
//! (`NotAKnot`, `Natural`, `Clamped`, `Periodic`), monotone shape-preserving
//! [`PchipInterpolator`], Cox-de Boor [`BSpline`], and [`interp1d_linear`].
//!
//! When built with `--features rattle`, batched cubic Horner evaluation ([`PPoly::eval`] for
//! cubic polynomials) dispatches to the formally proved AVX2 Rattle kernel `rs_horner_cubic_f64_opt`.

use crate::rattle_ffi::{horner_cubic_const_f64, horner_cubic_f64};

// ============================================================================
// Pure-Rust cubic Horner kernel (exact 0-ULP match to proved Rattle kernel)
// ============================================================================

/// Pure-Rust batched cubic Horner evaluation: `((c0 * t + c1) * t + c2) * t + c3`.
pub fn horner_cubic_f64_rust(
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
    t: &[f64],
    out: &mut [f64],
) {
    let n = out.len();
    assert_eq!(c0.len(), n);
    assert_eq!(c1.len(), n);
    assert_eq!(c2.len(), n);
    assert_eq!(c3.len(), n);
    assert_eq!(t.len(), n);

    let mut i = 0usize;
    while i + 4 <= n {
        for k in 0..4 {
            let idx = i + k;
            let ti = t[idx];
            let a1 = c0[idx] * ti + c1[idx];
            let a2 = a1 * ti + c2[idx];
            out[idx] = a2 * ti + c3[idx];
        }
        i += 4;
    }
    while i < n {
        let ti = t[i];
        let a1 = c0[i] * ti + c1[i];
        let a2 = a1 * ti + c2[i];
        out[i] = a2 * ti + c3[i];
        i += 1;
    }
}

/// Pure-Rust zero-gather constant-coefficient cubic Horner evaluation (`0 ULP` exact).
pub fn horner_cubic_const_f64_rust(
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    x0: f64,
    xq: &[f64],
    out: &mut [f64],
) {
    let n = out.len();
    assert_eq!(xq.len(), n);
    let mut i = 0usize;
    while i + 16 <= n {
        let sx = &xq[i..i + 16];
        let so = &mut out[i..i + 16];
        for l in 0..16 {
            let dt = sx[l] - x0;
            let a1 = c0 * dt + c1;
            let a2 = a1 * dt + c2;
            so[l] = a2 * dt + c3;
        }
        i += 16;
    }
    while i < n {
        let dt = xq[i] - x0;
        let a1 = c0 * dt + c1;
        let a2 = a1 * dt + c2;
        out[i] = a2 * dt + c3;
        i += 1;
    }
}

// ============================================================================
// PPoly (piecewise polynomial in power basis, matching `scipy.interpolate.PPoly`)
// ============================================================================

/// Piecewise polynomial in local power basis `(x - x[i])^(k - 1 - p)`, matching
/// `scipy.interpolate.PPoly`.
#[derive(Clone, Debug)]
pub struct PPoly {
    /// Strictly ascending breakpoints of length `m + 1`.
    pub x: Vec<f64>,
    /// Polynomial coefficients of shape `(order, m)`.
    /// `c[0]` holds the highest-degree term, `c[order - 1]` the constant term.
    pub c: Vec<Vec<f64>>,
    /// Whether to extrapolate out-of-bounds query points using edge intervals (`false` -> `NaN`).
    pub extrapolate: bool,
}

#[inline]
fn find_interval_hint(x: &[f64], xq: f64, hint: usize) -> usize {
    let m = x.len() - 1;
    if xq <= x[0] {
        return 0;
    }
    if xq >= x[m] {
        return m - 1;
    }
    // Fast cursor-hint check for sorted / locally coherent queries.
    if hint < m && xq >= x[hint] && xq < x[hint + 1] {
        return hint;
    }
    if hint + 1 < m && xq >= x[hint + 1] && xq < x[hint + 2] {
        return hint + 1;
    }
    // Binary search for largest `idx` with `x[idx] <= xq` (clamped to `0..m`).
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

impl PPoly {
    /// Construct a new `PPoly` from coefficient rows `c` (shape `(k, m)`) and breakpoints `x` (`m + 1`).
    pub fn new(c: Vec<Vec<f64>>, x: Vec<f64>, extrapolate: bool) -> Self {
        assert!(x.len() >= 2, "PPoly requires at least 2 breakpoints");
        let m = x.len() - 1;
        for w in x.windows(2) {
            assert!(w[1] > w[0], "PPoly breakpoints must be strictly ascending");
        }
        for row in &c {
            assert_eq!(row.len(), m, "PPoly coefficient row length must equal m");
        }
        Self { x, c, extrapolate }
    }

    /// Polynomial order `k` (`degree + 1`).
    pub fn order(&self) -> usize {
        self.c.len()
    }

    /// Number of intervals `m`.
    pub fn num_intervals(&self) -> usize {
        self.x.len() - 1
    }

    /// Construct a new `PPoly` representing the `nu`-th derivative (`scipy.interpolate.PPoly.derivative`).
    pub fn derivative(&self, nu: usize) -> Self {
        if nu == 0 {
            return self.clone();
        }
        let k = self.order();
        let m = self.num_intervals();
        if nu >= k {
            return Self {
                x: self.x.clone(),
                c: vec![vec![0.0_f64; m]],
                extrapolate: self.extrapolate,
            };
        }
        let new_k = k - nu;
        let mut new_c = Vec::with_capacity(new_k);
        for (p, row_src) in self.c.iter().enumerate().take(new_k) {
            let deg = k - 1 - p;
            let mut factor = 1.0_f64;
            for d in 0..nu {
                factor *= (deg - d) as f64;
            }
            let row: Vec<f64> = row_src.iter().map(|&v| v * factor).collect();
            new_c.push(row);
        }
        Self {
            x: self.x.clone(),
            c: new_c,
            extrapolate: self.extrapolate,
        }
    }

    /// Evaluate the piecewise polynomial at query points `xq` into `out`.
    pub fn eval_into(&self, xq: &[f64], out: &mut [f64]) {
        assert_eq!(xq.len(), out.len());
        let n = xq.len();
        if n == 0 {
            return;
        }
        let k = self.order();
        let x_min = self.x[0];
        let x_max = self.x[self.x.len() - 1];
        let mut hint = 0usize;

        if k == 4 {
            const TILE: usize = 512;
            let m = self.x.len() - 1;
            let c0 = &self.c[0];
            let c1 = &self.c[1];
            let c2 = &self.c[2];
            let c3 = &self.c[3];

            let mut bc0 = [0.0_f64; TILE];
            let mut bc1 = [0.0_f64; TILE];
            let mut bc2 = [0.0_f64; TILE];
            let mut bc3 = [0.0_f64; TILE];
            let mut bt = [0.0_f64; TILE];

            let mut off = 0usize;
            while off < n {
                let xv = xq[off];
                // Fast run-detection path: when >= 8 consecutive queries share the same
                // interval, evaluate directly with zero gather via `horner_cubic_const_f64`.
                if !xv.is_nan() && (self.extrapolate || (xv >= x_min && xv <= x_max)) {
                    let idx = find_interval_hint(&self.x, xv, hint);
                    hint = idx;
                    let is_last = idx + 1 == m;
                    let lo = if idx == 0 && self.extrapolate {
                        f64::NEG_INFINITY
                    } else {
                        self.x[idx]
                    };
                    let hi = if is_last && self.extrapolate {
                        f64::INFINITY
                    } else {
                        self.x[idx + 1]
                    };
                    let mut end = off + 1;
                    if is_last {
                        while end < n {
                            let v = xq[end];
                            if v >= lo && v <= hi {
                                end += 1;
                            } else {
                                break;
                            }
                        }
                    } else {
                        while end < n {
                            let v = xq[end];
                            if v >= lo && v < hi {
                                end += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    if end - off >= 8 {
                        horner_cubic_const_f64(
                            c0[idx],
                            c1[idx],
                            c2[idx],
                            c3[idx],
                            self.x[idx],
                            &xq[off..end],
                            &mut out[off..end],
                        );
                        off = end;
                        continue;
                    }
                }

                // Fallback tiled gather for scattered/short-run or out-of-bounds points.
                let len = (n - off).min(TILE);
                let mut has_oob = false;
                for j in 0..len {
                    let v = xq[off + j];
                    if v.is_nan() || (!self.extrapolate && (v < x_min || v > x_max)) {
                        has_oob = true;
                        bc0[j] = 0.0;
                        bc1[j] = 0.0;
                        bc2[j] = 0.0;
                        bc3[j] = f64::NAN;
                        bt[j] = 0.0;
                    } else {
                        let idx = find_interval_hint(&self.x, v, hint);
                        hint = idx;
                        bc0[j] = c0[idx];
                        bc1[j] = c1[idx];
                        bc2[j] = c2[idx];
                        bc3[j] = c3[idx];
                        bt[j] = v - self.x[idx];
                    }
                }
                horner_cubic_f64(
                    &bc0[..len],
                    &bc1[..len],
                    &bc2[..len],
                    &bc3[..len],
                    &bt[..len],
                    &mut out[off..off + len],
                );
                if has_oob {
                    for j in 0..len {
                        let v = xq[off + j];
                        if v.is_nan() || (!self.extrapolate && (v < x_min || v > x_max)) {
                            out[off + j] = f64::NAN;
                        }
                    }
                }
                off += len;
            }
            return;
        }

        // General polynomial order `k != 4`.
        for (j, &xv) in xq.iter().enumerate() {
            if xv.is_nan() || (!self.extrapolate && (xv < x_min || xv > x_max)) {
                out[j] = f64::NAN;
                continue;
            }
            let idx = find_interval_hint(&self.x, xv, hint);
            hint = idx;
            let dt = xv - self.x[idx];
            let mut acc = 0.0_f64;
            for row in &self.c {
                acc = acc * dt + row[idx];
            }
            out[j] = acc;
        }
    }

    /// Evaluate the piecewise polynomial at query points `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0_f64; xq.len()];
        self.eval_into(xq, &mut out);
        out
    }

    /// Evaluate the `nu`-th derivative at query points `xq`.
    pub fn eval_deriv(&self, xq: &[f64], nu: usize) -> Vec<f64> {
        if nu == 0 {
            self.eval(xq)
        } else {
            self.derivative(nu).eval(xq)
        }
    }

    /// Definite integral over `[a, b]` matching `scipy.interpolate.PPoly.integrate`.
    pub fn integrate(&self, a: f64, b: f64) -> f64 {
        if a == b {
            return 0.0;
        }
        let sign = if b < a { -1.0 } else { 1.0 };
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        let k = self.order();
        let m = self.num_intervals();
        let mut total = 0.0_f64;
        for i in 0..m {
            let xl = self.x[i];
            let xr = self.x[i + 1];
            let seg_l = if i == 0 && lo < xl && self.extrapolate {
                lo
            } else {
                lo.max(xl)
            };
            let seg_r = if i + 1 == m && hi > xr && self.extrapolate {
                hi
            } else {
                hi.min(xr)
            };
            if seg_r <= seg_l {
                continue;
            }
            let dt_l = seg_l - xl;
            let dt_r = seg_r - xl;
            let mut val_l = 0.0_f64;
            let mut val_r = 0.0_f64;
            for (p, row_src) in self.c.iter().enumerate().take(k) {
                let power = (k - p) as f64;
                let coeff = row_src[i] / power;
                val_l = val_l * dt_l + coeff;
                val_r = val_r * dt_r + coeff;
            }
            total += val_r * dt_r - val_l * dt_l;
        }
        sign * total
    }
}

// ============================================================================
// CubicSpline (matching `scipy.interpolate.CubicSpline`)
// ============================================================================

/// Boundary condition for [`CubicSpline`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CubicBcType {
    /// Third derivative continuous at `x[1]` and `x[n - 2]` (SciPy default).
    NotAKnot,
    /// Second derivative zero at both endpoints.
    Natural,
    /// First derivative specified at start and end `(d0, dn)`.
    Clamped(f64, f64),
    /// Periodic spline (`y[0] == y[n - 1]`).
    Periodic,
}

/// Solve tridiagonal system `dl[i]*x[i-1] + d[i]*x[i] + du[i]*x[i+1] = b[i]`
/// using Gaussian elimination with partial pivoting (LAPACK `dgtsv` algorithm).
fn solve_tridiagonal(dl: Vec<f64>, mut d: Vec<f64>, mut du: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = d.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![b[0] / d[0]];
    }
    let mut du2 = vec![0.0_f64; n];
    for i in 0..(n - 1) {
        if d[i].abs() >= dl[i + 1].abs() {
            if d[i] != 0.0 {
                let fact = dl[i + 1] / d[i];
                d[i + 1] -= fact * du[i];
                if i + 2 < n {
                    du[i + 1] -= fact * du2[i];
                }
                b[i + 1] -= fact * b[i];
            }
            du2[i] = 0.0;
        } else {
            let fact = d[i] / dl[i + 1];
            d[i] = dl[i + 1];
            let tmp_d = d[i + 1];
            d[i + 1] = du[i] - fact * tmp_d;
            du[i] = tmp_d;
            if i + 2 < n {
                let tmp_u = du[i + 1];
                du2[i] = tmp_u;
                du[i + 1] = -fact * tmp_u;
            }
            let tmp_b = b[i];
            b[i] = b[i + 1];
            b[i + 1] = tmp_b - fact * b[i + 1];
        }
    }

    let mut x = vec![0.0_f64; n];
    x[n - 1] = b[n - 1] / d[n - 1];
    if n >= 2 {
        x[n - 2] = (b[n - 2] - du[n - 2] * x[n - 1]) / d[n - 2];
    }
    for i in (0..n.saturating_sub(2)).rev() {
        x[i] = (b[i] - du[i] * x[i + 1] - du2[i] * x[i + 2]) / d[i];
    }
    x
}

fn cubic_hermite_ppoly(x: &[f64], y: &[f64], dydx: &[f64], extrapolate: bool) -> PPoly {
    let m = x.len() - 1;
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

/// Cubic spline builder matching `scipy.interpolate.CubicSpline`.
pub struct CubicSpline;

impl CubicSpline {
    /// Fit a `C^2` cubic spline to `(x, y)` with boundary condition `bc`.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(x: &[f64], y: &[f64], bc: CubicBcType) -> PPoly {
        let n = x.len();
        assert_eq!(y.len(), n, "CubicSpline: x and y lengths must match");
        assert!(n >= 2, "CubicSpline requires at least 2 points");
        for w in x.windows(2) {
            assert!(w[1] > w[0], "CubicSpline: x must be strictly increasing");
        }
        let dx: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let slope: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / dx[i]).collect();

        if n == 2 {
            let s = match bc {
                CubicBcType::NotAKnot | CubicBcType::Periodic => vec![slope[0], slope[0]],
                CubicBcType::Clamped(d0, d1) => vec![d0, d1],
                CubicBcType::Natural => vec![slope[0], slope[0]],
            };
            return cubic_hermite_ppoly(x, y, &s, true);
        }

        if n == 3 && bc == CubicBcType::NotAKnot {
            // Exact 3x3 parabola system (`_cubic.py:867-885`).
            let d0 = dx[0];
            let d1 = dx[1];
            let s0 = (2.0 * d0 * slope[0] + d1 * slope[0] - d0 * slope[1]) / (d0 + d1);
            let s1 = 2.0 * slope[0] - s0;
            let s2 = 2.0 * slope[1] - s1;
            return cubic_hermite_ppoly(x, y, &[s0, s1, s2], true);
        }

        if n == 3 && bc == CubicBcType::Periodic {
            let t = (slope[0] / dx[0] + slope[1] / dx[1]) / (1.0 / dx[0] + 1.0 / dx[1]);
            return cubic_hermite_ppoly(x, y, &[t, t, t], true);
        }

        if bc == CubicBcType::Periodic {
            assert!(
                (y[0] - y[n - 1]).abs() <= 1e-12 * (1.0 + y[0].abs()),
                "CubicSpline(Periodic): y[0] must equal y[n-1]"
            );
            // Condensed (n - 2) x (n - 2) tridiagonal system (`_cubic.py:912-963`).
            let m = n - 2;
            let mut dl = vec![0.0_f64; m];
            let mut d = vec![0.0_f64; m];
            let mut du = vec![0.0_f64; m];
            let mut b1 = vec![0.0_f64; m];
            d[0] = 2.0 * (dx[n - 2] + dx[0]);
            du[0] = dx[n - 2];
            b1[0] = 3.0 * (dx[0] * slope[n - 2] + dx[n - 2] * slope[0]);
            for i in 1..m {
                dl[i] = dx[i];
                d[i] = 2.0 * (dx[i - 1] + dx[i]);
                if i + 1 < m {
                    du[i] = dx[i - 1];
                }
                b1[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
            }
            let a_m1_0 = dx[n - 3];
            let a_m1_m2 = dx[n - 2];
            let a_m1_m1 = 2.0 * (dx[n - 2] + dx[n - 3]);
            let a_m2_m1 = dx[n - 4];
            let a_0_m1 = dx[0];
            let b_last = 3.0 * (dx[n - 2] * slope[n - 3] + dx[n - 3] * slope[n - 2]);

            let mut b2 = vec![0.0_f64; m];
            b2[0] = -a_0_m1;
            b2[m - 1] = -a_m2_m1;

            let s1 = solve_tridiagonal(dl.clone(), d.clone(), du.clone(), b1);
            let s2 = solve_tridiagonal(dl, d, du, b2);
            let s_m1 = (b_last - a_m1_0 * s1[0] - a_m1_m2 * s1[m - 1])
                / (a_m1_m1 + a_m1_0 * s2[0] + a_m1_m2 * s2[m - 1]);
            let mut s = vec![0.0_f64; n];
            for i in 0..m {
                s[i] = s1[i] + s_m1 * s2[i];
            }
            s[n - 2] = s_m1;
            s[n - 1] = s[0];
            return cubic_hermite_ppoly(x, y, &s, true);
        }

        // Standard n x n tridiagonal system (`_cubic.py:894-998`).
        let mut dl = vec![0.0_f64; n];
        let mut d = vec![0.0_f64; n];
        let mut du = vec![0.0_f64; n];
        let mut rhs = vec![0.0_f64; n];

        for i in 1..(n - 1) {
            dl[i] = dx[i];
            d[i] = 2.0 * (dx[i - 1] + dx[i]);
            du[i] = dx[i - 1];
            rhs[i] = 3.0 * (dx[i] * slope[i - 1] + dx[i - 1] * slope[i]);
        }

        match bc {
            CubicBcType::NotAKnot => {
                let d0 = x[2] - x[0];
                d[0] = dx[1];
                du[0] = d0;
                rhs[0] = ((dx[0] + 2.0 * d0) * dx[1] * slope[0] + dx[0] * dx[0] * slope[1]) / d0;

                let dn = x[n - 1] - x[n - 3];
                dl[n - 1] = dn;
                d[n - 1] = dx[n - 3];
                rhs[n - 1] = (dx[n - 2] * dx[n - 2] * slope[n - 3]
                    + (2.0 * dn + dx[n - 2]) * dx[n - 3] * slope[n - 2])
                    / dn;
            }
            CubicBcType::Natural => {
                d[0] = 2.0 * dx[0];
                du[0] = dx[0];
                rhs[0] = 3.0 * (y[1] - y[0]);

                dl[n - 1] = dx[n - 2];
                d[n - 1] = 2.0 * dx[n - 2];
                rhs[n - 1] = 3.0 * (y[n - 1] - y[n - 2]);
            }
            CubicBcType::Clamped(v0, vn) => {
                d[0] = 1.0;
                du[0] = 0.0;
                rhs[0] = v0;

                dl[n - 1] = 0.0;
                d[n - 1] = 1.0;
                rhs[n - 1] = vn;
            }
            CubicBcType::Periodic => unreachable!(),
        }

        let s = solve_tridiagonal(dl, d, du, rhs);
        cubic_hermite_ppoly(x, y, &s, true)
    }
}

// ============================================================================
// PchipInterpolator (Fritsch-Carlson monotone cubic Hermite spline)
// ============================================================================

/// Shape-preserving monotone cubic Hermite interpolator matching
/// `scipy.interpolate.PchipInterpolator`.
pub struct PchipInterpolator;

fn pchip_sign(v: f64) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

fn pchip_edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if pchip_sign(d) != pchip_sign(m0) {
        d = 0.0;
    } else if pchip_sign(m0) != pchip_sign(m1) && d.abs() > 3.0 * m0.abs() {
        d = 3.0 * m0;
    }
    d
}

impl PchipInterpolator {
    /// Fit a monotone `C^1` cubic Hermite interpolant to `(x, y)`.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(x: &[f64], y: &[f64]) -> PPoly {
        let n = x.len();
        assert_eq!(y.len(), n, "PchipInterpolator: x and y lengths must match");
        assert!(n >= 2, "PchipInterpolator requires at least 2 points");
        for w in x.windows(2) {
            assert!(
                w[1] > w[0],
                "PchipInterpolator: x must be strictly increasing"
            );
        }
        let hk: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let mk: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / hk[i]).collect();

        if n == 2 {
            return cubic_hermite_ppoly(x, y, &[mk[0], mk[0]], true);
        }

        let mut dk = vec![0.0_f64; n];
        for i in 1..(n - 1) {
            let m0 = mk[i - 1];
            let m1 = mk[i];
            if m0 == 0.0 || m1 == 0.0 || pchip_sign(m0) != pchip_sign(m1) {
                dk[i] = 0.0;
            } else {
                let w1 = 2.0 * hk[i] + hk[i - 1];
                let w2 = hk[i] + 2.0 * hk[i - 1];
                let whmean = (w1 / m0 + w2 / m1) / (w1 + w2);
                dk[i] = 1.0 / whmean;
            }
        }
        dk[0] = pchip_edge_slope(hk[0], hk[1], mk[0], mk[1]);
        dk[n - 1] = pchip_edge_slope(hk[n - 2], hk[n - 3], mk[n - 2], mk[n - 3]);
        cubic_hermite_ppoly(x, y, &dk, true)
    }
}

// ============================================================================
// BSpline (Cox-de Boor evaluation matching `scipy.interpolate.BSpline`)
// ============================================================================

/// Univariate B-spline in the B-spline basis matching `scipy.interpolate.BSpline`.
#[derive(Clone, Debug)]
pub struct BSpline {
    /// Non-decreasing knot vector `t` of length `>= n + k + 1`.
    pub t: Vec<f64>,
    /// B-spline coefficients `c` of length `n`.
    pub c: Vec<f64>,
    /// Spline degree `k`.
    pub k: usize,
    /// Whether to extrapolate outside `[t[k], t[n]]` (`false` -> `NaN`).
    pub extrapolate: bool,
}

impl BSpline {
    /// Construct a `BSpline` from knots `t`, coefficients `c`, and degree `k`.
    pub fn new(t: Vec<f64>, c: Vec<f64>, k: usize, extrapolate: bool) -> Self {
        let n = c.len();
        assert!(t.len() > n + k, "BSpline: need t.len() >= c.len() + k + 1");
        for w in t.windows(2) {
            assert!(w[1] >= w[0], "BSpline: knots must be non-decreasing");
        }
        Self {
            t,
            c,
            k,
            extrapolate,
        }
    }

    /// Highest degree whose de Boor scratch lives on the stack.
    const STACK_DEGREE: usize = 16;

    /// Run `f` with a `k + 1`-long de Boor scratch buffer (heap-allocated only for `k > 16`).
    #[inline]
    fn with_de_boor_scratch<R>(&self, f: impl FnOnce(&mut [f64]) -> R) -> R {
        let len = self.k + 1;
        if self.k <= Self::STACK_DEGREE {
            let mut buf = [0.0_f64; Self::STACK_DEGREE + 1];
            f(&mut buf[..len])
        } else {
            f(&mut vec![0.0_f64; len])
        }
    }

    /// Evaluate the B-spline at scalar point `x` via de Boor's algorithm.
    pub fn eval_scalar(&self, x: f64) -> f64 {
        self.with_de_boor_scratch(|d| self.eval_scalar_with(x, d))
    }

    /// `eval_scalar` with a caller-provided scratch buffer `d` of length `k + 1`.
    fn eval_scalar_with(&self, x: f64, d: &mut [f64]) -> f64 {
        let k = self.k;
        let n = self.c.len();
        if x.is_nan() {
            return f64::NAN;
        }
        let t_lo = self.t[k];
        let t_hi = self.t[n];
        if !self.extrapolate && (x < t_lo || x > t_hi) {
            return f64::NAN;
        }

        // Find knot span `i` in `k..n` with `t[i] <= x < t[i + 1]` (or last non-empty span).
        let mut i = if x < t_lo {
            let mut idx = k;
            while idx + 1 < n && self.t[idx + 1] == self.t[idx] {
                idx += 1;
            }
            idx
        } else if x >= t_hi {
            let mut idx = n - 1;
            while idx > k && self.t[idx] == t_hi {
                idx -= 1;
            }
            idx
        } else {
            let mut lo = k;
            let mut hi = n;
            while lo + 1 < hi {
                let mid = lo + ((hi - lo) >> 1);
                if self.t[mid] <= x {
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

        // de Boor recursion: d[j] = c[j + i - k] for j = 0..=k.
        for (j, slot) in d.iter_mut().enumerate() {
            *slot = self.c[i + j - k];
        }
        for r in 1..=k {
            for j in (r..=k).rev() {
                let left = self.t[j + i - k];
                let right = self.t[j + 1 + i - r];
                let denom = right - left;
                let alpha = if denom != 0.0 {
                    (x - left) / denom
                } else {
                    0.0
                };
                d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j];
            }
        }
        d[k]
    }

    /// Evaluate the B-spline at every point in `xq`.
    pub fn eval(&self, xq: &[f64]) -> Vec<f64> {
        self.with_de_boor_scratch(|d| xq.iter().map(|&x| self.eval_scalar_with(x, d)).collect())
    }
}

// ============================================================================
// Linear 1D interpolation
// ============================================================================

/// Fast 1D piecewise-linear interpolation matching `scipy.interpolate.interp1d(kind="linear")`.
pub fn interp1d_linear(x: &[f64], y: &[f64], xq: &[f64], extrapolate: bool) -> Vec<f64> {
    let n = x.len();
    assert_eq!(y.len(), n);
    assert!(n >= 2);
    for w in x.windows(2) {
        assert!(w[1] > w[0], "interp1d_linear: x must be strictly ascending");
    }
    let x_min = x[0];
    let x_max = x[n - 1];
    let mut hint = 0usize;
    let mut out = Vec::with_capacity(xq.len());
    for &xv in xq {
        if xv.is_nan() || (!extrapolate && (xv < x_min || xv > x_max)) {
            out.push(f64::NAN);
            continue;
        }
        let idx = find_interval_hint(x, xv, hint);
        hint = idx;
        let t = (xv - x[idx]) / (x[idx + 1] - x[idx]);
        out.push(y[idx] + t * (y[idx + 1] - y[idx]));
    }
    out
}
