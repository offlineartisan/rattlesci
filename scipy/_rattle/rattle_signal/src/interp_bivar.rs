//! Pure-Rust, zero-dependency, zero-`unsafe` bivariate B-spline (`bisplrep`, `bisplev`,
//! `SmoothBivariateSpline`, `LsqBivariateSpline`), legacy `Rbf`, `pchip_interpolate`, and
//! `generate_knots` matching `scipy.interpolate` 1.18.1.

use crate::interpolate::PchipInterpolator;

/// Convenience wrapper matching `scipy.interpolate.pchip_interpolate`.
pub fn pchip_interpolate(xi: &[f64], yi: &[f64], x: &[f64], der: usize) -> Vec<f64> {
    let pp = PchipInterpolator::new(xi, yi);
    if der == 0 {
        pp.eval(x)
    } else {
        pp.eval_deriv(x, der)
    }
}

/// Knot generator matching `scipy.interpolate.generate_knots` for interpolating (`s == 0`) splines.
pub fn generate_knots(x: &[f64], k: usize) -> Vec<Vec<f64>> {
    let n = x.len();
    assert!(n > k, "generate_knots: need len(x) > k");
    let mut t = Vec::with_capacity(n + k + 1);
    for _ in 0..=k {
        t.push(x[0]);
    }
    let n_int = n.saturating_sub(k + 1);
    if k % 2 == 1 {
        let half = (k - 1) / 2;
        for i in 0..n_int {
            t.push(x[i + half + 1]);
        }
    } else {
        let half = k / 2;
        for i in 0..n_int {
            t.push(0.5 * (x[i + half] + x[i + half + 1]));
        }
    }
    for _ in 0..=k {
        t.push(x[n - 1]);
    }
    vec![t]
}

// ============================================================================
// Legacy `scipy.interpolate.Rbf`
// ============================================================================

/// Radial basis kernel family matching `scipy.interpolate.Rbf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegacyRbfFunc {
    Multiquadric,
    Inverse,
    Gaussian,
    Linear,
    Cubic,
    Quintic,
    ThinPlate,
}

/// Radial basis function interpolator matching `scipy.interpolate.Rbf`.
#[derive(Clone, Debug)]
pub struct LegacyRbf {
    pub xi: Vec<Vec<f64>>,
    pub nodes: Vec<f64>,
    pub function: LegacyRbfFunc,
    pub epsilon: f64,
}

fn eval_legacy_rbf_kernel(r: f64, eps: f64, func: LegacyRbfFunc) -> f64 {
    match func {
        LegacyRbfFunc::Multiquadric => {
            let s = r / eps;
            (s * s + 1.0).sqrt()
        }
        LegacyRbfFunc::Inverse => {
            let s = r / eps;
            1.0 / (s * s + 1.0).sqrt()
        }
        LegacyRbfFunc::Gaussian => {
            let s = r / eps;
            (-(s * s)).exp()
        }
        LegacyRbfFunc::Linear => r,
        LegacyRbfFunc::Cubic => r * r * r,
        LegacyRbfFunc::Quintic => {
            let r2 = r * r;
            r2 * r2 * r
        }
        LegacyRbfFunc::ThinPlate => {
            if r == 0.0 {
                0.0
            } else {
                r * r * r.ln()
            }
        }
    }
}

fn solve_linear_system(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        if diag.abs() == 0.0 {
            continue;
        }
        for row in (col + 1)..n {
            let f = a[row * n + col] / diag;
            if f != 0.0 {
                for k in (col + 1)..n {
                    a[row * n + k] -= f * a[col * n + k];
                }
                b[row] -= f * b[col];
            }
        }
    }
    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut s = b[row];
        for k in (row + 1)..n {
            s -= a[row * n + k] * x[k];
        }
        let diag = a[row * n + row];
        x[row] = if diag.abs() == 0.0 { 0.0 } else { s / diag };
    }
    x
}

impl LegacyRbf {
    /// Construct a legacy `Rbf` interpolator from `coords` (`dim` slices each of length `n`) and values `di`.
    pub fn new(
        coords: &[&[f64]],
        di: &[f64],
        function: LegacyRbfFunc,
        epsilon: Option<f64>,
        smooth: f64,
    ) -> Self {
        let dim = coords.len();
        assert!(dim >= 1, "LegacyRbf: need at least 1 coordinate dimension");
        let n = di.len();
        for c in coords {
            assert_eq!(c.len(), n);
        }
        let xi: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..dim).map(|d| coords[d][i]).collect())
            .collect();

        let eps = epsilon.unwrap_or_else(|| {
            let mut prod = 1.0_f64;
            let mut active = 0usize;
            for c in coords {
                let mut mn = f64::INFINITY;
                let mut mx = f64::NEG_INFINITY;
                for &v in *c {
                    if v < mn {
                        mn = v;
                    }
                    if v > mx {
                        mx = v;
                    }
                }
                let span = mx - mn;
                if span > 0.0 {
                    prod *= span;
                    active += 1;
                }
            }
            if active == 0 || n == 0 {
                1.0
            } else {
                (prod / (n as f64)).powf(1.0 / (active as f64))
            }
        });

        let mut mat = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut sq = 0.0_f64;
                for d in 0..dim {
                    let diff = xi[i][d] - xi[j][d];
                    sq += diff * diff;
                }
                let r = sq.sqrt();
                let mut v = eval_legacy_rbf_kernel(r, eps, function);
                if i == j {
                    v -= smooth;
                }
                mat[i * n + j] = v;
            }
        }
        let nodes = solve_linear_system(mat, di.to_vec(), n);
        Self {
            xi,
            nodes,
            function,
            epsilon: eps,
        }
    }

    /// Evaluate at query coordinates `q` (`dim` slices each of length `m`).
    #[allow(clippy::needless_range_loop)]
    pub fn eval(&self, q: &[&[f64]]) -> Vec<f64> {
        let dim = q.len();
        assert_eq!(dim, self.xi[0].len());
        let m = q[0].len();
        let n = self.xi.len();
        let mut out = Vec::with_capacity(m);
        for j in 0..m {
            let mut acc = 0.0_f64;
            for i in 0..n {
                let mut sq = 0.0_f64;
                for d in 0..dim {
                    let diff = q[d][j] - self.xi[i][d];
                    sq += diff * diff;
                }
                acc +=
                    self.nodes[i] * eval_legacy_rbf_kernel(sq.sqrt(), self.epsilon, self.function);
            }
            out.push(acc);
        }
        out
    }
}

// ============================================================================
// Bivariate B-splines: `bisplev`, `bisplrep`, `SmoothBivariateSpline`, `LsqBivariateSpline`
// ============================================================================

/// Bivariate B-spline `(tx, ty, c, kx, ky)` representation matching `scipy.interpolate.bisplrep`.
#[derive(Clone, Debug)]
pub struct BivarTck {
    pub tx: Vec<f64>,
    pub ty: Vec<f64>,
    /// Row-major coefficients of shape `(nx, ny)` where `nx = tx.len() - kx - 1`, `ny = ty.len() - ky - 1`.
    pub c: Vec<f64>,
    pub kx: usize,
    pub ky: usize,
}

fn find_knot_span(t: &[f64], k: usize, n: usize, x: f64) -> usize {
    if x <= t[k] {
        return k;
    }
    if x >= t[n] {
        return n - 1;
    }
    let mut lo = k;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if x < t[mid] {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    lo
}

/// Evaluate all `k + 1` non-zero B-spline basis values (or `der`-th derivatives) at `x` on span `mu`.
fn bspline_basis_deriv(t: &[f64], k: usize, mu: usize, x: f64, der: usize) -> Vec<f64> {
    if der > k {
        return vec![0.0; k + 1];
    }
    let m = k - der;
    let mut b = vec![0.0_f64; k + 1];
    b[0] = 1.0;
    for r in 1..=m {
        let mut saved = 0.0_f64;
        for j in 0..r {
            let left = x - t[mu + 1 + j - r];
            let right = t[mu + 1 + j] - x;
            let denom = right + left;
            let term = if denom != 0.0 { b[j] / denom } else { 0.0 };
            b[j] = saved + right * term;
            saved = left * term;
        }
        b[r] = saved;
    }
    for d in 1..=der {
        let deg = (m + d) as f64;
        let cur_len = m + d;
        let mut next = vec![0.0_f64; k + 1];
        for j in 0..=cur_len {
            let idx = mu + j - cur_len;
            let mut val = 0.0_f64;
            if j > 0 {
                let denom = t[idx + cur_len] - t[idx];
                if denom != 0.0 {
                    val += deg * b[j - 1] / denom;
                }
            }
            if j < cur_len {
                let denom = t[idx + cur_len + 1] - t[idx + 1];
                if denom != 0.0 {
                    val -= deg * b[j] / denom;
                }
            }
            next[j] = val;
        }
        b = next;
    }
    b
}

/// Evaluate a bivariate B-spline on a rectilinear grid `x × y`, returning row-major `(x.len(), y.len())`,
/// matching `scipy.interpolate.bisplev`.
pub fn bisplev(x: &[f64], y: &[f64], tck: &BivarTck, dx: usize, dy: usize) -> Vec<f64> {
    let nx = tck.tx.len() - tck.kx - 1;
    let ny = tck.ty.len() - tck.ky - 1;
    assert_eq!(tck.c.len(), nx * ny);
    let mut out = vec![0.0_f64; x.len() * y.len()];
    let mut y_spans = Vec::with_capacity(y.len());
    let mut y_bases = Vec::with_capacity(y.len());
    for &yv in y {
        let muy = find_knot_span(&tck.ty, tck.ky, ny, yv);
        y_spans.push(muy);
        y_bases.push(bspline_basis_deriv(&tck.ty, tck.ky, muy, yv, dy));
    }
    for (ix, &xv) in x.iter().enumerate() {
        let mux = find_knot_span(&tck.tx, tck.kx, nx, xv);
        let bx = bspline_basis_deriv(&tck.tx, tck.kx, mux, xv, dx);
        for (iy, (&muy, by)) in y_spans.iter().zip(y_bases.iter()).enumerate() {
            let mut sum = 0.0_f64;
            for (jx, &bxv) in bx.iter().enumerate() {
                let rx = mux - tck.kx + jx;
                let mut row_s = 0.0_f64;
                for (jy, &byv) in by.iter().enumerate() {
                    let cy = muy - tck.ky + jy;
                    row_s += tck.c[rx * ny + cy] * byv;
                }
                sum += bxv * row_s;
            }
            out[ix * y.len() + iy] = sum;
        }
    }
    out
}

/// Evaluate a bivariate B-spline at paired query points `(x[i], y[i])` matching `BivariateSpline.ev`.
pub fn bisplev_points(x: &[f64], y: &[f64], tck: &BivarTck, dx: usize, dy: usize) -> Vec<f64> {
    assert_eq!(x.len(), y.len());
    let nx = tck.tx.len() - tck.kx - 1;
    let ny = tck.ty.len() - tck.ky - 1;
    assert_eq!(tck.c.len(), nx * ny);
    let mut out = Vec::with_capacity(x.len());
    for (&xv, &yv) in x.iter().zip(y.iter()) {
        let mux = find_knot_span(&tck.tx, tck.kx, nx, xv);
        let muy = find_knot_span(&tck.ty, tck.ky, ny, yv);
        let bx = bspline_basis_deriv(&tck.tx, tck.kx, mux, xv, dx);
        let by = bspline_basis_deriv(&tck.ty, tck.ky, muy, yv, dy);
        let mut sum = 0.0_f64;
        for (jx, &bxv) in bx.iter().enumerate() {
            let rx = mux - tck.kx + jx;
            let mut row_s = 0.0_f64;
            for (jy, &byv) in by.iter().enumerate() {
                let cy = muy - tck.ky + jy;
                row_s += tck.c[rx * ny + cy] * byv;
            }
            sum += bxv * row_s;
        }
        out.push(sum);
    }
    out
}

fn build_clamped_knots(min_v: f64, max_v: f64, interior: &[f64], k: usize) -> Vec<f64> {
    let mut t = Vec::with_capacity(2 * (k + 1) + interior.len());
    for _ in 0..=k {
        t.push(min_v);
    }
    for &v in interior {
        if v > min_v && v < max_v {
            t.push(v);
        }
    }
    for _ in 0..=k {
        t.push(max_v);
    }
    t
}

/// Fit a weighted least-squares / regularized bivariate B-spline surface `(tx, ty, c, kx, ky)`.
#[allow(clippy::too_many_arguments)]
pub fn bisplrep(
    x: &[f64],
    y: &[f64],
    z: &[f64],
    w: Option<&[f64]>,
    kx: usize,
    ky: usize,
    s: f64,
    tx_interior: Option<&[f64]>,
    ty_interior: Option<&[f64]>,
) -> BivarTck {
    let m = x.len();
    assert_eq!(y.len(), m);
    assert_eq!(z.len(), m);
    if let Some(ws) = w {
        assert_eq!(ws.len(), m);
    }
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&xv, &yv) in x.iter().zip(y.iter()) {
        if xv < xmin {
            xmin = xv;
        }
        if xv > xmax {
            xmax = xv;
        }
        if yv < ymin {
            ymin = yv;
        }
        if yv > ymax {
            ymax = yv;
        }
    }
    let default_int = |lo: f64, hi: f64, n_int: usize| -> Vec<f64> {
        (1..=n_int)
            .map(|i| lo + (hi - lo) * (i as f64) / ((n_int + 1) as f64))
            .collect()
    };
    let auto_n = (((m as f64).sqrt() * 0.5).floor() as usize)
        .saturating_sub(kx)
        .min(6);
    let tx_in = match tx_interior {
        Some(v) => v.to_vec(),
        None => default_int(xmin, xmax, auto_n),
    };
    let ty_in = match ty_interior {
        Some(v) => v.to_vec(),
        None => default_int(ymin, ymax, auto_n),
    };
    let tx = build_clamped_knots(xmin, xmax, &tx_in, kx);
    let ty = build_clamped_knots(ymin, ymax, &ty_in, ky);
    let nx = tx.len() - kx - 1;
    let ny = ty.len() - ky - 1;
    let p = nx * ny;

    // Assemble weighted normal equations (B^T W^2 B + ridge * I) c = B^T W^2 z
    let mut ata = vec![0.0_f64; p * p];
    let mut atb = vec![0.0_f64; p];
    let mut row_entries = Vec::with_capacity((kx + 1) * (ky + 1));

    for i in 0..m {
        let wi = w.map_or(1.0, |ws| ws[i]);
        let w2 = wi * wi;
        let mux = find_knot_span(&tx, kx, nx, x[i]);
        let muy = find_knot_span(&ty, ky, ny, y[i]);
        let bx = bspline_basis_deriv(&tx, kx, mux, x[i], 0);
        let by = bspline_basis_deriv(&ty, ky, muy, y[i], 0);
        row_entries.clear();
        for (jx, &bxv) in bx.iter().enumerate() {
            let rx = mux - kx + jx;
            for (jy, &byv) in by.iter().enumerate() {
                let cy = muy - ky + jy;
                let col = rx * ny + cy;
                let val = bxv * byv;
                if val != 0.0 {
                    row_entries.push((col, val));
                }
            }
        }
        for &(c1, v1) in &row_entries {
            atb[c1] += w2 * v1 * z[i];
            for &(c2, v2) in &row_entries {
                ata[c1 * p + c2] += w2 * v1 * v2;
            }
        }
    }

    // Small smoothness / Tikhonov ridge when `s > 0` or underdetermined
    let ridge = if s > 0.0 {
        (s / (m.max(1) as f64)) * 1e-4
    } else {
        1e-13
    };
    for i in 0..p {
        ata[i * p + i] += ridge;
    }
    let c = solve_linear_system(ata, atb, p);
    BivarTck { tx, ty, c, kx, ky }
}

/// Smooth bivariate B-spline approximation matching `scipy.interpolate.SmoothBivariateSpline`.
#[derive(Clone, Debug)]
pub struct SmoothBivariateSpline {
    pub tck: BivarTck,
}

impl SmoothBivariateSpline {
    pub fn new(
        x: &[f64],
        y: &[f64],
        z: &[f64],
        w: Option<&[f64]>,
        kx: usize,
        ky: usize,
        s: f64,
    ) -> Self {
        Self {
            tck: bisplrep(x, y, z, w, kx, ky, s, None, None),
        }
    }

    pub fn eval_grid(&self, x: &[f64], y: &[f64], dx: usize, dy: usize) -> Vec<f64> {
        bisplev(x, y, &self.tck, dx, dy)
    }

    pub fn ev(&self, x: &[f64], y: &[f64], dx: usize, dy: usize) -> Vec<f64> {
        bisplev_points(x, y, &self.tck, dx, dy)
    }
}

/// Weighted least-squares bivariate B-spline with explicit interior knots matching `scipy.interpolate.LSQBivariateSpline`.
#[derive(Clone, Debug)]
pub struct LsqBivariateSpline {
    pub tck: BivarTck,
}

impl LsqBivariateSpline {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x: &[f64],
        y: &[f64],
        z: &[f64],
        tx_interior: &[f64],
        ty_interior: &[f64],
        w: Option<&[f64]>,
        kx: usize,
        ky: usize,
    ) -> Self {
        Self {
            tck: bisplrep(
                x,
                y,
                z,
                w,
                kx,
                ky,
                0.0,
                Some(tx_interior),
                Some(ty_interior),
            ),
        }
    }

    pub fn eval_grid(&self, x: &[f64], y: &[f64], dx: usize, dy: usize) -> Vec<f64> {
        bisplev(x, y, &self.tck, dx, dy)
    }

    pub fn ev(&self, x: &[f64], y: &[f64], dx: usize, dy: usize) -> Vec<f64> {
        bisplev_points(x, y, &self.tck, dx, dy)
    }
}
