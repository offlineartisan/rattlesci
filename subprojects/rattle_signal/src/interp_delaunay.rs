//! Pure-Rust, zero-dependency, zero-`unsafe` implementation of remaining `scipy.interpolate`
//! routines matching SciPy 1.18.1 semantics:
//!
//! - **1D FITPACK / `(t, c, k)` B-spline API & `UnivariateSpline` family:**
//!   [`Tck`], [`splrep`], [`splev`], [`splint`], [`splder`], [`splantider`], [`spalde`],
//!   [`insert_knot`], [`sproot`], [`make_splrep`], [`make_splprep`], [`UnivariateSpline`],
//!   [`InterpolatedUnivariateSpline`], [`LsqUnivariateSpline`].
//! - **2D Delaunay scattered interpolation:**
//!   [`Delaunay2d`], [`LinearNdInterpolator2d`], [`CloughTocher2dInterpolator`],
//!   [`GriddataMethod`], [`griddata_2d`].
//! - **Spherical grid bivariate spline:**
//!   [`RectSphereBivariateSpline`].

use std::f64::consts::{PI, TAU};

use crate::interpolate::BSpline;

// ============================================================================
// Low-level linear algebra & B-spline basis helpers (Regime B: no `mul_add`)
// ============================================================================

/// Evaluate the `k + 1` non-zero normalized B-splines of degree `k` at `x` for knot span `span`
/// (`t[span] <= x < t[span + 1]`, or edge span for extrapolation).
/// Writes values into `b[0..=k]` corresponding to basis indices `span - k ..= span`.
fn eval_bspline_basis(t: &[f64], k: usize, span: usize, x: f64, b: &mut [f64]) {
    b[0] = 1.0;
    let mut left = [0.0_f64; 16];
    let mut right = [0.0_f64; 16];
    assert!(k < 16, "B-spline degree k must be < 16");
    for j in 1..=k {
        left[j] = x - t[span + 1 - j];
        right[j] = t[span + j] - x;
        let mut saved = 0.0_f64;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom != 0.0 { b[r] / denom } else { 0.0 };
            b[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        b[j] = saved;
    }
}

/// Find knot span index `span` in `k..n` for point `x` on knot vector `t` (`n = t.len() - k - 1`).
fn find_knot_span(t: &[f64], k: usize, n: usize, x: f64) -> usize {
    let t_lo = t[k];
    let t_hi = t[n];
    if x < t_lo {
        let mut idx = k;
        while idx + 1 < n && t[idx + 1] == t[idx] {
            idx += 1;
        }
        return idx;
    }
    if x >= t_hi {
        let mut idx = n - 1;
        while idx > k && t[idx] == t_hi {
            idx -= 1;
        }
        return idx;
    }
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
    lo.min(n - 1)
}

/// Construct `not-a-knot` knot vector of length `x.len() + k + 1` matching SciPy's `_not_a_knot`.
fn not_a_knot_knots(x: &[f64], k: usize) -> Vec<f64> {
    let m = x.len();
    assert!(m > k, "need at least k + 1 data points");
    let mut t = Vec::with_capacity(m + k + 1);
    for _ in 0..=k {
        t.push(x[0]);
    }
    if k % 2 == 1 {
        let k2 = k.div_ceil(2);
        if m > 2 * k2 {
            t.extend_from_slice(&x[k2..m - k2]);
        }
    } else {
        let k2 = k / 2;
        if m > 2 * k2 + 1 {
            for i in k2..(m - 1 - k2) {
                t.push(0.5 * (x[i] + x[i + 1]));
            }
        }
    }
    for _ in 0..=k {
        t.push(x[m - 1]);
    }
    t
}

/// Solve a general dense `n x n` linear system `A X = B` (`B` has `rhs_cols` columns, row-major)
/// via Gaussian elimination with partial pivoting.
fn solve_dense_multi(a_in: &[f64], b_in: &[f64], n: usize, rhs_cols: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for col in 0..n {
        let mut piv_row = col;
        let mut piv_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = row;
            }
        }
        if piv_row != col {
            for j in col..n {
                a.swap(col * n + j, piv_row * n + j);
            }
            for j in 0..rhs_cols {
                b.swap(col * rhs_cols + j, piv_row * rhs_cols + j);
            }
        }
        let diag = a[col * n + col];
        if diag == 0.0 {
            continue;
        }
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            if factor == 0.0 {
                continue;
            }
            a[row * n + col] = 0.0;
            for j in (col + 1)..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            for j in 0..rhs_cols {
                b[row * rhs_cols + j] -= factor * b[col * rhs_cols + j];
            }
        }
    }

    let mut x = vec![0.0_f64; n * rhs_cols];
    for row in (0..n).rev() {
        let diag = a[row * n + row];
        for c in 0..rhs_cols {
            let mut sum = b[row * rhs_cols + c];
            for j in (row + 1)..n {
                sum -= a[row * n + j] * x[j * rhs_cols + c];
            }
            x[row * rhs_cols + c] = if diag != 0.0 { sum / diag } else { 0.0 };
        }
    }
    x
}

/// Solve a banded linear system `A X = B` where `A` is `n x n` with lower bandwidth `kl` and
/// upper bandwidth `ku`, stored as `(kl + ku + 1)` rows per column (or row-major band storage).
/// Here we accept `row_offsets: &[usize]` and `row_vals: &[f64]` (stride `k + 1` per row) for
/// B-spline collocation matrices, using banded Gaussian elimination with partial pivoting.
fn solve_banded_collocation(
    x: &[f64],
    y: &[f64],
    rhs_cols: usize,
    t: &[f64],
    k: usize,
) -> Vec<f64> {
    let n = x.len();
    assert_eq!(t.len(), n + k + 1);
    if k == 0 {
        return y.to_vec();
    }
    // Determine actual lower/upper bandwidths kl, ku.
    let mut kl = 0usize;
    let mut ku = 0usize;
    let mut spans = vec![0usize; n];
    for i in 0..n {
        let sp = find_knot_span(t, k, n, x[i]);
        spans[i] = sp;
        let first_col = sp - k;
        let last_col = sp;
        if first_col < i {
            kl = kl.max(i - first_col);
        }
        if last_col > i {
            ku = ku.max(last_col - i);
        }
    }

    // LAPACK-style row-band storage for LU with partial pivoting:
    // entry `(row, col)` with `col >= row - kl` and `col <= row + kl + ku` is stored at
    // `row * (2 * kl + ku + 1) + (col + kl - row)`.
    let ld = 2 * kl + ku + 1;
    let mut m_band = vec![0.0_f64; n * ld];
    let mut b = y.to_vec();
    let mut basis = [0.0_f64; 16];
    for i in 0..n {
        let sp = spans[i];
        eval_bspline_basis(t, k, sp, x[i], &mut basis[..=k]);
        let first_col = sp - k;
        for (j, &bv) in basis.iter().enumerate().take(k + 1) {
            let c = first_col + j;
            let slot = (c + kl) - i;
            m_band[i * ld + slot] = bv;
        }
    }

    for col in 0..n {
        let max_row = (col + kl).min(n - 1);
        let mut piv_row = col;
        let mut piv_val = m_band[col * ld + kl].abs();
        for row in (col + 1)..=max_row {
            let slot = (col + kl) - row;
            let v = m_band[row * ld + slot].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = row;
            }
        }
        let max_c = (col + kl + ku).min(n - 1);
        if piv_row != col {
            // Swap columns `col..=max_c` between `col` and `piv_row`.
            for c in col..=max_c {
                let s1 = (c + kl) - col;
                let s2 = (c + kl) - piv_row;
                m_band.swap(col * ld + s1, piv_row * ld + s2);
            }
            for rcol in 0..rhs_cols {
                b.swap(col * rhs_cols + rcol, piv_row * rhs_cols + rcol);
            }
        }
        let diag = m_band[col * ld + kl];
        if diag == 0.0 {
            continue;
        }
        for row in (col + 1)..=max_row {
            let sub_slot = (col + kl) - row;
            let factor = m_band[row * ld + sub_slot] / diag;
            if factor == 0.0 {
                continue;
            }
            m_band[row * ld + sub_slot] = 0.0;
            for c in (col + 1)..=max_c {
                let s_piv = (c + kl) - col;
                let s_row = (c + kl) - row;
                let v = m_band[col * ld + s_piv];
                if v != 0.0 {
                    m_band[row * ld + s_row] -= factor * v;
                }
            }
            for rcol in 0..rhs_cols {
                b[row * rhs_cols + rcol] -= factor * b[col * rhs_cols + rcol];
            }
        }
    }

    let mut sol = vec![0.0_f64; n * rhs_cols];
    for row in (0..n).rev() {
        let diag = m_band[row * ld + kl];
        let max_c = (row + kl + ku).min(n - 1);
        for rcol in 0..rhs_cols {
            let mut sum = b[row * rhs_cols + rcol];
            for c in (row + 1)..=max_c {
                let s = (c + kl) - row;
                sum -= m_band[row * ld + s] * sol[c * rhs_cols + rcol];
            }
            sol[row * rhs_cols + rcol] = if diag != 0.0 { sum / diag } else { 0.0 };
        }
    }
    sol
}

/// Apply a Givens rotation to zero `x` using pivot `p`, matching FITPACK's `fpgivs`.
#[inline]
fn givens_params(piv: f64, ww: f64) -> (f64, f64, f64) {
    let store = piv.abs();
    let dd = if store >= ww {
        store * (1.0 + (ww / piv) * (ww / piv)).sqrt()
    } else {
        ww * (1.0 + (piv / ww) * (piv / ww)).sqrt()
    };
    let cos = ww / dd;
    let sin = piv / dd;
    (cos, sin, dd)
}

/// Rotate one sparse row `init_vals` (length `<= r_width`) starting at column `col0` with RHS
/// `rhs_row[0..rhs_cols]` into upper-triangular banded matrix `r_mat` (`nc x r_width`) and `qy`
/// (`nc x rhs_cols`) using a sliding-window Givens sweep (FITPACK `qr_reduce`).
#[allow(clippy::too_many_arguments)]
fn givens_rotate_row(
    r_mat: &mut [f64],
    r_width: usize,
    qy: &mut [f64],
    nc: usize,
    rhs_cols: usize,
    col0: usize,
    init_vals: &[f64],
    rhs_row: &mut [f64],
) {
    assert!(r_width <= 16, "givens_rotate_row: band width must be <= 16");
    let mut win = [0.0_f64; 16];
    let n_init = init_vals.len().min(r_width);
    win[..n_init].copy_from_slice(&init_vals[..n_init]);

    for col in col0..nc {
        let piv = win[0];
        if piv != 0.0 {
            let r_diag = r_mat[col * r_width];
            let (cos, sin, new_diag) = givens_params(piv, r_diag);
            r_mat[col * r_width] = new_diag;
            let rem = (r_width - 1).min(nc - 1 - col);
            for l in 1..=rem {
                let rv = r_mat[col * r_width + l];
                let av = win[l];
                r_mat[col * r_width + l] = cos * rv + sin * av;
                win[l] = -sin * rv + cos * av;
            }
            for c in 0..rhs_cols {
                let yv = qy[col * rhs_cols + c];
                let bv = rhs_row[c];
                qy[col * rhs_cols + c] = cos * yv + sin * bv;
                rhs_row[c] = -sin * yv + cos * bv;
            }
        }
        let mut any_nz = false;
        for l in 0..(r_width - 1) {
            win[l] = win[l + 1];
            if win[l] != 0.0 {
                any_nz = true;
            }
        }
        win[r_width - 1] = 0.0;
        if !any_nz {
            break;
        }
    }
}

/// Back-substitute upper-triangular banded `R c = QY` where `R` is `nc x r_width`.
fn banded_upper_backsub(
    r_mat: &[f64],
    r_width: usize,
    qy: &[f64],
    nc: usize,
    rhs_cols: usize,
) -> Vec<f64> {
    let mut c = vec![0.0_f64; nc * rhs_cols];
    for row in (0..nc).rev() {
        let diag = r_mat[row * r_width];
        let max_l = (r_width - 1).min(nc - 1 - row);
        for col in 0..rhs_cols {
            let mut sum = qy[row * rhs_cols + col];
            for l in 1..=max_l {
                sum -= r_mat[row * r_width + l] * c[(row + l) * rhs_cols + col];
            }
            c[row * rhs_cols + col] = if diag != 0.0 { sum / diag } else { 0.0 };
        }
    }
    c
}

/// Compute weighted B-spline LSQ QR factorization `(R, QY, c, fp, residuals)` for multi-column `y`
/// (`m x rhs_cols`, row-major), matching SciPy's `_lsq_solve_qr`.
fn lsq_solve_qr_multi(
    x: &[f64],
    y: &[f64],
    rhs_cols: usize,
    t: &[f64],
    k: usize,
    w: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let m = x.len();
    let nc = t.len() - k - 1;
    let r_width = k + 1;
    let mut r_mat = vec![0.0_f64; nc * r_width];
    let mut qy = vec![0.0_f64; nc * rhs_cols];
    let mut basis = vec![0.0_f64; k + 1];
    let mut rhs_row = vec![0.0_f64; rhs_cols];

    for i in 0..m {
        let sp = find_knot_span(t, k, nc, x[i]);
        eval_bspline_basis(t, k, sp, x[i], &mut basis);
        let wi = w[i];
        for v in &mut basis {
            *v *= wi;
        }
        for d in 0..rhs_cols {
            rhs_row[d] = wi * y[i * rhs_cols + d];
        }
        givens_rotate_row(
            &mut r_mat,
            r_width,
            &mut qy,
            nc,
            rhs_cols,
            sp - k,
            &basis,
            &mut rhs_row,
        );
    }

    let c = banded_upper_backsub(&r_mat, r_width, &qy, nc, rhs_cols);
    let (fp, residuals) = compute_residuals_multi(x, y, rhs_cols, t, &c, k, w);
    (r_mat, qy, c, fp, residuals)
}

/// Evaluate weighted squared residuals `residuals[i] = sum_d (w[i] * (S_d(x[i]) - y[i, d]))^2`
/// and their total `fp`.
fn compute_residuals_multi(
    x: &[f64],
    y: &[f64],
    rhs_cols: usize,
    t: &[f64],
    c: &[f64],
    k: usize,
    w: &[f64],
) -> (f64, Vec<f64>) {
    let m = x.len();
    let nc = t.len() - k - 1;
    let mut basis = [0.0_f64; 16];
    let mut residuals = vec![0.0_f64; m];
    let mut fp = 0.0_f64;
    for i in 0..m {
        let sp = find_knot_span(t, k, nc, x[i]);
        eval_bspline_basis(t, k, sp, x[i], &mut basis[..=k]);
        let col0 = sp - k;
        let wi = w[i];
        let mut r_sum = 0.0_f64;
        for d in 0..rhs_cols {
            let mut val = 0.0_f64;
            for j in 0..=k {
                val += basis[j] * c[(col0 + j) * rhs_cols + d];
            }
            let diff = wi * (y[i * rhs_cols + d] - val);
            r_sum += diff * diff;
        }
        residuals[i] = r_sum;
        fp += r_sum;
    }
    (fp, residuals)
}

/// FITPACK `fpknot`: choose one new interior knot from `x` in the knot interval with largest
/// residual sum (splitting boundary-coincident data residuals 50/50 across adjacent intervals).
fn fpknot(x: &[f64], t: &[f64], k: usize, residuals: &[f64]) -> Option<f64> {
    let nrint = t.len() - 2 * k - 1;
    let mut fpint = vec![0.0_f64; nrint];
    let mut nrdata = vec![0usize; nrint];
    let mut first_in = vec![0usize; nrint];
    let mut last_in = vec![0usize; nrint];

    let mut j = 0usize;
    for (i, &xi) in x.iter().enumerate() {
        while j + 1 < nrint && xi > t[k + j + 1] {
            j += 1;
        }
        let a = t[k + j];
        let b = t[k + j + 1];
        if xi > a && xi < b {
            fpint[j] += residuals[i];
            if nrdata[j] == 0 {
                first_in[j] = i;
            }
            last_in[j] = i;
            nrdata[j] += 1;
        } else if xi == a {
            if j == 0 {
                fpint[0] += residuals[i];
            } else {
                fpint[j - 1] += 0.5 * residuals[i];
                fpint[j] += 0.5 * residuals[i];
            }
        } else if xi == b {
            if j + 1 == nrint {
                fpint[j] += residuals[i];
            } else {
                fpint[j] += 0.5 * residuals[i];
                fpint[j + 1] += 0.5 * residuals[i];
            }
        }
    }

    let mut best_j = None;
    let mut max_fp = -1.0_f64;
    for jj in 0..nrint {
        if nrdata[jj] > 0 && fpint[jj] > max_fp {
            max_fp = fpint[jj];
            best_j = Some(jj);
        }
    }
    let jj = best_j?;
    let idx = first_in[jj] + nrdata[jj] / 2;
    Some(x[idx])
}

/// Insert a knot into sorted vector `t`.
fn insert_sorted_knot(t: &[f64], new_knot: f64) -> Vec<f64> {
    let pos = t.partition_point(|&v| v < new_knot);
    let mut out = Vec::with_capacity(t.len() + 1);
    out.extend_from_slice(&t[..pos]);
    out.push(new_knot);
    out.extend_from_slice(&t[pos..]);
    out
}

/// FITPACK `fpdisc`: discontinuity jump matrix of the `k`-th derivative of B-splines at internal
/// knots `t[k+1] .. t[n-k-2]`. Returns `(nrint - 1)` rows of width `k + 2` (row-major).
fn disc_matrix(t: &[f64], k: usize) -> Vec<f64> {
    let n = t.len();
    let delta = t[n - k - 1] - t[k];
    let nrint = n - 2 * k - 1;
    let nrows = nrint.saturating_sub(1);
    let width = k + 2;
    let mut matr = vec![0.0_f64; nrows * width];
    let scale = (delta / (nrint as f64)).powi(k as i32);

    for jj in 0..nrows {
        let j = jj + k + 1;
        for ii in 0..width {
            let i = jj + ii;
            let mut prod = 1.0_f64;
            for s in 0..width {
                if i + s != j {
                    prod *= t[j] - t[i + s];
                }
            }
            matr[jj * width + ii] = ((t[i + k + 1] - t[i]) / prod) * scale;
        }
    }
    matr
}

/// FITPACK `fprati`: rational interpolation root step for `r(p) = (u*p + v) / (p + w) = 0`.
fn fprati(p1: f64, f1: f64, p2: f64, f2: f64, p3: f64, f3: f64) -> f64 {
    let h1 = f1 * (f2 - f3);
    let h2 = f2 * (f3 - f1);
    let h3 = f3 * (f1 - f2);
    if p3.is_infinite() {
        -(p2 * h1 + p1 * h2) / h3
    } else {
        -(p1 * p2 * h3 + p2 * p3 * h1 + p1 * p3 * h2) / (p1 * h1 + p2 * h2 + p3 * h3)
    }
}

/// Shared Dierckx smoothing spline core matching SciPy's `_make_splrep_impl` (`_fitpack_repro.py`)
/// for both 1D (`rhs_cols == 1`) and parametric (`rhs_cols > 1`) curves.
fn dierckx_smoothing_fit(
    x: &[f64],
    y: &[f64],
    rhs_cols: usize,
    w: &[f64],
    k: usize,
    s: f64,
) -> (Vec<f64>, Vec<f64>) {
    const TOL: f64 = 0.001;
    const MAXIT: usize = 20;

    let m = x.len();
    let xb = x[0];
    let xe = x[m - 1];
    let nmin = 2 * (k + 1);
    let nmax = m + k + 1;
    let acc = s * TOL;

    // Part 1: adaptive knot placement (`_generate_knots_impl`).
    let mut t = Vec::with_capacity(nmin);
    for _ in 0..=k {
        t.push(xb);
    }
    for _ in 0..=k {
        t.push(xe);
    }

    let mut fp = 0.0_f64;
    let mut nplus = 1usize;

    for _iter in 0..m {
        let fpold = fp;
        let (_r, _qy, _c, fp_cur, mut residuals) = lsq_solve_qr_multi(x, y, rhs_cols, &t, k, w);
        fp = fp_cur;
        let fpms = fp - s;
        if fpms.abs() < acc || fpms < 0.0 {
            break;
        }
        let n = t.len();
        if n == nmin {
            nplus = 1;
        } else {
            let delta = fpold - fp;
            let npl1 = if delta > acc {
                ((nplus as f64) * fpms / delta) as usize
            } else {
                nplus * 2
            };
            nplus = (nplus * 2).min(npl1.max(nplus / 2).max(1));
        }

        let mut hit_max = false;
        for j in 0..nplus {
            let Some(nk) = fpknot(x, &t, k, &residuals) else {
                hit_max = true;
                break;
            };
            t = insert_sorted_knot(&t, nk);
            if t.len() >= nmax {
                t = not_a_knot_knots(x, k);
                hit_max = true;
                break;
            }
            if j + 1 < nplus {
                let (_, _, _, _, new_res) = lsq_solve_qr_multi(x, y, rhs_cols, &t, k, w);
                residuals = new_res;
            }
        }
        if hit_max {
            break;
        }
    }

    // If no internal knots, return LSQ polynomial spline directly.
    if t.len() == nmin {
        let (_, _, c, _, _) = lsq_solve_qr_multi(x, y, rhs_cols, &t, k, w);
        return (t, c);
    }

    // Part 2: determine smoothing parameter `p` via rational interpolation (`root_rati`).
    let nc = t.len() - k - 1;
    let (r_base, qy_base, c_inf, fpinf_raw, _) = lsq_solve_qr_multi(x, y, rhs_cols, &t, k, w);
    let fpinf = fpinf_raw - s;
    if fpinf >= 0.0 {
        return (t, c_inf);
    }

    // f(p = 0): LSQ polynomial with no internal knots.
    let mut t0 = Vec::with_capacity(nmin);
    for _ in 0..=k {
        t0.push(xb);
    }
    for _ in 0..=k {
        t0.push(xe);
    }
    let (_, _, c0, fp0_raw, _) = lsq_solve_qr_multi(x, y, rhs_cols, &t0, k, w);
    let fp0 = fp0_raw - s;
    if fp0 <= 0.0 {
        return (t0, c0);
    }

    let disc = disc_matrix(&t, k);
    let disc_width = k + 2;
    let disc_rows = t.len() - 2 * k - 2;
    let r_base_w = k + 1;

    // Initial p = nc / sum(R[:, 0])
    let mut diag_sum = 0.0_f64;
    for row in 0..nc {
        diag_sum += r_base[row * r_base_w];
    }
    let mut p = if diag_sum != 0.0 {
        (nc as f64) / diag_sum
    } else {
        1.0
    };

    let eval_p = |p_val: f64| -> (f64, Vec<f64>) {
        let mut ab = vec![0.0_f64; nc * disc_width];
        for row in 0..nc {
            for l in 0..r_base_w {
                ab[row * disc_width + l] = r_base[row * r_base_w + l];
            }
        }
        let mut qy = qy_base.clone();
        let inv_p = 1.0 / p_val;
        let mut row_buf = vec![0.0_f64; disc_width];
        let mut rhs_buf = vec![0.0_f64; rhs_cols];
        for jj in 0..disc_rows {
            for l in 0..disc_width {
                row_buf[l] = disc[jj * disc_width + l] * inv_p;
            }
            rhs_buf.fill(0.0);
            givens_rotate_row(
                &mut ab,
                disc_width,
                &mut qy,
                nc,
                rhs_cols,
                jj,
                &row_buf,
                &mut rhs_buf,
            );
        }
        let c = banded_upper_backsub(&ab, disc_width, &qy, nc, rhs_cols);
        let (fp_p, _) = compute_residuals_multi(x, y, rhs_cols, &t, &c, k, w);
        (fp_p - s, c)
    };

    const CON1: f64 = 0.1;
    const CON9: f64 = 0.9;
    const CON4: f64 = 0.04;

    let mut p1 = 0.0_f64;
    let mut f1 = fp0;
    let mut p3 = f64::INFINITY;
    let mut f3 = fpinf;
    let mut ich1 = false;
    let mut ich3 = false;
    let mut best_c = c_inf;

    for _it in 0..MAXIT {
        let p2 = p;
        let (f2, c2) = eval_p(p2);
        best_c = c2;
        if f2.abs() < acc {
            break;
        }
        if !ich3 {
            if f2 - f3 <= acc {
                p3 = p2;
                f3 = f2;
                p = p2 * CON4;
                if p <= p1 {
                    p = p1 * CON9 + p2 * CON1;
                }
                continue;
            } else if f2 < 0.0 {
                ich3 = true;
            }
        }
        if !ich1 {
            if f1 - f2 <= acc {
                p1 = p2;
                f1 = f2;
                p = p2 / CON4;
                if p3.is_finite() && p <= p3 {
                    p = p2 * CON1 + p3 * CON9;
                }
                continue;
            } else if f2 > 0.0 {
                ich1 = true;
            }
        }
        if f1 <= f2 || f2 <= f3 {
            break;
        }
        p = fprati(p1, f1, p2, f2, p3, f3);
        if f2 < 0.0 {
            p3 = p2;
            f3 = f2;
        } else {
            p1 = p2;
            f1 = f2;
        }
    }

    (t, best_c)
}

// ============================================================================
// 1. 1D FITPACK / (t, c, k) Spline API & UnivariateSpline Family
// ============================================================================

/// FITPACK B-spline tuple `(t, c, k)` matching `scipy.interpolate.splrep` / `splev`.
///
/// Following FITPACK convention, `splrep`, `splder`, `splantider`, and `insert_knot` return `c`
/// zero-padded to `t.len()`; evaluation and manipulation routines accept either padded
/// (`c.len() == t.len()`) or unpadded (`c.len() == t.len() - k - 1`) coefficient slices.
#[derive(Clone, Debug)]
pub struct Tck {
    /// Non-decreasing knot vector `t` of length `n + k + 1`.
    pub t: Vec<f64>,
    /// B-spline coefficients (active prefix of length `n = t.len() - k - 1`, optionally zero-padded
    /// to `t.len()`).
    pub c: Vec<f64>,
    /// Spline degree `k`.
    pub k: usize,
}

impl Tck {
    /// Number of active B-spline basis functions `n = t.len() - k - 1`.
    #[inline]
    pub fn num_coeffs(&self) -> usize {
        assert!(
            self.t.len() > self.k + 1,
            "Tck: knot vector too short for degree k"
        );
        let n = self.t.len() - self.k - 1;
        assert!(
            self.c.len() >= n,
            "Tck: need at least t.len() - k - 1 coefficients"
        );
        n
    }

    /// Convert to a [`BSpline`] with `extrapolate = true`.
    pub fn to_bspline(&self) -> BSpline {
        let n = self.num_coeffs();
        BSpline::new(self.t.clone(), self.c[..n].to_vec(), self.k, true)
    }
}

fn pad_tck_coeffs(mut c: Vec<f64>, k: usize) -> Vec<f64> {
    c.resize(c.len() + k + 1, 0.0);
    c
}

/// Find the B-spline representation `(t, c, k)` of a 1D curve matching `scipy.interpolate.splrep`.
///
/// - If `task_knots` is `Some(interior)`, computes the weighted least-squares spline with the
///   given strictly interior knots (`task = -1`).
/// - Otherwise, uses smoothing condition `s` (defaulting to `0.0` if `w` is `None`, or
///   `m - sqrt(2 * m)` if `w` is `Some`, matching SciPy's `splrep`).
/// - For `s == 0.0`, constructs the `not-a-knot` interpolating B-spline via banded collocation.
/// - For `s > 0.0`, runs Dierckx's adaptive knot placement and penalized QR rational iteration.
pub fn splrep(
    x: &[f64],
    y: &[f64],
    w: Option<&[f64]>,
    k: usize,
    s: Option<f64>,
    task_knots: Option<&[f64]>,
) -> Tck {
    let m = x.len();
    assert_eq!(y.len(), m, "splrep: x and y lengths must match");
    assert!(
        (1..=5).contains(&k),
        "splrep: degree k must satisfy 1 <= k <= 5"
    );
    assert!(m > k, "splrep: need m > k data points");
    for win in x.windows(2) {
        assert!(win[1] > win[0], "splrep: x must be strictly increasing");
    }
    let weights: Vec<f64> = match w {
        Some(ws) => {
            assert_eq!(ws.len(), m, "splrep: w length must match x");
            for &wv in ws {
                assert!(wv > 0.0, "splrep: weights must be strictly positive");
            }
            ws.to_vec()
        }
        None => vec![1.0_f64; m],
    };

    if let Some(interior) = task_knots {
        let mut t = Vec::with_capacity(interior.len() + 2 * (k + 1));
        for _ in 0..=k {
            t.push(x[0]);
        }
        for &tk in interior {
            assert!(
                tk > x[0] && tk < x[m - 1],
                "splrep: interior knots must lie strictly inside (x[0], x[m-1])"
            );
            t.push(tk);
        }
        for win in interior.windows(2) {
            assert!(
                win[1] >= win[0],
                "splrep: task_knots must be non-decreasing"
            );
        }
        for _ in 0..=k {
            t.push(x[m - 1]);
        }
        let (_, _, c, _, _) = lsq_solve_qr_multi(x, y, 1, &t, k, &weights);
        return Tck {
            t,
            c: pad_tck_coeffs(c, k),
            k,
        };
    }

    let s_val = match s {
        Some(v) => {
            assert!(v >= 0.0, "splrep: smoothing factor s must be non-negative");
            v
        }
        None => {
            if w.is_some() {
                let mf = m as f64;
                (mf - (2.0 * mf).sqrt()).max(0.0)
            } else {
                0.0
            }
        }
    };

    if s_val == 0.0 {
        let t = not_a_knot_knots(x, k);
        let c = if k == 1 {
            y.to_vec()
        } else {
            solve_banded_collocation(x, y, 1, &t, k)
        };
        return Tck {
            t,
            c: pad_tck_coeffs(c, k),
            k,
        };
    }

    let (t, c) = dierckx_smoothing_fit(x, y, 1, &weights, k, s_val);
    Tck {
        t,
        c: pad_tck_coeffs(c, k),
        k,
    }
}

/// Evaluate a B-spline or its `der`-th derivative at points `x`, matching `scipy.interpolate.splev`.
///
/// Out-of-bounds behavior `ext` outside `[t[k], t[n]]`:
/// - `0`: extrapolate using boundary polynomial segments
/// - `1`: return `0.0`
/// - `2`: return `f64::NAN`
/// - `3`: return boundary value (clamp `x` to `[t[k], t[n]]` for `der == 0`; matches FITPACK for `der > 0`)
pub fn splev(x: &[f64], tck: &Tck, der: usize, ext: usize) -> Vec<f64> {
    assert!(ext <= 3, "splev: ext must be 0, 1, 2, or 3");
    let n = tck.num_coeffs();
    let t_lo = tck.t[tck.k];
    let t_hi = tck.t[n];

    if der > tck.k {
        return x
            .iter()
            .map(|&xv| {
                if xv.is_nan() || ((xv < t_lo || xv > t_hi) && ext == 2) {
                    f64::NAN
                } else {
                    0.0
                }
            })
            .collect();
    }

    let eval_tck = if der == 0 {
        tck.clone()
    } else {
        splder(tck, der)
    };
    let bsp = eval_tck.to_bspline();

    x.iter()
        .map(|&xv| {
            if xv.is_nan() {
                return f64::NAN;
            }
            if xv < t_lo || xv > t_hi {
                match ext {
                    0 => bsp.eval_scalar(xv),
                    1 => 0.0,
                    2 => f64::NAN,
                    3 => {
                        if der == 0 {
                            bsp.eval_scalar(xv.clamp(t_lo, t_hi))
                        } else {
                            // Matches FITPACK `splder` behavior when `der > 0, ext == 3`.
                            bsp.eval_scalar(xv)
                        }
                    }
                    _ => unreachable!(),
                }
            } else {
                bsp.eval_scalar(xv)
            }
        })
        .collect()
}

/// Evaluate the definite integral of a B-spline over `[a, b]`, matching `scipy.interpolate.splint`.
///
/// Consistent with FITPACK `splint`, the spline is treated as zero outside `[t[k], t[n]]`.
pub fn splint(a: f64, b: f64, tck: &Tck) -> f64 {
    if a == b {
        return 0.0;
    }
    let n = tck.num_coeffs();
    let t_lo = tck.t[tck.k];
    let t_hi = tck.t[n];
    let sign = if b < a { -1.0 } else { 1.0 };
    let lo = a.min(b).max(t_lo);
    let hi = a.max(b).min(t_hi);
    if hi <= lo {
        return 0.0;
    }
    let anti = splantider(tck, 1);
    let bsp = anti.to_bspline();
    sign * (bsp.eval_scalar(hi) - bsp.eval_scalar(lo))
}

/// Compute the B-spline representation of the `n`-th derivative of `tck`, matching
/// `scipy.interpolate.splder`.
pub fn splder(tck: &Tck, n: usize) -> Tck {
    assert!(
        n <= tck.k,
        "splder: derivative order n ({n}) must be <= spline degree k ({})",
        tck.k
    );
    let active = tck.num_coeffs();
    let mut t = tck.t.clone();
    let mut c = tck.c[..active].to_vec();
    let mut k = tck.k;

    for _ in 0..n {
        let m = c.len();
        assert!(m >= 2, "splder: too few coefficients");
        let mut new_c = Vec::with_capacity(m - 1);
        for i in 0..(m - 1) {
            let dt = t[i + k + 1] - t[i + 1];
            assert!(
                dt != 0.0,
                "splder: spline has internal repeated knots and is not differentiable"
            );
            new_c.push((c[i + 1] - c[i]) * (k as f64) / dt);
        }
        t = t[1..t.len() - 1].to_vec();
        c = new_c;
        k -= 1;
    }

    Tck {
        t,
        c: pad_tck_coeffs(c, k),
        k,
    }
}

/// Compute the B-spline representation of the `n`-th antiderivative of `tck`, matching
/// `scipy.interpolate.splantider`.
pub fn splantider(tck: &Tck, n: usize) -> Tck {
    let active = tck.num_coeffs();
    let mut t = tck.t.clone();
    let mut c = tck.c[..active].to_vec();
    let mut k = tck.k;

    for _ in 0..n {
        let m = c.len();
        let mut new_c = Vec::with_capacity(m + 1);
        new_c.push(0.0_f64);
        let inv_kp1 = 1.0 / ((k + 1) as f64);
        let mut acc = 0.0_f64;
        for i in 0..m {
            let dt = t[i + k + 1] - t[i];
            acc += c[i] * dt;
            new_c.push(acc * inv_kp1);
        }
        let mut new_t = Vec::with_capacity(t.len() + 2);
        new_t.push(t[0]);
        new_t.extend_from_slice(&t);
        new_t.push(t[t.len() - 1]);
        t = new_t;
        c = new_c;
        k += 1;
    }

    // FITPACK pads splantider trailing slots with `c_last` (ignored by evaluation); keeping
    // `c_last` in the first padding slot matches SciPy's `splantider` exact array contents!
    let last_val = c.last().copied().unwrap_or(0.0);
    let pad_len = t.len() - c.len();
    if n > 0 {
        c.resize(c.len() + pad_len, last_val);
    } else {
        c = pad_tck_coeffs(c, k);
    }

    Tck { t, c, k }
}

/// Evaluate a B-spline and all derivatives `0..=k` at a specific knot span `span` (helper used by
/// [`spalde`] and [`sproot`]).
fn eval_all_derivs_in_span(t: &[f64], c: &[f64], k: usize, span: usize, x: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; k + 1];
    // Maintain local de Boor coefficients for each derivative order r = 0..=k.
    // On span `span`, only coefficients `c[span - k ..= span]` participate.
    let mut cur_c = vec![0.0_f64; k + 1];
    for j in 0..=k {
        cur_c[j] = c[span - k + j];
    }

    // Evaluate degree-(k - r) B-spline at `x` on the same knot span `span`.
    let mut basis = [0.0_f64; 16];
    for (r, out_slot) in out.iter_mut().enumerate().take(k + 1) {
        let deg = k - r;
        eval_bspline_basis(t, deg, span, x, &mut basis[..=deg]);
        let mut val = 0.0_f64;
        for j in 0..=deg {
            val += basis[j] * cur_c[j];
        }
        *out_slot = val;
        if r < k {
            // Differentiate local coefficients for degree `deg` -> `deg - 1`:
            // Basis `j` (0..=deg-1) corresponds to global index `span - deg + 1 + j`.
            // Its derivative coeff is `deg * (cur_c[j + 1] - cur_c[j]) / (t[idx + deg] - t[idx])`.
            let mut next_c = vec![0.0_f64; deg];
            for j in 0..deg {
                let g_idx = span - deg + 1 + j;
                let dt = t[g_idx + deg] - t[g_idx];
                next_c[j] = if dt != 0.0 {
                    (deg as f64) * (cur_c[j + 1] - cur_c[j]) / dt
                } else {
                    0.0
                };
            }
            cur_c = next_c;
        }
    }
    out
}

/// Evaluate a B-spline and all its derivatives `0..=k` at scalar `x`, matching
/// `scipy.interpolate.spalde`.
pub fn spalde(x: f64, tck: &Tck) -> Vec<f64> {
    let n = tck.num_coeffs();
    let span = find_knot_span(&tck.t, tck.k, n, x);
    eval_all_derivs_in_span(&tck.t, &tck.c[..n], tck.k, span, x)
}

/// Insert a new knot at `x` with multiplicity `m` via Boehm's algorithm, matching
/// `scipy.interpolate.insert`.
pub fn insert_knot(x: f64, tck: &Tck, m: usize) -> Tck {
    let k = tck.k;
    let active = tck.num_coeffs();
    let mut t = tck.t.clone();
    let mut c = tck.c[..active].to_vec();

    if m == 0 {
        return Tck {
            t,
            c: pad_tck_coeffs(c, k),
            k,
        };
    }

    let t_lo = t[k];
    let t_hi = t[active];
    assert!(
        x >= t_lo && x <= t_hi,
        "insert_knot: x ({x}) must lie in [t[k], t[n]] ([{t_lo}, {t_hi}])"
    );

    for _ in 0..m {
        let n = c.len();
        // Find knot interval index `l` with `t[l] <= x < t[l + 1]` (or last non-empty span at `t_hi`).
        let l = if x >= t[n] {
            let mut idx = n - 1;
            while idx > k && t[idx] == t[n] {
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

        let mut new_c = vec![0.0_f64; n + 1];
        for j in 0..=n {
            if j <= l - k {
                new_c[j] = c[j];
            } else if j <= l {
                let denom = t[j + k] - t[j];
                let alpha = if denom != 0.0 {
                    (x - t[j]) / denom
                } else {
                    0.0
                };
                new_c[j] = (1.0 - alpha) * c[j - 1] + alpha * c[j];
            } else {
                new_c[j] = c[j - 1];
            }
        }

        let mut new_t = Vec::with_capacity(t.len() + 1);
        new_t.extend_from_slice(&t[..=l]);
        new_t.push(x);
        new_t.extend_from_slice(&t[l + 1..]);

        t = new_t;
        c = new_c;
    }

    Tck {
        t,
        c: pad_tck_coeffs(c, k),
        k,
    }
}

/// Find real roots of `a*u^3 + b*u^2 + c*u + d = 0` inside `[0, h]`, polished with Newton steps.
fn cubic_roots_on_interval(a: f64, b: f64, c: f64, d: f64, h: f64) -> Vec<f64> {
    let scale = a.abs() * h * h * h + b.abs() * h * h + c.abs() * h + d.abs();
    if scale == 0.0 {
        return Vec::new();
    }
    let eps = 1e-13 * scale;
    let mut cands = Vec::with_capacity(4);

    if a.abs() * h * h * h <= 1e-14 * scale {
        // Quadratic or linear: b*u^2 + c*u + d = 0
        if b.abs() * h * h <= 1e-14 * scale {
            if c.abs() * h > 1e-14 * scale {
                cands.push(-d / c);
            }
        } else {
            let disc = c * c - 4.0 * b * d;
            if disc >= -1e-14 * (c * c + (b * d).abs()) {
                let s = disc.max(0.0).sqrt();
                let q = -0.5 * (c + if c >= 0.0 { s } else { -s });
                if q != 0.0 {
                    cands.push(q / b);
                    cands.push(d / q);
                } else {
                    cands.push(-c / (2.0 * b));
                }
            }
        }
    } else {
        // Depressed cubic: substitute u = z - b / (3a) -> z^3 + p*z + q = 0
        let inv_a = 1.0 / a;
        let b1 = b * inv_a;
        let c1 = c * inv_a;
        let d1 = d * inv_a;
        let shift = b1 / 3.0;
        let p = c1 - b1 * b1 / 3.0;
        let q = (2.0 * b1 * b1 * b1) / 27.0 - (b1 * c1) / 3.0 + d1;
        let disc = 0.25 * q * q + (p * p * p) / 27.0;

        if disc > 1e-15 * (q * q + p.abs().powi(3)) {
            let sqrt_d = disc.sqrt();
            let u_term = (-0.5 * q + sqrt_d).cbrt();
            let v_term = (-0.5 * q - sqrt_d).cbrt();
            cands.push(u_term + v_term - shift);
        } else if p < 0.0 {
            // Three real roots (trigonometric solution)
            let r = 2.0 * (-p / 3.0).sqrt();
            let cos_arg = ((3.0 * q) / (2.0 * p) * (-3.0 / p).sqrt()).clamp(-1.0, 1.0);
            let theta = cos_arg.acos() / 3.0;
            cands.push(r * theta.cos() - shift);
            cands.push(r * (theta - TAU / 3.0).cos() - shift);
            cands.push(r * (theta - 2.0 * TAU / 3.0).cos() - shift);
        } else {
            cands.push((-q).cbrt() - shift);
        }
    }

    let mut roots = Vec::new();
    let tol_bound = 1e-11 * h;
    for mut u in cands {
        if !u.is_finite() || u < -tol_bound || u > h + tol_bound {
            continue;
        }
        // Polish with up to 4 safeguarded Newton steps
        for _ in 0..4 {
            let f = ((a * u + b) * u + c) * u + d;
            let df = (3.0 * a * u + 2.0 * b) * u + c;
            if df.abs() > 1e-15 * scale / h {
                let step = f / df;
                let u_next = u - step;
                if u_next >= -tol_bound && u_next <= h + tol_bound {
                    u = u_next;
                }
                if step.abs() <= 1e-15 * h {
                    break;
                }
            } else {
                break;
            }
        }
        let u_clamped = u.clamp(0.0, h);
        let f_final = ((a * u_clamped + b) * u_clamped + c) * u_clamped + d;
        if f_final.abs() <= 1e-8 * scale + eps {
            roots.push(u_clamped);
        }
    }
    roots
}

/// Find all real roots of a cubic (`k = 3`) B-spline on `[t[3], t[n]]`, matching
/// `scipy.interpolate.sproot`.
pub fn sproot(tck: &Tck) -> Vec<f64> {
    assert_eq!(
        tck.k, 3,
        "sproot: only cubic splines (k == 3) are supported"
    );
    assert!(
        tck.t.len() >= 8,
        "sproot: cubic spline requires at least 8 knots"
    );
    let n = tck.num_coeffs();
    let mut raw_roots = Vec::new();

    for j in 3..n {
        let xl = tck.t[j];
        let xr = tck.t[j + 1];
        let h = xr - xl;
        if h <= 0.0 {
            continue;
        }
        let d = eval_all_derivs_in_span(&tck.t, &tck.c[..n], 3, j, xl);
        let a = d[3] / 6.0;
        let b = d[2] / 2.0;
        let c = d[1];
        let d0 = d[0];
        for u in cubic_roots_on_interval(a, b, c, d0, h) {
            raw_roots.push(xl + u);
        }
    }

    raw_roots.sort_by(f64::total_cmp);
    let mut roots: Vec<f64> = Vec::with_capacity(raw_roots.len());
    for r in raw_roots {
        if let Some(&prev) = roots.last()
            && (r - prev).abs() <= 1e-11 * (1.0 + prev.abs().max(r.abs()))
        {
            continue;
        }
        roots.push(r);
    }
    roots
}

/// Construct a smoothing or interpolating univariate [`BSpline`], matching
/// `scipy.interpolate.make_splrep`.
pub fn make_splrep(x: &[f64], y: &[f64], w: Option<&[f64]>, k: usize, s: f64) -> BSpline {
    let m = x.len();
    assert_eq!(y.len(), m, "make_splrep: x and y lengths must match");
    assert!(
        (1..=5).contains(&k),
        "make_splrep: degree k must satisfy 1 <= k <= 5"
    );
    assert!(m > k, "make_splrep: need m > k data points");
    assert!(s >= 0.0, "make_splrep: s must be non-negative");
    for win in x.windows(2) {
        assert!(
            win[1] > win[0],
            "make_splrep: x must be strictly increasing"
        );
    }

    if s == 0.0 {
        let t = not_a_knot_knots(x, k);
        let c = if k == 1 {
            y.to_vec()
        } else {
            solve_banded_collocation(x, y, 1, &t, k)
        };
        return BSpline::new(t, c, k, true);
    }

    let weights: Vec<f64> = match w {
        Some(ws) => {
            assert_eq!(ws.len(), m, "make_splrep: w length must match x");
            for &wv in ws {
                assert!(wv > 0.0, "make_splrep: weights must be strictly positive");
            }
            ws.to_vec()
        }
        None => vec![1.0_f64; m],
    };
    let (t, c) = dierckx_smoothing_fit(x, y, 1, &weights, k, s);
    BSpline::new(t, c, k, true)
}

/// Construct a smoothing or interpolating parametric B-spline curve and its chord-length
/// parameterization `u`, matching `scipy.interpolate.make_splprep`.
///
/// `coords` is a slice of `D` coordinate arrays, each of length `m`. Returns `(splines, u)` where
/// `splines.len() == D` share the same knot vector and `u` has length `m` with `u[0] = 0.0` and
/// `u[m - 1] = 1.0`.
pub fn make_splprep(
    coords: &[&[f64]],
    w: Option<&[f64]>,
    k: usize,
    s: f64,
) -> (Vec<BSpline>, Vec<f64>) {
    let ndim = coords.len();
    assert!(
        ndim >= 1,
        "make_splprep: need at least 1 coordinate dimension"
    );
    let m = coords[0].len();
    for dim in coords {
        assert_eq!(
            dim.len(),
            m,
            "make_splprep: all coordinate arrays must have the same length"
        );
    }
    assert!(
        (1..=5).contains(&k),
        "make_splprep: degree k must satisfy 1 <= k <= 5"
    );
    assert!(m > k, "make_splprep: need m > k points");
    assert!(s >= 0.0, "make_splprep: s must be non-negative");

    // Chord-length parameterization u[0]=0, u[i]=cumsum(dist)/total.
    let mut u = vec![0.0_f64; m];
    let mut cum = 0.0_f64;
    for i in 1..m {
        let mut dist2 = 0.0_f64;
        for dim in coords {
            let diff = dim[i] - dim[i - 1];
            dist2 += diff * diff;
        }
        cum += dist2.sqrt();
        u[i] = cum;
    }
    assert!(
        cum > 0.0,
        "make_splprep: total curve length must be positive"
    );
    for val in &mut u {
        *val /= cum;
    }
    u[m - 1] = 1.0;

    // Pack coords as row-major `m x ndim`.
    let mut y_mat = vec![0.0_f64; m * ndim];
    for i in 0..m {
        for d in 0..ndim {
            y_mat[i * ndim + d] = coords[d][i];
        }
    }

    let (t, c_mat) = if s == 0.0 {
        let t = not_a_knot_knots(&u, k);
        let c_mat = if k == 1 {
            y_mat
        } else {
            solve_banded_collocation(&u, &y_mat, ndim, &t, k)
        };
        (t, c_mat)
    } else {
        let weights: Vec<f64> = match w {
            Some(ws) => {
                assert_eq!(ws.len(), m, "make_splprep: w length must match point count");
                for &wv in ws {
                    assert!(wv > 0.0, "make_splprep: weights must be strictly positive");
                }
                ws.to_vec()
            }
            None => vec![1.0_f64; m],
        };
        dierckx_smoothing_fit(&u, &y_mat, ndim, &weights, k, s)
    };

    let nc = t.len() - k - 1;
    let mut splines = Vec::with_capacity(ndim);
    for d in 0..ndim {
        let mut cd = Vec::with_capacity(nc);
        for row in 0..nc {
            cd.push(c_mat[row * ndim + d]);
        }
        splines.push(BSpline::new(t.clone(), cd, k, true));
    }
    (splines, u)
}

/// 1D smoothing spline wrapper matching `scipy.interpolate.UnivariateSpline`.
#[derive(Clone, Debug)]
pub struct UnivariateSpline {
    tck: Tck,
    ext: usize,
}

impl UnivariateSpline {
    /// Fit a smoothing spline to `(x, y)` with optional weights `w`, degree `k`, smoothing `s`,
    /// and extrapolation mode `ext` (`0..=3`).
    pub fn new(
        x: &[f64],
        y: &[f64],
        w: Option<&[f64]>,
        k: usize,
        s: Option<f64>,
        ext: usize,
    ) -> Self {
        assert!(ext <= 3, "UnivariateSpline: ext must be 0..=3");
        // Note: SciPy's UnivariateSpline defaults s = len(x) when s is None (even if w is None).
        let eff_s = match s {
            Some(v) => Some(v),
            None => Some(x.len() as f64),
        };
        let tck = splrep(x, y, w, k, eff_s, None);
        Self { tck, ext }
    }

    /// Wrap an existing [`Tck`] with extrapolation mode `ext`.
    pub fn from_tck(tck: Tck, ext: usize) -> Self {
        assert!(ext <= 3, "UnivariateSpline: ext must be 0..=3");
        Self { tck, ext }
    }

    /// Evaluate the spline at query points `x`.
    pub fn eval(&self, x: &[f64]) -> Vec<f64> {
        splev(x, &self.tck, 0, self.ext)
    }

    /// Evaluate the `nu`-th derivative at query points `x`.
    pub fn eval_deriv(&self, x: &[f64], nu: usize) -> Vec<f64> {
        splev(x, &self.tck, nu, self.ext)
    }

    /// Definite integral over `[a, b]`.
    pub fn integral(&self, a: f64, b: f64) -> f64 {
        splint(a, b, &self.tck)
    }

    /// Return a new [`UnivariateSpline`] representing the `n`-th derivative.
    pub fn derivative(&self, n: usize) -> UnivariateSpline {
        let new_ext = if self.ext == 3 && n > 0 { 1 } else { self.ext };
        UnivariateSpline {
            tck: splder(&self.tck, n),
            ext: new_ext,
        }
    }

    /// Return a new [`UnivariateSpline`] representing the `n`-th antiderivative.
    pub fn antiderivative(&self, n: usize) -> UnivariateSpline {
        UnivariateSpline {
            tck: splantider(&self.tck, n),
            ext: self.ext,
        }
    }

    /// Real roots of a cubic (`k == 3`) spline on `[t[3], t[n]]`.
    pub fn roots(&self) -> Vec<f64> {
        sproot(&self.tck)
    }

    /// Return the positions of interior and boundary knots `t[k..=n]`.
    pub fn get_knots(&self) -> Vec<f64> {
        let n = self.tck.num_coeffs();
        self.tck.t[self.tck.k..=n].to_vec()
    }

    /// Return active spline coefficients `c[..n]`.
    pub fn get_coeffs(&self) -> Vec<f64> {
        let n = self.tck.num_coeffs();
        self.tck.c[..n].to_vec()
    }

    /// Access the underlying [`Tck`].
    pub fn tck(&self) -> &Tck {
        &self.tck
    }
}

/// 1D interpolating spline wrapper (`s = 0`) matching
/// `scipy.interpolate.InterpolatedUnivariateSpline`.
#[derive(Clone, Debug)]
pub struct InterpolatedUnivariateSpline {
    inner: UnivariateSpline,
}

impl InterpolatedUnivariateSpline {
    /// Fit an interpolating spline (`s = 0`) to `(x, y)`.
    pub fn new(x: &[f64], y: &[f64], w: Option<&[f64]>, k: usize, ext: usize) -> Self {
        assert!(ext <= 3, "InterpolatedUnivariateSpline: ext must be 0..=3");
        let tck = splrep(x, y, w, k, Some(0.0), None);
        Self {
            inner: UnivariateSpline::from_tck(tck, ext),
        }
    }

    /// Evaluate the spline at query points `x`.
    pub fn eval(&self, x: &[f64]) -> Vec<f64> {
        self.inner.eval(x)
    }

    /// Evaluate the `nu`-th derivative at query points `x`.
    pub fn eval_deriv(&self, x: &[f64], nu: usize) -> Vec<f64> {
        self.inner.eval_deriv(x, nu)
    }

    /// Definite integral over `[a, b]`.
    pub fn integral(&self, a: f64, b: f64) -> f64 {
        self.inner.integral(a, b)
    }

    /// Return the `n`-th derivative spline.
    pub fn derivative(&self, n: usize) -> UnivariateSpline {
        self.inner.derivative(n)
    }

    /// Return the `n`-th antiderivative spline.
    pub fn antiderivative(&self, n: usize) -> UnivariateSpline {
        self.inner.antiderivative(n)
    }

    /// Real roots of a cubic (`k == 3`) spline.
    pub fn roots(&self) -> Vec<f64> {
        self.inner.roots()
    }

    /// Return knots `t[k..=n]`.
    pub fn get_knots(&self) -> Vec<f64> {
        self.inner.get_knots()
    }

    /// Return active spline coefficients `c[..n]`.
    pub fn get_coeffs(&self) -> Vec<f64> {
        self.inner.get_coeffs()
    }

    /// Access the underlying [`Tck`].
    pub fn tck(&self) -> &Tck {
        self.inner.tck()
    }
}

/// 1D explicit-knot weighted least-squares spline wrapper matching
/// `scipy.interpolate.LSQUnivariateSpline`.
#[derive(Clone, Debug)]
pub struct LsqUnivariateSpline {
    inner: UnivariateSpline,
}

impl LsqUnivariateSpline {
    /// Fit a weighted least-squares spline to `(x, y)` with explicit interior knots `t`.
    pub fn new(x: &[f64], y: &[f64], t: &[f64], w: Option<&[f64]>, k: usize, ext: usize) -> Self {
        assert!(ext <= 3, "LsqUnivariateSpline: ext must be 0..=3");
        let tck = splrep(x, y, w, k, None, Some(t));
        Self {
            inner: UnivariateSpline::from_tck(tck, ext),
        }
    }

    /// Evaluate the spline at query points `x`.
    pub fn eval(&self, x: &[f64]) -> Vec<f64> {
        self.inner.eval(x)
    }

    /// Evaluate the `nu`-th derivative at query points `x`.
    pub fn eval_deriv(&self, x: &[f64], nu: usize) -> Vec<f64> {
        self.inner.eval_deriv(x, nu)
    }

    /// Definite integral over `[a, b]`.
    pub fn integral(&self, a: f64, b: f64) -> f64 {
        self.inner.integral(a, b)
    }

    /// Return the `n`-th derivative spline.
    pub fn derivative(&self, n: usize) -> UnivariateSpline {
        self.inner.derivative(n)
    }

    /// Return the `n`-th antiderivative spline.
    pub fn antiderivative(&self, n: usize) -> UnivariateSpline {
        self.inner.antiderivative(n)
    }

    /// Real roots of a cubic (`k == 3`) spline.
    pub fn roots(&self) -> Vec<f64> {
        self.inner.roots()
    }

    /// Return knots `t[k..=n]`.
    pub fn get_knots(&self) -> Vec<f64> {
        self.inner.get_knots()
    }

    /// Return active spline coefficients `c[..n]`.
    pub fn get_coeffs(&self) -> Vec<f64> {
        self.inner.get_coeffs()
    }

    /// Access the underlying [`Tck`].
    pub fn tck(&self) -> &Tck {
        self.inner.tck()
    }
}

// ============================================================================
// 2. Exact Shewchuk Geometric Predicates (orient2d / incircle, no `mul_add`)
// ============================================================================

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let b_virt = x - a;
    let a_virt = x - b_virt;
    let b_round = b - b_virt;
    let a_round = a - a_virt;
    (x, a_round + b_round)
}

#[inline]
fn two_diff(a: f64, b: f64) -> (f64, f64) {
    let x = a - b;
    let b_virt = a - x;
    let a_virt = x + b_virt;
    let b_round = b_virt - b;
    let a_round = a - a_virt;
    (x, a_round + b_round)
}

#[inline]
fn split_f64(a: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0; // 2^27 + 1
    let c = SPLITTER * a;
    let a_big = c - a;
    let a_hi = c - a_big;
    let a_lo = a - a_hi;
    (a_hi, a_lo)
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    let (a_hi, a_lo) = split_f64(a);
    let (b_hi, b_lo) = split_f64(b);
    let err1 = x - (a_hi * b_hi);
    let err2 = err1 - (a_lo * b_hi);
    let err3 = err2 - (a_hi * b_lo);
    let y = (a_lo * b_lo) - err3;
    (x, y)
}

fn grow_expansion(e: &[f64], b: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(e.len() + 1);
    let mut q = b;
    for &en in e {
        let (q_new, hh) = two_sum(q, en);
        q = q_new;
        if hh != 0.0 {
            h.push(hh);
        }
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
    h
}

fn expansion_sum(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut h = e.to_vec();
    for &fn_val in f {
        h = grow_expansion(&h, fn_val);
    }
    h
}

fn scale_expansion(e: &[f64], b: f64) -> Vec<f64> {
    let mut h = Vec::with_capacity(e.len() * 2);
    if e.is_empty() || b == 0.0 {
        h.push(0.0);
        return h;
    }
    let (mut q, hh) = two_prod(e[0], b);
    if hh != 0.0 {
        h.push(hh);
    }
    for &en in &e[1..] {
        let (prod, prod_err) = two_prod(en, b);
        let (sum1, hh1) = two_sum(q, prod_err);
        if hh1 != 0.0 {
            h.push(hh1);
        }
        let (sum2, hh2) = two_sum(prod, sum1);
        q = sum2;
        if hh2 != 0.0 {
            h.push(hh2);
        }
    }
    if q != 0.0 || h.is_empty() {
        h.push(q);
    }
    h
}

fn expansion_neg(e: &[f64]) -> Vec<f64> {
    e.iter().map(|&v| -v).collect()
}

fn expansion_sign(e: &[f64]) -> f64 {
    for &v in e.iter().rev() {
        if v != 0.0 {
            return v;
        }
    }
    0.0
}

/// Exact product of two two-term differences `(a1 - a2) * (b1 - b2)` as an expansion.
fn diff_prod_exp(a1: f64, a2: f64, b1: f64, b2: f64) -> Vec<f64> {
    let (da, da_e) = two_diff(a1, a2);
    let (db, db_e) = two_diff(b1, b2);
    let (p0, e0) = two_prod(da, db);
    let mut exp = vec![e0, p0];
    if da_e != 0.0 {
        let (p1, e1) = two_prod(da_e, db);
        exp = expansion_sum(&exp, &[e1, p1]);
    }
    if db_e != 0.0 {
        let (p2, e2) = two_prod(da, db_e);
        exp = expansion_sum(&exp, &[e2, p2]);
    }
    if da_e != 0.0 && db_e != 0.0 {
        let (p3, e3) = two_prod(da_e, db_e);
        exp = expansion_sum(&exp, &[e3, p3]);
    }
    exp
}

/// Exact 2x2 determinant `(a - c) x (b - c)`: positive iff `(a, b, c)` is counter-clockwise.
fn orient2d(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2]) -> f64 {
    let detleft = (pa[0] - pc[0]) * (pb[1] - pc[1]);
    let detright = (pa[1] - pc[1]) * (pb[0] - pc[0]);
    let det = detleft - detright;
    let detsum = detleft.abs() + detright.abs();
    // Shewchuk error bound: (3 + 16 * eps) * eps ~= 3.3306690738754716e-16
    if det.abs() >= 3.330_669_073_875_471_6e-16 * detsum {
        return det;
    }
    let left_e = diff_prod_exp(pa[0], pc[0], pb[1], pc[1]);
    let right_e = diff_prod_exp(pa[1], pc[1], pb[0], pc[0]);
    let diff = expansion_sum(&left_e, &expansion_neg(&right_e));
    expansion_sign(&diff)
}

/// Exact 4x4 incircle predicate: for CCW triangle `(pa, pb, pc)`, returns `> 0` iff `pd` lies
/// strictly inside the circumcircle of `(pa, pb, pc)`.
fn incircle(pa: [f64; 2], pb: [f64; 2], pc: [f64; 2], pd: [f64; 2]) -> f64 {
    let adx = pa[0] - pd[0];
    let bdx = pb[0] - pd[0];
    let cdx = pc[0] - pd[0];
    let ady = pa[1] - pd[1];
    let bdy = pb[1] - pd[1];
    let cdy = pc[1] - pd[1];

    let bdxcdy = bdx * cdy;
    let cdxbdy = cdx * bdy;
    let alift = adx * adx + ady * ady;

    let cdxady = cdx * ady;
    let adxcdy = adx * cdy;
    let blift = bdx * bdx + bdy * bdy;

    let adxbdy = adx * bdy;
    let bdxady = bdx * ady;
    let clift = cdx * cdx + cdy * cdy;

    let det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
    let permanent = (bdxcdy.abs() + cdxbdy.abs()) * alift
        + (cdxady.abs() + adxcdy.abs()) * blift
        + (adxbdy.abs() + bdxady.abs()) * clift;
    // Shewchuk error bound: (10 + 96 * eps) * eps ~= 1.1102230246251565e-15
    if det.abs() > 1.110_223_024_625_156_5e-15 * permanent {
        return det;
    }

    // Full exact expansion fallback:
    let adx_e = two_diff(pa[0], pd[0]);
    let ady_e = two_diff(pa[1], pd[1]);
    let bdx_e = two_diff(pb[0], pd[0]);
    let bdy_e = two_diff(pb[1], pd[1]);
    let cdx_e = two_diff(pc[0], pd[0]);
    let cdy_e = two_diff(pc[1], pd[1]);

    let bc = expansion_sum(
        &diff_prod_exp(pb[0], pd[0], pc[1], pd[1]),
        &expansion_neg(&diff_prod_exp(pc[0], pd[0], pb[1], pd[1])),
    );
    let ca = expansion_sum(
        &diff_prod_exp(pc[0], pd[0], pa[1], pd[1]),
        &expansion_neg(&diff_prod_exp(pa[0], pd[0], pc[1], pd[1])),
    );
    let ab = expansion_sum(
        &diff_prod_exp(pa[0], pd[0], pb[1], pd[1]),
        &expansion_neg(&diff_prod_exp(pb[0], pd[0], pa[1], pd[1])),
    );

    let lift_scale = |minor: &[f64], dx: (f64, f64), dy: (f64, f64)| -> Vec<f64> {
        // minor * (dx^2 + dy^2) using exact expansion scaling by each term of dx, dy
        let mx = expansion_sum(&scale_expansion(minor, dx.0), &scale_expansion(minor, dx.1));
        let mx2 = expansion_sum(&scale_expansion(&mx, dx.0), &scale_expansion(&mx, dx.1));
        let my = expansion_sum(&scale_expansion(minor, dy.0), &scale_expansion(minor, dy.1));
        let my2 = expansion_sum(&scale_expansion(&my, dy.0), &scale_expansion(&my, dy.1));
        expansion_sum(&mx2, &my2)
    };

    let ta = lift_scale(&bc, adx_e, ady_e);
    let tb = lift_scale(&ca, bdx_e, bdy_e);
    let tc = lift_scale(&ab, cdx_e, cdy_e);
    let total = expansion_sum(&expansion_sum(&ta, &tb), &tc);
    expansion_sign(&total)
}

// ============================================================================
// 2. 2D Delaunay Triangulation & Scattered Interpolators
// ============================================================================

/// 2D Delaunay triangulation constructed with exact Shewchuk `orient2d` and `incircle` predicates.
#[derive(Clone, Debug)]
pub struct Delaunay2d {
    /// Input 2D point coordinates.
    pub points: Vec<[f64; 2]>,
    /// Counter-clockwise triangles `[i, j, k]` indexing into [`Self::points`].
    pub simplices: Vec<[usize; 3]>,
    /// Adjacent simplex opposite each local vertex (`neighbors[s][k]` is opposite `simplices[s][k]`).
    neighbors: Vec<[Option<usize>; 3]>,
}

impl Delaunay2d {
    /// Triangulate a set of 2D points using lexicographic hull sweep + exact Lawson edge flips
    /// (topologically equivalent to exact Bowyer-Watson with zero finite super-triangle artifacts).
    pub fn new(points: &[[f64; 2]]) -> Self {
        let pts = points.to_vec();
        let n = pts.len();
        if n < 3 {
            return Self {
                points: pts,
                simplices: Vec::new(),
                neighbors: Vec::new(),
            };
        }

        // Sort point indices lexicographically by (x, y) and deduplicate exact duplicates.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            pts[a][0]
                .total_cmp(&pts[b][0])
                .then_with(|| pts[a][1].total_cmp(&pts[b][1]))
        });
        let mut unique_order: Vec<usize> = Vec::with_capacity(n);
        for idx in order {
            if let Some(&prev) = unique_order.last()
                && pts[idx][0] == pts[prev][0]
                && pts[idx][1] == pts[prev][1]
            {
                continue;
            }
            unique_order.push(idx);
        }
        let nu = unique_order.len();
        if nu < 3 {
            return Self {
                points: pts,
                simplices: Vec::new(),
                neighbors: Vec::new(),
            };
        }

        // Find first point not collinear with unique_order[0], unique_order[1].
        let p0 = unique_order[0];
        let p1 = unique_order[1];
        let mut first_nc = None;
        for (pos, &idx) in unique_order.iter().enumerate().skip(2) {
            if orient2d(pts[p0], pts[p1], pts[idx]) != 0.0 {
                first_nc = Some(pos);
                break;
            }
        }
        let Some(k_pos) = first_nc else {
            return Self {
                points: pts,
                simplices: Vec::new(),
                neighbors: Vec::new(),
            };
        };

        let mut simplices: Vec<[usize; 3]> = Vec::with_capacity(2 * nu);
        let mut neighbors: Vec<[Option<usize>; 3]> = Vec::with_capacity(2 * nu);

        // Initial fan from unique_order[k_pos] to collinear chain unique_order[0..k_pos].
        let pk = unique_order[k_pos];
        let orient_init = orient2d(pts[p0], pts[p1], pts[pk]);
        // Build CCW hull edges `(start_vertex, end_vertex, tri_idx)`.
        let mut hull: Vec<(usize, usize, usize)> = Vec::with_capacity(k_pos + 1);

        if orient_init > 0.0 {
            // (u[i], u[i+1], pk) is CCW for i = 0..k_pos-1.
            for i in 0..(k_pos - 1) {
                let u = unique_order[i];
                let v = unique_order[i + 1];
                let tid = simplices.len();
                simplices.push([u, v, pk]);
                let nb_prev = if i > 0 { Some(tid - 1) } else { None };
                let nb_next = if i + 1 < k_pos - 1 {
                    Some(tid + 1)
                } else {
                    None
                };
                // Edge opposite u (0) is (v, pk) -> next tri; opposite v (1) is (pk, u) -> prev tri;
                // opposite pk (2) is (u, v) -> boundary.
                neighbors.push([nb_next, nb_prev, None]);
                hull.push((u, v, tid));
            }
            hull.push((unique_order[k_pos - 1], pk, k_pos - 2));
            hull.push((pk, unique_order[0], 0));
        } else {
            // (u[i+1], u[i], pk) is CCW for i = 0..k_pos-1.
            for i in 0..(k_pos - 1) {
                let u = unique_order[i + 1];
                let v = unique_order[i];
                let tid = simplices.len();
                simplices.push([u, v, pk]);
                let nb_prev = if i > 0 { Some(tid - 1) } else { None };
                let nb_next = if i + 1 < k_pos - 1 {
                    Some(tid + 1)
                } else {
                    None
                };
                // Opposite u (0) is (v, pk) -> prev tri; opposite v (1) is (pk, u) -> next tri.
                neighbors.push([nb_prev, nb_next, None]);
            }
            // CCW hull order: u[k_pos-1] -> u[k_pos-2] -> ... -> u[0] -> pk -> u[k_pos-1]
            for i in (0..(k_pos - 1)).rev() {
                hull.push((unique_order[i + 1], unique_order[i], i));
            }
            hull.push((unique_order[0], pk, 0));
            hull.push((pk, unique_order[k_pos - 1], k_pos - 2));
        }

        // Helper: find local vertex index in triangle `t` opposite edge `(a, b)`.
        let local_opp = |simps: &[[usize; 3]], tid: usize, a: usize, b: usize| -> usize {
            let tri = simps[tid];
            if tri[0] != a && tri[0] != b {
                0
            } else if tri[1] != a && tri[1] != b {
                1
            } else {
                2
            }
        };

        // Helper: Lawson flip stack (stores `(tri_id, local_edge_opp_vertex)`).
        let mut flip_stack: Vec<(usize, usize)> = Vec::new();

        // Incremental lexicographic insertion of remaining points.
        for &p in &unique_order[(k_pos + 1)..] {
            let hlen = hull.len();
            // Find all hull edges (u, v) strictly visible from p: orient2d(u, v, p) < 0.
            let mut vis = vec![false; hlen];
            for (idx, &(u, v, _)) in hull.iter().enumerate() {
                if orient2d(pts[u], pts[v], pts[p]) < 0.0 {
                    vis[idx] = true;
                }
            }
            // Locate start of contiguous visible arc on the circular hull.
            let mut start = None;
            for idx in 0..hlen {
                let prev = (idx + hlen - 1) % hlen;
                if vis[idx] && !vis[prev] {
                    start = Some(idx);
                    break;
                }
            }
            let Some(vis_start) = start else {
                continue;
            };
            let mut vis_indices = Vec::new();
            let mut cur = vis_start;
            while vis[cur] {
                vis_indices.push(cur);
                cur = (cur + 1) % hlen;
                if cur == vis_start {
                    break;
                }
            }

            let nv = vis_indices.len();
            let mut new_tris = Vec::with_capacity(nv);
            for (k_i, &h_idx) in vis_indices.iter().enumerate() {
                let (u, v, adj_t) = hull[h_idx];
                // Since orient2d(u, v, p) < 0, (v, u, p) is CCW!
                let tid = simplices.len();
                simplices.push([v, u, p]);
                // Opposite v (0): edge (u, p) -> prev new tri (if k_i > 0)
                // Opposite u (1): edge (p, v) -> next new tri (if k_i + 1 < nv)
                // Opposite p (2): edge (v, u) -> adj_t
                neighbors.push([None, None, Some(adj_t)]);
                let opp_in_adj = local_opp(&simplices, adj_t, u, v);
                neighbors[adj_t][opp_in_adj] = Some(tid);
                if k_i > 0 {
                    let prev_tid = new_tris[k_i - 1];
                    neighbors[tid][0] = Some(prev_tid);
                    neighbors[prev_tid][1] = Some(tid);
                }
                new_tris.push(tid);
                flip_stack.push((tid, 2));
            }

            // Rebuild hull keeping invisible edges in order, replacing visible arc with
            // (first_u, p, new_tris[0]) and (p, last_v, new_tris[nv - 1]).
            let first_u = hull[vis_indices[0]].0;
            let last_v = hull[vis_indices[nv - 1]].1;
            let mut new_hull = Vec::with_capacity(hlen - nv + 2);
            new_hull.push((first_u, p, new_tris[0]));
            new_hull.push((p, last_v, new_tris[nv - 1]));
            let mut idx = (vis_indices[nv - 1] + 1) % hlen;
            while idx != vis_start {
                new_hull.push(hull[idx]);
                idx = (idx + 1) % hlen;
            }
            hull = new_hull;

            // Process Lawson edge flips until locally Delaunay everywhere.
            while let Some((t1, opp1)) = flip_stack.pop() {
                let Some(t2) = neighbors[t1][opp1] else {
                    continue;
                };
                // In CCW triangle t1 = (c, a, b) where c = t1[opp1], a = t1[(opp1+1)%3], b = t1[(opp1+2)%3].
                let c = simplices[t1][opp1];
                let a = simplices[t1][(opp1 + 1) % 3];
                let b = simplices[t1][(opp1 + 2) % 3];
                let opp2 = local_opp(&simplices, t2, a, b);
                let d = simplices[t2][opp2];

                // Check exact Delaunay condition: d strictly inside circumcircle of CCW (c, a, b).
                if incircle(pts[c], pts[a], pts[b], pts[d]) <= 0.0 {
                    continue;
                }

                // Flip diagonal (a, b) to (c, d):
                // New t1 = (c, a, d) [CCW], new t2 = (c, d, b) [CCW].
                // Outer neighbors before flip:
                // t1 opposite a -> edge (b, c): n_bc
                // t1 opposite b -> edge (c, a): n_ca
                // t2 is CCW (d, b, a): opposite b -> edge (a, d): n_ad; opposite a -> edge (d, b): n_db
                let n_bc = neighbors[t1][(opp1 + 1) % 3];
                let n_ca = neighbors[t1][(opp1 + 2) % 3];
                let i_b_in_t2 = (opp2 + 1) % 3;
                let i_a_in_t2 = (opp2 + 2) % 3;
                debug_assert_eq!(simplices[t2][i_b_in_t2], b);
                debug_assert_eq!(simplices[t2][i_a_in_t2], a);
                let n_ad = neighbors[t2][i_b_in_t2];
                let n_db = neighbors[t2][i_a_in_t2];

                // Update t1 = [c, a, d]:
                // opp c (0): edge (a, d) -> n_ad
                // opp a (1): edge (d, c) -> t2
                // opp d (2): edge (c, a) -> n_ca
                simplices[t1] = [c, a, d];
                neighbors[t1] = [n_ad, Some(t2), n_ca];

                // Update t2 = [c, d, b]:
                // opp c (0): edge (d, b) -> n_db
                // opp d (1): edge (b, c) -> n_bc
                // opp b (2): edge (c, d) -> t1
                simplices[t2] = [c, d, b];
                neighbors[t2] = [n_db, n_bc, Some(t1)];

                // Fix reciprocal neighbor pointers on affected outer triangles & hull!
                if let Some(nb) = n_ad {
                    let o = local_opp(&simplices, nb, a, d);
                    neighbors[nb][o] = Some(t1);
                }
                if let Some(nb) = n_bc {
                    let o = local_opp(&simplices, nb, b, c);
                    neighbors[nb][o] = Some(t2);
                }
                // Update hull triangle references if (a, d) or (b, c) is a hull edge.
                for he in &mut hull {
                    if (he.0 == a && he.1 == d) || (he.0 == c && he.1 == a) {
                        he.2 = t1;
                    } else if (he.0 == d && he.1 == b) || (he.0 == b && he.1 == c) {
                        he.2 = t2;
                    }
                }

                // Push newly formed opposite edges (a, d) in t1 and (d, b) in t2 onto flip stack.
                flip_stack.push((t1, 0));
                flip_stack.push((t2, 0));
            }
        }

        Self {
            points: pts,
            simplices,
            neighbors,
        }
    }

    /// Return the neighbor table (`neighbors[s][k]` is the simplex opposite `simplices[s][k]`).
    pub fn neighbors(&self) -> &[[Option<usize>; 3]] {
        &self.neighbors
    }

    /// Compute barycentric coordinates `[b0, b1, b2]` of point `p` in simplex `s`.
    #[inline]
    fn barycentric(&self, s: usize, p: [f64; 2]) -> [f64; 3] {
        let [i0, i1, i2] = self.simplices[s];
        let p0 = self.points[i0];
        let p1 = self.points[i1];
        let p2 = self.points[i2];
        let v0x = p1[0] - p0[0];
        let v0y = p1[1] - p0[1];
        let v1x = p2[0] - p0[0];
        let v1y = p2[1] - p0[1];
        let v2x = p[0] - p0[0];
        let v2y = p[1] - p0[1];
        let denom = v0x * v1y - v1x * v0y;
        let b1 = (v2x * v1y - v1x * v2y) / denom;
        let b2 = (v0x * v2y - v2x * v0y) / denom;
        let b0 = 1.0 - b1 - b2;
        [b0, b1, b2]
    }

    /// Locate a simplex containing point `p` starting from optional `hint`, returning
    /// `Some((simplex_idx, barycentric_coords))` or `None` if `p` is outside the convex hull.
    pub fn find_simplex_with_hint(&self, p: [f64; 2], hint: usize) -> Option<(usize, [f64; 3])> {
        let ns = self.simplices.len();
        if ns == 0 || p[0].is_nan() || p[1].is_nan() {
            return None;
        }
        const TOL: f64 = -1e-12;

        // Fast visibility walk from `hint`.
        let mut cur = hint.min(ns - 1);
        let max_steps = (ns * 2).clamp(32, 4096);
        for _ in 0..max_steps {
            let b = self.barycentric(cur, p);
            if b[0] >= TOL && b[1] >= TOL && b[2] >= TOL {
                return Some((cur, b));
            }
            // Step across the most negative barycentric coordinate's opposite edge.
            let mut min_k = 0usize;
            if b[1] < b[min_k] {
                min_k = 1;
            }
            if b[2] < b[min_k] {
                min_k = 2;
            }
            if let Some(nb) = self.neighbors[cur][min_k] {
                cur = nb;
            } else {
                // Try any other negative barycentric edge with a valid neighbor before giving up.
                let mut stepped = false;
                for k in 0..3 {
                    if b[k] < TOL
                        && let Some(nb) = self.neighbors[cur][k]
                    {
                        cur = nb;
                        stepped = true;
                        break;
                    }
                }
                if !stepped {
                    break;
                }
            }
        }

        // Exact fallback scan to guarantee never missing a boundary/sliver hit.
        for s in 0..ns {
            let b = self.barycentric(s, p);
            if b[0] >= TOL && b[1] >= TOL && b[2] >= TOL {
                return Some((s, b));
            }
        }
        None
    }

    /// Locate a simplex containing point `p`, returning `Some((simplex_idx, barycentric_coords))`
    /// or `None` if outside the convex hull.
    pub fn find_simplex(&self, p: [f64; 2]) -> Option<(usize, [f64; 3])> {
        self.find_simplex_with_hint(p, 0)
    }
}

/// Piecewise linear scattered 2D interpolator on a Delaunay triangulation, matching
/// `scipy.interpolate.LinearNDInterpolator`.
#[derive(Clone, Debug)]
pub struct LinearNdInterpolator2d {
    tri: Delaunay2d,
    values: Vec<f64>,
    fill_value: f64,
}

impl LinearNdInterpolator2d {
    /// Construct a piecewise-linear 2D interpolator from scattered `points` and `values`.
    pub fn new(points: &[[f64; 2]], values: &[f64], fill_value: f64) -> Self {
        assert_eq!(
            points.len(),
            values.len(),
            "LinearNdInterpolator2d: points and values lengths must match"
        );
        let tri = Delaunay2d::new(points);
        Self {
            tri,
            values: values.to_vec(),
            fill_value,
        }
    }

    /// Evaluate the interpolant at a single query point `p`.
    pub fn eval_point(&self, p: [f64; 2]) -> f64 {
        match self.tri.find_simplex(p) {
            Some((s, b)) => {
                let [i0, i1, i2] = self.tri.simplices[s];
                b[0] * self.values[i0] + b[1] * self.values[i1] + b[2] * self.values[i2]
            }
            None => self.fill_value,
        }
    }

    /// Evaluate the interpolant at every query point in `xi`.
    pub fn eval(&self, xi: &[[f64; 2]]) -> Vec<f64> {
        let mut out = Vec::with_capacity(xi.len());
        let mut hint = 0usize;
        for &p in xi {
            match self.tri.find_simplex_with_hint(p, hint) {
                Some((s, b)) => {
                    hint = s;
                    let [i0, i1, i2] = self.tri.simplices[s];
                    out.push(
                        b[0] * self.values[i0] + b[1] * self.values[i1] + b[2] * self.values[i2],
                    );
                }
                None => out.push(self.fill_value),
            }
        }
        out
    }

    /// Access the underlying 2D Delaunay triangulation.
    pub fn triangulation(&self) -> &Delaunay2d {
        &self.tri
    }
}

/// Global curvature-minimizing nodal gradient estimator (Nielson 1983 / Renka & Cline 1984),
/// matching `scipy.interpolate._interpnd.estimate_gradients_2d_global`.
fn estimate_gradients_2d_global(
    tri: &Delaunay2d,
    values: &[f64],
    tol: f64,
    maxiter: usize,
) -> Vec<[f64; 2]> {
    let n = tri.points.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[a, b, c] in &tri.simplices {
        for &(u, v) in &[(a, b), (b, c), (c, a)] {
            if !adj[u].contains(&v) {
                adj[u].push(v);
            }
            if !adj[v].contains(&u) {
                adj[v].push(u);
            }
        }
    }

    let mut grads = vec![[0.0_f64; 2]; n];
    // Precompute per-vertex 2x2 inverse Q^{-1} and edge factors `1 / L^3`.
    let mut q_inv = vec![[0.0_f64; 4]; n];
    type EdgeEntry = (usize, f64, f64, f64, f64);
    let mut edge_data: Vec<Vec<EdgeEntry>> = vec![Vec::new(); n];
    for i in 0..n {
        let mut q00 = 0.0_f64;
        let mut q01 = 0.0_f64;
        let mut q11 = 0.0_f64;
        let pi = tri.points[i];
        let fi = values[i];
        for &j in &adj[i] {
            let pj = tri.points[j];
            let ex = pj[0] - pi[0];
            let ey = pj[1] - pi[1];
            let l2 = ex * ex + ey * ey;
            if l2 == 0.0 {
                continue;
            }
            let w = 1.0 / (l2 * l2.sqrt());
            q00 += 2.0 * w * ex * ex;
            q01 += 2.0 * w * ex * ey;
            q11 += 2.0 * w * ey * ey;
            edge_data[i].push((j, ex, ey, w, values[j] - fi));
        }
        let det = q00 * q11 - q01 * q01;
        if det.abs() > 1e-30 {
            let inv_det = 1.0 / det;
            q_inv[i] = [q11 * inv_det, -q01 * inv_det, -q01 * inv_det, q00 * inv_det];
        }
    }

    // Gauss-Seidel relaxation matching SciPy `_interpnd.pyx`.
    for _iter in 0..maxiter {
        let mut max_err = 0.0_f64;
        let mut max_norm = 0.0_f64;
        for i in 0..n {
            if edge_data[i].is_empty() {
                continue;
            }
            let mut r0 = 0.0_f64;
            let mut r1 = 0.0_f64;
            for &(j, ex, ey, w, df) in &edge_data[i] {
                let g_dot_e = grads[j][0] * ex + grads[j][1] * ey;
                let s = w * (3.0 * df - g_dot_e);
                r0 += s * ex;
                r1 += s * ey;
            }
            let qi = q_inv[i];
            let gx = qi[0] * r0 + qi[1] * r1;
            let gy = qi[2] * r0 + qi[3] * r1;
            let err = (gx - grads[i][0]).abs().max((gy - grads[i][1]).abs());
            let norm = gx.abs().max(gy.abs());
            if err > max_err {
                max_err = err;
            }
            if norm > max_norm {
                max_norm = norm;
            }
            grads[i] = [gx, gy];
        }
        if max_err <= tol * (1.0 + max_norm) {
            break;
        }
    }
    grads
}

#[inline]
fn cross2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

#[inline]
fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn sub2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_bezier_cubic_tri(
    u: f64,
    v: f64,
    w: f64,
    b300: f64,
    b030: f64,
    b003: f64,
    b210: f64,
    b120: f64,
    b201: f64,
    b102: f64,
    b021: f64,
    b012: f64,
    b111: f64,
) -> f64 {
    b300 * u * u * u
        + b030 * v * v * v
        + b003 * w * w * w
        + 3.0
            * (b210 * u * u * v
                + b120 * u * v * v
                + b201 * u * u * w
                + b102 * u * w * w
                + b021 * v * v * w
                + b012 * v * w * w)
        + 6.0 * b111 * u * v * w
}

/// Piecewise cubic `C^1` Clough-Tocher 2D interpolator on a Delaunay triangulation, matching
/// `scipy.interpolate.CloughTocher2DInterpolator`.
#[derive(Clone, Debug)]
pub struct CloughTocher2dInterpolator {
    tri: Delaunay2d,
    values: Vec<f64>,
    grads: Vec<[f64; 2]>,
    fill_value: f64,
}

impl CloughTocher2dInterpolator {
    /// Construct a `C^1` cubic Clough-Tocher interpolator with Nielson/Renka-Cline global
    /// curvature-minimizing nodal gradient estimation.
    pub fn new(points: &[[f64; 2]], values: &[f64], fill_value: f64) -> Self {
        assert_eq!(
            points.len(),
            values.len(),
            "CloughTocher2dInterpolator: points and values lengths must match"
        );
        let tri = Delaunay2d::new(points);
        let grads = estimate_gradients_2d_global(&tri, values, 1e-12, 1000);
        Self {
            tri,
            values: values.to_vec(),
            grads,
            fill_value,
        }
    }

    /// Evaluate the Clough-Tocher macro-element on simplex `s` at barycentric coordinates `b`.
    fn eval_on_simplex(&self, s: usize, b: [f64; 3]) -> f64 {
        let verts = self.tri.simplices[s];
        let neigh = self.tri.neighbors[s];
        let p1 = self.tri.points[verts[0]];
        let p2 = self.tri.points[verts[1]];
        let p3 = self.tri.points[verts[2]];
        let f1 = self.values[verts[0]];
        let f2 = self.values[verts[1]];
        let f3 = self.values[verts[2]];
        let g1 = self.grads[verts[0]];
        let g2 = self.grads[verts[1]];
        let g3 = self.grads[verts[2]];

        let c3000 = f1;
        let c0300 = f2;
        let c0030 = f3;
        let c2100 = f1 + dot2(g1, sub2(p2, p1)) / 3.0;
        let c1200 = f2 + dot2(g2, sub2(p1, p2)) / 3.0;
        let c2010 = f1 + dot2(g1, sub2(p3, p1)) / 3.0;
        let c1020 = f3 + dot2(g3, sub2(p1, p3)) / 3.0;
        let c0210 = f2 + dot2(g2, sub2(p3, p2)) / 3.0;
        let c0120 = f3 + dot2(g3, sub2(p2, p3)) / 3.0;

        let c2001 = (c3000 + c2100 + c2010) / 3.0;
        let c0201 = (c0300 + c1200 + c0210) / 3.0;
        let c0021 = (c0030 + c1020 + c0120) / 3.0;
        let p0 = [(p1[0] + p2[0] + p3[0]) / 3.0, (p1[1] + p2[1] + p3[1]) / 3.0];

        let face_mid = |opp_local: usize,
                        pa: [f64; 2],
                        pb: [f64; 2],
                        pk: [f64; 2],
                        ga: [f64; 2],
                        gb: [f64; 2],
                        c3a: f64,
                        c2a1b: f64,
                        c1a2b: f64,
                        c3b: f64,
                        c2a0: f64,
                        c2b0: f64|
         -> f64 {
            let e = sub2(pb, pa);
            let m = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
            let v0 = sub2(p0, m);
            let g_avg = [0.5 * (ga[0] + gb[0]), 0.5 * (ga[1] + gb[1])];
            let d_v0 = match neigh[opp_local] {
                None => dot2(g_avg, v0),
                Some(nb) => {
                    let va = verts[(opp_local + 1) % 3];
                    let vb = verts[(opp_local + 2) % 3];
                    let nverts = self.tri.simplices[nb];
                    let v_opp = if nverts[0] != va && nverts[0] != vb {
                        nverts[0]
                    } else if nverts[1] != va && nverts[1] != vb {
                        nverts[1]
                    } else {
                        nverts[2]
                    };
                    let p_opp = self.tri.points[v_opp];
                    let v_cross = sub2(pk, p_opp);
                    let denom = cross2(v_cross, e);
                    if denom.abs() > 1e-30 {
                        let alpha = cross2(v0, e) / denom;
                        let beta = cross2(v_cross, v0) / denom;
                        let d_tan = 3.0
                            * (0.25 * (c2a1b - c3a) + 0.5 * (c1a2b - c2a1b) + 0.25 * (c3b - c1a2b));
                        alpha * dot2(g_avg, v_cross) + beta * d_tan
                    } else {
                        dot2(g_avg, v0)
                    }
                }
            };
            (d_v0 / 1.5) - 0.5 * (c2a0 + c2b0) + 0.25 * (c3a + c3b) + 0.75 * (c2a1b + c1a2b)
        };

        let c0111 = face_mid(
            0, p2, p3, p1, g2, g3, c0300, c0210, c0120, c0030, c0201, c0021,
        );
        let c1011 = face_mid(
            1, p3, p1, p2, g3, g1, c0030, c1020, c2010, c3000, c0021, c2001,
        );
        let c1101 = face_mid(
            2, p1, p2, p3, g1, g2, c3000, c2100, c1200, c0300, c2001, c0201,
        );

        let c1002 = (c2001 + c1101 + c1011) / 3.0;
        let c0102 = (c0201 + c1101 + c0111) / 3.0;
        let c0012 = (c0021 + c1011 + c0111) / 3.0;
        let c0003 = (c1002 + c0102 + c0012) / 3.0;

        let [b1, b2, b3] = b;
        if b1 <= b2 && b1 <= b3 {
            eval_bezier_cubic_tri(
                b2 - b1,
                b3 - b1,
                3.0 * b1,
                c0300,
                c0030,
                c0003,
                c0210,
                c0120,
                c0201,
                c0102,
                c0021,
                c0012,
                c0111,
            )
        } else if b2 <= b1 && b2 <= b3 {
            eval_bezier_cubic_tri(
                b3 - b2,
                b1 - b2,
                3.0 * b2,
                c0030,
                c3000,
                c0003,
                c1020,
                c2010,
                c0021,
                c0012,
                c2001,
                c1002,
                c1011,
            )
        } else {
            eval_bezier_cubic_tri(
                b1 - b3,
                b2 - b3,
                3.0 * b3,
                c3000,
                c0300,
                c0003,
                c2100,
                c1200,
                c2001,
                c1002,
                c0201,
                c0102,
                c1101,
            )
        }
    }

    /// Evaluate the interpolant at a single query point `p`.
    pub fn eval_point(&self, p: [f64; 2]) -> f64 {
        match self.tri.find_simplex(p) {
            Some((s, b)) => self.eval_on_simplex(s, b),
            None => self.fill_value,
        }
    }

    /// Evaluate the interpolant at every query point in `xi`.
    pub fn eval(&self, xi: &[[f64; 2]]) -> Vec<f64> {
        let mut out = Vec::with_capacity(xi.len());
        let mut hint = 0usize;
        for &p in xi {
            match self.tri.find_simplex_with_hint(p, hint) {
                Some((s, b)) => {
                    hint = s;
                    out.push(self.eval_on_simplex(s, b));
                }
                None => out.push(self.fill_value),
            }
        }
        out
    }

    /// Estimated nodal gradients `[df/dx, df/dy]` at each input point.
    pub fn gradients(&self) -> &[[f64; 2]] {
        &self.grads
    }

    /// Access the underlying 2D Delaunay triangulation.
    pub fn triangulation(&self) -> &Delaunay2d {
        &self.tri
    }
}

/// Interpolation method for [`griddata_2d`], matching `scipy.interpolate.griddata`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GriddataMethod {
    /// Nearest Euclidean neighbor (ignores `fill_value`, matching SciPy).
    Nearest,
    /// Piecewise linear interpolation on the 2D Delaunay triangulation.
    Linear,
    /// `C^1` cubic Clough-Tocher interpolation on the 2D Delaunay triangulation.
    Cubic,
}

/// Interpolate unstructured 2D scattered data `(points, values)` at query locations `xi`,
/// matching `scipy.interpolate.griddata`.
pub fn griddata_2d(
    points: &[[f64; 2]],
    values: &[f64],
    xi: &[[f64; 2]],
    method: GriddataMethod,
    fill_value: f64,
) -> Vec<f64> {
    assert_eq!(
        points.len(),
        values.len(),
        "griddata_2d: points and values lengths must match"
    );
    match method {
        GriddataMethod::Nearest => {
            assert!(
                !points.is_empty(),
                "griddata_2d(Nearest): need at least 1 data point"
            );
            xi.iter()
                .map(|&q| {
                    if q[0].is_nan() || q[1].is_nan() {
                        return f64::NAN;
                    }
                    let mut best_idx = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (i, &p) in points.iter().enumerate() {
                        let dx = q[0] - p[0];
                        let dy = q[1] - p[1];
                        let d2 = dx * dx + dy * dy;
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_idx = i;
                        }
                    }
                    values[best_idx]
                })
                .collect()
        }
        GriddataMethod::Linear => LinearNdInterpolator2d::new(points, values, fill_value).eval(xi),
        GriddataMethod::Cubic => {
            CloughTocher2dInterpolator::new(points, values, fill_value).eval(xi)
        }
    }
}

// ============================================================================
// 3. Spherical Grid Bivariate Spline (`RectSphereBivariateSpline`)
// ============================================================================

/// Interpolating bicubic B-spline on a rectangular spherical grid `(u, v)` with periodicity in
/// longitude `v` (period `2*pi`) and polar continuity (`C^0` or `C^1`) at `theta = 0` and
/// `theta = pi`, matching `scipy.interpolate.RectSphereBivariateSpline`.
#[derive(Clone, Debug)]
pub struct RectSphereBivariateSpline {
    tu: Vec<f64>,
    tv: Vec<f64>,
    /// Row-major B-spline coefficient matrix of shape `(nu_c, nv_c)` where `nu_c = tu.len() - 4`
    /// and `nv_c = tv.len() - 4`.
    c: Vec<f64>,
    nu_c: usize,
    nv_c: usize,
    v0: f64,
}

/// Solve `min ||D3 c||_2^2` subject to `A c = y` and `C_eq c = 0` via KKT linear system.
fn solve_min_jump_1d(
    a: &[f64],
    a_rows: usize,
    y: &[f64],
    c_eq: &[Vec<f64>],
    d3: &[f64],
    d3_rows: usize,
    n: usize,
) -> Vec<f64> {
    let m_eq = a_rows + c_eq.len();
    if m_eq == n {
        let mut a_full = vec![0.0_f64; n * n];
        a_full[..a_rows * n].copy_from_slice(a);
        for (idx, row) in c_eq.iter().enumerate() {
            a_full[(a_rows + idx) * n..(a_rows + idx + 1) * n].copy_from_slice(row);
        }
        let mut y_full = vec![0.0_f64; n];
        y_full[..a_rows].copy_from_slice(y);
        return solve_dense_multi(&a_full, &y_full, n, 1);
    }

    // KKT system of size (n + m_eq):
    // [ 2 * D3^T D3,  A_full^T ] [ c   ] = [ 0      ]
    // [ A_full,       0        ] [ lam ]   [ y_full ]
    let dim = n + m_eq;
    let mut kkt = vec![0.0_f64; dim * dim];
    for r in 0..d3_rows {
        let row = &d3[r * n..(r + 1) * n];
        for i in 0..n {
            let vi = row[i];
            if vi == 0.0 {
                continue;
            }
            for j in 0..n {
                let vj = row[j];
                if vj != 0.0 {
                    kkt[i * dim + j] += 2.0 * vi * vj;
                }
            }
        }
    }
    for i in 0..a_rows {
        for j in 0..n {
            let v = a[i * n + j];
            kkt[j * dim + (n + i)] = v;
            kkt[(n + i) * dim + j] = v;
        }
    }
    for (idx, row) in c_eq.iter().enumerate() {
        let r = a_rows + idx;
        for (j, &v) in row.iter().enumerate() {
            kkt[j * dim + (n + r)] = v;
            kkt[(n + r) * dim + j] = v;
        }
    }
    let mut rhs = vec![0.0_f64; dim];
    rhs[n..n + a_rows].copy_from_slice(y);
    let sol = solve_dense_multi(&kkt, &rhs, dim, 1);
    sol[..n].to_vec()
}

impl RectSphereBivariateSpline {
    /// Construct an interpolating spherical bicubic spline over colatitude grid `u` (`0 < u < pi`),
    /// longitude grid `v` (`-pi <= v[0] < pi`, `v[-1] <= v[0] + 2*pi`), and row-major data `r` of
    /// length `u.len() * v.len()`.
    ///
    /// `pole_continuity = (north_c1, south_c1)` selects `C^1` (`true`) or `C^0` (`false`)
    /// continuity at the north pole (`theta = 0`) and south pole (`theta = pi`).
    pub fn new(u: &[f64], v: &[f64], r: &[f64], pole_continuity: (bool, bool)) -> Self {
        let mu = u.len();
        let mv_in = v.len();
        assert!(
            mu >= 3,
            "RectSphereBivariateSpline: need at least 3 colatitude points"
        );
        assert!(
            mv_in >= 4,
            "RectSphereBivariateSpline: need at least 4 longitude points"
        );
        assert_eq!(
            r.len(),
            mu * mv_in,
            "RectSphereBivariateSpline: r.len() must equal u.len() * v.len()"
        );
        assert!(
            u[0] > 0.0 && u[mu - 1] < PI,
            "RectSphereBivariateSpline: u must lie strictly inside (0, pi)"
        );
        for win in u.windows(2) {
            assert!(
                win[1] > win[0],
                "RectSphereBivariateSpline: u must be strictly increasing"
            );
        }
        assert!(
            v[0] >= -PI && v[0] < PI,
            "RectSphereBivariateSpline: v[0] must lie in [-pi, pi)"
        );
        assert!(
            v[mv_in - 1] <= v[0] + TAU + 1e-12,
            "RectSphereBivariateSpline: v[-1] must be <= v[0] + 2*pi"
        );
        for win in v.windows(2) {
            assert!(
                win[1] > win[0],
                "RectSphereBivariateSpline: v must be strictly increasing"
            );
        }

        // If v[-1] == v[0] + 2*pi, drop duplicate periodic endpoint column for solving.
        let has_dup_end = (v[mv_in - 1] - (v[0] + TAU)).abs() <= 1e-12;
        let mv = if has_dup_end { mv_in - 1 } else { mv_in };
        assert!(
            mv >= 4,
            "RectSphereBivariateSpline: need at least 4 unique longitudes"
        );
        let v_uniq = &v[..mv];
        let v0 = v_uniq[0];

        // Build periodic cubic knot vector `tv` of length `mv + 7` (matching FITPACK `spgrid`).
        let mut tv = vec![0.0_f64; mv + 7];
        tv[3..(mv + 3)].copy_from_slice(&v_uniq[..mv]);
        tv[3 + mv] = v0 + TAU;
        for j in 1..=3 {
            tv[3 - j] = tv[3 + mv - j] - TAU;
            tv[3 + mv + j] = tv[3 + j] + TAU;
        }
        let nv_c = tv.len() - 4; // mv + 3

        // Build periodic cubic B-spline collocation matrix Mv (mv x mv).
        let mut m_v = vec![0.0_f64; mv * mv];
        let mut basis = [0.0_f64; 16];
        for i in 0..mv {
            let sp = find_knot_span(&tv, 3, nv_c, v_uniq[i]);
            eval_bspline_basis(&tv, 3, sp, v_uniq[i], &mut basis[..=3]);
            let col0 = sp - 3;
            for (j, &bv) in basis.iter().enumerate().take(4) {
                let c_idx = (col0 + j) % mv;
                m_v[i * mv + c_idx] += bv;
            }
        }

        // Solve Mv * D^T = R^T for all `mu` latitude rows simultaneously, plus cos(v) and sin(v).
        let rhs_cols = mu + 2;
        let mut rhs_v = vec![0.0_f64; mv * rhs_cols];
        for j in 0..mv {
            for i in 0..mu {
                rhs_v[j * rhs_cols + i] = r[i * mv_in + j];
            }
            rhs_v[j * rhs_cols + mu] = v_uniq[j].cos();
            rhs_v[j * rhs_cols + mu + 1] = v_uniq[j].sin();
        }
        let sol_v = solve_dense_multi(&m_v, &rhs_v, mv, rhs_cols);

        // Extract D (mu x mv), ec (mv), es (mv).
        let mut d_mat = vec![0.0_f64; mu * mv];
        let mut ec = vec![0.0_f64; mv];
        let mut es = vec![0.0_f64; mv];
        for j in 0..mv {
            for i in 0..mu {
                d_mat[i * mv + j] = sol_v[j * rhs_cols + i];
            }
            ec[j] = sol_v[j * rhs_cols + mu];
            es[j] = sol_v[j * rhs_cols + mu + 1];
        }

        // Orthonormalize {e1, ec, es} in R^mv via Gram-Schmidt.
        let mut q1 = vec![1.0 / (mv as f64).sqrt(); mv];
        let _ = &mut q1;
        let mut qc = ec.clone();
        let proj_c1: f64 = qc.iter().zip(&q1).map(|(&a, &b)| a * b).sum();
        for (c, &q) in qc.iter_mut().zip(&q1) {
            *c -= proj_c1 * q;
        }
        let norm_qc = qc.iter().map(|&v| v * v).sum::<f64>().sqrt();
        for c in &mut qc {
            *c /= norm_qc;
        }
        let mut qs = es.clone();
        let proj_s1: f64 = qs.iter().zip(&q1).map(|(&a, &b)| a * b).sum();
        let proj_sc: f64 = qs.iter().zip(&qc).map(|(&a, &b)| a * b).sum();
        for j in 0..mv {
            qs[j] -= proj_s1 * q1[j] + proj_sc * qc[j];
        }
        let norm_qs = qs.iter().map(|&v| v * v).sum::<f64>().sqrt();
        for s in &mut qs {
            *s /= norm_qs;
        }

        // Build clamped colatitude knot vector `tu` on [0, pi] (matching FITPACK `spgrid`).
        let start_u = if pole_continuity.0 { 0 } else { 1 };
        let end_u = if pole_continuity.1 { mu } else { mu - 1 };
        let mut tu = Vec::with_capacity((end_u - start_u) + 8);
        tu.extend(std::iter::repeat_n(0.0, 4));
        tu.extend_from_slice(&u[start_u..end_u]);
        tu.extend(std::iter::repeat_n(PI, 4));
        let nu_c = tu.len() - 4;

        // Collocation matrix Bu (mu x nu_c) and 3rd-derivative jump matrix D3.
        let mut b_u = vec![0.0_f64; mu * nu_c];
        for i in 0..mu {
            let sp = find_knot_span(&tu, 3, nu_c, u[i]);
            eval_bspline_basis(&tu, 3, sp, u[i], &mut basis[..=3]);
            let col0 = sp - 3;
            for j in 0..=3 {
                b_u[i * nu_c + (col0 + j)] = basis[j];
            }
        }

        let disc_packed = disc_matrix(&tu, 3);
        let d3_rows = tu.len().saturating_sub(8);
        let mut d3 = vec![0.0_f64; d3_rows * nu_c];
        for r_idx in 0..d3_rows {
            for l in 0..5 {
                d3[r_idx * nu_c + r_idx + l] = disc_packed[r_idx * 5 + l];
            }
        }

        // Project D rows onto q1, qc, qs.
        let mut y_q1 = vec![0.0_f64; mu];
        let mut y_qc = vec![0.0_f64; mu];
        let mut y_qs = vec![0.0_f64; mu];
        let mut d_perp = vec![0.0_f64; mu * mv];
        for i in 0..mu {
            let row = &d_mat[i * mv..(i + 1) * mv];
            let p1: f64 = row.iter().zip(&q1).map(|(&a, &b)| a * b).sum();
            let pc: f64 = row.iter().zip(&qc).map(|(&a, &b)| a * b).sum();
            let ps: f64 = row.iter().zip(&qs).map(|(&a, &b)| a * b).sum();
            y_q1[i] = p1;
            y_qc[i] = pc;
            y_qs[i] = ps;
            for j in 0..mv {
                d_perp[i * mv + j] = row[j] - p1 * q1[j] - pc * qc[j] - ps * qs[j];
            }
        }

        // Mode 1 (constant in phi): C^1 poles require dS/dtheta = 0 => c[1] = c[0], c[-2] = c[-1].
        let mut eq_1 = Vec::new();
        if pole_continuity.0 {
            let mut row = vec![0.0_f64; nu_c];
            row[0] = 1.0;
            row[1] = -1.0;
            eq_1.push(row);
        }
        if pole_continuity.1 {
            let mut row = vec![0.0_f64; nu_c];
            row[nu_c - 1] = 1.0;
            row[nu_c - 2] = -1.0;
            eq_1.push(row);
        }
        let c1 = solve_min_jump_1d(&b_u, mu, &y_q1, &eq_1, &d3, d3_rows, nu_c);

        // Modes cos(phi), sin(phi): always vanish at poles (c[0] = 0, c[-1] = 0);
        // slope c[1] / c[-2] free when pole_continuity is true.
        let mut eq_cs = Vec::with_capacity(2);
        let mut row0 = vec![0.0_f64; nu_c];
        row0[0] = 1.0;
        eq_cs.push(row0);
        let mut row1 = vec![0.0_f64; nu_c];
        row1[nu_c - 1] = 1.0;
        eq_cs.push(row1);
        let cc = solve_min_jump_1d(&b_u, mu, &y_qc, &eq_cs, &d3, d3_rows, nu_c);
        let cs = solve_min_jump_1d(&b_u, mu, &y_qs, &eq_cs, &d3, d3_rows, nu_c);

        // Remaining modes orthogonal to {1, cos, sin}: exact square mu x mu inner solve.
        let i0 = if pole_continuity.0 { 2 } else { 1 };
        let i1 = nu_c - if pole_continuity.1 { 2 } else { 1 };
        debug_assert_eq!(i1 - i0, mu);
        let mut bu_inner = vec![0.0_f64; mu * mu];
        for i in 0..mu {
            for j in 0..mu {
                bu_inner[i * mu + j] = b_u[i * nu_c + (i0 + j)];
            }
        }
        let c_perp_inner = solve_dense_multi(&bu_inner, &d_perp, mu, mv);

        // Reassemble full periodic coefficient table of shape (nu_c, nv_c).
        let mut c_full = vec![0.0_f64; nu_c * nv_c];
        for i in 0..nu_c {
            for j in 0..mv {
                let mut val = c1[i] * q1[j] + cc[i] * qc[j] + cs[i] * qs[j];
                if i >= i0 && i < i1 {
                    val += c_perp_inner[(i - i0) * mv + j];
                }
                c_full[i * nv_c + j] = val;
            }
            // Periodic wrap for trailing 3 columns.
            for j in 0..3 {
                c_full[i * nv_c + mv + j] = c_full[i * nv_c + j];
            }
        }

        Self {
            tu,
            tv,
            c: c_full,
            nu_c,
            nv_c,
            v0,
        }
    }

    /// Evaluate the spherical spline at a single coordinate `(theta, phi)`.
    /// `phi` is wrapped periodically into `[v0, v0 + 2*pi)`; `theta` is evaluated on `[0, pi]`.
    pub fn eval_point(&self, theta: f64, phi: f64) -> f64 {
        if theta.is_nan() || phi.is_nan() {
            return f64::NAN;
        }
        let th = theta.clamp(0.0, PI);
        let mut ph = self.v0 + (phi - self.v0).rem_euclid(TAU);
        if ph >= self.v0 + TAU {
            ph -= TAU;
        }
        let sp_u = find_knot_span(&self.tu, 3, self.nu_c, th);
        let sp_v = find_knot_span(&self.tv, 3, self.nv_c, ph);
        let mut bu = [0.0_f64; 16];
        let mut bv = [0.0_f64; 16];
        eval_bspline_basis(&self.tu, 3, sp_u, th, &mut bu[..=3]);
        eval_bspline_basis(&self.tv, 3, sp_v, ph, &mut bv[..=3]);

        let u0 = sp_u - 3;
        let v0_idx = sp_v - 3;
        let mut total = 0.0_f64;
        for (iu, &bu_val) in bu.iter().enumerate().take(4) {
            let mut row_acc = 0.0_f64;
            let base = (u0 + iu) * self.nv_c + v0_idx;
            for (iv, &bv_val) in bv.iter().enumerate().take(4) {
                row_acc += bv_val * self.c[base + iv];
            }
            total += bu_val * row_acc;
        }
        total
    }

    /// Evaluate the spherical spline at paired query coordinates `(theta[i], phi[i])`,
    /// matching `RectSphereBivariateSpline.ev(theta, phi)` (`grid=False`).
    pub fn eval(&self, theta: &[f64], phi: &[f64]) -> Vec<f64> {
        assert_eq!(
            theta.len(),
            phi.len(),
            "RectSphereBivariateSpline::eval: theta and phi lengths must match"
        );
        theta
            .iter()
            .zip(phi.iter())
            .map(|(&th, &ph)| self.eval_point(th, ph))
            .collect()
    }

    /// Evaluate the spherical spline on the tensor grid `theta x phi` (row-major length
    /// `theta.len() * phi.len()`), matching `RectSphereBivariateSpline.__call__(theta, phi, grid=True)`.
    pub fn eval_grid(&self, theta: &[f64], phi: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(theta.len() * phi.len());
        for &th in theta {
            for &ph in phi {
                out.push(self.eval_point(th, ph));
            }
        }
        out
    }
}
