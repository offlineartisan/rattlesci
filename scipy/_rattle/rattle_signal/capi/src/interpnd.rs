//! C ABI for the `interpnd` area. Cython side: `scipy/_rattle/_c_interpnd.pyx`.

use crate::abi::{DECLINED, OK, guard, slice, slice_mut};

const STACK_DEGREE: usize = 16;
const MAX_RGI_LINEAR_DIMS: usize = 6;
const MAX_RGI_NEAREST_DIMS: usize = 8;
const MAX_NDBSPLINE_STACK_DIMS: usize = 8;

#[inline]
fn overlaps<A, B>(a: &[A], b: &[B]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let a_lo = a.as_ptr() as usize;
    let a_hi = a_lo + std::mem::size_of_val(a);
    let b_lo = b.as_ptr() as usize;
    let b_hi = b_lo + std::mem::size_of_val(b);
    a_lo < b_hi && b_lo < a_hi
}

#[inline]
fn is_strictly_ascending(x: &[f64]) -> bool {
    x.windows(2).all(|w| w[1] > w[0])
}

#[inline]
fn is_non_decreasing(x: &[f64]) -> bool {
    x.windows(2).all(|w| w[1] >= w[0])
}

/// Binary search with locality hint matching `_poly_common.pxi::find_interval_ascending`
/// with `extrapolate=1`. Caller guarantees `ax.len() >= 2` and `!x.is_nan()`.
#[inline]
fn find_interval_rgi_hint(ax: &[f64], x: f64, hint: usize) -> usize {
    let m = ax.len() - 1;
    if x <= ax[0] {
        return 0;
    }
    if x >= ax[m] {
        return m - 1;
    }
    if hint < m && x >= ax[hint] && x < ax[hint + 1] {
        return hint;
    }
    if hint + 1 < m && x >= ax[hint + 1] && x < ax[hint + 2] {
        return hint + 1;
    }
    let mut lo = 0usize;
    let mut hi = m;
    while lo + 1 < hi {
        let mid = lo + ((hi - lo) >> 1);
        if ax[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Find knot span matching SciPy's `__fitpack.cc::_find_interval` exactly, using a cursor
/// hint followed by binary search. Assumes `!x.is_nan()` and `k < n`.
#[inline]
fn find_knot_span_scipy(t: &[f64], k: usize, n: usize, x: f64, prev_l: usize) -> usize {
    if x < t[k] {
        return k;
    }
    if x >= t[n] {
        return n - 1;
    }
    if prev_l >= k && prev_l < n && t[prev_l] <= x && x < t[prev_l + 1] {
        return prev_l;
    }
    if prev_l >= k && prev_l + 1 < n && t[prev_l + 1] <= x && x < t[prev_l + 2] {
        return prev_l + 1;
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
    lo
}

/// Evaluate `k + 1` non-zero B-splines (or `m`-th derivatives) on interval `ell`, matching
/// SciPy's `__fitpack.cc::_deBoor_D` line for line. `h` and `hh` must each have length `>= k + 1`.
#[inline]
fn eval_de_boor_d_scipy(
    t: &[f64],
    x: f64,
    k: usize,
    ell: usize,
    m: usize,
    h: &mut [f64],
    hh: &mut [f64],
) {
    h[0] = 1.0;
    let deg_end = k.saturating_sub(m);
    for j in 1..=deg_end {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for n in 1..=j {
            let ind = ell + n;
            let xb = t[ind];
            let xa = t[ind - j];
            if xb == xa {
                h[n] = 0.0;
                continue;
            }
            let w = hh[n - 1] / (xb - xa);
            h[n - 1] += w * (xb - x);
            h[n] = w * (x - xa);
        }
    }
    if m > 0 {
        let start = k + 1 - m;
        for j in start..=k {
            hh[..j].copy_from_slice(&h[..j]);
            h[0] = 0.0;
            for n in 1..=j {
                let ind = ell + n;
                let xb = t[ind];
                let xa = t[ind - j];
                if xb == xa {
                    h[n] = 0.0;
                    continue;
                }
                let w = (j as f64) * hh[n - 1] / (xb - xa);
                h[n - 1] -= w;
                h[n] = w;
            }
        }
    }
}

/// Evaluate `k + 1` non-zero B-splines (`m = 0`) matching `dfitpack.c::fpbspl` (1 <= k <= 5).
/// `l` is 0-based with `k <= l <= n - 1` where `n = t.len() - k - 1`.
#[inline]
fn eval_fpbspl(t: &[f64], k: usize, x: f64, l: usize, h: &mut [f64]) {
    let mut hh = [0.0_f64; 6];
    h[0] = 1.0;
    for j in 1..=k {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li] != t[lj] {
                let f = hh[i - 1] / (t[li] - t[lj]);
                h[i - 1] += f * (t[li] - x);
                h[i] = f * (x - t[lj]);
            } else {
                h[i] = 0.0;
            }
        }
    }
}

/// Clamped knot span search matching `dfitpack.c::fpbisp`. Returns 0-based `l` in `k..=n-1`.
#[inline]
fn find_fpbisp_span(t: &[f64], k: usize, n: usize, arg: f64, hint: usize) -> usize {
    if arg <= t[k] {
        // Match fpbisp: advance from k while arg >= t[l+1] and l < n-1
        let mut l = k;
        while l + 1 < n && arg >= t[l + 1] {
            l += 1;
        }
        return l;
    }
    if arg >= t[n] {
        return n - 1;
    }
    if hint >= k && hint < n && t[hint] <= arg && arg < t[hint + 1] {
        return hint;
    }
    if hint >= k && hint + 1 < n && t[hint + 1] <= arg && arg < t[hint + 2] {
        return hint + 1;
    }
    let mut lo = k;
    let mut hi = n;
    while lo + 1 < hi {
        let mid = lo + ((hi - lo) >> 1);
        if t[mid] <= arg {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Fused N-D rectilinear grid linear interpolation (real `f64`, scalar output, C-contiguous).
///
/// For 3-D grids with all axis lengths >= 2, batches finite corners through
/// `rattle_signal::trilinear_interp_f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_rgi_linear_f64(
    grid_ptrs: *const *const f64,
    grid_lens: *const usize,
    ndim: usize,
    values: *const f64,
    values_len: usize,
    xi: *const f64,
    npts: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || ndim > MAX_RGI_LINEAR_DIMS || npts == 0 {
            return DECLINED;
        }
        let ptrs = slice(grid_ptrs, ndim);
        let lens = slice(grid_lens, ndim);
        let mut expected = 1usize;
        for &l in lens {
            if l == 0 {
                return DECLINED;
            }
            expected = match expected.checked_mul(l) {
                Some(v) => v,
                None => return DECLINED,
            };
        }
        if values_len != expected {
            return DECLINED;
        }
        let values = slice(values, values_len);
        let xi_len = match npts.checked_mul(ndim) {
            Some(v) => v,
            None => return DECLINED,
        };
        let xi = slice(xi, xi_len);
        let out = slice_mut(out, npts);
        if overlaps(out, values) || overlaps(out, xi) {
            return DECLINED;
        }

        let mut grids: [&[f64]; MAX_RGI_LINEAR_DIMS] = [&[]; MAX_RGI_LINEAR_DIMS];
        for d in 0..ndim {
            let g = slice(ptrs[d], lens[d]);
            if overlaps(out, g) || !is_strictly_ascending(g) {
                return DECLINED;
            }
            grids[d] = g;
        }

        let mut strides = [1usize; MAX_RGI_LINEAR_DIMS];
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1] * lens[d + 1];
        }

        match ndim {
            1 => {
                let g0 = grids[0];
                let n0 = lens[0];
                if n0 == 1 {
                    let v0 = values[0];
                    for (p, dst) in out.iter_mut().enumerate() {
                        *dst = if xi[p].is_nan() { f64::NAN } else { v0 };
                    }
                    return OK;
                }
                let mut h0 = 0usize;
                for (p, dst) in out.iter_mut().enumerate() {
                    let x0 = xi[p];
                    if x0.is_nan() {
                        *dst = f64::NAN;
                        continue;
                    }
                    let i0 = find_interval_rgi_hint(g0, x0, h0);
                    h0 = i0;
                    let y0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0]);
                    *dst = values[i0] * (1.0 - y0) + values[i0 + 1] * y0;
                }
            }
            2 => {
                let (g0, g1) = (grids[0], grids[1]);
                let (n0, n1) = (lens[0], lens[1]);
                if n0 == 1 && n1 == 1 {
                    let v00 = values[0];
                    for (p, dst) in out.iter_mut().enumerate() {
                        let base = 2 * p;
                        *dst = if xi[base].is_nan() || xi[base + 1].is_nan() {
                            f64::NAN
                        } else {
                            v00
                        };
                    }
                    return OK;
                }
                if n1 == 1 {
                    let mut h0 = 0usize;
                    for (p, dst) in out.iter_mut().enumerate() {
                        let x0 = xi[2 * p];
                        let x1 = xi[2 * p + 1];
                        if x0.is_nan() || x1.is_nan() {
                            *dst = f64::NAN;
                            continue;
                        }
                        let i0 = find_interval_rgi_hint(g0, x0, h0);
                        h0 = i0;
                        let y0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0]);
                        *dst = values[i0] * (1.0 - y0) + values[i0 + 1] * y0;
                    }
                    return OK;
                }
                if n0 == 1 {
                    let mut h1 = 0usize;
                    for (p, dst) in out.iter_mut().enumerate() {
                        let x0 = xi[2 * p];
                        let x1 = xi[2 * p + 1];
                        if x0.is_nan() || x1.is_nan() {
                            *dst = f64::NAN;
                            continue;
                        }
                        let i1 = find_interval_rgi_hint(g1, x1, h1);
                        h1 = i1;
                        let y1 = (x1 - g1[i1]) / (g1[i1 + 1] - g1[i1]);
                        *dst = values[i1] * (1.0 - y1) + values[i1 + 1] * y1;
                    }
                    return OK;
                }
                let s0 = n1;
                let mut h0 = 0usize;
                let mut h1 = 0usize;
                for (p, dst) in out.iter_mut().enumerate() {
                    let x0 = xi[2 * p];
                    let x1 = xi[2 * p + 1];
                    if x0.is_nan() || x1.is_nan() {
                        *dst = f64::NAN;
                        continue;
                    }
                    let i0 = find_interval_rgi_hint(g0, x0, h0);
                    let i1 = find_interval_rgi_hint(g1, x1, h1);
                    h0 = i0;
                    h1 = i1;
                    let y0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0]);
                    let y1 = (x1 - g1[i1]) / (g1[i1 + 1] - g1[i1]);
                    let om0 = 1.0 - y0;
                    let om1 = 1.0 - y1;
                    let b0 = i0 * s0 + i1;
                    let b1 = b0 + s0;
                    let mut res = 0.0_f64;
                    res += values[b0] * om0 * om1;
                    res += values[b0 + 1] * om0 * y1;
                    res += values[b1] * y0 * om1;
                    res += values[b1 + 1] * y0 * y1;
                    *dst = res;
                }
            }
            3 if lens[0] >= 2 && lens[1] >= 2 && lens[2] >= 2 => {
                // Match SciPy's exact `_evaluate_linear` hypercube weighting and accumulation
                // order so ascending/descending tests agree bit-for-bit (0 ULP).
                // `trilinear_interp_f64` uses `v0 + (v1 - v0) * t`, which differs by ~1 ULP
                // under axis reversal.
                let (g0, g1, g2) = (grids[0], grids[1], grids[2]);
                let (s0, s1) = (strides[0], strides[1]);
                let mut h0 = 0usize;
                let mut h1 = 0usize;
                let mut h2 = 0usize;

                for (p, dst) in out.iter_mut().enumerate() {
                    let x0 = xi[3 * p];
                    let x1 = xi[3 * p + 1];
                    let x2 = xi[3 * p + 2];
                    if x0.is_nan() || x1.is_nan() || x2.is_nan() {
                        *dst = f64::NAN;
                        continue;
                    }
                    let i0 = find_interval_rgi_hint(g0, x0, h0);
                    let i1 = find_interval_rgi_hint(g1, x1, h1);
                    let i2 = find_interval_rgi_hint(g2, x2, h2);
                    h0 = i0;
                    h1 = i1;
                    h2 = i2;
                    let b00 = i0 * s0 + i1 * s1 + i2;
                    let b01 = b00 + s1;
                    let b10 = b00 + s0;
                    let b11 = b10 + s1;
                    let y0 = (x0 - g0[i0]) / (g0[i0 + 1] - g0[i0]);
                    let y1 = (x1 - g1[i1]) / (g1[i1 + 1] - g1[i1]);
                    let y2 = (x2 - g2[i2]) / (g2[i2 + 1] - g2[i2]);
                    let om0 = 1.0 - y0;
                    let om1 = 1.0 - y1;
                    let om2 = 1.0 - y2;
                    let mut acc = 0.0_f64;
                    acc += values[b00] * ((om0 * om1) * om2);
                    acc += values[b00 + 1] * ((om0 * om1) * y2);
                    acc += values[b01] * ((om0 * y1) * om2);
                    acc += values[b01 + 1] * ((om0 * y1) * y2);
                    acc += values[b10] * ((y0 * om1) * om2);
                    acc += values[b10 + 1] * ((y0 * om1) * y2);
                    acc += values[b11] * ((y0 * y1) * om2);
                    acc += values[b11 + 1] * ((y0 * y1) * y2);
                    *dst = acc;
                }
            }
            _ => {
                let mut hints = [0usize; MAX_RGI_LINEAR_DIMS];
                let mut idxs = [0usize; MAX_RGI_LINEAR_DIMS];
                let mut ys = [0.0_f64; MAX_RGI_LINEAR_DIMS];
                let n_corners = 1usize << ndim;
                for (p, dst) in out.iter_mut().enumerate() {
                    let base = p * ndim;
                    let mut has_nan = false;
                    for d in 0..ndim {
                        let xv = xi[base + d];
                        if xv.is_nan() {
                            has_nan = true;
                            break;
                        }
                        if lens[d] == 1 {
                            idxs[d] = 0;
                            ys[d] = 0.0;
                        } else {
                            let i = find_interval_rgi_hint(grids[d], xv, hints[d]);
                            hints[d] = i;
                            idxs[d] = i;
                            ys[d] = (xv - grids[d][i]) / (grids[d][i + 1] - grids[d][i]);
                        }
                    }
                    if has_nan {
                        *dst = f64::NAN;
                        continue;
                    }
                    let mut acc = 0.0_f64;
                    for mask in 0..n_corners {
                        let mut flat = 0usize;
                        let mut w = 1.0_f64;
                        for d in 0..ndim {
                            let bit = (mask >> (ndim - 1 - d)) & 1;
                            if bit == 0 {
                                flat += idxs[d] * strides[d];
                                w *= 1.0 - ys[d];
                            } else {
                                let hi = if lens[d] == 1 { 0 } else { idxs[d] + 1 };
                                flat += hi * strides[d];
                                w *= ys[d];
                            }
                        }
                        acc += values[flat] * w;
                    }
                    *dst = acc;
                }
            }
        }
        OK
    })
}

/// Fused N-D rectilinear grid nearest-neighbor interpolation (real `f64`, scalar output).
/// Matches SciPy's exact half-point rule: `norm_dist <= 0.5` rounds down.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_rgi_nearest_f64(
    grid_ptrs: *const *const f64,
    grid_lens: *const usize,
    ndim: usize,
    values: *const f64,
    values_len: usize,
    xi: *const f64,
    npts: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || ndim > MAX_RGI_NEAREST_DIMS || npts == 0 {
            return DECLINED;
        }
        let ptrs = slice(grid_ptrs, ndim);
        let lens = slice(grid_lens, ndim);
        let mut expected = 1usize;
        for &l in lens {
            if l == 0 {
                return DECLINED;
            }
            expected = match expected.checked_mul(l) {
                Some(v) => v,
                None => return DECLINED,
            };
        }
        if values_len != expected {
            return DECLINED;
        }
        let values = slice(values, values_len);
        let xi_len = match npts.checked_mul(ndim) {
            Some(v) => v,
            None => return DECLINED,
        };
        let xi = slice(xi, xi_len);
        let out = slice_mut(out, npts);
        if overlaps(out, values) || overlaps(out, xi) {
            return DECLINED;
        }

        let mut grids: [&[f64]; MAX_RGI_NEAREST_DIMS] = [&[]; MAX_RGI_NEAREST_DIMS];
        for d in 0..ndim {
            let g = slice(ptrs[d], lens[d]);
            if overlaps(out, g) || !is_strictly_ascending(g) {
                return DECLINED;
            }
            grids[d] = g;
        }

        let mut strides = [1usize; MAX_RGI_NEAREST_DIMS];
        for d in (0..ndim - 1).rev() {
            strides[d] = strides[d + 1] * lens[d + 1];
        }

        let mut hints = [0usize; MAX_RGI_NEAREST_DIMS];
        for (p, dst) in out.iter_mut().enumerate() {
            let base = p * ndim;
            let mut has_nan = false;
            let mut flat = 0usize;
            for d in 0..ndim {
                let xv = xi[base + d];
                if xv.is_nan() {
                    has_nan = true;
                    break;
                }
                if lens[d] > 1 {
                    let g = grids[d];
                    let i = find_interval_rgi_hint(g, xv, hints[d]);
                    hints[d] = i;
                    let y = (xv - g[i]) / (g[i + 1] - g[i]);
                    let idx = if y <= 0.5 { i } else { i + 1 };
                    flat += idx * strides[d];
                }
            }
            *dst = if has_nan { f64::NAN } else { values[flat] };
        }
        OK
    })
}

/// Evaluate an N-D tensor-product `NdBSpline` matching `scipy/interpolate/src/__fitpack.cc`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rsci_ndbspline_eval_f64(
    xi: *const f64,
    npts: usize,
    ndim: usize,
    t: *const f64,
    max_len_t: usize,
    len_t: *const i64,
    k: *const i64,
    nu: *const i64,
    extrapolate: i32,
    c1: *const f64,
    num_c1: usize,
    num_c_tr: usize,
    strides_c1: *const i64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if npts == 0 || ndim == 0 || ndim > MAX_NDBSPLINE_STACK_DIMS || num_c_tr == 0 {
            return DECLINED;
        }
        let len_t = slice(len_t, ndim);
        let k = slice(k, ndim);
        let nu = slice(nu, ndim);
        let strides_c1 = slice(strides_c1, ndim);
        let xi_len = match npts.checked_mul(ndim) {
            Some(v) => v,
            None => return DECLINED,
        };
        let t_len = match ndim.checked_mul(max_len_t) {
            Some(v) => v,
            None => return DECLINED,
        };
        let out_len = match npts.checked_mul(num_c_tr) {
            Some(v) => v,
            None => return DECLINED,
        };
        let xi = slice(xi, xi_len);
        let t = slice(t, t_len);
        let c1 = slice(c1, num_c1);
        let out = slice_mut(out, out_len);
        if overlaps(out, xi) || overlaps(out, t) || overlaps(out, c1) {
            return DECLINED;
        }

        let mut max_k = 0usize;
        let mut all_nu_zero = true;
        let mut has_zero_deriv = false;
        let mut n_arr = [0usize; MAX_NDBSPLINE_STACK_DIMS];
        let mut k_arr = [0usize; MAX_NDBSPLINE_STACK_DIMS];
        let mut nu_arr = [0usize; MAX_NDBSPLINE_STACK_DIMS];
        let mut st_arr = [0usize; MAX_NDBSPLINE_STACK_DIMS];
        let mut lt_arr = [0usize; MAX_NDBSPLINE_STACK_DIMS];

        for d in 0..ndim {
            if k[d] < 0 || nu[d] < 0 || len_t[d] < 0 || strides_c1[d] < 0 {
                return DECLINED;
            }
            let kd = k[d] as usize;
            let nud = nu[d] as usize;
            let ltd = len_t[d] as usize;
            if ltd > max_len_t || ltd < 2 * kd + 2 {
                return DECLINED;
            }
            let nd = ltd - kd - 1;
            let td = &t[d * max_len_t..d * max_len_t + ltd];
            if !is_non_decreasing(td) || td[nd] <= td[kd] {
                return DECLINED;
            }
            if nud > kd + 1 {
                has_zero_deriv = true;
            }
            if nud != 0 {
                all_nu_zero = false;
            }
            if kd > max_k {
                max_k = kd;
            }
            k_arr[d] = kd;
            nu_arr[d] = nud;
            lt_arr[d] = ltd;
            n_arr[d] = nd;
            st_arr[d] = strides_c1[d] as usize;
        }
        if max_k > STACK_DEGREE {
            return DECLINED;
        }

        if has_zero_deriv {
            out.fill(0.0);
            return OK;
        }

        let mut max_off = num_c_tr - 1;
        for d in 0..ndim {
            let term = match (n_arr[d] - 1).checked_mul(st_arr[d]) {
                Some(v) => v,
                None => return DECLINED,
            };
            max_off = match max_off.checked_add(term) {
                Some(v) => v,
                None => return DECLINED,
            };
        }
        if max_off >= num_c1 {
            return DECLINED;
        }

        let extrap = extrapolate != 0;
        let mut hh = [0.0_f64; STACK_DEGREE + 1];

        // Specialized separable fast path for 2-D scalar output.
        if ndim == 2 && num_c_tr == 1 {
            let (k0, k1) = (k_arr[0], k_arr[1]);
            let (n0, n1) = (n_arr[0], n_arr[1]);
            let (s0, s1) = (st_arr[0], st_arr[1]);
            let (nu0, nu1) = (nu_arr[0], nu_arr[1]);
            let t0 = &t[0..lt_arr[0]];
            let t1 = &t[max_len_t..max_len_t + lt_arr[1]];
            let (t0_lo, t0_hi) = (t0[k0], t0[n0]);
            let (t1_lo, t1_hi) = (t1[k1], t1[n1]);
            let mut h0 = k0;
            let mut h1 = k1;
            let mut b0 = [0.0_f64; STACK_DEGREE + 1];
            let mut b1 = [0.0_f64; STACK_DEGREE + 1];

            for (p, dst) in out.iter_mut().enumerate() {
                let x0 = xi[2 * p];
                let x1 = xi[2 * p + 1];
                if x0.is_nan()
                    || x1.is_nan()
                    || (!extrap && (x0 < t0_lo || x0 > t0_hi || x1 < t1_lo || x1 > t1_hi))
                {
                    *dst = f64::NAN;
                    continue;
                }
                let i0 = find_knot_span_scipy(t0, k0, n0, x0, h0);
                let i1 = find_knot_span_scipy(t1, k1, n1, x1, h1);
                h0 = i0;
                h1 = i1;
                eval_de_boor_d_scipy(t0, x0, k0, i0, nu0, &mut b0[..=k0], &mut hh[..=k0]);
                eval_de_boor_d_scipy(t1, x1, k1, i1, nu1, &mut b1[..=k1], &mut hh[..=k1]);
                let base0 = i0 - k0;
                let base1 = i1 - k1;
                let mut acc = 0.0_f64;
                if s1 == 1 {
                    for (a, &b0a) in b0.iter().enumerate().take(k0 + 1) {
                        let row = (base0 + a) * s0 + base1;
                        let mut rsum = 0.0_f64;
                        for b in 0..=k1 {
                            rsum += c1[row + b] * b1[b];
                        }
                        acc += rsum * b0a;
                    }
                } else {
                    for (a, &b0a) in b0.iter().enumerate().take(k0 + 1) {
                        let row = (base0 + a) * s0;
                        let mut rsum = 0.0_f64;
                        for b in 0..=k1 {
                            rsum += c1[row + (base1 + b) * s1] * b1[b];
                        }
                        acc += rsum * b0a;
                    }
                }
                *dst = acc;
            }
            return OK;
        }

        // Specialized separable fast path for 3-D scalar output.
        if ndim == 3 && num_c_tr == 1 {
            let (k0, k1, k2) = (k_arr[0], k_arr[1], k_arr[2]);
            let (n0, n1, n2) = (n_arr[0], n_arr[1], n_arr[2]);
            let (s0, s1, s2) = (st_arr[0], st_arr[1], st_arr[2]);
            let (nu0, nu1, nu2) = (nu_arr[0], nu_arr[1], nu_arr[2]);
            let t0 = &t[0..lt_arr[0]];
            let t1 = &t[max_len_t..max_len_t + lt_arr[1]];
            let t2 = &t[2 * max_len_t..2 * max_len_t + lt_arr[2]];
            let (t0_lo, t0_hi) = (t0[k0], t0[n0]);
            let (t1_lo, t1_hi) = (t1[k1], t1[n1]);
            let (t2_lo, t2_hi) = (t2[k2], t2[n2]);
            let mut h0 = k0;
            let mut h1 = k1;
            let mut h2 = k2;
            let mut b0 = [0.0_f64; STACK_DEGREE + 1];
            let mut b1 = [0.0_f64; STACK_DEGREE + 1];
            let mut b2 = [0.0_f64; STACK_DEGREE + 1];

            for (p, dst) in out.iter_mut().enumerate() {
                let x0 = xi[3 * p];
                let x1 = xi[3 * p + 1];
                let x2 = xi[3 * p + 2];
                if x0.is_nan()
                    || x1.is_nan()
                    || x2.is_nan()
                    || (!extrap
                        && (x0 < t0_lo
                            || x0 > t0_hi
                            || x1 < t1_lo
                            || x1 > t1_hi
                            || x2 < t2_lo
                            || x2 > t2_hi))
                {
                    *dst = f64::NAN;
                    continue;
                }
                let i0 = find_knot_span_scipy(t0, k0, n0, x0, h0);
                let i1 = find_knot_span_scipy(t1, k1, n1, x1, h1);
                let i2 = find_knot_span_scipy(t2, k2, n2, x2, h2);
                h0 = i0;
                h1 = i1;
                h2 = i2;
                eval_de_boor_d_scipy(t0, x0, k0, i0, nu0, &mut b0[..=k0], &mut hh[..=k0]);
                eval_de_boor_d_scipy(t1, x1, k1, i1, nu1, &mut b1[..=k1], &mut hh[..=k1]);
                eval_de_boor_d_scipy(t2, x2, k2, i2, nu2, &mut b2[..=k2], &mut hh[..=k2]);
                let base0 = i0 - k0;
                let base1 = i1 - k1;
                let base2 = i2 - k2;
                let mut acc = 0.0_f64;
                if s2 == 1 {
                    for (a, &b0a) in b0.iter().enumerate().take(k0 + 1) {
                        let o0 = (base0 + a) * s0;
                        let mut s_plane = 0.0_f64;
                        for (b, &b1b) in b1.iter().enumerate().take(k1 + 1) {
                            let row = o0 + (base1 + b) * s1 + base2;
                            let mut s_line = 0.0_f64;
                            for c_idx in 0..=k2 {
                                s_line += c1[row + c_idx] * b2[c_idx];
                            }
                            s_plane += s_line * b1b;
                        }
                        acc += s_plane * b0a;
                    }
                } else {
                    for (a, &b0a) in b0.iter().enumerate().take(k0 + 1) {
                        let o0 = (base0 + a) * s0;
                        let mut s_plane = 0.0_f64;
                        for (b, &b1b) in b1.iter().enumerate().take(k1 + 1) {
                            let o1 = o0 + (base1 + b) * s1;
                            let mut s_line = 0.0_f64;
                            for c_idx in 0..=k2 {
                                s_line += c1[o1 + (base2 + c_idx) * s2] * b2[c_idx];
                            }
                            s_plane += s_line * b1b;
                        }
                        acc += s_plane * b0a;
                    }
                }
                *dst = acc;
            }
            return OK;
        }

        // General N-D path (also supports num_c_tr > 1 and arbitrary nu).
        let _ = all_nu_zero;
        let mut bases = [[0.0_f64; STACK_DEGREE + 1]; MAX_NDBSPLINE_STACK_DIMS];
        let mut hints = [0usize; MAX_NDBSPLINE_STACK_DIMS];
        let mut idxs = [0usize; MAX_NDBSPLINE_STACK_DIMS];
        hints[..ndim].copy_from_slice(&k_arr[..ndim]);
        let mut volume = 1usize;
        for &kd in k_arr.iter().take(ndim) {
            volume = match volume.checked_mul(kd + 1) {
                Some(v) => v,
                None => return DECLINED,
            };
        }

        for p in 0..npts {
            let mut oob = false;
            for d in 0..ndim {
                let xd = xi[p * ndim + d];
                let kd = k_arr[d];
                let nd = n_arr[d];
                let td = &t[d * max_len_t..d * max_len_t + lt_arr[d]];
                if xd.is_nan() || (!extrap && (xd < td[kd] || xd > td[nd])) {
                    oob = true;
                    break;
                }
                let id = find_knot_span_scipy(td, kd, nd, xd, hints[d]);
                hints[d] = id;
                idxs[d] = id;
                eval_de_boor_d_scipy(
                    td,
                    xd,
                    kd,
                    id,
                    nu_arr[d],
                    &mut bases[d][..=kd],
                    &mut hh[..=kd],
                );
            }
            let out_row = &mut out[p * num_c_tr..(p + 1) * num_c_tr];
            if oob {
                out_row.fill(f64::NAN);
                continue;
            }
            out_row.fill(0.0);
            for flat in 0..volume {
                let mut rem = flat;
                let mut c_base = 0usize;
                let mut factor = 1.0_f64;
                for d in (0..ndim).rev() {
                    let kp1 = k_arr[d] + 1;
                    let idx_d = rem % kp1;
                    rem /= kp1;
                    factor *= bases[d][idx_d];
                    c_base += (idx_d + idxs[d] - k_arr[d]) * st_arr[d];
                }
                let c_slice = &c1[c_base..c_base + num_c_tr];
                for (dst, &cv) in out_row.iter_mut().zip(c_slice) {
                    *dst += cv * factor;
                }
            }
        }
        OK
    })
}

/// Evaluate a 2-D FITPACK bivariate B-spline on a rectilinear grid `x` x `y` into `out`
/// of shape `(mx, my)` (C-contiguous), matching `dfitpack.c::bispev` / `fpbisp`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rsci_bispev_f64(
    tx: *const f64,
    n_tx: usize,
    ty: *const f64,
    n_ty: usize,
    c: *const f64,
    n_c: usize,
    kx: usize,
    ky: usize,
    x: *const f64,
    mx: usize,
    y: *const f64,
    my: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if !(1..=5).contains(&kx) || !(1..=5).contains(&ky) || mx == 0 || my == 0 {
            return DECLINED;
        }
        if n_tx < 2 * kx + 2 || n_ty < 2 * ky + 2 {
            return DECLINED;
        }
        let nkx = n_tx - kx - 1;
        let nky = n_ty - ky - 1;
        let expected_c = match nkx.checked_mul(nky) {
            Some(v) => v,
            None => return DECLINED,
        };
        if n_c != expected_c {
            return DECLINED;
        }
        let out_len = match mx.checked_mul(my) {
            Some(v) => v,
            None => return DECLINED,
        };
        let tx = slice(tx, n_tx);
        let ty = slice(ty, n_ty);
        let c = slice(c, n_c);
        let x = slice(x, mx);
        let y = slice(y, my);
        let out = slice_mut(out, out_len);
        if overlaps(out, tx) || overlaps(out, ty) || overlaps(out, c) {
            return DECLINED;
        }
        if !is_non_decreasing(tx)
            || !is_non_decreasing(ty)
            || !is_non_decreasing(x)
            || !is_non_decreasing(y)
        {
            return DECLINED;
        }
        // Reject NaN queries so native handles them identically.
        if x.iter().any(|v| v.is_nan()) || y.iter().any(|v| v.is_nan()) {
            return DECLINED;
        }

        let kx1 = kx + 1;
        let ky1 = ky + 1;
        let (xb, xe) = (tx[kx], tx[nkx]);
        let (yb, ye) = (ty[ky], ty[nky]);

        let mut wx = vec![0.0_f64; mx * kx1];
        let mut lx = vec![0usize; mx];
        let mut l = kx;
        let mut h = [0.0_f64; 6];
        for i in 0..mx {
            let arg = x[i].clamp(xb, xe);
            while l + 1 < nkx && arg >= tx[l + 1] {
                l += 1;
            }
            eval_fpbspl(tx, kx, arg, l, &mut h[..kx1]);
            lx[i] = l - kx;
            wx[i * kx1..(i + 1) * kx1].copy_from_slice(&h[..kx1]);
        }

        let mut wy = vec![0.0_f64; my * ky1];
        let mut ly = vec![0usize; my];
        l = ky;
        for j in 0..my {
            let arg = y[j].clamp(yb, ye);
            while l + 1 < nky && arg >= ty[l + 1] {
                l += 1;
            }
            eval_fpbspl(ty, ky, arg, l, &mut h[..ky1]);
            ly[j] = l - ky;
            wy[j * ky1..(j + 1) * ky1].copy_from_slice(&h[..ky1]);
        }

        if kx == 3 && ky == 3 {
            for i in 0..mx {
                let bx = lx[i] * nky;
                let wx0 = wx[i * 4];
                let wx1 = wx[i * 4 + 1];
                let wx2 = wx[i * 4 + 2];
                let wx3 = wx[i * 4 + 3];
                let r0 = &c[bx..bx + nky];
                let r1 = &c[bx + nky..bx + 2 * nky];
                let r2 = &c[bx + 2 * nky..bx + 3 * nky];
                let r3 = &c[bx + 3 * nky..bx + 4 * nky];
                let out_row = &mut out[i * my..(i + 1) * my];
                for j in 0..my {
                    let by = ly[j];
                    let wy0 = wy[j * 4];
                    let wy1 = wy[j * 4 + 1];
                    let wy2 = wy[j * 4 + 2];
                    let wy3 = wy[j * 4 + 3];
                    let mut sp = 0.0_f64;
                    sp += (r0[by] * wx0) * wy0;
                    sp += (r0[by + 1] * wx0) * wy1;
                    sp += (r0[by + 2] * wx0) * wy2;
                    sp += (r0[by + 3] * wx0) * wy3;
                    sp += (r1[by] * wx1) * wy0;
                    sp += (r1[by + 1] * wx1) * wy1;
                    sp += (r1[by + 2] * wx1) * wy2;
                    sp += (r1[by + 3] * wx1) * wy3;
                    sp += (r2[by] * wx2) * wy0;
                    sp += (r2[by + 1] * wx2) * wy1;
                    sp += (r2[by + 2] * wx2) * wy2;
                    sp += (r2[by + 3] * wx2) * wy3;
                    sp += (r3[by] * wx3) * wy0;
                    sp += (r3[by + 1] * wx3) * wy1;
                    sp += (r3[by + 2] * wx3) * wy2;
                    sp += (r3[by + 3] * wx3) * wy3;
                    out_row[j] = sp;
                }
            }
        } else {
            for i in 0..mx {
                let bx = lx[i] * nky;
                let wxi = &wx[i * kx1..(i + 1) * kx1];
                let out_row = &mut out[i * my..(i + 1) * my];
                for j in 0..my {
                    let by = ly[j];
                    let wyj = &wy[j * ky1..(j + 1) * ky1];
                    let mut sp = 0.0_f64;
                    for a in 0..kx1 {
                        let row = &c[bx + a * nky + by..bx + a * nky + by + ky1];
                        let wa = wxi[a];
                        for b in 0..ky1 {
                            sp += (row[b] * wa) * wyj[b];
                        }
                    }
                    out_row[j] = sp;
                }
            }
        }
        OK
    })
}

/// Evaluate a 2-D FITPACK bivariate B-spline at scattered pairs `(x[i], y[i])` into `out`,
/// matching `dfitpack.c::bispeu` / `fpbisp`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rsci_bispeu_f64(
    tx: *const f64,
    n_tx: usize,
    ty: *const f64,
    n_ty: usize,
    c: *const f64,
    n_c: usize,
    kx: usize,
    ky: usize,
    x: *const f64,
    y: *const f64,
    m: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if !(1..=5).contains(&kx) || !(1..=5).contains(&ky) || m == 0 {
            return DECLINED;
        }
        if n_tx < 2 * kx + 2 || n_ty < 2 * ky + 2 {
            return DECLINED;
        }
        let nkx = n_tx - kx - 1;
        let nky = n_ty - ky - 1;
        let expected_c = match nkx.checked_mul(nky) {
            Some(v) => v,
            None => return DECLINED,
        };
        if n_c != expected_c {
            return DECLINED;
        }
        let tx = slice(tx, n_tx);
        let ty = slice(ty, n_ty);
        let c = slice(c, n_c);
        let x = slice(x, m);
        let y = slice(y, m);
        let out = slice_mut(out, m);
        if overlaps(out, tx) || overlaps(out, ty) || overlaps(out, c) {
            return DECLINED;
        }
        if !is_non_decreasing(tx) || !is_non_decreasing(ty) {
            return DECLINED;
        }

        let (xb, xe) = (tx[kx], tx[nkx]);
        let (yb, ye) = (ty[ky], ty[nky]);
        let mut hx = kx;
        let mut hy = ky;
        let mut wx = [0.0_f64; 6];
        let mut wy = [0.0_f64; 6];

        if kx == 3 && ky == 3 {
            for (i, dst) in out.iter_mut().enumerate() {
                let xv = x[i];
                let yv = y[i];
                if xv.is_nan() || yv.is_nan() {
                    *dst = f64::NAN;
                    continue;
                }
                let ax = xv.clamp(xb, xe);
                let ay = yv.clamp(yb, ye);
                let lx = find_fpbisp_span(tx, kx, nkx, ax, hx);
                let ly = find_fpbisp_span(ty, ky, nky, ay, hy);
                hx = lx;
                hy = ly;
                eval_fpbspl(tx, 3, ax, lx, &mut wx[..4]);
                eval_fpbspl(ty, 3, ay, ly, &mut wy[..4]);
                let bx = (lx - 3) * nky + (ly - 3);
                let b1 = bx + nky;
                let b2 = b1 + nky;
                let b3 = b2 + nky;
                let mut sp = 0.0_f64;
                sp += (c[bx] * wx[0]) * wy[0];
                sp += (c[bx + 1] * wx[0]) * wy[1];
                sp += (c[bx + 2] * wx[0]) * wy[2];
                sp += (c[bx + 3] * wx[0]) * wy[3];
                sp += (c[b1] * wx[1]) * wy[0];
                sp += (c[b1 + 1] * wx[1]) * wy[1];
                sp += (c[b1 + 2] * wx[1]) * wy[2];
                sp += (c[b1 + 3] * wx[1]) * wy[3];
                sp += (c[b2] * wx[2]) * wy[0];
                sp += (c[b2 + 1] * wx[2]) * wy[1];
                sp += (c[b2 + 2] * wx[2]) * wy[2];
                sp += (c[b2 + 3] * wx[2]) * wy[3];
                sp += (c[b3] * wx[3]) * wy[0];
                sp += (c[b3 + 1] * wx[3]) * wy[1];
                sp += (c[b3 + 2] * wx[3]) * wy[2];
                sp += (c[b3 + 3] * wx[3]) * wy[3];
                *dst = sp;
            }
        } else {
            let kx1 = kx + 1;
            let ky1 = ky + 1;
            for (i, dst) in out.iter_mut().enumerate() {
                let xv = x[i];
                let yv = y[i];
                if xv.is_nan() || yv.is_nan() {
                    *dst = f64::NAN;
                    continue;
                }
                let ax = xv.clamp(xb, xe);
                let ay = yv.clamp(yb, ye);
                let lx = find_fpbisp_span(tx, kx, nkx, ax, hx);
                let ly = find_fpbisp_span(ty, ky, nky, ay, hy);
                hx = lx;
                hy = ly;
                eval_fpbspl(tx, kx, ax, lx, &mut wx[..kx1]);
                eval_fpbspl(ty, ky, ay, ly, &mut wy[..ky1]);
                let bx = (lx - kx) * nky + (ly - ky);
                let mut sp = 0.0_f64;
                for a in 0..kx1 {
                    let row = &c[bx + a * nky..bx + a * nky + ky1];
                    let wa = wx[a];
                    for b in 0..ky1 {
                        sp += (row[b] * wa) * wy[b];
                    }
                }
                *dst = sp;
            }
        }
        OK
    })
}

#[inline]
fn eval_rbf_kernel_sq<const K: i32>(sq: f64) -> f64 {
    match K {
        0 => -sq.sqrt(), // linear
        1 => {
            // thin_plate_spline
            if sq == 0.0 { 0.0 } else { 0.5 * sq * sq.ln() }
        }
        2 => sq * sq.sqrt(),          // cubic
        3 => -(sq * sq * sq.sqrt()),  // quintic
        4 => -(sq + 1.0).sqrt(),      // multiquadric
        5 => 1.0 / (sq + 1.0).sqrt(), // inverse_multiquadric
        6 => 1.0 / (sq + 1.0),        // inverse_quadratic
        7 => (-sq).exp(),             // gaussian
        _ => f64::NAN,
    }
}

#[allow(clippy::too_many_arguments)]
fn rbf_eval_scalar<const K: i32>(
    x: &[f64],
    q: usize,
    ndim: usize,
    y: &[f64],
    p: usize,
    epsilon: f64,
    powers: &[i64],
    r: usize,
    shift: &[f64],
    scale: &[f64],
    coeffs: &[f64],
    coeffs_sr: usize,
    out: &mut [f64],
) {
    let unit_eps = epsilon == 1.0;
    let eps2 = epsilon * epsilon;
    let use_eps2 = !unit_eps && eps2.is_finite() && eps2 > 0.0;
    for qi in 0..q {
        let xq = &x[qi * ndim..(qi + 1) * ndim];
        let mut acc = 0.0_f64;
        if unit_eps {
            for pi in 0..p {
                let yp = &y[pi * ndim..(pi + 1) * ndim];
                let mut sq = 0.0_f64;
                for d in 0..ndim {
                    let diff = xq[d] - yp[d];
                    sq += diff * diff;
                }
                acc += eval_rbf_kernel_sq::<K>(sq) * coeffs[pi * coeffs_sr];
            }
        } else if use_eps2 {
            for pi in 0..p {
                let yp = &y[pi * ndim..(pi + 1) * ndim];
                let mut sq = 0.0_f64;
                for d in 0..ndim {
                    let diff = xq[d] - yp[d];
                    sq += diff * diff;
                }
                acc += eval_rbf_kernel_sq::<K>(sq * eps2) * coeffs[pi * coeffs_sr];
            }
        } else {
            for pi in 0..p {
                let yp = &y[pi * ndim..(pi + 1) * ndim];
                let mut sq = 0.0_f64;
                for d in 0..ndim {
                    let diff = xq[d] * epsilon - yp[d] * epsilon;
                    sq += diff * diff;
                }
                acc += eval_rbf_kernel_sq::<K>(sq) * coeffs[pi * coeffs_sr];
            }
        }
        for ri in 0..r {
            let pw = &powers[ri * ndim..(ri + 1) * ndim];
            let mut mono = 1.0_f64;
            for d in 0..ndim {
                let e = pw[d];
                if e > 0 && e <= i32::MAX as i64 {
                    let z = (xq[d] - shift[d]) / scale[d];
                    mono *= z.powi(e as i32);
                } else if e != 0 {
                    let z = (xq[d] - shift[d]) / scale[d];
                    mono *= z.powf(e as f64);
                }
            }
            acc += mono * coeffs[(p + ri) * coeffs_sr];
        }
        out[qi] = acc;
    }
}

#[inline]
fn eval_rbf_kernel_sq_dyn(kernel_id: i32, sq: f64) -> f64 {
    match kernel_id {
        0 => eval_rbf_kernel_sq::<0>(sq),
        1 => eval_rbf_kernel_sq::<1>(sq),
        2 => eval_rbf_kernel_sq::<2>(sq),
        3 => eval_rbf_kernel_sq::<3>(sq),
        4 => eval_rbf_kernel_sq::<4>(sq),
        5 => eval_rbf_kernel_sq::<5>(sq),
        6 => eval_rbf_kernel_sq::<6>(sq),
        7 => eval_rbf_kernel_sq::<7>(sq),
        _ => f64::NAN,
    }
}

/// Fused zero-allocation evaluation of `scipy.interpolate.RBFInterpolator`
/// (`compute_interpolation`). Avoids materializing the `(Q, P + R)` design matrix.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rsci_rbf_eval_f64(
    x: *const f64,
    q: usize,
    ndim: usize,
    y: *const f64,
    p: usize,
    kernel_id: i32,
    epsilon: f64,
    powers: *const i64,
    r: usize,
    shift: *const f64,
    scale: *const f64,
    coeffs: *const f64,
    s: usize,
    coeffs_sr: usize,
    coeffs_sc: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if q == 0 || ndim == 0 || p == 0 || s == 0 || !(0..=7).contains(&kernel_id) {
            return DECLINED;
        }
        if !epsilon.is_finite() {
            return DECLINED;
        }
        let x = slice(x, q * ndim);
        let y = slice(y, p * ndim);
        let powers = slice(powers, r * ndim);
        let shift = slice(shift, ndim);
        let scale = slice(scale, ndim);
        let pr = p + r;
        let coeffs_span = match (pr - 1)
            .checked_mul(coeffs_sr)
            .and_then(|a| {
                (s - 1)
                    .checked_mul(coeffs_sc)
                    .and_then(|b| a.checked_add(b))
            })
            .and_then(|v| v.checked_add(1))
        {
            Some(v) => v,
            None => return DECLINED,
        };
        let coeffs = slice(coeffs, coeffs_span);
        let out = slice_mut(out, q * s);
        if overlaps(out, x) || overlaps(out, y) || overlaps(out, coeffs) {
            return DECLINED;
        }
        if r > 0 && (overlaps(out, shift) || overlaps(out, scale)) {
            return DECLINED;
        }

        if s == 1 {
            macro_rules! go {
                ($k:expr) => {
                    rbf_eval_scalar::<$k>(
                        x, q, ndim, y, p, epsilon, powers, r, shift, scale, coeffs, coeffs_sr, out,
                    )
                };
            }
            match kernel_id {
                0 => go!(0),
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                5 => go!(5),
                6 => go!(6),
                7 => go!(7),
                _ => return DECLINED,
            }
        } else {
            let unit_eps = epsilon == 1.0;
            for qi in 0..q {
                let xq = &x[qi * ndim..(qi + 1) * ndim];
                let out_row = &mut out[qi * s..(qi + 1) * s];
                out_row.fill(0.0);
                for pi in 0..p {
                    let yp = &y[pi * ndim..(pi + 1) * ndim];
                    let mut sq = 0.0_f64;
                    if unit_eps {
                        for d in 0..ndim {
                            let diff = xq[d] - yp[d];
                            sq += diff * diff;
                        }
                    } else {
                        for d in 0..ndim {
                            let diff = xq[d] * epsilon - yp[d] * epsilon;
                            sq += diff * diff;
                        }
                    }
                    let kv = eval_rbf_kernel_sq_dyn(kernel_id, sq);
                    let row_off = pi * coeffs_sr;
                    for (si, dst) in out_row.iter_mut().enumerate() {
                        *dst += kv * coeffs[row_off + si * coeffs_sc];
                    }
                }
                for ri in 0..r {
                    let pw = &powers[ri * ndim..(ri + 1) * ndim];
                    let mut mono = 1.0_f64;
                    for d in 0..ndim {
                        let e = pw[d];
                        if e > 0 && e <= i32::MAX as i64 {
                            let z = (xq[d] - shift[d]) / scale[d];
                            mono *= z.powi(e as i32);
                        } else if e != 0 {
                            let z = (xq[d] - shift[d]) / scale[d];
                            mono *= z.powf(e as f64);
                        }
                    }
                    let row_off = (p + ri) * coeffs_sr;
                    for (si, dst) in out_row.iter_mut().enumerate() {
                        *dst += mono * coeffs[row_off + si * coeffs_sc];
                    }
                }
            }
        }
        OK
    })
}

#[inline]
fn eval_legacy_rbf_kernel_sq<const K: i32>(sq: f64, inv_eps2: f64) -> f64 {
    match K {
        0 => (sq * inv_eps2 + 1.0).sqrt(),       // multiquadric
        1 => 1.0 / (sq * inv_eps2 + 1.0).sqrt(), // inverse_multiquadric
        2 => (-(sq * inv_eps2)).exp(),           // gaussian
        3 => sq.sqrt(),                          // linear
        4 => sq * sq.sqrt(),                     // cubic
        5 => sq * sq * sq.sqrt(),                // quintic
        6 => {
            // thin_plate
            if sq == 0.0 { 0.0 } else { 0.5 * sq * sq.ln() }
        }
        _ => f64::NAN,
    }
}

#[allow(clippy::too_many_arguments)]
fn legacy_rbf_eval_scalar<const K: i32>(
    xa: &[f64],
    ndim: usize,
    q: usize,
    xi: &[f64],
    n: usize,
    nodes: &[f64],
    nodes_sr: usize,
    inv_eps2: f64,
    out: &mut [f64],
) {
    if ndim == 2 && nodes_sr == 1 {
        let (x0, x1) = (&xa[..q], &xa[q..2 * q]);
        let (y0, y1) = (&xi[..n], &xi[n..2 * n]);
        for (qi, dst) in out.iter_mut().enumerate() {
            let qx = x0[qi];
            let qy = x1[qi];
            let mut acc = 0.0_f64;
            for ni in 0..n {
                let dx = qx - y0[ni];
                let dy = qy - y1[ni];
                let sq = dx * dx + dy * dy;
                acc += eval_legacy_rbf_kernel_sq::<K>(sq, inv_eps2) * nodes[ni];
            }
            *dst = acc;
        }
        return;
    }
    for (qi, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for ni in 0..n {
            let mut sq = 0.0_f64;
            for d in 0..ndim {
                let diff = xa[d * q + qi] - xi[d * n + ni];
                sq += diff * diff;
            }
            acc += eval_legacy_rbf_kernel_sq::<K>(sq, inv_eps2) * nodes[ni * nodes_sr];
        }
        *dst = acc;
    }
}

#[inline]
fn eval_legacy_rbf_kernel_sq_dyn(kernel_id: i32, sq: f64, inv_eps2: f64) -> f64 {
    match kernel_id {
        0 => eval_legacy_rbf_kernel_sq::<0>(sq, inv_eps2),
        1 => eval_legacy_rbf_kernel_sq::<1>(sq, inv_eps2),
        2 => eval_legacy_rbf_kernel_sq::<2>(sq, inv_eps2),
        3 => eval_legacy_rbf_kernel_sq::<3>(sq, inv_eps2),
        4 => eval_legacy_rbf_kernel_sq::<4>(sq, inv_eps2),
        5 => eval_legacy_rbf_kernel_sq::<5>(sq, inv_eps2),
        6 => eval_legacy_rbf_kernel_sq::<6>(sq, inv_eps2),
        _ => f64::NAN,
    }
}

/// Fused zero-allocation evaluation of legacy `scipy.interpolate.Rbf.__call__`
/// for `norm == 'euclidean'` and the 7 built-in string kernels.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rsci_legacy_rbf_eval_f64(
    xa: *const f64,
    ndim: usize,
    q: usize,
    xi: *const f64,
    n: usize,
    nodes: *const f64,
    s: usize,
    nodes_sr: usize,
    nodes_sc: usize,
    kernel_id: i32,
    epsilon: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || q == 0 || n == 0 || s == 0 || !(0..=6).contains(&kernel_id) {
            return DECLINED;
        }
        let inv_eps2 = if kernel_id <= 2 {
            if !epsilon.is_finite() || epsilon == 0.0 {
                return DECLINED;
            }
            let ie = 1.0 / epsilon;
            let ie2 = ie * ie;
            if !ie2.is_finite() || ie2 == 0.0 {
                return DECLINED;
            }
            ie2
        } else {
            1.0
        };
        let xa = slice(xa, ndim * q);
        let xi = slice(xi, ndim * n);
        let nodes_span = match (n - 1)
            .checked_mul(nodes_sr)
            .and_then(|a| (s - 1).checked_mul(nodes_sc).and_then(|b| a.checked_add(b)))
            .and_then(|v| v.checked_add(1))
        {
            Some(v) => v,
            None => return DECLINED,
        };
        let nodes = slice(nodes, nodes_span);
        let out = slice_mut(out, q * s);
        if overlaps(out, xa) || overlaps(out, xi) || overlaps(out, nodes) {
            return DECLINED;
        }

        if s == 1 {
            macro_rules! go {
                ($k:expr) => {
                    legacy_rbf_eval_scalar::<$k>(xa, ndim, q, xi, n, nodes, nodes_sr, inv_eps2, out)
                };
            }
            match kernel_id {
                0 => go!(0),
                1 => go!(1),
                2 => go!(2),
                3 => go!(3),
                4 => go!(4),
                5 => go!(5),
                6 => go!(6),
                _ => return DECLINED,
            }
        } else {
            for qi in 0..q {
                let out_row = &mut out[qi * s..(qi + 1) * s];
                out_row.fill(0.0);
                for ni in 0..n {
                    let mut sq = 0.0_f64;
                    for d in 0..ndim {
                        let diff = xa[d * q + qi] - xi[d * n + ni];
                        sq += diff * diff;
                    }
                    let kv = eval_legacy_rbf_kernel_sq_dyn(kernel_id, sq, inv_eps2);
                    let row_off = ni * nodes_sr;
                    for (si, dst) in out_row.iter_mut().enumerate() {
                        *dst += kv * nodes[row_off + si * nodes_sc];
                    }
                }
            }
        }
        OK
    })
}
