//! C ABI for the `interp1d` area. Cython side: `scipy/_rattle/_c_interp1d.pyx`.

use crate::abi::{DECLINED, OK, guard, slice, slice_mut};
use rattle_signal::{Tck, horner_cubic_const_f64, horner_cubic_f64, splint};

const TILE: usize = 512;
const STACK_DEGREE: usize = 16;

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
fn is_non_decreasing(t: &[f64]) -> bool {
    t.windows(2).all(|w| w[1] >= w[0])
}

/// Binary search with cursor hint for strictly ascending breakpoints `x` (`x.len() >= 2`).
/// Returns `idx` in `0..(x.len() - 1)` clamped to boundary intervals.
#[inline]
fn find_interval_hint(x: &[f64], xq: f64, hint: usize) -> usize {
    let m = x.len() - 1;
    if xq <= x[0] {
        return 0;
    }
    if xq >= x[m] {
        return m - 1;
    }
    if hint < m && xq >= x[hint] && xq < x[hint + 1] {
        return hint;
    }
    if hint + 1 < m && xq >= x[hint + 1] && xq < x[hint + 2] {
        return hint + 1;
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

/// Find knot span matching SciPy's `__fitpack.cc::_find_interval` exactly, using a cursor
/// hint followed by binary search.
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

/// Evaluate the `k + 1` non-zero B-splines on interval `ell` in-place (matching SciPy's
/// `__fitpack.cc::_deBoor_D` with `m = 0`, handling repeated knots identically).
#[inline]
fn eval_bspline_basis_scipy(t: &[f64], x: f64, k: usize, ell: usize, h: &mut [f64]) {
    h[0] = 1.0;
    for j in 1..=k {
        let mut saved = 0.0_f64;
        for r in 0..j {
            let xb = t[ell + r + 1];
            let xa = t[ell + r + 1 - j];
            let denom = xb - xa;
            let temp = if denom != 0.0 { h[r] / denom } else { 0.0 };
            h[r] = saved + (xb - x) * temp;
            saved = (x - xa) * temp;
        }
        h[j] = saved;
    }
}

/// Find knot span `i` in `k..n` with `t[i] <= x < t[i + 1]` (or last non-empty span at `t[n]`).
#[inline]
fn find_knot_span_hint(t: &[f64], k: usize, n: usize, x: f64, hint: usize) -> usize {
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
    if hint >= k && hint < n && t[hint] <= x && x < t[hint + 1] {
        return hint;
    }
    if hint >= k && hint + 1 < n && t[hint + 1] <= x && x < t[hint + 2] {
        return hint + 1;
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

/// Evaluate a single de Boor point with caller-provided scratch `d` of length `k + 1`.
#[inline]
fn de_boor_eval_scalar(
    t: &[f64],
    c: &[f64],
    k: usize,
    n: usize,
    x: f64,
    span: usize,
    d: &mut [f64],
) -> f64 {
    let i = span.min(n - 1);
    for (j, slot) in d.iter_mut().enumerate() {
        *slot = c[i + j - k];
    }
    for r in 1..=k {
        for j in (r..=k).rev() {
            let left = t[j + i - k];
            let right = t[j + 1 + i - r];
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

/// Evaluate 1-D real `f64` `PPoly` (`c` shape `(k, m)`, C-contiguous) at `xq` into `out`.
///
/// For cubic polynomials (`k == 4, dx == 0`), dispatches directly to `rattle_signal`'s
/// `horner_cubic_const_f64` (zero-gather run path) and `horner_cubic_f64` (tiled gather path)
/// with no copy of `c` or `x`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_ppoly_eval_f64(
    c: *const f64,
    k: usize,
    m: usize,
    x: *const f64,
    xq: *const f64,
    n: usize,
    dx: i32,
    extrapolate: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if k == 0 || m == 0 || n == 0 || dx < 0 {
            return DECLINED;
        }
        let c = slice(c, k * m);
        let x = slice(x, m + 1);
        let xq = slice(xq, n);
        let out = slice_mut(out, n);
        if overlaps(out, c) || overlaps(out, x) || !is_strictly_ascending(x) {
            return DECLINED;
        }

        let extrap = extrapolate != 0;
        let dx = dx as usize;
        let x_min = x[0];
        let x_max = x[m];
        let mut hint = 0usize;

        if dx >= k {
            for (dst, &xv) in out.iter_mut().zip(xq) {
                if xv.is_nan() || (!extrap && (xv < x_min || xv > x_max)) {
                    *dst = f64::NAN;
                } else {
                    *dst = 0.0;
                }
            }
            return OK;
        }

        if k == 4 && dx == 0 {
            let c0 = &c[0..m];
            let c1 = &c[m..2 * m];
            let c2 = &c[2 * m..3 * m];
            let c3 = &c[3 * m..4 * m];

            let mut bc0 = [0.0_f64; TILE];
            let mut bc1 = [0.0_f64; TILE];
            let mut bc2 = [0.0_f64; TILE];
            let mut bc3 = [0.0_f64; TILE];
            let mut bt = [0.0_f64; TILE];

            let mut off = 0usize;
            while off < n {
                let xv = xq[off];
                if xv.is_finite() && (extrap || (xv >= x_min && xv <= x_max)) {
                    let idx = find_interval_hint(x, xv, hint);
                    hint = idx;
                    let is_last = idx + 1 == m;
                    let lo = if idx == 0 && extrap {
                        -f64::MAX
                    } else {
                        x[idx]
                    };
                    let hi = if is_last && extrap {
                        f64::MAX
                    } else {
                        x[idx + 1]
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
                            x[idx],
                            &xq[off..end],
                            &mut out[off..end],
                        );
                        off = end;
                        continue;
                    }
                }

                let len = (n - off).min(TILE);
                let mut has_special = false;
                for j in 0..len {
                    let v = xq[off + j];
                    if !v.is_finite() || (!extrap && (v < x_min || v > x_max)) {
                        has_special = true;
                        bc0[j] = 0.0;
                        bc1[j] = 0.0;
                        bc2[j] = 0.0;
                        bc3[j] = f64::NAN;
                        bt[j] = 0.0;
                    } else {
                        let idx = find_interval_hint(x, v, hint);
                        hint = idx;
                        bc0[j] = c0[idx];
                        bc1[j] = c1[idx];
                        bc2[j] = c2[idx];
                        bc3[j] = c3[idx];
                        bt[j] = v - x[idx];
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
                if has_special {
                    for j in 0..len {
                        let v = xq[off + j];
                        if v.is_nan() || (!extrap && (v < x_min || v > x_max)) {
                            out[off + j] = f64::NAN;
                        } else if !v.is_finite() {
                            // Match SciPy's ascending-power evaluation on ±inf.
                            let idx = find_interval_hint(x, v, hint);
                            hint = idx;
                            let s = v - x[idx];
                            let mut z = 1.0_f64;
                            let mut res = c3[idx];
                            z *= s;
                            res += c2[idx] * z;
                            z *= s;
                            res += c1[idx] * z;
                            z *= s;
                            res += c0[idx] * z;
                            out[off + j] = res;
                        }
                    }
                }
                off += len;
            }
            return OK;
        }

        if k == 4 {
            let c0 = &c[0..m];
            let c1 = &c[m..2 * m];
            let c2 = &c[2 * m..3 * m];
            for (dst, &xv) in out.iter_mut().zip(xq) {
                if xv.is_nan() || (!extrap && (xv < x_min || xv > x_max)) {
                    *dst = f64::NAN;
                    continue;
                }
                let idx = find_interval_hint(x, xv, hint);
                hint = idx;
                let dt = xv - x[idx];
                *dst = match dx {
                    1 => (3.0 * c0[idx] * dt + 2.0 * c1[idx]) * dt + c2[idx],
                    2 => 6.0 * c0[idx] * dt + 2.0 * c1[idx],
                    3 => 6.0 * c0[idx],
                    _ => unreachable!(),
                };
            }
            return OK;
        }

        if dx == 0 {
            for (dst, &xv) in out.iter_mut().zip(xq) {
                if xv.is_nan() || (!extrap && (xv < x_min || xv > x_max)) {
                    *dst = f64::NAN;
                    continue;
                }
                let idx = find_interval_hint(x, xv, hint);
                hint = idx;
                let dt = xv - x[idx];
                let mut acc = 0.0_f64;
                for p in 0..k {
                    acc = acc * dt + c[p * m + idx];
                }
                *dst = acc;
            }
        } else {
            let new_k = k - dx;
            let mut factors_stack = [0.0_f64; STACK_DEGREE + 1];
            let mut factors_heap = Vec::new();
            let factors: &mut [f64] = if new_k <= factors_stack.len() {
                &mut factors_stack[..new_k]
            } else {
                factors_heap.resize(new_k, 0.0);
                &mut factors_heap[..]
            };
            for (p, slot) in factors.iter_mut().enumerate() {
                let deg = k - 1 - p;
                let mut f = 1.0_f64;
                for d in 0..dx {
                    f *= (deg - d) as f64;
                }
                *slot = f;
            }
            for (dst, &xv) in out.iter_mut().zip(xq) {
                if xv.is_nan() || (!extrap && (xv < x_min || xv > x_max)) {
                    *dst = f64::NAN;
                    continue;
                }
                let idx = find_interval_hint(x, xv, hint);
                hint = idx;
                let dt = xv - x[idx];
                let mut acc = 0.0_f64;
                for (p, &f) in factors.iter().enumerate() {
                    acc = acc * dt + c[p * m + idx] * f;
                }
                *dst = acc;
            }
        }
        OK
    })
}

/// Evaluate 1-D real `f64` `BPoly` (`c` shape `(k, m)`, C-contiguous, `nu == 0`) using
/// de Casteljau's algorithm matching `rattle_signal::BPoly`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_bpoly_eval_f64(
    c: *const f64,
    k: usize,
    m: usize,
    x: *const f64,
    xq: *const f64,
    n: usize,
    extrapolate: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if k == 0 || m == 0 || n == 0 {
            return DECLINED;
        }
        let c = slice(c, k * m);
        let x = slice(x, m + 1);
        let xq = slice(xq, n);
        let out = slice_mut(out, n);
        if overlaps(out, c) || overlaps(out, x) || !is_strictly_ascending(x) {
            return DECLINED;
        }

        let extrap = extrapolate != 0;
        let x_min = x[0];
        let x_max = x[m];
        let mut hint = 0usize;

        if k <= 4 {
            for (dst, &xv) in out.iter_mut().zip(xq) {
                if xv.is_nan() || (!extrap && (xv < x_min || xv > x_max)) {
                    *dst = f64::NAN;
                    continue;
                }
                let idx = find_interval_hint(x, xv, hint);
                hint = idx;
                let s = (xv - x[idx]) / (x[idx + 1] - x[idx]);
                let s1 = 1.0 - s;
                *dst = match k {
                    1 => c[idx],
                    2 => c[idx] * s1 + c[m + idx] * s,
                    3 => c[idx] * s1 * s1 + c[m + idx] * 2.0 * s1 * s + c[2 * m + idx] * s * s,
                    4 => {
                        c[idx] * s1 * s1 * s1
                            + c[m + idx] * 3.0 * s1 * s1 * s
                            + c[2 * m + idx] * 3.0 * s1 * s * s
                            + c[3 * m + idx] * s * s * s
                    }
                    _ => unreachable!(),
                };
            }
            return OK;
        }

        let mut stack_buf = [0.0_f64; STACK_DEGREE + 1];
        let mut heap_buf = Vec::new();
        let b: &mut [f64] = if k <= stack_buf.len() {
            &mut stack_buf[..k]
        } else {
            heap_buf.resize(k, 0.0);
            &mut heap_buf[..]
        };

        for (dst, &xv) in out.iter_mut().zip(xq) {
            if xv.is_nan() || (!extrap && (xv < x_min || xv > x_max)) {
                *dst = f64::NAN;
                continue;
            }
            let idx = find_interval_hint(x, xv, hint);
            hint = idx;
            let dx = x[idx + 1] - x[idx];
            let s = (xv - x[idx]) / dx;
            let t = 1.0 - s;
            for (j, slot) in b.iter_mut().enumerate() {
                *slot = c[j * m + idx];
            }
            for r in 1..k {
                for j in 0..(k - r) {
                    b[j] = t * b[j] + s * b[j + 1];
                }
            }
            *dst = b[0];
        }
        OK
    })
}

/// Evaluate 1-D real `f64` `BSpline` (`nu == 0`) via de Boor's algorithm matching
/// `rattle_signal::BSpline`, with zero copy of `t` or `c`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_bspline_eval_f64(
    t: *const f64,
    n_t: usize,
    c: *const f64,
    n_c: usize,
    k: usize,
    xq: *const f64,
    n_x: usize,
    extrapolate: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_x == 0 || n_t < 2 * k + 2 || n_c != n_t - k - 1 {
            return DECLINED;
        }
        let t = slice(t, n_t);
        let c = slice(c, n_c);
        let xq = slice(xq, n_x);
        let out = slice_mut(out, n_x);
        if overlaps(out, t) || overlaps(out, c) || !is_non_decreasing(t) || t[n_c] <= t[k] {
            return DECLINED;
        }

        let extrap = extrapolate != 0;
        let t_lo = t[k];
        let t_hi = t[n_c];
        let mut hint = k;

        let mut h_stack = [0.0_f64; STACK_DEGREE + 1];
        let mut h_heap = Vec::new();
        let h: &mut [f64] = if k <= STACK_DEGREE {
            &mut h_stack[..k + 1]
        } else {
            h_heap.resize(k + 1, 0.0);
            &mut h_heap[..]
        };

        for (dst, &xv) in out.iter_mut().zip(xq) {
            if xv.is_nan() || (!extrap && (xv < t_lo || xv > t_hi)) {
                *dst = f64::NAN;
                continue;
            }
            let ell = find_knot_span_scipy(t, k, n_c, xv, hint);
            hint = ell;
            eval_bspline_basis_scipy(t, xv, k, ell, h);
            let mut acc = 0.0_f64;
            for (a, &ha) in h.iter().enumerate() {
                acc += c[ell + a - k] * ha;
            }
            *dst = acc;
        }
        OK
    })
}

/// Evaluate 1-D FITPACK `splev` (`der == 0`, `ext in {0, 1, 3}`). `ext == 2` must fall through
/// because SciPy raises `ValueError` for out-of-domain queries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fitpack_splev_f64(
    t: *const f64,
    n_t: usize,
    c: *const f64,
    n_c: usize,
    k: usize,
    xq: *const f64,
    n_x: usize,
    ext: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_x == 0 || !(1..=5).contains(&k) || n_t < 2 * k + 2 {
            return DECLINED;
        }
        if !matches!(ext, 0 | 1 | 3) {
            return DECLINED;
        }
        let n = n_t - k - 1;
        if n_c < n {
            return DECLINED;
        }
        let t = slice(t, n_t);
        let c = slice(c, n);
        let xq = slice(xq, n_x);
        let out = slice_mut(out, n_x);
        if overlaps(out, t) || overlaps(out, c) || !is_non_decreasing(t) || t[n] <= t[k] {
            return DECLINED;
        }

        let t_lo = t[k];
        let t_hi = t[n];
        let mut hint = k;
        let mut d = [0.0_f64; 6];

        for (dst, &xv) in out.iter_mut().zip(xq) {
            if xv.is_nan() {
                *dst = f64::NAN;
                continue;
            }
            let x_eval = if xv < t_lo || xv > t_hi {
                match ext {
                    0 => xv,
                    1 => {
                        *dst = 0.0;
                        continue;
                    }
                    3 => xv.clamp(t_lo, t_hi),
                    _ => unreachable!(),
                }
            } else {
                xv
            };
            let span = find_knot_span_hint(t, k, n, x_eval, hint);
            hint = span;
            *dst = de_boor_eval_scalar(t, c, k, n, x_eval, span, &mut d[..k + 1]);
        }
        OK
    })
}

/// Evaluate 1-D FITPACK definite integral `splint(a, b, (t, c, k))` via `rattle_signal::splint`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fitpack_splint_f64(
    t: *const f64,
    n_t: usize,
    c: *const f64,
    n_c: usize,
    k: usize,
    a: f64,
    b: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if !(1..=5).contains(&k) || n_t < 2 * k + 2 || !a.is_finite() || !b.is_finite() {
            return DECLINED;
        }
        let n = n_t - k - 1;
        if n_c < n {
            return DECLINED;
        }
        let t = slice(t, n_t);
        if !is_non_decreasing(t) || t[n] <= t[k] {
            return DECLINED;
        }
        let c = slice(c, n);
        let tck = Tck {
            t: t.to_vec(),
            c: c.to_vec(),
            k,
        };
        *out = splint(a, b, &tck);
        OK
    })
}

/// Fused zero-allocation evaluation of 1-D real `f64` `BarycentricInterpolator`.
/// Matches SciPy's exact `NaN`/`inf`/duplicate-node handling without forming an outer matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_barycentric_eval_f64(
    xi: *const f64,
    yi: *const f64,
    wi: *const f64,
    n_nodes: usize,
    xq: *const f64,
    n_x: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_nodes == 0 || n_x == 0 {
            return DECLINED;
        }
        let xi = slice(xi, n_nodes);
        let yi = slice(yi, n_nodes);
        let wi = slice(wi, n_nodes);
        let xq = slice(xq, n_x);
        let out = slice_mut(out, n_x);
        if overlaps(out, xi) || overlaps(out, yi) || overlaps(out, wi) {
            return DECLINED;
        }

        for (dst, &xv) in out.iter_mut().zip(xq) {
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            let mut exact = false;
            let mut exact_val = 0.0_f64;
            for j in 0..n_nodes {
                let d = xv - xi[j];
                if d == 0.0 {
                    exact = true;
                    exact_val = yi[j];
                } else {
                    let term = wi[j] / d;
                    num += term * yi[j];
                    den += term;
                }
            }
            *dst = if exact { exact_val } else { num / den };
        }
        OK
    })
}

/// Fused zero-allocation evaluation of 1-D real `f64` `_BaryRational` (`AAA` and
/// `FloaterHormannInterpolator`). Matches SciPy's `inf`, `NaN`, and support-point handling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_bary_rational_eval_f64(
    sp: *const f64,
    sv: *const f64,
    w: *const f64,
    n_nodes: usize,
    zq: *const f64,
    n_z: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_nodes == 0 || n_z == 0 {
            return DECLINED;
        }
        let sp = slice(sp, n_nodes);
        let sv = slice(sv, n_nodes);
        let w = slice(w, n_nodes);
        let zq = slice(zq, n_z);
        let out = slice_mut(out, n_z);
        if overlaps(out, sp)
            || overlaps(out, sv)
            || overlaps(out, w)
            || zq.iter().any(|v| v.is_infinite())
        {
            return DECLINED;
        }

        for (dst, &zv) in out.iter_mut().zip(zq) {
            if zv.is_nan() {
                *dst = f64::NAN;
                continue;
            }
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            let mut exact_count = 0usize;
            let mut exact_val = 0.0_f64;
            for j in 0..n_nodes {
                let d = zv - sp[j];
                if d == 0.0 {
                    exact_count += 1;
                    exact_val = sv[j];
                }
                let cc = 1.0 / d;
                num += cc * (w[j] * sv[j]);
                den += cc * w[j];
            }
            let r = num / den;
            if r.is_nan() && exact_count == 1 {
                *dst = exact_val;
            } else {
                *dst = r;
            }
        }
        OK
    })
}
