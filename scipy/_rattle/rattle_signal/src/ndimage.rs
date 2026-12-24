//! Pure-Rust, zero-dependency, zero-`unsafe` alternative to hot `scipy.ndimage` filters.
//!
//! Includes 1D/2D separable correlation and convolution (`correlate1d`, `convolve1d`,
//! `gaussian_filter1d`, `gaussian_filter2d`, `uniform_filter1d`, `uniform_filter2d`,
//! `sobel_2d`, `prewitt_2d`, `laplace_2d`), frequency-domain phase shifting (`fourier_shift_1d`,
//! `fourier_shift_2d`), B-spline prefiltering (`spline_filter1d`, `spline_filter2d`), and
//! spline interpolation (`map_coordinates_2d`).
//!
//! When built with `--features rattle`, the inner symmetric 1D correlation, 4-line causal and
//! anticausal B-spline IIR passes, and split-complex phase multiplication dispatch to the
//! source-proved AVX2 Rattle kernels in `rattle_opt/`.

use std::f64::consts::PI;

use crate::rattle_ffi::{
    add_slice_f64, cmul_split_f64, correlate1d_antisym_f64, correlate1d_sym_f64,
    fourier_shift_row_f64, spline_anticausal_bank4_f64, spline_anticausal_bank4x4_f64,
    spline_anticausal_f64, spline_causal_bank4_f64, spline_causal_bank4x4_f64, spline_causal_f64,
    sym_pair_mac_f64, uniform_col_step_f64,
};

/// Boundary extension mode matching `scipy.ndimage` (`ni_support.c`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NdMode {
    /// `d c b a | a b c d | d c b a` (half-sample symmetric, SciPy default).
    Reflect,
    /// `k k k k | a b c d | k k k k`
    Constant(f64),
    /// `a a a a | a b c d | d d d d`
    Nearest,
    /// `d c b | a b c d | c b a` (whole-sample symmetric).
    Mirror,
    /// `a b c d | a b c d | a b c d` (periodic wrap).
    Wrap,
}

// ============================================================================
// Pure-Rust core kernels (exact 0-ULP IEEE-754 match to proved Rattle kernels)
// ============================================================================

/// Pure-Rust outer-to-inner symmetric folded 1D correlation (`ni_filters.c:103-108`).
///
/// Requires `x.len() >= out.len() + 2 * w_half.len()`.
pub fn correlate1d_sym_f64_rust(x: &[f64], w_center: f64, w_half: &[f64], out: &mut [f64]) {
    let n_out = out.len();
    let r = w_half.len();
    let r2 = r * 2;
    assert!(
        x.len() >= n_out + r2,
        "correlate1d_sym_f64_rust: x.len()={} < out.len()+2*r={}",
        x.len(),
        n_out + r2
    );

    let mut j = 0usize;
    while j + 16 <= n_out {
        let c = j + r;
        let xc = &x[c..c + 16];
        let mut a0 = [
            xc[0] * w_center,
            xc[1] * w_center,
            xc[2] * w_center,
            xc[3] * w_center,
        ];
        let mut a1 = [
            xc[4] * w_center,
            xc[5] * w_center,
            xc[6] * w_center,
            xc[7] * w_center,
        ];
        let mut a2 = [
            xc[8] * w_center,
            xc[9] * w_center,
            xc[10] * w_center,
            xc[11] * w_center,
        ];
        let mut a3 = [
            xc[12] * w_center,
            xc[13] * w_center,
            xc[14] * w_center,
            xc[15] * w_center,
        ];
        for (k, &wk) in w_half.iter().enumerate() {
            let xl = &x[j + k..j + k + 16];
            let xr = &x[j + (r2 - k)..j + (r2 - k) + 16];
            for l in 0..4 {
                a0[l] += (xl[l] + xr[l]) * wk;
                a1[l] += (xl[4 + l] + xr[4 + l]) * wk;
                a2[l] += (xl[8 + l] + xr[8 + l]) * wk;
                a3[l] += (xl[12 + l] + xr[12 + l]) * wk;
            }
        }
        out[j..j + 4].copy_from_slice(&a0);
        out[j + 4..j + 8].copy_from_slice(&a1);
        out[j + 8..j + 12].copy_from_slice(&a2);
        out[j + 12..j + 16].copy_from_slice(&a3);
        j += 16;
    }
    while j + 4 <= n_out {
        let c = j + r;
        let mut a0 = x[c] * w_center;
        let mut a1 = x[c + 1] * w_center;
        let mut a2 = x[c + 2] * w_center;
        let mut a3 = x[c + 3] * w_center;
        for (k, &wk) in w_half.iter().enumerate() {
            let bl = j + k;
            let br = j + (r2 - k);
            a0 += (x[bl] + x[br]) * wk;
            a1 += (x[bl + 1] + x[br + 1]) * wk;
            a2 += (x[bl + 2] + x[br + 2]) * wk;
            a3 += (x[bl + 3] + x[br + 3]) * wk;
        }
        out[j] = a0;
        out[j + 1] = a1;
        out[j + 2] = a2;
        out[j + 3] = a3;
        j += 4;
    }
    while j < n_out {
        let mut acc = x[j + r] * w_center;
        for (k, &wk) in w_half.iter().enumerate() {
            acc += (x[j + k] + x[j + (r2 - k)]) * wk;
        }
        out[j] = acc;
        j += 1;
    }
}

/// Pure-Rust symmetric pair MAC: `out[k] += (a[k] + b[k]) * w` (`0 ULP` exact).
pub fn sym_pair_mac_f64_rust(a: &[f64], b: &[f64], w: f64, out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    let mut i = 0usize;
    while i + 16 <= n {
        let sa = &a[i..i + 16];
        let sb = &b[i..i + 16];
        let so = &mut out[i..i + 16];
        for l in 0..16 {
            so[l] += (sa[l] + sb[l]) * w;
        }
        i += 16;
    }
    while i < n {
        out[i] += (a[i] + b[i]) * w;
        i += 1;
    }
}

/// Pure-Rust transpose-free 2D boxcar column step:
/// `acc[k] += add_row[k] - sub_row[k]; out[k] = acc[k] * inv_size` (`0 ULP` exact).
pub fn uniform_col_step_f64_rust(
    acc: &mut [f64],
    add_row: &[f64],
    sub_row: &[f64],
    inv_size: f64,
    out: &mut [f64],
) {
    let n = acc.len();
    assert_eq!(add_row.len(), n);
    assert_eq!(sub_row.len(), n);
    assert_eq!(out.len(), n);
    let mut i = 0usize;
    while i + 16 <= n {
        let sa = &mut acc[i..i + 16];
        let s_add = &add_row[i..i + 16];
        let s_sub = &sub_row[i..i + 16];
        let so = &mut out[i..i + 16];
        for l in 0..16 {
            let na = sa[l] + (s_add[l] - s_sub[l]);
            sa[l] = na;
            so[l] = na * inv_size;
        }
        i += 16;
    }
    while i < n {
        let na = acc[i] + (add_row[i] - sub_row[i]);
        acc[i] = na;
        out[i] = na * inv_size;
        i += 1;
    }
}

/// Pure-Rust single-line causal 1-pole B-spline IIR pass (`ni_splines.c:258-260`).
pub fn spline_causal_f64_rust(pole: f64, data: &mut [f64]) {
    for i in 1..data.len() {
        data[i] += pole * data[i - 1];
    }
}

/// Pure-Rust single-line anticausal 1-pole B-spline IIR pass (`ni_splines.c:262-264`).
pub fn spline_anticausal_f64_rust(pole: f64, data: &mut [f64]) {
    if data.len() < 2 {
        return;
    }
    for i in (0..data.len() - 1).rev() {
        data[i] = pole * (data[i + 1] - data[i]);
    }
}

/// Pure-Rust 4-line simultaneous causal 1-pole B-spline IIR pass.
pub fn spline_causal_bank4_f64_rust(pole: f64, data: &mut [[f64; 4]]) {
    if data.is_empty() {
        return;
    }
    let mut prev = data[0];
    for frame in &mut data[1..] {
        for ch in 0..4 {
            prev[ch] = frame[ch] + pole * prev[ch];
        }
        *frame = prev;
    }
}

/// Pure-Rust 4-line simultaneous anticausal 1-pole B-spline IIR pass.
pub fn spline_anticausal_bank4_f64_rust(pole: f64, data: &mut [[f64; 4]]) {
    let n = data.len();
    if n < 2 {
        return;
    }
    let mut next = data[n - 1];
    for i in (0..n - 1).rev() {
        let cur = data[i];
        for ch in 0..4 {
            next[ch] = pole * (next[ch] - cur[ch]);
        }
        data[i] = next;
    }
}

/// Pure-Rust 16-line (`4 × 4`) simultaneous causal 1-pole B-spline IIR pass.
pub fn spline_causal_bank4x4_f64_rust(
    pole: f64,
    d0: &mut [[f64; 4]],
    d1: &mut [[f64; 4]],
    d2: &mut [[f64; 4]],
    d3: &mut [[f64; 4]],
) {
    let n = d0.len();
    if n < 2 {
        return;
    }
    let mut p0 = d0[0];
    let mut p1 = d1[0];
    let mut p2 = d2[0];
    let mut p3 = d3[0];
    for i in 1..n {
        let c0 = d0[i];
        let c1 = d1[i];
        let c2 = d2[i];
        let c3 = d3[i];
        for ch in 0..4 {
            p0[ch] = c0[ch] + pole * p0[ch];
            p1[ch] = c1[ch] + pole * p1[ch];
            p2[ch] = c2[ch] + pole * p2[ch];
            p3[ch] = c3[ch] + pole * p3[ch];
        }
        d0[i] = p0;
        d1[i] = p1;
        d2[i] = p2;
        d3[i] = p3;
    }
}

/// Pure-Rust 16-line (`4 × 4`) simultaneous anticausal 1-pole B-spline IIR pass.
pub fn spline_anticausal_bank4x4_f64_rust(
    pole: f64,
    d0: &mut [[f64; 4]],
    d1: &mut [[f64; 4]],
    d2: &mut [[f64; 4]],
    d3: &mut [[f64; 4]],
) {
    let n = d0.len();
    if n < 2 {
        return;
    }
    let mut p0 = d0[n - 1];
    let mut p1 = d1[n - 1];
    let mut p2 = d2[n - 1];
    let mut p3 = d3[n - 1];
    for i in (0..n - 1).rev() {
        let c0 = d0[i];
        let c1 = d1[i];
        let c2 = d2[i];
        let c3 = d3[i];
        for ch in 0..4 {
            p0[ch] = pole * (p0[ch] - c0[ch]);
            p1[ch] = pole * (p1[ch] - c1[ch]);
            p2[ch] = pole * (p2[ch] - c2[ch]);
            p3[ch] = pole * (p3[ch] - c3[ch]);
        }
        d0[i] = p0;
        d1[i] = p1;
        d2[i] = p2;
        d3[i] = p3;
    }
}

/// Pure-Rust split-complex elementwise multiply (`ni_fourier.c:462-463`, exact `cmul64`).
pub fn cmul_split_f64_rust(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
) {
    let n = out_r.len();
    assert_eq!(ar.len(), n);
    assert_eq!(ai.len(), n);
    assert_eq!(br.len(), n);
    assert_eq!(bi.len(), n);
    assert_eq!(out_i.len(), n);

    let mut i = 0usize;
    while i + 4 <= n {
        for k in 0..4 {
            let idx = i + k;
            let a_r = ar[idx];
            let a_i = ai[idx];
            let b_r = br[idx];
            let b_i = bi[idx];
            out_r[idx] = a_r * b_r - a_i * b_i;
            out_i[idx] = a_r * b_i + a_i * b_r;
        }
        i += 4;
    }
    while i < n {
        let a_r = ar[i];
        let a_i = ai[i];
        let b_r = br[i];
        let b_i = bi[i];
        out_r[i] = a_r * b_r - a_i * b_i;
        out_i[i] = a_r * b_i + a_i * b_r;
        i += 1;
    }
}

/// Pure-Rust fused 2D Fourier-shift row pass (`0 ULP` exact match to `rs_fourier_shift_row_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn fourier_shift_row_f64_rust(
    re: &[f64],
    im: &[f64],
    cos_c: &[f64],
    sin_c: &[f64],
    cr: f64,
    sr: f64,
    out_r: &mut [f64],
    out_i: &mut [f64],
) {
    let n = out_r.len();
    assert_eq!(re.len(), n);
    assert_eq!(im.len(), n);
    assert_eq!(cos_c.len(), n);
    assert_eq!(sin_c.len(), n);
    assert_eq!(out_i.len(), n);
    let mut i = 0usize;
    while i + 8 <= n {
        let s_re = &re[i..i + 8];
        let s_im = &im[i..i + 8];
        let s_cc = &cos_c[i..i + 8];
        let s_sc = &sin_c[i..i + 8];
        let o_r = &mut out_r[i..i + 8];
        let o_i = &mut out_i[i..i + 8];
        for l in 0..8 {
            let pr = cr * s_cc[l] - sr * s_sc[l];
            let pi = cr * s_sc[l] + sr * s_cc[l];
            o_r[l] = s_re[l] * pr - s_im[l] * pi;
            o_i[l] = s_re[l] * pi + s_im[l] * pr;
        }
        i += 8;
    }
    while i < n {
        let pr = cr * cos_c[i] - sr * sin_c[i];
        let pi = cr * sin_c[i] + sr * cos_c[i];
        out_r[i] = re[i] * pr - im[i] * pi;
        out_i[i] = re[i] * pi + im[i] * pr;
        i += 1;
    }
}

// ============================================================================
// Boundary extension & cache-blocked 2D transpose helpers
// ============================================================================

fn map_index_extend(idx: isize, len: usize, mode: NdMode) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if idx >= 0 && (idx as usize) < len {
        return Some(idx as usize);
    }
    let effective = if len == 1 && matches!(mode, NdMode::Mirror) {
        NdMode::Nearest
    } else {
        mode
    };
    let n = len as isize;
    match effective {
        NdMode::Constant(_) => None,
        NdMode::Nearest => Some(idx.clamp(0, n - 1) as usize),
        NdMode::Wrap => Some(idx.rem_euclid(n) as usize),
        NdMode::Reflect => {
            let period = 2 * n;
            let m = idx.rem_euclid(period);
            if m < n {
                Some(m as usize)
            } else {
                Some((period - 1 - m) as usize)
            }
        }
        NdMode::Mirror => {
            let period = 2 * n - 2;
            let m = idx.rem_euclid(period);
            if m < n {
                Some(m as usize)
            } else {
                Some((period - m) as usize)
            }
        }
    }
}

fn extend_line_into(
    input: &[f64],
    size_before: usize,
    size_after: usize,
    mode: NdMode,
    buf: &mut Vec<f64>,
) {
    let n = input.len();
    buf.resize(size_before + n + size_after, 0.0);
    if n == 0 {
        return;
    }
    buf[size_before..size_before + n].copy_from_slice(input);
    let cval = match mode {
        NdMode::Constant(c) => c,
        _ => 0.0,
    };
    for (k, slot) in buf.iter_mut().enumerate().take(size_before) {
        let src_idx = (k as isize) - (size_before as isize);
        *slot = match map_index_extend(src_idx, n, mode) {
            Some(i) => input[i],
            None => cval,
        };
    }
    for k in 0..size_after {
        let src_idx = (n + k) as isize;
        buf[size_before + n + k] = match map_index_extend(src_idx, n, mode) {
            Some(i) => input[i],
            None => cval,
        };
    }
}

// ============================================================================
// 1D & 2D correlation, convolution, Gaussian, uniform, edge filters
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Symmetry {
    Symmetric,
    Antisymmetric,
    General,
}

fn classify_weights(weights: &[f64]) -> Symmetry {
    let len = weights.len();
    if len.is_multiple_of(2) {
        return Symmetry::General;
    }
    let half = len / 2;
    let mut is_sym = true;
    let mut is_anti = weights[half] == 0.0;
    for k in 0..half {
        let l = weights[k];
        let r = weights[len - 1 - k];
        if l != r {
            is_sym = false;
        }
        if l != -r {
            is_anti = false;
        }
    }
    if is_sym {
        Symmetry::Symmetric
    } else if is_anti {
        Symmetry::Antisymmetric
    } else {
        Symmetry::General
    }
}

fn correlate1d_line_with_buf(
    input: &[f64],
    weights: &[f64],
    sym: Symmetry,
    mode: NdMode,
    origin: isize,
    buf: &mut Vec<f64>,
    out: &mut [f64],
) {
    let n = input.len();
    assert_eq!(out.len(), n);
    if n == 0 || weights.is_empty() {
        return;
    }
    let size1 = weights.len() / 2;
    let size2 = weights.len() - size1 - 1;
    let pad_left = size1 as isize + origin;
    let pad_right = size2 as isize - origin;
    assert!(
        pad_left >= 0 && pad_right >= 0,
        "correlate1d: invalid origin {origin} for kernel length {}",
        weights.len()
    );
    let pad_left = pad_left as usize;
    let pad_right = pad_right as usize;
    extend_line_into(input, pad_left, pad_right, mode, buf);

    match sym {
        Symmetry::Symmetric => {
            let r = size1;
            let w_center = weights[r];
            let w_half = &weights[..r];
            correlate1d_sym_f64(buf, w_center, w_half, out);
        }
        Symmetry::Antisymmetric => {
            let r = size1;
            let w_half = &weights[..r];
            correlate1d_antisym_f64(buf, w_half, out);
            // The kernel skips the center weight, which is 0. SciPy multiplies by it, so a center
            // sample that is NaN or infinite gives NaN.
            for (o, &x) in out.iter_mut().zip(&buf[r..]) {
                *o += x * weights[r];
            }
        }
        Symmetry::General => {
            let last = weights.len() - 1;
            let w_last = weights[last];
            let w_init = &weights[..last];
            for (j, slot) in out.iter_mut().enumerate() {
                let mut acc = buf[j + last] * w_last;
                for (k, &wk) in w_init.iter().enumerate() {
                    acc += buf[j + k] * wk;
                }
                *slot = acc;
            }
        }
    }
}

/// 1D correlation matching `scipy.ndimage.correlate1d`.
pub fn correlate1d_f64(input: &[f64], weights: &[f64], mode: NdMode, origin: isize) -> Vec<f64> {
    let sym = classify_weights(weights);
    let mut buf = Vec::new();
    let mut out = vec![0.0_f64; input.len()];
    correlate1d_line_with_buf(input, weights, sym, mode, origin, &mut buf, &mut out);
    out
}

/// 1D convolution matching `scipy.ndimage.convolve1d`.
pub fn convolve1d_f64(input: &[f64], weights: &[f64], mode: NdMode, origin: isize) -> Vec<f64> {
    let rev: Vec<f64> = weights.iter().copied().rev().collect();
    let mut orig = -origin;
    if weights.len().is_multiple_of(2) {
        orig -= 1;
    }
    correlate1d_f64(input, &rev, mode, orig)
}

fn correlate1d_rows(
    src: &[f64],
    rows: usize,
    cols: usize,
    weights: &[f64],
    mode: NdMode,
    origin: isize,
    dst: &mut [f64],
) {
    let sym = classify_weights(weights);
    let mut buf = Vec::with_capacity(cols + weights.len());
    for r in 0..rows {
        let row_in = &src[r * cols..(r + 1) * cols];
        let row_out = &mut dst[r * cols..(r + 1) * cols];
        correlate1d_line_with_buf(row_in, weights, sym, mode, origin, &mut buf, row_out);
    }
}

/// 1D Gaussian (or derivative-of-Gaussian) kernel matching `scipy.ndimage._filters._gaussian_kernel1d`.
pub fn gaussian_kernel1d(sigma: f64, order: usize, radius: usize) -> Vec<f64> {
    assert!(sigma > 0.0, "sigma must be positive");
    let sigma2 = sigma * sigma;
    let len = 2 * radius + 1;
    let mut phi = Vec::with_capacity(len);
    let mut sum = 0.0_f64;
    for i in 0..len {
        let x = (i as isize - radius as isize) as f64;
        let v = (-0.5 / sigma2 * (x * x)).exp();
        phi.push(v);
        sum += v;
    }
    for v in &mut phi {
        *v /= sum;
    }
    if order == 0 {
        return phi;
    }

    // Apply polynomial differentiation operator Q_deriv = D + P, `order` times.
    let deg = order + 1;
    let mut q = vec![0.0_f64; deg];
    q[0] = 1.0;
    let mut next = vec![0.0_f64; deg];
    for _ in 0..order {
        next.fill(0.0);
        for j in 0..deg {
            if j + 1 < deg {
                next[j] += ((j + 1) as f64) * q[j + 1];
            }
            if j > 0 {
                next[j] += (-1.0 / sigma2) * q[j - 1];
            }
        }
        std::mem::swap(&mut q, &mut next);
    }

    let mut out = Vec::with_capacity(len);
    for (i, &p) in phi.iter().enumerate() {
        let x = (i as isize - radius as isize) as f64;
        let mut poly = 0.0_f64;
        let mut xpow = 1.0_f64;
        for &coeff in &q {
            poly += xpow * coeff;
            xpow *= x;
        }
        out.push(poly * p);
    }
    out
}

/// 1D Gaussian filter matching `scipy.ndimage.gaussian_filter1d`.
pub fn gaussian_filter1d_f64(
    input: &[f64],
    sigma: f64,
    order: usize,
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    if sigma <= 0.0 {
        return input.to_vec();
    }
    let radius = (truncate * sigma + 0.5).floor() as usize;
    let mut weights = gaussian_kernel1d(sigma, order, radius);
    weights.reverse();
    correlate1d_f64(input, &weights, mode, 0)
}

#[inline]
fn extended_row<'a>(
    src: &'a [f64],
    rows: usize,
    cols: usize,
    r_idx: isize,
    mode: NdMode,
    const_row: &'a [f64],
) -> &'a [f64] {
    match map_index_extend(r_idx, rows, mode) {
        Some(r) => &src[r * cols..(r + 1) * cols],
        None => const_row,
    }
}

/// Transpose-free 2D axis-0 (column) 1D correlation at unit horizontal stride (`0 ULP` exact).
/// Computes the output rows from `first_row` that `dst` has room for.
#[allow(clippy::too_many_arguments)]
fn correlate1d_cols_transpose_free(
    src: &[f64],
    rows: usize,
    cols: usize,
    weights: &[f64],
    mode: NdMode,
    origin: isize,
    first_row: usize,
    dst: &mut [f64],
) {
    if rows == 0 || cols == 0 || weights.is_empty() {
        return;
    }
    let sym = classify_weights(weights);
    let size1 = weights.len() / 2;
    let size2 = weights.len() - size1 - 1;
    let pad_top = size1 as isize + origin;
    let pad_bot = size2 as isize - origin;
    assert!(
        pad_top >= 0 && pad_bot >= 0,
        "correlate1d: invalid origin {origin} for kernel length {}",
        weights.len()
    );
    let const_row = match mode {
        NdMode::Constant(c) => vec![c; cols],
        _ => Vec::new(),
    };

    match sym {
        Symmetry::Symmetric => {
            let r = size1;
            let r2 = r * 2;
            let w_center = weights[r];
            let w_half = &weights[..r];
            for (i, dst_row) in dst.chunks_exact_mut(cols).enumerate() {
                let base = (first_row + i) as isize - pad_top;
                let center_row = extended_row(src, rows, cols, base + r as isize, mode, &const_row);
                for (d, &c) in dst_row.iter_mut().zip(center_row.iter()) {
                    *d = c * w_center;
                }
                for (k, &wk) in w_half.iter().enumerate() {
                    let top = extended_row(src, rows, cols, base + k as isize, mode, &const_row);
                    let bot =
                        extended_row(src, rows, cols, base + (r2 - k) as isize, mode, &const_row);
                    sym_pair_mac_f64(top, bot, wk, dst_row);
                }
            }
        }
        Symmetry::Antisymmetric => {
            let r = size1;
            let r2 = r * 2;
            let w_center = weights[r];
            let w_half = &weights[..r];
            for (i, dst_row) in dst.chunks_exact_mut(cols).enumerate() {
                let base = (first_row + i) as isize - pad_top;
                let center_row = extended_row(src, rows, cols, base + r as isize, mode, &const_row);
                for (d, &c) in dst_row.iter_mut().zip(center_row.iter()) {
                    *d = c * w_center;
                }
                for (k, &wk) in w_half.iter().enumerate() {
                    let top = extended_row(src, rows, cols, base + k as isize, mode, &const_row);
                    let bot =
                        extended_row(src, rows, cols, base + (r2 - k) as isize, mode, &const_row);
                    for c in 0..cols {
                        dst_row[c] += (top[c] - bot[c]) * wk;
                    }
                }
            }
        }
        Symmetry::General => {
            let last = weights.len() - 1;
            let w_last = weights[last];
            let w_init = &weights[..last];
            for (i, dst_row) in dst.chunks_exact_mut(cols).enumerate() {
                let base = (first_row + i) as isize - pad_top;
                let last_row =
                    extended_row(src, rows, cols, base + last as isize, mode, &const_row);
                for (d, &v) in dst_row.iter_mut().zip(last_row.iter()) {
                    *d = v * w_last;
                }
                for (k, &wk) in w_init.iter().enumerate() {
                    let row_k = extended_row(src, rows, cols, base + k as isize, mode, &const_row);
                    for c in 0..cols {
                        dst_row[c] += row_k[c] * wk;
                    }
                }
            }
        }
    }
}

/// Rows per strip in the 2D filters: 128 KiB of `f64`, and a multiple of the 4-row passes.
///
/// A strip goes through every pass before the next one starts, so the filters need no temporary the
/// size of the image. Those are fresh pages on every call, which cost more than the filter itself.
pub(crate) fn strip_rows(cols: usize) -> usize {
    (16_384 / cols.max(1)).clamp(4, 64) & !3
}

/// Weights for each axis of a separable 2D correlation. An axis with `None` is left alone.
#[derive(Clone, Copy)]
pub(crate) struct Separable<'a> {
    pub axis0: Option<&'a [f64]>,
    pub axis1: Option<&'a [f64]>,
}

impl Separable<'_> {
    /// Writes the output rows from `first_row` that `dst` has room for. `mid` must be as long.
    pub(crate) fn strip(
        &self,
        input: &[f64],
        (rows, cols): (usize, usize),
        mode: NdMode,
        first_row: usize,
        mid: &mut [f64],
        dst: &mut [f64],
    ) {
        let n = dst.len() / cols;
        let same = &input[first_row * cols..(first_row + n) * cols];
        match (self.axis0, self.axis1) {
            (Some(w0), Some(w1)) => {
                let mid = &mut mid[..n * cols];
                correlate1d_cols_transpose_free(input, rows, cols, w0, mode, 0, first_row, mid);
                correlate1d_rows(mid, n, cols, w1, mode, 0, dst);
            }
            (Some(w0), None) => {
                correlate1d_cols_transpose_free(input, rows, cols, w0, mode, 0, first_row, dst);
            }
            (None, Some(w1)) => correlate1d_rows(same, n, cols, w1, mode, 0, dst),
            (None, None) => dst.copy_from_slice(same),
        }
    }
}

/// Sum of separable correlations of one image, added in order.
pub(crate) fn separable_sum_2d_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    passes: &[Separable],
    mode: NdMode,
    out: &mut [f64],
) {
    assert_eq!(input.len(), rows * cols);
    assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let step = strip_rows(cols).min(rows);
    let mut mid = vec![0.0_f64; step * cols];
    let mut term = vec![0.0_f64; if passes.len() > 1 { step * cols } else { 0 }];
    for (k, dst) in out.chunks_mut(step * cols).enumerate() {
        passes[0].strip(input, (rows, cols), mode, k * step, &mut mid, dst);
        for pass in &passes[1..] {
            let term = &mut term[..dst.len()];
            pass.strip(input, (rows, cols), mode, k * step, &mut mid, term);
            add_slice_f64(term, dst);
        }
    }
}

/// 2D separable Gaussian filter matching `scipy.ndimage.gaussian_filter`.
///
/// Uses a transpose-free unit-stride AVX2 column pass followed by a 16-wide row pass.
pub fn gaussian_filter2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    gaussian_filter2d_f64_into(
        input, rows, cols, sigma_r, sigma_c, mode, truncate, &mut out,
    );
    out
}

/// [`gaussian_filter2d_f64`] into a caller-provided image.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_filter2d_f64_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: NdMode,
    truncate: f64,
    out: &mut [f64],
) {
    let weights = |sigma: f64| {
        (sigma > 0.0).then(|| {
            let radius = (truncate * sigma + 0.5).floor() as usize;
            let mut w = gaussian_kernel1d(sigma, 0, radius);
            w.reverse();
            w
        })
    };
    let (w0, w1) = (weights(sigma_r), weights(sigma_c));
    let pass = Separable {
        axis0: w0.as_deref(),
        axis1: w1.as_deref(),
    };
    separable_sum_2d_into(input, rows, cols, &[pass], mode, out);
}

fn uniform_filter1d_line_with_buf(
    input: &[f64],
    size: usize,
    mode: NdMode,
    origin: isize,
    buf: &mut Vec<f64>,
    out: &mut [f64],
) {
    let n = input.len();
    assert_eq!(out.len(), n);
    if n == 0 {
        return;
    }
    if size <= 1 {
        out.copy_from_slice(input);
        return;
    }
    let size1 = size / 2;
    let size2 = size - size1 - 1;
    let pad_left = (size1 as isize + origin) as usize;
    let pad_right = (size2 as isize - origin) as usize;
    extend_line_into(input, pad_left, pad_right, mode, buf);

    let inv_size = 1.0 / (size as f64);
    let mut acc = 0.0_f64;
    for &v in &buf[..size] {
        acc += v;
    }
    out[0] = acc * inv_size;
    for i in 1..n {
        acc += buf[i + size - 1] - buf[i - 1];
        out[i] = acc * inv_size;
    }
}

/// 1D boxcar uniform filter matching `scipy.ndimage.uniform_filter1d`.
pub fn uniform_filter1d_f64(input: &[f64], size: usize, mode: NdMode, origin: isize) -> Vec<f64> {
    let mut buf = Vec::new();
    let mut out = vec![0.0_f64; input.len()];
    uniform_filter1d_line_with_buf(input, size, mode, origin, &mut buf, &mut out);
    out
}

/// 2D separable boxcar uniform filter matching `scipy.ndimage.uniform_filter`.
///
/// Uses a transpose-free AVX2 column pass followed by a 4-row simultaneous ILP-saturated row pass.
pub fn uniform_filter2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    uniform_filter2d_f64_into(input, rows, cols, size_r, size_c, mode, &mut out);
    out
}

/// [`uniform_filter2d_f64`] into a caller-provided image.
pub fn uniform_filter2d_f64_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
    out: &mut [f64],
) {
    assert_eq!(input.len(), rows * cols);
    assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let pad_top = (size_r / 2) as isize;
    let inv_r = 1.0 / (size_r as f64);
    let const_row = match mode {
        NdMode::Constant(c) => vec![c; cols],
        _ => Vec::new(),
    };
    let mut acc = vec![0.0_f64; if size_r > 1 { cols } else { 0 }];
    if size_r > 1 {
        for k in 0..size_r {
            let srow = extended_row(input, rows, cols, (k as isize) - pad_top, mode, &const_row);
            for (a, &v) in acc.iter_mut().zip(srow.iter()) {
                *a += v;
            }
        }
    }
    // Running column sums, one output row at a time.
    let mut column_pass = |first_row: usize, dst: &mut [f64]| {
        for (r, dst) in (first_row..).zip(dst.chunks_exact_mut(cols)) {
            if r == 0 {
                for (m, &a) in dst.iter_mut().zip(acc.iter()) {
                    *m = a * inv_r;
                }
                continue;
            }
            let row =
                |i: usize| extended_row(input, rows, cols, i as isize - pad_top, mode, &const_row);
            uniform_col_step_f64(&mut acc, row(r + size_r - 1), row(r - 1), inv_r, dst);
        }
    };
    let step = strip_rows(cols).min(rows);
    let both = size_r > 1 && size_c > 1;
    let mut mid = vec![0.0_f64; if both { step * cols } else { 0 }];
    let mut bufs: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(cols + size_c));
    for (k, dst) in out.chunks_mut(step * cols).enumerate() {
        let first_row = k * step;
        let same = &input[first_row * cols..first_row * cols + dst.len()];
        if both {
            let mid = &mut mid[..dst.len()];
            column_pass(first_row, mid);
            uniform_rows(mid, cols, size_c, mode, &mut bufs, dst);
        } else if size_r > 1 {
            column_pass(first_row, dst);
        } else if size_c > 1 {
            uniform_rows(same, cols, size_c, mode, &mut bufs, dst);
        } else {
            dst.copy_from_slice(same);
        }
    }
}

/// `uniform_filter1d` along every row, four rows at a time.
fn uniform_rows(
    src_axis1: &[f64],
    cols: usize,
    size_c: usize,
    mode: NdMode,
    [b0, b1, b2, b3]: &mut [Vec<f64>; 4],
    out: &mut [f64],
) {
    let rows = out.len() / cols;
    {
        let size1 = size_c / 2;
        let size2 = size_c - size1 - 1;
        let inv_c = 1.0 / (size_c as f64);
        let mut r = 0usize;
        while r + 4 <= rows {
            extend_line_into(&src_axis1[r * cols..(r + 1) * cols], size1, size2, mode, b0);
            extend_line_into(
                &src_axis1[(r + 1) * cols..(r + 2) * cols],
                size1,
                size2,
                mode,
                b1,
            );
            extend_line_into(
                &src_axis1[(r + 2) * cols..(r + 3) * cols],
                size1,
                size2,
                mode,
                b2,
            );
            extend_line_into(
                &src_axis1[(r + 3) * cols..(r + 4) * cols],
                size1,
                size2,
                mode,
                b3,
            );
            let (mut a0, mut a1, mut a2, mut a3) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for k in 0..size_c {
                a0 += b0[k];
                a1 += b1[k];
                a2 += b2[k];
                a3 += b3[k];
            }
            let (o0, rest) = out[r * cols..(r + 4) * cols].split_at_mut(cols);
            let (o1, rest) = rest.split_at_mut(cols);
            let (o2, o3) = rest.split_at_mut(cols);
            o0[0] = a0 * inv_c;
            o1[0] = a1 * inv_c;
            o2[0] = a2 * inv_c;
            o3[0] = a3 * inv_c;
            for i in 1..cols {
                let hi = i + size_c - 1;
                let lo = i - 1;
                a0 += b0[hi] - b0[lo];
                a1 += b1[hi] - b1[lo];
                a2 += b2[hi] - b2[lo];
                a3 += b3[hi] - b3[lo];
                o0[i] = a0 * inv_c;
                o1[i] = a1 * inv_c;
                o2[i] = a2 * inv_c;
                o3[i] = a3 * inv_c;
            }
            r += 4;
        }
        while r < rows {
            uniform_filter1d_line_with_buf(
                &src_axis1[r * cols..(r + 1) * cols],
                size_c,
                mode,
                0,
                b0,
                &mut out[r * cols..(r + 1) * cols],
            );
            r += 1;
        }
    }
}

const DIFF: [f64; 3] = [-1.0, 0.0, 1.0];

fn edge_2d_into(
    input: &[f64],
    (rows, cols): (usize, usize),
    axis: usize,
    smooth: &[f64],
    mode: NdMode,
    out: &mut [f64],
) {
    let (axis0, axis1) = match axis {
        0 => (Some(&DIFF[..]), Some(smooth)),
        1 => (Some(smooth), Some(&DIFF[..])),
        _ => panic!("edge filter: axis must be 0 or 1"),
    };
    separable_sum_2d_into(input, rows, cols, &[Separable { axis0, axis1 }], mode, out);
}

/// 2D Sobel edge filter matching `scipy.ndimage.sobel(input, axis=axis, mode=mode)`.
pub fn sobel_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    axis: usize,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    sobel_2d_f64_into(input, rows, cols, axis, mode, &mut out);
    out
}

/// [`sobel_2d_f64`] into a caller-provided image.
pub fn sobel_2d_f64_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    axis: usize,
    mode: NdMode,
    out: &mut [f64],
) {
    edge_2d_into(input, (rows, cols), axis, &[1.0, 2.0, 1.0], mode, out);
}

/// 2D Prewitt edge filter matching `scipy.ndimage.prewitt(input, axis=axis, mode=mode)`.
pub fn prewitt_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    axis: usize,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    prewitt_2d_f64_into(input, rows, cols, axis, mode, &mut out);
    out
}

/// [`prewitt_2d_f64`] into a caller-provided image.
pub fn prewitt_2d_f64_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    axis: usize,
    mode: NdMode,
    out: &mut [f64],
) {
    edge_2d_into(input, (rows, cols), axis, &[1.0, 1.0, 1.0], mode, out);
}

/// 2D discrete Laplacian matching `scipy.ndimage.laplace(input, mode=mode)`.
pub fn laplace_2d_f64(input: &[f64], rows: usize, cols: usize, mode: NdMode) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    laplace_2d_f64_into(input, rows, cols, mode, &mut out);
    out
}

/// [`laplace_2d_f64`] into a caller-provided image.
pub fn laplace_2d_f64_into(input: &[f64], rows: usize, cols: usize, mode: NdMode, out: &mut [f64]) {
    let w = Some(&[1.0_f64, -2.0, 1.0][..]);
    let passes = [
        Separable {
            axis0: w,
            axis1: None,
        },
        Separable {
            axis0: None,
            axis1: w,
        },
    ];
    separable_sum_2d_into(input, rows, cols, &passes, mode, out);
}

// ============================================================================
// Fourier shift (separable phase tables + proved AVX2 split-complex multiply)
// ============================================================================

fn fourier_shift_axis_table(n: usize, shift: f64) -> (Vec<f64>, Vec<f64>) {
    let mut cos_t = vec![1.0_f64; n];
    let mut sin_t = vec![0.0_f64; n];
    if n <= 1 {
        return (cos_t, sin_t);
    }
    let step = -2.0 * PI * shift / (n as f64);
    let pos_len = n.div_ceil(2);
    for k in 0..pos_len {
        let (s, c) = (step * (k as f64)).sin_cos();
        cos_t[k] = c;
        sin_t[k] = s;
    }
    let neg_start = -((n / 2) as isize);
    for (idx, k) in (neg_start..0).enumerate() {
        let (s, c) = (step * (k as f64)).sin_cos();
        cos_t[pos_len + idx] = c;
        sin_t[pos_len + idx] = s;
    }
    (cos_t, sin_t)
}

/// 1D complex Fourier-domain shift matching `scipy.ndimage.fourier_shift`.
pub fn fourier_shift_1d_f64(
    re: &[f64],
    im: &[f64],
    shift: f64,
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let n = re.len();
    assert_eq!(im.len(), n);
    assert_eq!(out_re.len(), n);
    assert_eq!(out_im.len(), n);
    let (cos_t, sin_t) = fourier_shift_axis_table(n, shift);
    cmul_split_f64(re, im, &cos_t, &sin_t, out_re, out_im);
}

/// 2D complex Fourier-domain shift matching `scipy.ndimage.fourier_shift` (`c128` split SoA).
///
/// Exploits phase separability `exp(i*(theta_r + theta_c)) = exp(i*theta_r) * exp(i*theta_c)`
/// so only `rows + cols` `sin`/`cos` evaluations are needed instead of `rows * cols`.
#[allow(clippy::too_many_arguments)]
pub fn fourier_shift_2d_f64(
    re: &[f64],
    im: &[f64],
    rows: usize,
    cols: usize,
    shift_r: f64,
    shift_c: f64,
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    let total = rows * cols;
    assert_eq!(re.len(), total);
    assert_eq!(im.len(), total);
    assert_eq!(out_re.len(), total);
    assert_eq!(out_im.len(), total);
    if total == 0 {
        return;
    }
    let (cos_r, sin_r) = fourier_shift_axis_table(rows, shift_r);
    let (cos_c, sin_c) = fourier_shift_axis_table(cols, shift_c);
    for r in 0..rows {
        let off = r * cols;
        fourier_shift_row_f64(
            &re[off..off + cols],
            &im[off..off + cols],
            &cos_c,
            &sin_c,
            cos_r[r],
            sin_r[r],
            &mut out_re[off..off + cols],
            &mut out_im[off..off + cols],
        );
    }
}

// ============================================================================
// B-spline prefilter (`ni_splines.c`) & `map_coordinates_2d`
// ============================================================================

fn spline_poles(order: usize) -> &'static [f64] {
    match order {
        0 | 1 => &[],
        2 => &[-0.1715728752538099],
        3 => &[-0.2679491924311227],
        4 => &[-0.3613412259002202, -0.013725429297339122],
        5 => &[-0.4305753470999738, -0.04309628820326465],
        _ => panic!("spline_filter: order must be in 0..=5 (got {order})"),
    }
}

fn spline_effective_mode(mode: NdMode) -> NdMode {
    match mode {
        NdMode::Reflect | NdMode::Mirror | NdMode::Wrap => mode,
        NdMode::Constant(_) | NdMode::Nearest => NdMode::Mirror,
    }
}

fn init_causal_1d(c: &mut [f64], z: f64, mode: NdMode) {
    let n = c.len();
    match spline_effective_mode(mode) {
        NdMode::Mirror => {
            let z_n_1 = z.powi((n - 1) as i32);
            let mut z_i = z;
            c[0] += z_n_1 * c[n - 1];
            for i in 1..(n - 1) {
                c[0] += z_i * (c[i] + z_n_1 * c[n - 1 - i]);
                z_i *= z;
            }
            c[0] /= 1.0 - z_n_1 * z_n_1;
        }
        NdMode::Wrap => {
            let mut z_i = z;
            for i in 1..n {
                c[0] += z_i * c[n - i];
                z_i *= z;
            }
            c[0] /= 1.0 - z_i;
        }
        NdMode::Reflect => {
            let z_n = z.powi(n as i32);
            let mut z_i = z;
            let mut sum = c[0] + z_n * c[n - 1];
            for i in 1..n {
                sum += z_i * (c[i] + z_n * c[n - 1 - i]);
                z_i *= z;
            }
            c[0] += sum * z / (1.0 - z_n * z_n);
        }
        _ => unreachable!(),
    }
}

fn init_anticausal_1d(c: &mut [f64], z: f64, mode: NdMode) {
    let n = c.len();
    match spline_effective_mode(mode) {
        NdMode::Mirror => {
            c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0);
        }
        NdMode::Wrap => {
            let mut z_i = z;
            for i in 0..(n - 1) {
                c[n - 1] += z_i * c[i];
                z_i *= z;
            }
            c[n - 1] *= z / (z_i - 1.0);
        }
        NdMode::Reflect => {
            c[n - 1] *= z / (z - 1.0);
        }
        _ => unreachable!(),
    }
}

/// Truncation horizon matching SciPy `ni_splines.c`: stops when `|z|^k < 1e-17`
/// so long lines skip hundreds of negligible / subnormal multiplications.
#[inline]
fn spline_horizon(z: f64, n: usize) -> usize {
    let az = z.abs();
    if az <= 0.0 || az >= 1.0 {
        return n;
    }
    let h = ((-39.14394658089878_f64) / az.ln()).ceil() as usize; // ln(1e-17) / ln(|z|)
    h.min(n)
}

fn init_causal_bank4(data: &mut [[f64; 4]], z: f64, mode: NdMode) {
    let n = data.len();
    let horizon = spline_horizon(z, n);
    match spline_effective_mode(mode) {
        NdMode::Mirror => {
            if horizon < n {
                let mut acc = data[0];
                let mut z_i = z;
                for item in data.iter().take(horizon).skip(1) {
                    let a = *item;
                    for ch in 0..4 {
                        acc[ch] += z_i * a[ch];
                    }
                    z_i *= z;
                }
                data[0] = acc;
            } else {
                let z_n_1 = z.powi((n - 1) as i32);
                let inv_denom = 1.0 / (1.0 - z_n_1 * z_n_1);
                let last = data[n - 1];
                for ch in 0..4 {
                    data[0][ch] += z_n_1 * last[ch];
                }
                let mut z_i = z;
                for i in 1..(n - 1) {
                    let a = data[i];
                    let b = data[n - 1 - i];
                    for ch in 0..4 {
                        data[0][ch] += z_i * (a[ch] + z_n_1 * b[ch]);
                    }
                    z_i *= z;
                }
                for v in &mut data[0] {
                    *v *= inv_denom;
                }
            }
        }
        NdMode::Wrap => {
            let mut z_i = z;
            for i in 1..horizon {
                let b = data[n - i];
                for ch in 0..4 {
                    data[0][ch] += z_i * b[ch];
                }
                z_i *= z;
            }
            let inv_denom = 1.0 / (1.0 - z_i);
            for v in &mut data[0] {
                *v *= inv_denom;
            }
        }
        NdMode::Reflect => {
            if horizon < n {
                let mut sum = data[0];
                let mut z_i = z;
                for item in data.iter().take(horizon).skip(1) {
                    let a = *item;
                    for ch in 0..4 {
                        sum[ch] += z_i * a[ch];
                    }
                    z_i *= z;
                }
                for ch in 0..4 {
                    data[0][ch] += sum[ch] * z;
                }
            } else {
                let z_n = z.powi(n as i32);
                let scale = z / (1.0 - z_n * z_n);
                let mut sum = [0.0_f64; 4];
                for ch in 0..4 {
                    sum[ch] = data[0][ch] + z_n * data[n - 1][ch];
                }
                let mut z_i = z;
                for i in 1..n {
                    let a = data[i];
                    let b = data[n - 1 - i];
                    for ch in 0..4 {
                        sum[ch] += z_i * (a[ch] + z_n * b[ch]);
                    }
                    z_i *= z;
                }
                for ch in 0..4 {
                    data[0][ch] += sum[ch] * scale;
                }
            }
        }
        _ => unreachable!(),
    }
}

fn init_anticausal_bank4(data: &mut [[f64; 4]], z: f64, mode: NdMode) {
    let n = data.len();
    match spline_effective_mode(mode) {
        NdMode::Mirror => {
            let scale = z / (z * z - 1.0);
            let prev = data[n - 2];
            for ch in 0..4 {
                data[n - 1][ch] = (z * prev[ch] + data[n - 1][ch]) * scale;
            }
        }
        NdMode::Wrap => {
            let mut z_i = z;
            for i in 0..(n - 1) {
                let a = data[i];
                for ch in 0..4 {
                    data[n - 1][ch] += z_i * a[ch];
                }
                z_i *= z;
            }
            let scale = z / (z_i - 1.0);
            for v in &mut data[n - 1] {
                *v *= scale;
            }
        }
        NdMode::Reflect => {
            let scale = z / (z - 1.0);
            for v in &mut data[n - 1] {
                *v *= scale;
            }
        }
        _ => unreachable!(),
    }
}

fn spline_filter_1d_inplace(line: &mut [f64], poles: &[f64], mode: NdMode) {
    if line.len() <= 1 || poles.is_empty() {
        return;
    }
    let mut gain = 1.0_f64;
    for &z in poles {
        gain *= (1.0 - z) * (1.0 - 1.0 / z);
    }
    for v in line.iter_mut() {
        *v *= gain;
    }
    for &z in poles {
        init_causal_1d(line, z, mode);
        spline_causal_f64(z, line);
        init_anticausal_1d(line, z, mode);
        spline_anticausal_f64(z, line);
    }
}

fn spline_filter_bank4_inplace(bank: &mut [[f64; 4]], poles: &[f64], mode: NdMode) {
    if bank.len() <= 1 || poles.is_empty() {
        return;
    }
    let mut gain = 1.0_f64;
    for &z in poles {
        gain *= (1.0 - z) * (1.0 - 1.0 / z);
    }
    for frame in bank.iter_mut() {
        for v in frame.iter_mut() {
            *v *= gain;
        }
    }
    for &z in poles {
        init_causal_bank4(bank, z, mode);
        spline_causal_bank4_f64(z, bank);
        init_anticausal_bank4(bank, z, mode);
        spline_anticausal_bank4_f64(z, bank);
    }
}

fn spline_filter_bank4x4_inplace(
    b0: &mut [[f64; 4]],
    b1: &mut [[f64; 4]],
    b2: &mut [[f64; 4]],
    b3: &mut [[f64; 4]],
    poles: &[f64],
    mode: NdMode,
) {
    if b0.len() <= 1 || poles.is_empty() {
        return;
    }
    let mut gain = 1.0_f64;
    for &z in poles {
        gain *= (1.0 - z) * (1.0 - 1.0 / z);
    }
    for i in 0..b0.len() {
        for ch in 0..4 {
            b0[i][ch] *= gain;
            b1[i][ch] *= gain;
            b2[i][ch] *= gain;
            b3[i][ch] *= gain;
        }
    }
    for &z in poles {
        init_causal_bank4(b0, z, mode);
        init_causal_bank4(b1, z, mode);
        init_causal_bank4(b2, z, mode);
        init_causal_bank4(b3, z, mode);
        spline_causal_bank4x4_f64(z, b0, b1, b2, b3);
        init_anticausal_bank4(b0, z, mode);
        init_anticausal_bank4(b1, z, mode);
        init_anticausal_bank4(b2, z, mode);
        init_anticausal_bank4(b3, z, mode);
        spline_anticausal_bank4x4_f64(z, b0, b1, b2, b3);
    }
}

/// 1D B-spline prefilter matching `scipy.ndimage.spline_filter1d`.
pub fn spline_filter1d_f64(input: &[f64], order: usize, mode: NdMode) -> Vec<f64> {
    let poles = spline_poles(order);
    let mut out = input.to_vec();
    spline_filter_1d_inplace(&mut out, poles, mode);
    out
}

/// 2D B-spline prefilter matching `scipy.ndimage.spline_filter`.
///
/// Batches 16 adjacent lines (`4 × [f64; 4]`) simultaneously to hide Zen 4's 6-cycle
/// 1-pole recurrence latency on both axes.
pub fn spline_filter2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    order: usize,
    mode: NdMode,
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    let poles = spline_poles(order);
    let mut out = input.to_vec();
    if rows == 0 || cols == 0 || poles.is_empty() {
        return out;
    }

    // Pass 1: axis 0 (columns), 16 columns at a time (4 concurrent AVX2 chains).
    if rows > 1 {
        let mut b0 = vec![[0.0_f64; 4]; rows];
        let mut b1 = vec![[0.0_f64; 4]; rows];
        let mut b2 = vec![[0.0_f64; 4]; rows];
        let mut b3 = vec![[0.0_f64; 4]; rows];
        let mut c = 0usize;
        while c + 16 <= cols {
            for r in 0..rows {
                let off = r * cols + c;
                b0[r] = [out[off], out[off + 1], out[off + 2], out[off + 3]];
                b1[r] = [out[off + 4], out[off + 5], out[off + 6], out[off + 7]];
                b2[r] = [out[off + 8], out[off + 9], out[off + 10], out[off + 11]];
                b3[r] = [out[off + 12], out[off + 13], out[off + 14], out[off + 15]];
            }
            spline_filter_bank4x4_inplace(&mut b0, &mut b1, &mut b2, &mut b3, poles, mode);
            for r in 0..rows {
                let off = r * cols + c;
                out[off..off + 4].copy_from_slice(&b0[r]);
                out[off + 4..off + 8].copy_from_slice(&b1[r]);
                out[off + 8..off + 12].copy_from_slice(&b2[r]);
                out[off + 12..off + 16].copy_from_slice(&b3[r]);
            }
            c += 16;
        }
        while c + 4 <= cols {
            for (r, slot) in b0.iter_mut().enumerate().take(rows) {
                let off = r * cols + c;
                *slot = [out[off], out[off + 1], out[off + 2], out[off + 3]];
            }
            spline_filter_bank4_inplace(&mut b0, poles, mode);
            for (r, slot) in b0.iter().enumerate().take(rows) {
                let off = r * cols + c;
                out[off..off + 4].copy_from_slice(slot);
            }
            c += 4;
        }
        let mut col_buf = vec![0.0_f64; rows];
        while c < cols {
            for r in 0..rows {
                col_buf[r] = out[r * cols + c];
            }
            spline_filter_1d_inplace(&mut col_buf, poles, mode);
            for r in 0..rows {
                out[r * cols + c] = col_buf[r];
            }
            c += 1;
        }
    }

    // Pass 2: axis 1 (rows), 16 rows at a time (4 concurrent AVX2 chains).
    if cols > 1 {
        let mut b0 = vec![[0.0_f64; 4]; cols];
        let mut b1 = vec![[0.0_f64; 4]; cols];
        let mut b2 = vec![[0.0_f64; 4]; cols];
        let mut b3 = vec![[0.0_f64; 4]; cols];
        let mut r = 0usize;
        while r + 16 <= rows {
            for (k, bank) in [&mut b0, &mut b1, &mut b2, &mut b3].iter_mut().enumerate() {
                for ch in 0..4 {
                    let row = &out[(r + k * 4 + ch) * cols..(r + k * 4 + ch + 1) * cols];
                    for c in 0..cols {
                        bank[c][ch] = row[c];
                    }
                }
            }
            spline_filter_bank4x4_inplace(&mut b0, &mut b1, &mut b2, &mut b3, poles, mode);
            for (k, bank) in [&b0, &b1, &b2, &b3].iter().enumerate() {
                for ch in 0..4 {
                    let dst = &mut out[(r + k * 4 + ch) * cols..(r + k * 4 + ch + 1) * cols];
                    for c in 0..cols {
                        dst[c] = bank[c][ch];
                    }
                }
            }
            r += 16;
        }
        while r + 4 <= rows {
            let r0 = r * cols;
            let r1 = (r + 1) * cols;
            let r2 = (r + 2) * cols;
            let r3 = (r + 3) * cols;
            for c in 0..cols {
                b0[c] = [out[r0 + c], out[r1 + c], out[r2 + c], out[r3 + c]];
            }
            spline_filter_bank4_inplace(&mut b0, poles, mode);
            for c in 0..cols {
                let f = b0[c];
                out[r0 + c] = f[0];
                out[r1 + c] = f[1];
                out[r2 + c] = f[2];
                out[r3 + c] = f[3];
            }
            r += 4;
        }
        while r < rows {
            spline_filter_1d_inplace(&mut out[r * cols..(r + 1) * cols], poles, mode);
            r += 1;
        }
    }
    out
}

fn map_coordinate_scalar(mut coord: f64, len: usize, mode: NdMode) -> Option<f64> {
    if len == 0 {
        return None;
    }
    let len_f = len as f64;
    if coord < 0.0 {
        match mode {
            NdMode::Mirror => {
                if len <= 1 {
                    coord = 0.0;
                } else {
                    let sz2 = 2.0 * len_f - 2.0;
                    coord %= sz2;
                    coord = if coord <= 1.0 - len_f {
                        coord + sz2
                    } else {
                        -coord
                    };
                }
            }
            NdMode::Reflect => {
                if len <= 1 {
                    coord = 0.0;
                } else {
                    let sz2 = 2.0 * len_f;
                    if coord < -sz2 {
                        coord %= sz2;
                    }
                    coord = if coord < -len_f {
                        coord + sz2
                    } else {
                        (if coord > -1e-15 { 1e-15 } else { -coord }) - 1.0
                    };
                }
            }
            NdMode::Wrap => {
                if len <= 1 {
                    coord = 0.0;
                } else {
                    let sz = (len - 1) as f64;
                    coord = (coord % sz) + sz;
                }
            }
            NdMode::Nearest => coord = 0.0,
            NdMode::Constant(_) => return None,
        }
    } else if coord > len_f - 1.0 {
        match mode {
            NdMode::Mirror => {
                if len <= 1 {
                    coord = 0.0;
                } else {
                    let sz2 = 2.0 * len_f - 2.0;
                    coord %= sz2;
                    if coord >= len_f {
                        coord = sz2 - coord;
                    }
                }
            }
            NdMode::Reflect => {
                if len <= 1 {
                    coord = 0.0;
                } else {
                    let sz2 = 2.0 * len_f;
                    coord %= sz2;
                    if coord >= len_f {
                        coord = sz2 - coord - 1.0;
                    }
                }
            }
            NdMode::Wrap => {
                if len <= 1 {
                    coord = 0.0;
                } else {
                    let sz = (len - 1) as f64;
                    coord %= sz;
                }
            }
            NdMode::Nearest => coord = len_f - 1.0,
            NdMode::Constant(_) => return None,
        }
    }
    Some(coord)
}

fn spline_weights(coord: f64, order: usize, weights: &mut [f64; 6]) {
    let x = coord
        - if order & 1 == 1 {
            coord.floor()
        } else {
            (coord + 0.5).floor()
        };
    let mut y = x;
    let mut z = 1.0 - x;
    match order {
        0 => {
            weights[0] = 1.0;
            return;
        }
        1 => {
            weights[0] = 1.0 - x;
        }
        2 => {
            weights[1] = 0.75 - x * x;
            let yy = 0.5 - x;
            weights[0] = 0.5 * yy * yy;
        }
        3 => {
            weights[1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
            weights[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
            weights[0] = z * z * z / 6.0;
        }
        4 => {
            let t = x * x;
            weights[2] = t * (t * 0.25 - 0.625) + 115.0 / 192.0;
            y = 1.0 + x;
            weights[1] = y * (y * (y * (5.0 - y) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            weights[3] = z * (z * (z * (5.0 - z) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            let yy = 0.5 - x;
            let ty = yy * yy;
            weights[0] = ty * ty / 24.0;
        }
        5 => {
            let ty = y * y;
            weights[2] = ty * (ty * (0.25 - y / 12.0) - 0.5) + 0.55;
            let tz = z * z;
            weights[3] = tz * (tz * (0.25 - z / 12.0) - 0.5) + 0.55;
            y += 1.0;
            weights[1] = y * (y * (y * (y * (y / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            z += 1.0;
            weights[4] = z * (z * (z * (z * (z / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            let yy = 1.0 - x;
            let t = yy * yy;
            weights[0] = yy * t * t / 120.0;
        }
        _ => panic!("map_coordinates_2d_f64: order must be in 0..=5"),
    }
    let mut rem = 1.0;
    for &w in &weights[..order] {
        rem -= w;
    }
    weights[order] = rem;
}

/// 2D spline coordinate interpolation matching `scipy.ndimage.map_coordinates`.
#[allow(clippy::too_many_arguments)]
pub fn map_coordinates_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    coords_r: &[f64],
    coords_c: &[f64],
    order: usize,
    mode: NdMode,
    prefilter: bool,
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    assert_eq!(coords_r.len(), coords_c.len());
    assert!(order <= 5, "map_coordinates_2d_f64: order must be in 0..=5");
    let n_pts = coords_r.len();
    if n_pts == 0 || rows == 0 || cols == 0 {
        return Vec::new();
    }

    let cval = match mode {
        NdMode::Constant(v) => v,
        _ => 0.0,
    };
    let spline_mode = spline_effective_mode(mode);
    let filtered;
    let coeffs: &[f64] = if prefilter && order > 1 {
        filtered = spline_filter2d_f64(input, rows, cols, order, spline_mode);
        &filtered
    } else {
        input
    };

    let mut out = Vec::with_capacity(n_pts);
    let mut wr = [0.0_f64; 6];
    let mut wc = [0.0_f64; 6];
    let mut idx_r = [0usize; 6];
    let mut idx_c = [0usize; 6];

    for p in 0..n_pts {
        let Some(cr) = map_coordinate_scalar(coords_r[p], rows, mode) else {
            out.push(cval);
            continue;
        };
        let Some(cc) = map_coordinate_scalar(coords_c[p], cols, mode) else {
            out.push(cval);
            continue;
        };

        if order == 0 {
            let r = (cr + 0.5).floor() as isize;
            let c = (cc + 0.5).floor() as isize;
            let ri = map_index_extend(r, rows, spline_mode).unwrap_or(0);
            let ci = map_index_extend(c, cols, spline_mode).unwrap_or(0);
            out.push(coeffs[ri * cols + ci]);
            continue;
        }

        let start_r = if order & 1 == 1 {
            cr.floor() as isize - (order / 2) as isize
        } else {
            (cr + 0.5).floor() as isize - (order / 2) as isize
        };
        let start_c = if order & 1 == 1 {
            cc.floor() as isize - (order / 2) as isize
        } else {
            (cc + 0.5).floor() as isize - (order / 2) as isize
        };

        spline_weights(cr, order, &mut wr);
        spline_weights(cc, order, &mut wc);

        let klen = order + 1;
        for k in 0..klen {
            idx_r[k] = map_index_extend(start_r + k as isize, rows, spline_mode).unwrap_or(0);
            idx_c[k] = map_index_extend(start_c + k as isize, cols, spline_mode).unwrap_or(0);
        }

        let mut acc = 0.0_f64;
        for kr in 0..klen {
            let row_base = idx_r[kr] * cols;
            let mut row_acc = 0.0_f64;
            for kc in 0..klen {
                row_acc += coeffs[row_base + idx_c[kc]] * wc[kc];
            }
            acc += row_acc * wr[kr];
        }
        out.push(acc);
    }
    out
}
