//! Pure-Rust, zero-dependency, zero-`unsafe` alternative to `scipy.fft`.
//!
//! Provides split-complex `f64` 1D/2D FFT and IFFT (auto-sort mixed-radix-2/3/4/5/8 Stockham for
//! 5-smooth lengths, Bluestein chirp-Z for every other length including primes), real transforms
//! (`rfft_f64`, `irfft_f64`), DCT/DST Types II and III, and frequency-grid utilities.
//!
//! With `--features rattle`, the radix-3/4/5/8 Stockham stages and the split-complex multiply
//! (`cmul_split_f64`) dispatch to the formally proved AVX2 Rattle kernels in `rattle_opt/`.

use std::cell::RefCell;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::rattle_ffi::{
    cmul_split_f64, fft_stockham_radix3_stage_f64, fft_stockham_radix4_stage_f64,
    fft_stockham_radix5_stage_f64, fft_stockham_radix8_m1_f64, fft_stockham_radix8_stage_f64,
};

const C3: f64 = -0.5;
const S3_MAG: f64 = 0.866_025_403_784_438_6; // sqrt(3) / 2
const C51: f64 = 0.309_016_994_374_947_45; // cos(2*pi/5)
const C52: f64 = -0.809_016_994_374_947_3; // cos(4*pi/5)
const S51_MAG: f64 = 0.951_056_516_295_153_5; // sin(2*pi/5)
const S52_MAG: f64 = 0.587_785_252_292_473_1; // sin(4*pi/5)

/// Returns true iff `n > 0` factors solely into primes `{2, 3, 5}`.
#[inline]
pub fn is_5smooth(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    while n.is_multiple_of(2) {
        n /= 2;
    }
    while n.is_multiple_of(3) {
        n /= 3;
    }
    while n.is_multiple_of(5) {
        n /= 5;
    }
    n == 1
}

/// DCT normalization convention matching `scipy.fft.dct`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DctNorm {
    /// Unnormalized forward (`norm=None` / `"backward"`), `1/(2N)` on inverse.
    Backward,
    /// Orthonormal scaling (`norm="ortho"`).
    Ortho,
}

// ============================================================================
// Pure-Rust radix-2 butterfly kernel (exact 0-ULP match to proved Rattle kernel)
// ============================================================================

/// Pure-Rust Cooley-Tukey radix-2 butterfly over contiguous half-blocks `(ur, ui)` and `(vr, vi)`.
pub fn fft_radix2_bfly_f64_rust(
    ur: &mut [f64],
    ui: &mut [f64],
    vr: &mut [f64],
    vi: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    let n = ur.len();
    assert_eq!(ui.len(), n);
    assert_eq!(vr.len(), n);
    assert_eq!(vi.len(), n);
    assert_eq!(wr.len(), n);
    assert_eq!(wi.len(), n);

    let mut i = 0usize;
    while i + 4 <= n {
        for k in 0..4 {
            let idx = i + k;
            let a_r = ur[idx];
            let a_i = ui[idx];
            let b_r = vr[idx];
            let b_i = vi[idx];
            let w_r = wr[idx];
            let w_i = wi[idx];
            let tr = b_r * w_r - b_i * w_i;
            let ti = b_r * w_i + b_i * w_r;
            ur[idx] = a_r + tr;
            ui[idx] = a_i + ti;
            vr[idx] = a_r - tr;
            vi[idx] = a_i - ti;
        }
        i += 4;
    }
    while i < n {
        let a_r = ur[i];
        let a_i = ui[i];
        let b_r = vr[i];
        let b_i = vi[i];
        let w_r = wr[i];
        let w_i = wi[i];
        let tr = b_r * w_r - b_i * w_i;
        let ti = b_r * w_i + b_i * w_r;
        ur[i] = a_r + tr;
        ui[i] = a_i + ti;
        vr[i] = a_r - tr;
        vi[i] = a_i - ti;
        i += 1;
    }
}

// ============================================================================
// Pure-Rust Stockham radix-4 / radix-8 kernels (exact 0-ULP match to Rattle)
// ============================================================================

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn radix4_notwiddle_scalar(
    t0r: f64,
    t0i: f64,
    t1r: f64,
    t1i: f64,
    t2r: f64,
    t2i: f64,
    t3r: f64,
    t3i: f64,
    s: f64,
    ns: f64,
) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
    let a0r = t0r + t2r;
    let a0i = t0i + t2i;
    let a1r = t0r - t2r;
    let a1i = t0i - t2i;
    let a2r = t1r + t3r;
    let a2i = t1i + t3i;
    let a3r = t1r - t3r;
    let a3i = t1i - t3i;
    let d3r = ns * a3i;
    let d3i = s * a3r;
    (
        a0r + a2r,
        a0i + a2i,
        a1r + d3r,
        a1i + d3i,
        a0r - a2r,
        a0i - a2i,
        a1r - d3r,
        a1i - d3i,
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn radix8_notwiddle_scalar(
    t0r: f64,
    t0i: f64,
    t1r: f64,
    t1i: f64,
    t2r: f64,
    t2i: f64,
    t3r: f64,
    t3i: f64,
    t4r: f64,
    t4i: f64,
    t5r: f64,
    t5i: f64,
    t6r: f64,
    t6i: f64,
    t7r: f64,
    t7i: f64,
    s: f64,
    ns: f64,
    c8: f64,
) -> (
    (f64, f64, f64, f64, f64, f64, f64, f64),
    (f64, f64, f64, f64, f64, f64, f64, f64),
) {
    let (e0r, e0i, e1r, e1i, e2r, e2i, e3r, e3i) =
        radix4_notwiddle_scalar(t0r, t0i, t2r, t2i, t4r, t4i, t6r, t6i, s, ns);
    let (o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i) =
        radix4_notwiddle_scalar(t1r, t1i, t3r, t3i, t5r, t5i, t7r, t7i, s, ns);
    let u0r = o0r;
    let u0i = o0i;
    let u1r = c8 * (o1r + ns * o1i);
    let u1i = c8 * (o1i + s * o1r);
    let u2r = ns * o2i;
    let u2i = s * o2r;
    let u3r = c8 * (ns * o3i - o3r);
    let u3i = c8 * (s * o3r - o3i);
    (
        (
            e0r + u0r,
            e0i + u0i,
            e1r + u1r,
            e1i + u1i,
            e2r + u2r,
            e2i + u2i,
            e3r + u3r,
            e3i + u3i,
        ),
        (
            e0r - u0r,
            e0i - u0i,
            e1r - u1r,
            e1i - u1i,
            e2r - u2r,
            e2i - u2i,
            e3r - u3r,
            e3i - u3i,
        ),
    )
}

/// Pure-Rust Stockham radix-4 group pass (`0 ULP` exact to `rs_fft_stockham_radix4_group_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix4_group_f64_rust(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    s: f64,
    ns: f64,
) {
    assert!(m <= qm);
    assert!(in_r.len() >= 3 * qm + m);
    assert!(in_i.len() >= 3 * qm + m);
    assert_eq!(out_r.len(), 4 * m);
    assert_eq!(out_i.len(), 4 * m);
    assert_eq!(wr.len(), 3 * m);
    assert_eq!(wi.len(), 3 * m);

    let qm2 = 2 * qm;
    let qm3 = 3 * qm;
    let m2 = 2 * m;
    let m3 = 3 * m;

    let x0r = &in_r[..m];
    let x0i = &in_i[..m];
    let x1r = &in_r[qm..qm + m];
    let x1i = &in_i[qm..qm + m];
    let x2r = &in_r[qm2..qm2 + m];
    let x2i = &in_i[qm2..qm2 + m];
    let x3r = &in_r[qm3..qm3 + m];
    let x3i = &in_i[qm3..qm3 + m];

    let w1r = &wr[..m];
    let w1i = &wi[..m];
    let w2r = &wr[m..m2];
    let w2i = &wi[m..m2];
    let w3r = &wr[m2..m3];
    let w3i = &wi[m2..m3];

    let (o0r, rest_r) = out_r.split_at_mut(m);
    let (o1r, rest_r) = rest_r.split_at_mut(m);
    let (o2r, o3r) = rest_r.split_at_mut(m);
    let (o0i, rest_i) = out_i.split_at_mut(m);
    let (o1i, rest_i) = rest_i.split_at_mut(m);
    let (o2i, o3i) = rest_i.split_at_mut(m);

    for j in 0..m {
        let t1r = x1r[j] * w1r[j] - x1i[j] * w1i[j];
        let t1i = x1r[j] * w1i[j] + x1i[j] * w1r[j];
        let t2r = x2r[j] * w2r[j] - x2i[j] * w2i[j];
        let t2i = x2r[j] * w2i[j] + x2i[j] * w2r[j];
        let t3r = x3r[j] * w3r[j] - x3i[j] * w3i[j];
        let t3i = x3r[j] * w3i[j] + x3i[j] * w3r[j];
        let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) =
            radix4_notwiddle_scalar(x0r[j], x0i[j], t1r, t1i, t2r, t2i, t3r, t3i, s, ns);
        o0r[j] = y0r;
        o1r[j] = y1r;
        o2r[j] = y2r;
        o3r[j] = y3r;
        o0i[j] = y0i;
        o1i[j] = y1i;
        o2i[j] = y2i;
        o3i[j] = y3i;
    }
}

/// Pure-Rust Stockham radix-8 group pass (`0 ULP` exact to `rs_fft_stockham_radix8_group_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix8_group_f64_rust(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    s: f64,
    ns: f64,
    c8: f64,
) {
    assert!(m <= qm);
    assert!(in_r.len() >= 7 * qm + m);
    assert!(in_i.len() >= 7 * qm + m);
    assert_eq!(out_r.len(), 8 * m);
    assert_eq!(out_i.len(), 8 * m);
    assert_eq!(wr.len(), 7 * m);
    assert_eq!(wi.len(), 7 * m);

    let x0r = &in_r[..m];
    let x0i = &in_i[..m];
    let x1r = &in_r[qm..qm + m];
    let x1i = &in_i[qm..qm + m];
    let x2r = &in_r[2 * qm..2 * qm + m];
    let x2i = &in_i[2 * qm..2 * qm + m];
    let x3r = &in_r[3 * qm..3 * qm + m];
    let x3i = &in_i[3 * qm..3 * qm + m];
    let x4r = &in_r[4 * qm..4 * qm + m];
    let x4i = &in_i[4 * qm..4 * qm + m];
    let x5r = &in_r[5 * qm..5 * qm + m];
    let x5i = &in_i[5 * qm..5 * qm + m];
    let x6r = &in_r[6 * qm..6 * qm + m];
    let x6i = &in_i[6 * qm..6 * qm + m];
    let x7r = &in_r[7 * qm..7 * qm + m];
    let x7i = &in_i[7 * qm..7 * qm + m];

    let w1r = &wr[..m];
    let w1i = &wi[..m];
    let w2r = &wr[m..2 * m];
    let w2i = &wi[m..2 * m];
    let w3r = &wr[2 * m..3 * m];
    let w3i = &wi[2 * m..3 * m];
    let w4r = &wr[3 * m..4 * m];
    let w4i = &wi[3 * m..4 * m];
    let w5r = &wr[4 * m..5 * m];
    let w5i = &wi[4 * m..5 * m];
    let w6r = &wr[5 * m..6 * m];
    let w6i = &wi[5 * m..6 * m];
    let w7r = &wr[6 * m..7 * m];
    let w7i = &wi[6 * m..7 * m];

    let (o0r, r) = out_r.split_at_mut(m);
    let (o1r, r) = r.split_at_mut(m);
    let (o2r, r) = r.split_at_mut(m);
    let (o3r, r) = r.split_at_mut(m);
    let (o4r, r) = r.split_at_mut(m);
    let (o5r, r) = r.split_at_mut(m);
    let (o6r, o7r) = r.split_at_mut(m);

    let (o0i, r) = out_i.split_at_mut(m);
    let (o1i, r) = r.split_at_mut(m);
    let (o2i, r) = r.split_at_mut(m);
    let (o3i, r) = r.split_at_mut(m);
    let (o4i, r) = r.split_at_mut(m);
    let (o5i, r) = r.split_at_mut(m);
    let (o6i, o7i) = r.split_at_mut(m);

    for j in 0..m {
        let t1r = x1r[j] * w1r[j] - x1i[j] * w1i[j];
        let t1i = x1r[j] * w1i[j] + x1i[j] * w1r[j];
        let t2r = x2r[j] * w2r[j] - x2i[j] * w2i[j];
        let t2i = x2r[j] * w2i[j] + x2i[j] * w2r[j];
        let t3r = x3r[j] * w3r[j] - x3i[j] * w3i[j];
        let t3i = x3r[j] * w3i[j] + x3i[j] * w3r[j];
        let t4r = x4r[j] * w4r[j] - x4i[j] * w4i[j];
        let t4i = x4r[j] * w4i[j] + x4i[j] * w4r[j];
        let t5r = x5r[j] * w5r[j] - x5i[j] * w5i[j];
        let t5i = x5r[j] * w5i[j] + x5i[j] * w5r[j];
        let t6r = x6r[j] * w6r[j] - x6i[j] * w6i[j];
        let t6i = x6r[j] * w6i[j] + x6i[j] * w6r[j];
        let t7r = x7r[j] * w7r[j] - x7i[j] * w7i[j];
        let t7i = x7r[j] * w7i[j] + x7i[j] * w7r[j];
        let ((y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i), (y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i)) =
            radix8_notwiddle_scalar(
                x0r[j], x0i[j], t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, t7r,
                t7i, s, ns, c8,
            );
        o0r[j] = y0r;
        o1r[j] = y1r;
        o2r[j] = y2r;
        o3r[j] = y3r;
        o4r[j] = y4r;
        o5r[j] = y5r;
        o6r[j] = y6r;
        o7r[j] = y7r;
        o0i[j] = y0i;
        o1i[j] = y1i;
        o2i[j] = y2i;
        o3i[j] = y3i;
        o4i[j] = y4i;
        o5i[j] = y5i;
        o6i[j] = y6i;
        o7i[j] = y7i;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn radix3_notwiddle_scalar(
    x0r: f64,
    x0i: f64,
    t1r: f64,
    t1i: f64,
    t2r: f64,
    t2i: f64,
    c3: f64,
    s3: f64,
    ns3: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let sr = t1r + t2r;
    let si = t1i + t2i;
    let dr = t1r - t2r;
    let di = t1i - t2i;
    let mr = x0r + c3 * sr;
    let mi = x0i + c3 * si;
    let ir = ns3 * di;
    let ii = s3 * dr;
    (x0r + sr, x0i + si, mr + ir, mi + ii, mr - ir, mi - ii)
}

/// Pure-Rust Stockham radix-3 group pass (0 ULP exact to `rs_fft_stockham_radix3_group_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix3_group_f64_rust(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    c3: f64,
    s3: f64,
    ns3: f64,
) {
    let x0r = &in_r[..m];
    let x0i = &in_i[..m];
    let x1r = &in_r[qm..qm + m];
    let x1i = &in_i[qm..qm + m];
    let x2r = &in_r[2 * qm..2 * qm + m];
    let x2i = &in_i[2 * qm..2 * qm + m];
    let w1r = &wr[..m];
    let w1i = &wi[..m];
    let w2r = &wr[m..2 * m];
    let w2i = &wi[m..2 * m];
    let (o0r, rest_r) = out_r.split_at_mut(m);
    let (o1r, o2r) = rest_r.split_at_mut(m);
    let (o0i, rest_i) = out_i.split_at_mut(m);
    let (o1i, o2i) = rest_i.split_at_mut(m);
    for j in 0..m {
        let t1r = x1r[j] * w1r[j] - x1i[j] * w1i[j];
        let t1i = x1r[j] * w1i[j] + x1i[j] * w1r[j];
        let t2r = x2r[j] * w2r[j] - x2i[j] * w2i[j];
        let t2i = x2r[j] * w2i[j] + x2i[j] * w2r[j];
        let (y0r, y0i, y1r, y1i, y2r, y2i) =
            radix3_notwiddle_scalar(x0r[j], x0i[j], t1r, t1i, t2r, t2i, c3, s3, ns3);
        o0r[j] = y0r;
        o1r[j] = y1r;
        o2r[j] = y2r;
        o0i[j] = y0i;
        o1i[j] = y1i;
        o2i[j] = y2i;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn radix5_notwiddle_scalar(
    x0r: f64,
    x0i: f64,
    t1r: f64,
    t1i: f64,
    t2r: f64,
    t2i: f64,
    t3r: f64,
    t3i: f64,
    t4r: f64,
    t4i: f64,
    c51: f64,
    c52: f64,
    s51: f64,
    ns51: f64,
    s52: f64,
    ns52: f64,
) -> ((f64, f64, f64, f64, f64, f64), (f64, f64, f64, f64)) {
    let s1r = t1r + t4r;
    let s1i = t1i + t4i;
    let d1r = t1r - t4r;
    let d1i = t1i - t4i;
    let s2r = t2r + t3r;
    let s2i = t2i + t3i;
    let d2r = t2r - t3r;
    let d2i = t2i - t3i;
    let m1r = x0r + (c51 * s1r + c52 * s2r);
    let m1i = x0i + (c51 * s1i + c52 * s2i);
    let m2r = x0r + (c52 * s1r + c51 * s2r);
    let m2i = x0i + (c52 * s1i + c51 * s2i);
    let i1r = ns51 * d1i + ns52 * d2i;
    let i1i = s51 * d1r + s52 * d2r;
    let i2r = ns52 * d1i - ns51 * d2i;
    let i2i = s52 * d1r - s51 * d2r;
    (
        (
            x0r + (s1r + s2r),
            x0i + (s1i + s2i),
            m1r + i1r,
            m1i + i1i,
            m2r + i2r,
            m2i + i2i,
        ),
        (m2r - i2r, m2i - i2i, m1r - i1r, m1i - i1i),
    )
}

/// Pure-Rust Stockham radix-5 group pass (0 ULP exact to `rs_fft_stockham_radix5_group_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix5_group_f64_rust(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    c51: f64,
    c52: f64,
    s51: f64,
    ns51: f64,
    s52: f64,
    ns52: f64,
) {
    let x0r = &in_r[..m];
    let x0i = &in_i[..m];
    let x1r = &in_r[qm..qm + m];
    let x1i = &in_i[qm..qm + m];
    let x2r = &in_r[2 * qm..2 * qm + m];
    let x2i = &in_i[2 * qm..2 * qm + m];
    let x3r = &in_r[3 * qm..3 * qm + m];
    let x3i = &in_i[3 * qm..3 * qm + m];
    let x4r = &in_r[4 * qm..4 * qm + m];
    let x4i = &in_i[4 * qm..4 * qm + m];
    let w1r = &wr[..m];
    let w1i = &wi[..m];
    let w2r = &wr[m..2 * m];
    let w2i = &wi[m..2 * m];
    let w3r = &wr[2 * m..3 * m];
    let w3i = &wi[2 * m..3 * m];
    let w4r = &wr[3 * m..4 * m];
    let w4i = &wi[3 * m..4 * m];
    let (o0r, r1) = out_r.split_at_mut(m);
    let (o1r, r2) = r1.split_at_mut(m);
    let (o2r, r3) = r2.split_at_mut(m);
    let (o3r, o4r) = r3.split_at_mut(m);
    let (o0i, i1) = out_i.split_at_mut(m);
    let (o1i, i2) = i1.split_at_mut(m);
    let (o2i, i3) = i2.split_at_mut(m);
    let (o3i, o4i) = i3.split_at_mut(m);
    for j in 0..m {
        let t1r = x1r[j] * w1r[j] - x1i[j] * w1i[j];
        let t1i = x1r[j] * w1i[j] + x1i[j] * w1r[j];
        let t2r = x2r[j] * w2r[j] - x2i[j] * w2i[j];
        let t2i = x2r[j] * w2i[j] + x2i[j] * w2r[j];
        let t3r = x3r[j] * w3r[j] - x3i[j] * w3i[j];
        let t3i = x3r[j] * w3i[j] + x3i[j] * w3r[j];
        let t4r = x4r[j] * w4r[j] - x4i[j] * w4i[j];
        let t4i = x4r[j] * w4i[j] + x4i[j] * w4r[j];
        let ((y0r, y0i, y1r, y1i, y2r, y2i), (y3r, y3i, y4r, y4i)) = radix5_notwiddle_scalar(
            x0r[j], x0i[j], t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, c51, c52, s51, ns51, s52, ns52,
        );
        o0r[j] = y0r;
        o1r[j] = y1r;
        o2r[j] = y2r;
        o3r[j] = y3r;
        o4r[j] = y4r;
        o0i[j] = y0i;
        o1i[j] = y1i;
        o2i[j] = y2i;
        o3i[j] = y3i;
        o4i[j] = y4i;
    }
}

// ============================================================================
// Power-of-two Mixed Radix-8 / Radix-4 / Radix-2 Stockham Auto-Sort FFT
// ============================================================================

struct StockhamStage {
    radix: usize,
    m: usize,
    q: usize,
    wr: Vec<f64>,
    wi: Vec<f64>,
}

struct StockhamPlan {
    n: usize,
    inverse: bool,
    stages: Vec<StockhamStage>,
}

/// Exact octant-reduced `(cos, sin)` of `±2*pi * num / den` with exact `0.0` / `±1.0` on axes.
#[inline]
pub(crate) fn exact_unit_root(num: u64, den: u64, positive: bool) -> (f64, f64) {
    let k = num % den;
    if k == 0 {
        return (1.0, 0.0);
    }
    let k8 = (k as u128) * 8;
    let d = den as u128;
    let octant = (k8 / d) as u8;
    let rem = k8 % d;
    let (c, s) = if rem == 0 {
        match octant {
            0 => (1.0, 0.0),
            1 => (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            2 => (0.0, 1.0),
            3 => (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            4 => (-1.0, 0.0),
            5 => (-FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
            6 => (0.0, -1.0),
            _ => (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        }
    } else {
        // Reduce angle into (0, pi/4) using exact integer remainder.
        let (frac, swap) = if octant & 1 == 0 {
            (rem as f64 / d as f64, false)
        } else {
            ((d - rem) as f64 / d as f64, true)
        };
        let (sa, ca) = (frac * std::f64::consts::FRAC_PI_4).sin_cos();
        let (a, b) = if swap { (sa, ca) } else { (ca, sa) };
        match octant >> 1 {
            0 => (a, b),
            1 => (-b, a),
            2 => (-a, -b),
            _ => (b, -a),
        }
    };
    if positive { (c, s) } else { (c, -s) }
}

impl StockhamPlan {
    fn new(n: usize, inverse: bool) -> Self {
        let mut rem = n;
        let mut pow2 = 0usize;
        while rem.is_multiple_of(2) {
            rem /= 2;
            pow2 += 1;
        }
        let mut pow3 = 0usize;
        while rem.is_multiple_of(3) {
            rem /= 3;
            pow3 += 1;
        }
        let mut pow5 = 0usize;
        while rem.is_multiple_of(5) {
            rem /= 5;
            pow5 += 1;
        }
        debug_assert_eq!(rem, 1, "StockhamPlan requires 5-smooth length");

        // Schedule power-of-two stages FIRST so m is a multiple of 4 for every subsequent
        // radix-5 and radix-3 stage whenever pow2 >= 2 (unlocking 100% AVX2 dispatch).
        let mut radices: Vec<usize> = match pow2 {
            0 => Vec::new(),
            1 => vec![2],
            2 => vec![4],
            3 => vec![8],
            4 => vec![4, 4],
            5 => vec![8, 4],
            6 => vec![8, 8],
            7 => vec![8, 4, 4],
            8 => vec![8, 8, 4],
            _ if pow2.is_multiple_of(2) => {
                let mut rs = vec![8, 8];
                rs.resize(2 + (pow2 - 6) / 2, 4);
                rs
            }
            _ => {
                let mut rs = vec![8, 8, 8];
                rs.resize(3 + (pow2 - 9) / 2, 4);
                rs
            }
        };
        radices.extend(std::iter::repeat_n(5, pow5));
        radices.extend(std::iter::repeat_n(3, pow3));

        let mut stages = Vec::with_capacity(radices.len());
        let mut m = 1usize;
        for &radix in &radices {
            let q = n / (radix * m);
            let (wr, wi) = if m == 1 {
                (Vec::new(), Vec::new())
            } else {
                let mut wr = Vec::with_capacity((radix - 1) * m);
                let mut wi = Vec::with_capacity((radix - 1) * m);
                let den = (radix * m) as u64;
                for p in 1..radix {
                    for j in 0..m {
                        let (c_val, s_val) = exact_unit_root((p * j) as u64, den, inverse);
                        wr.push(c_val);
                        wi.push(s_val);
                    }
                }
                (wr, wi)
            };
            stages.push(StockhamStage {
                radix,
                m,
                q,
                wr,
                wi,
            });
            m *= radix;
        }
        Self { n, inverse, stages }
    }
}

struct RfftPlan {
    n: usize,
    /// `cos/sin(-pi * k / m)` for `k = 0..m` (`m = n / 2`).
    wr: Vec<f64>,
    wi: Vec<f64>,
}

struct DctPlan {
    n: usize,
    /// `2 * cos/sin(-pi * k / (2n))` for `k = 0..n`.
    wr: Vec<f64>,
    wi: Vec<f64>,
}

/// Odd cache-line padding (56 f64 = 448 bytes = 7 cache lines) between split
/// `re` and `im` scratch slices to break 4 KiB L1D set-associativity aliasing.
const SCRATCH_SET_PAD: usize = 56;

thread_local! {
    static STOCKHAM_CACHE: RefCell<Vec<StockhamPlan>> = const { RefCell::new(Vec::new()) };
    static STOCKHAM_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static DCT_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static RFFT_CACHE: RefCell<Vec<RfftPlan>> = const { RefCell::new(Vec::new()) };
    static DCT_CACHE: RefCell<Vec<DctPlan>> = const { RefCell::new(Vec::new()) };
}

fn with_stockham_plan<R>(n: usize, inverse: bool, f: impl FnOnce(&StockhamPlan) -> R) -> R {
    STOCKHAM_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(pos) = cache.iter().position(|p| p.n == n && p.inverse == inverse) {
            return f(&cache[pos]);
        }
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push(StockhamPlan::new(n, inverse));
        let last = cache.len() - 1;
        f(&cache[last])
    })
}

fn with_rfft_plan<R>(n: usize, f: impl FnOnce(&RfftPlan) -> R) -> R {
    RFFT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(pos) = cache.iter().position(|p| p.n == n) {
            return f(&cache[pos]);
        }
        let m = n / 2;
        let den = (2 * m) as u64;
        let mut wr = Vec::with_capacity(m);
        let mut wi = Vec::with_capacity(m);
        for k in 0..m {
            let (c, s) = exact_unit_root(k as u64, den, false);
            wr.push(c);
            wi.push(s);
        }
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push(RfftPlan { n, wr, wi });
        let last = cache.len() - 1;
        f(&cache[last])
    })
}

fn with_dct_plan<R>(n: usize, f: impl FnOnce(&DctPlan) -> R) -> R {
    DCT_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(pos) = cache.iter().position(|p| p.n == n) {
            return f(&cache[pos]);
        }
        let step = -PI / (2.0 * (n as f64));
        let mut wr = Vec::with_capacity(n);
        let mut wi = Vec::with_capacity(n);
        for k in 0..n {
            let (s, c) = (step * (k as f64)).sin_cos();
            wr.push(2.0 * c);
            wi.push(2.0 * s);
        }
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push(DctPlan { n, wr, wi });
        let last = cache.len() - 1;
        f(&cache[last])
    })
}

fn stockham_stage_m1(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    stage: &StockhamStage,
    s: f64,
    ns: f64,
) {
    let q = stage.q;
    match stage.radix {
        2 => {
            for k in 0..q {
                let a_r = src_r[k];
                let a_i = src_i[k];
                let b_r = src_r[q + k];
                let b_i = src_i[q + k];
                let o = k * 2;
                dst_r[o] = a_r + b_r;
                dst_i[o] = a_i + b_i;
                dst_r[o + 1] = a_r - b_r;
                dst_i[o + 1] = a_i - b_i;
            }
        }
        3 => {
            let s3 = s * S3_MAG;
            let ns3 = -s3;
            for k in 0..q {
                let (y0r, y0i, y1r, y1i, y2r, y2i) = radix3_notwiddle_scalar(
                    src_r[k],
                    src_i[k],
                    src_r[q + k],
                    src_i[q + k],
                    src_r[2 * q + k],
                    src_i[2 * q + k],
                    C3,
                    s3,
                    ns3,
                );
                let o = k * 3;
                dst_r[o] = y0r;
                dst_r[o + 1] = y1r;
                dst_r[o + 2] = y2r;
                dst_i[o] = y0i;
                dst_i[o + 1] = y1i;
                dst_i[o + 2] = y2i;
            }
        }
        5 => {
            let s51 = s * S51_MAG;
            let ns51 = -s51;
            let s52 = s * S52_MAG;
            let ns52 = -s52;
            for k in 0..q {
                let ((y0r, y0i, y1r, y1i, y2r, y2i), (y3r, y3i, y4r, y4i)) =
                    radix5_notwiddle_scalar(
                        src_r[k],
                        src_i[k],
                        src_r[q + k],
                        src_i[q + k],
                        src_r[2 * q + k],
                        src_i[2 * q + k],
                        src_r[3 * q + k],
                        src_i[3 * q + k],
                        src_r[4 * q + k],
                        src_i[4 * q + k],
                        C51,
                        C52,
                        s51,
                        ns51,
                        s52,
                        ns52,
                    );
                let o = k * 5;
                dst_r[o] = y0r;
                dst_r[o + 1] = y1r;
                dst_r[o + 2] = y2r;
                dst_r[o + 3] = y3r;
                dst_r[o + 4] = y4r;
                dst_i[o] = y0i;
                dst_i[o + 1] = y1i;
                dst_i[o + 2] = y2i;
                dst_i[o + 3] = y3i;
                dst_i[o + 4] = y4i;
            }
        }
        4 => {
            let x0r = &src_r[..q];
            let x0i = &src_i[..q];
            let x1r = &src_r[q..2 * q];
            let x1i = &src_i[q..2 * q];
            let x2r = &src_r[2 * q..3 * q];
            let x2i = &src_i[2 * q..3 * q];
            let x3r = &src_r[3 * q..4 * q];
            let x3i = &src_i[3 * q..4 * q];
            let mut k = 0usize;
            while k + 4 <= q {
                let mut yr = [[0.0_f64; 4]; 4];
                let mut yi = [[0.0_f64; 4]; 4];
                for lane in 0..4 {
                    let kk = k + lane;
                    let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_notwiddle_scalar(
                        x0r[kk], x0i[kk], x1r[kk], x1i[kk], x2r[kk], x2i[kk], x3r[kk], x3i[kk], s,
                        ns,
                    );
                    yr[lane] = [y0r, y1r, y2r, y3r];
                    yi[lane] = [y0i, y1i, y2i, y3i];
                }
                let dr = &mut dst_r[k * 4..k * 4 + 16];
                let di = &mut dst_i[k * 4..k * 4 + 16];
                for lane in 0..4 {
                    let base = lane * 4;
                    dr[base..base + 4].copy_from_slice(&yr[lane]);
                    di[base..base + 4].copy_from_slice(&yi[lane]);
                }
                k += 4;
            }
            while k < q {
                let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_notwiddle_scalar(
                    x0r[k], x0i[k], x1r[k], x1i[k], x2r[k], x2i[k], x3r[k], x3i[k], s, ns,
                );
                let o = k * 4;
                dst_r[o] = y0r;
                dst_r[o + 1] = y1r;
                dst_r[o + 2] = y2r;
                dst_r[o + 3] = y3r;
                dst_i[o] = y0i;
                dst_i[o + 1] = y1i;
                dst_i[o + 2] = y2i;
                dst_i[o + 3] = y3i;
                k += 1;
            }
        }
        8 => {
            if fft_stockham_radix8_m1_f64(src_r, src_i, dst_r, dst_i, q, s, ns, FRAC_1_SQRT_2) {
                return;
            }
            let x0r = &src_r[..q];
            let x0i = &src_i[..q];
            let x1r = &src_r[q..2 * q];
            let x1i = &src_i[q..2 * q];
            let x2r = &src_r[2 * q..3 * q];
            let x2i = &src_i[2 * q..3 * q];
            let x3r = &src_r[3 * q..4 * q];
            let x3i = &src_i[3 * q..4 * q];
            let x4r = &src_r[4 * q..5 * q];
            let x4i = &src_i[4 * q..5 * q];
            let x5r = &src_r[5 * q..6 * q];
            let x5i = &src_i[5 * q..6 * q];
            let x6r = &src_r[6 * q..7 * q];
            let x6i = &src_i[6 * q..7 * q];
            let x7r = &src_r[7 * q..8 * q];
            let x7i = &src_i[7 * q..8 * q];
            let mut k = 0usize;
            while k + 4 <= q {
                let mut yr = [[0.0_f64; 8]; 4];
                let mut yi = [[0.0_f64; 8]; 4];
                for lane in 0..4 {
                    let kk = k + lane;
                    let (
                        (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i),
                        (y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i),
                    ) = radix8_notwiddle_scalar(
                        x0r[kk],
                        x0i[kk],
                        x1r[kk],
                        x1i[kk],
                        x2r[kk],
                        x2i[kk],
                        x3r[kk],
                        x3i[kk],
                        x4r[kk],
                        x4i[kk],
                        x5r[kk],
                        x5i[kk],
                        x6r[kk],
                        x6i[kk],
                        x7r[kk],
                        x7i[kk],
                        s,
                        ns,
                        FRAC_1_SQRT_2,
                    );
                    yr[lane] = [y0r, y1r, y2r, y3r, y4r, y5r, y6r, y7r];
                    yi[lane] = [y0i, y1i, y2i, y3i, y4i, y5i, y6i, y7i];
                }
                let dr = &mut dst_r[k * 8..k * 8 + 32];
                let di = &mut dst_i[k * 8..k * 8 + 32];
                for lane in 0..4 {
                    let base = lane * 8;
                    dr[base..base + 8].copy_from_slice(&yr[lane]);
                    di[base..base + 8].copy_from_slice(&yi[lane]);
                }
                k += 4;
            }
            while k < q {
                let (
                    (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i),
                    (y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i),
                ) = radix8_notwiddle_scalar(
                    x0r[k],
                    x0i[k],
                    x1r[k],
                    x1i[k],
                    x2r[k],
                    x2i[k],
                    x3r[k],
                    x3i[k],
                    x4r[k],
                    x4i[k],
                    x5r[k],
                    x5i[k],
                    x6r[k],
                    x6i[k],
                    x7r[k],
                    x7i[k],
                    s,
                    ns,
                    FRAC_1_SQRT_2,
                );
                let o = k * 8;
                dst_r[o] = y0r;
                dst_r[o + 1] = y1r;
                dst_r[o + 2] = y2r;
                dst_r[o + 3] = y3r;
                dst_r[o + 4] = y4r;
                dst_r[o + 5] = y5r;
                dst_r[o + 6] = y6r;
                dst_r[o + 7] = y7r;
                dst_i[o] = y0i;
                dst_i[o + 1] = y1i;
                dst_i[o + 2] = y2i;
                dst_i[o + 3] = y3i;
                dst_i[o + 4] = y4i;
                dst_i[o + 5] = y5i;
                dst_i[o + 6] = y6i;
                dst_i[o + 7] = y7i;
                k += 1;
            }
        }
        _ => unreachable!(),
    }
}

fn stockham_stage_run(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    stage: &StockhamStage,
    s: f64,
    ns: f64,
) {
    if stage.m == 1 {
        stockham_stage_m1(src_r, src_i, dst_r, dst_i, stage, s, ns);
        return;
    }
    let m = stage.m;
    let q = stage.q;
    match stage.radix {
        3 => {
            let s3 = s * S3_MAG;
            let ns3 = -s3;
            fft_stockham_radix3_stage_f64(
                src_r, src_i, dst_r, dst_i, &stage.wr, &stage.wi, q, m, C3, s3, ns3,
            );
        }
        4 => {
            fft_stockham_radix4_stage_f64(
                src_r, src_i, dst_r, dst_i, &stage.wr, &stage.wi, q, m, s, ns,
            );
        }
        5 => {
            let s51 = s * S51_MAG;
            let ns51 = -s51;
            let s52 = s * S52_MAG;
            let ns52 = -s52;
            fft_stockham_radix5_stage_f64(
                src_r, src_i, dst_r, dst_i, &stage.wr, &stage.wi, q, m, C51, C52, s51, ns51, s52,
                ns52,
            );
        }
        8 => {
            fft_stockham_radix8_stage_f64(
                src_r,
                src_i,
                dst_r,
                dst_i,
                &stage.wr,
                &stage.wi,
                q,
                m,
                s,
                ns,
                FRAC_1_SQRT_2,
            );
        }
        _ => unreachable!(),
    }
}

/// Runs power-of-two Stockham FFT ping-ponging between `(re, im)` and `STOCKHAM_SCRATCH`,
/// then invokes `f` with whichever buffer holds the final result (avoiding any final copy
/// on odd stage counts).
fn fft_pow2_with_result<R>(
    re: &mut [f64],
    im: &mut [f64],
    inverse: bool,
    f: impl FnOnce(&[f64], &[f64]) -> R,
) -> R {
    let n = re.len();
    debug_assert!(is_5smooth(n));
    if n <= 1 {
        return f(re, im);
    }
    let s = if inverse { 1.0_f64 } else { -1.0_f64 };
    let ns = -s;

    with_stockham_plan(n, inverse, |plan| {
        STOCKHAM_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let need = 2 * n + SCRATCH_SET_PAD;
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (left, right) = scratch.split_at_mut(n + SCRATCH_SET_PAD);
            let br = &mut left[..n];
            let bi = &mut right[..n];
            let mut in_main = true;
            for stage in &plan.stages {
                if in_main {
                    stockham_stage_run(re, im, br, bi, stage, s, ns);
                } else {
                    stockham_stage_run(br, bi, re, im, stage, s, ns);
                }
                in_main = !in_main;
            }
            if in_main { f(re, im) } else { f(br, bi) }
        })
    })
}

/// Out-of-place power-of-two Stockham FFT reading `(src_r, src_i)` directly in Stage 0 and
/// landing in `(dst_r, dst_i)` with zero input copy and zero final copy for every `N = 2^k`.
fn fft_pow2_outofplace(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    inverse: bool,
) {
    let n = src_r.len();
    debug_assert!(is_5smooth(n));
    if n == 0 {
        return;
    }
    if n == 1 {
        dst_r[0] = src_r[0];
        dst_i[0] = src_i[0];
        return;
    }
    let s = if inverse { 1.0_f64 } else { -1.0_f64 };
    let ns = -s;

    with_stockham_plan(n, inverse, |plan| {
        STOCKHAM_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let need = 2 * n + SCRATCH_SET_PAD;
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (left, right) = scratch.split_at_mut(n + SCRATCH_SET_PAD);
            let br = &mut left[..n];
            let bi = &mut right[..n];

            // Choose Stage 0 target so the final stage always writes directly into (dst_r, dst_i).
            let odd_stages = !plan.stages.len().is_multiple_of(2);
            let mut in_dst = if odd_stages {
                stockham_stage_run(src_r, src_i, dst_r, dst_i, &plan.stages[0], s, ns);
                true
            } else {
                stockham_stage_run(src_r, src_i, br, bi, &plan.stages[0], s, ns);
                false
            };

            for stage in &plan.stages[1..] {
                if in_dst {
                    stockham_stage_run(dst_r, dst_i, br, bi, stage, s, ns);
                } else {
                    stockham_stage_run(br, bi, dst_r, dst_i, stage, s, ns);
                }
                in_dst = !in_dst;
            }
            debug_assert!(in_dst);
        });
    });
}

fn fft_pow2_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(is_5smooth(n));
    if n <= 1 {
        return;
    }
    let s = if inverse { 1.0_f64 } else { -1.0_f64 };
    let ns = -s;

    with_stockham_plan(n, inverse, |plan| {
        STOCKHAM_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let need = 2 * n + SCRATCH_SET_PAD;
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (left, right) = scratch.split_at_mut(n + SCRATCH_SET_PAD);
            let br = &mut left[..n];
            let bi = &mut right[..n];
            let mut in_main = true;
            for stage in &plan.stages {
                if in_main {
                    stockham_stage_run(re, im, br, bi, stage, s, ns);
                } else {
                    stockham_stage_run(br, bi, re, im, stage, s, ns);
                }
                in_main = !in_main;
            }
            if !in_main {
                re.copy_from_slice(br);
                im.copy_from_slice(bi);
            }
        });
    });
}

// ============================================================================
// Bluestein chirp-Z FFT for arbitrary (including prime) lengths
// ============================================================================

fn fft_bluestein_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    if is_5smooth(n) {
        fft_pow2_inplace(re, im, inverse);
        return;
    }
    if n <= 13 {
        let mut out_r = [0.0_f64; 13];
        let mut out_i = [0.0_f64; 13];
        let n_u64 = n as u64;
        for k in 0..n {
            let mut sr = 0.0_f64;
            let mut si = 0.0_f64;
            for j in 0..n {
                let (c, s) = exact_unit_root(((j * k) % n) as u64, n_u64, inverse);
                sr += re[j] * c - im[j] * s;
                si += re[j] * s + im[j] * c;
            }
            out_r[k] = sr;
            out_i[k] = si;
        }
        re.copy_from_slice(&out_r[..n]);
        im.copy_from_slice(&out_i[..n]);
        return;
    }
    for &p in &[2usize, 3, 5, 7, 11, 13] {
        if n.is_multiple_of(p) {
            let q = n / p;
            let mut sub_r = vec![0.0_f64; n];
            let mut sub_i = vec![0.0_f64; n];
            for r in 0..p {
                let base = r * q;
                for j in 0..q {
                    sub_r[base + j] = re[p * j + r];
                    sub_i[base + j] = im[p * j + r];
                }
                fft_bluestein_inplace(
                    &mut sub_r[base..base + q],
                    &mut sub_i[base..base + q],
                    inverse,
                );
            }
            let n_u64 = n as u64;
            let p_u64 = p as u64;
            let mut wp_r = [[0.0_f64; 13]; 13];
            let mut wp_i = [[0.0_f64; 13]; 13];
            for s in 0..p {
                for r in 0..p {
                    let (c, si) = exact_unit_root(((r * s) % p) as u64, p_u64, inverse);
                    wp_r[s][r] = c;
                    wp_i[s][r] = si;
                }
            }
            let mut tr = [0.0_f64; 13];
            let mut ti = [0.0_f64; 13];
            for k in 0..q {
                tr[0] = sub_r[k];
                ti[0] = sub_i[k];
                for r in 1..p {
                    let yr = sub_r[r * q + k];
                    let yi = sub_i[r * q + k];
                    let (c, s) = exact_unit_root((r * k) as u64, n_u64, inverse);
                    tr[r] = yr * c - yi * s;
                    ti[r] = yr * s + yi * c;
                }
                for s in 0..p {
                    let mut sum_r = tr[0];
                    let mut sum_i = ti[0];
                    for r in 1..p {
                        let c = wp_r[s][r];
                        let si = wp_i[s][r];
                        sum_r += tr[r] * c - ti[r] * si;
                        sum_i += tr[r] * si + ti[r] * c;
                    }
                    re[k + s * q] = sum_r;
                    im[k + s * q] = sum_i;
                }
            }
            return;
        }
    }
    let m = (2 * n - 1).next_power_of_two();
    let two_n = (2 * n) as u128;

    let mut chirp_r = Vec::with_capacity(n);
    let mut chirp_i = Vec::with_capacity(n);
    for k in 0..n {
        let k2_mod = (((k as u128) * (k as u128)) % two_n) as u64;
        let (c, s) = exact_unit_root(k2_mod, two_n as u64, inverse);
        chirp_r.push(c);
        chirp_i.push(s);
    }

    let mut ar = vec![0.0_f64; m];
    let mut ai = vec![0.0_f64; m];
    cmul_split_f64(re, im, &chirp_r, &chirp_i, &mut ar[..n], &mut ai[..n]);

    let mut br = vec![0.0_f64; m];
    let mut bi = vec![0.0_f64; m];
    br[0] = chirp_r[0];
    bi[0] = -chirp_i[0];
    for k in 1..n {
        let cr = chirp_r[k];
        let ci = -chirp_i[k];
        br[k] = cr;
        bi[k] = ci;
        br[m - k] = cr;
        bi[m - k] = ci;
    }

    fft_pow2_inplace(&mut ar, &mut ai, false);
    fft_pow2_inplace(&mut br, &mut bi, false);

    let mut pr = vec![0.0_f64; m];
    let mut pi = vec![0.0_f64; m];
    cmul_split_f64(&ar, &ai, &br, &bi, &mut pr, &mut pi);

    fft_pow2_inplace(&mut pr, &mut pi, true);
    let inv_m = 1.0 / (m as f64);
    for k in 0..n {
        pr[k] *= inv_m;
        pi[k] *= inv_m;
    }
    cmul_split_f64(&pr[..n], &pi[..n], &chirp_r, &chirp_i, re, im);
}

// ============================================================================
// Public 1D / 2D FFT, RFFT, DCT, and frequency-grid APIs
// ============================================================================

/// In-place 1D forward DFT matching `scipy.fft.fft` (split-complex `f64`).
pub fn fft_inplace_f64(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    assert_eq!(im.len(), n);
    if n <= 1 {
        return;
    }
    if is_5smooth(n) {
        fft_pow2_inplace(re, im, false);
    } else {
        fft_bluestein_inplace(re, im, false);
    }
}

/// In-place 1D inverse DFT matching `scipy.fft.ifft` (`1/N` normalized, split-complex `f64`).
pub fn ifft_inplace_f64(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    assert_eq!(im.len(), n);
    if n <= 1 {
        return;
    }
    if is_5smooth(n) {
        fft_pow2_inplace(re, im, true);
    } else {
        fft_bluestein_inplace(re, im, true);
    }
    let inv_n = 1.0 / (n as f64);
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        *r *= inv_n;
        *i *= inv_n;
    }
}

/// Non-allocating out-of-place 1D forward DFT matching `scipy.fft.fft`.
pub fn fft_into_f64(re: &[f64], im: &[f64], out_r: &mut [f64], out_i: &mut [f64]) {
    let n = re.len();
    assert_eq!(im.len(), n);
    assert_eq!(out_r.len(), n);
    assert_eq!(out_i.len(), n);
    if is_5smooth(n) {
        fft_pow2_outofplace(re, im, out_r, out_i, false);
    } else {
        out_r.copy_from_slice(re);
        out_i.copy_from_slice(im);
        fft_bluestein_inplace(out_r, out_i, false);
    }
}

/// 1D forward DFT matching `scipy.fft.fft`.
pub fn fft_f64(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    assert_eq!(im.len(), n);
    if is_5smooth(n) && n > 1 {
        let mut out_r = vec![0.0_f64; n];
        let mut out_i = vec![0.0_f64; n];
        fft_pow2_outofplace(re, im, &mut out_r, &mut out_i, false);
        return (out_r, out_i);
    }
    let mut out_r = re.to_vec();
    let mut out_i = im.to_vec();
    fft_inplace_f64(&mut out_r, &mut out_i);
    (out_r, out_i)
}

/// 1D inverse DFT matching `scipy.fft.ifft`.
pub fn ifft_f64(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    assert_eq!(im.len(), n);
    if is_5smooth(n) && n > 1 {
        let mut out_r = vec![0.0_f64; n];
        let mut out_i = vec![0.0_f64; n];
        fft_pow2_outofplace(re, im, &mut out_r, &mut out_i, true);
        let inv_n = 1.0 / (n as f64);
        for (r, i) in out_r.iter_mut().zip(out_i.iter_mut()) {
            *r *= inv_n;
            *i *= inv_n;
        }
        return (out_r, out_i);
    }
    let mut out_r = re.to_vec();
    let mut out_i = im.to_vec();
    ifft_inplace_f64(&mut out_r, &mut out_i);
    (out_r, out_i)
}

/// 1D real-input forward DFT matching `scipy.fft.rfft` (returns `n/2 + 1` complex bins).
pub fn rfft_f64(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![x[0]], vec![0.0]);
    }
    if n.is_multiple_of(2) {
        let m = n / 2;
        if is_5smooth(m) {
            let mut out_r = vec![0.0_f64; m + 1];
            let mut out_i = vec![0.0_f64; m + 1];
            DCT_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let need = 2 * m + SCRATCH_SET_PAD;
                if scratch.len() < need {
                    scratch.resize(need, 0.0);
                }
                let (left, right) = scratch.split_at_mut(m + SCRATCH_SET_PAD);
                let zr = &mut left[..m];
                let zi = &mut right[..m];
                let mut dc = 0.0_f64;
                let mut nyq = 0.0_f64;
                for (k, pair) in x.as_chunks::<2>().0.iter().enumerate() {
                    zr[k] = pair[0];
                    zi[k] = pair[1];
                    dc += pair[0] + pair[1];
                    nyq += pair[0] - pair[1];
                }
                fft_pow2_with_result(zr, zi, false, |fr, fi| {
                    out_r[0] = dc;
                    out_i[0] = 0.0;
                    out_r[m] = nyq;
                    out_i[m] = 0.0;
                    let half = m / 2;
                    with_rfft_plan(n, |plan| {
                        let wr = &plan.wr;
                        let wi = &plan.wi;
                        let k_end = if m.is_multiple_of(2) { half } else { half + 1 };
                        for k in 1..k_end {
                            let mk = m - k;
                            let zkr = fr[k];
                            let zki = fi[k];
                            let zmkr = fr[mk];
                            let zmki = fi[mk];
                            let er = 0.5 * (zkr + zmkr);
                            let ei = 0.5 * (zki - zmki);
                            let or = 0.5 * (zki + zmki);
                            let oi = 0.5 * (zmkr - zkr);
                            let c = wr[k];
                            let s = wi[k];
                            let tr = or * c - oi * s;
                            let ti = or * s + oi * c;
                            out_r[k] = er + tr;
                            out_i[k] = ei + ti;
                            out_r[mk] = er - tr;
                            out_i[mk] = ti - ei;
                        }
                        if m.is_multiple_of(2) && half > 0 {
                            out_r[half] = fr[half];
                            out_i[half] = -fi[half];
                        }
                    });
                });
            });
            return (out_r, out_i);
        }

        let mut zr = Vec::with_capacity(m + 1);
        let mut zi = Vec::with_capacity(m + 1);
        let mut dc = 0.0_f64;
        let mut nyq = 0.0_f64;
        for pair in x.as_chunks::<2>().0 {
            zr.push(pair[0]);
            zi.push(pair[1]);
            dc += pair[0] + pair[1];
            nyq += pair[0] - pair[1];
        }
        fft_inplace_f64(&mut zr, &mut zi);

        zr[0] = dc;
        zi[0] = 0.0;
        zr.push(nyq);
        zi.push(0.0);

        let half = m / 2;
        with_rfft_plan(n, |plan| {
            let wr = &plan.wr;
            let wi = &plan.wi;
            for k in 1..half {
                let mk = m - k;
                let zkr = zr[k];
                let zki = zi[k];
                let zmkr = zr[mk];
                let zmki = zi[mk];
                let er = 0.5 * (zkr + zmkr);
                let ei = 0.5 * (zki - zmki);
                let or = 0.5 * (zki + zmki);
                let oi = 0.5 * (zmkr - zkr);
                let c = wr[k];
                let s = wi[k];
                let tr = or * c - oi * s;
                let ti = or * s + oi * c;
                zr[k] = er + tr;
                zi[k] = ei + ti;
                zr[mk] = er - tr;
                zi[mk] = ti - ei;
            }
            if m.is_multiple_of(2) && half > 0 {
                // k == m / 2: W[m/2] = -i, E = (zr[half], 0), O = (zi[half], 0)
                zi[half] = -zi[half];
            } else if half > 0 {
                let k = half;
                let mk = m - k;
                let zkr = zr[k];
                let zki = zi[k];
                let zmkr = zr[mk];
                let zmki = zi[mk];
                let er = 0.5 * (zkr + zmkr);
                let ei = 0.5 * (zki - zmki);
                let or = 0.5 * (zki + zmki);
                let oi = 0.5 * (zmkr - zkr);
                let c = wr[k];
                let s = wi[k];
                let tr = or * c - oi * s;
                let ti = or * s + oi * c;
                zr[k] = er + tr;
                zi[k] = ei + ti;
                zr[mk] = er - tr;
                zi[mk] = ti - ei;
            }
        });
        (zr, zi)
    } else {
        let im = vec![0.0_f64; n];
        let (fr, fi) = fft_f64(x, &im);
        let out_len = n / 2 + 1;
        (fr[..out_len].to_vec(), fi[..out_len].to_vec())
    }
}

/// 1D real-output inverse DFT matching `scipy.fft.irfft`.
pub fn irfft_f64(re: &[f64], im: &[f64], n: Option<usize>) -> Vec<f64> {
    assert_eq!(re.len(), im.len());
    if re.is_empty() {
        return Vec::new();
    }
    let out_n = n.unwrap_or_else(|| 2 * (re.len() - 1));
    if out_n == 0 {
        return Vec::new();
    }
    if out_n == 1 {
        return vec![re[0]];
    }
    if out_n.is_multiple_of(2) && re.len() == out_n / 2 + 1 {
        let m = out_n / 2;
        let mut zr = vec![0.0_f64; m];
        let mut zi = vec![0.0_f64; m];
        zr[0] = 0.5 * (re[0] + re[m]);
        zi[0] = 0.5 * (re[0] - re[m]);
        let mut even_all_zero = zr[0] == 0.0 && zi[0].is_finite();
        let mut odd_all_zero = zi[0] == 0.0 && zr[0].is_finite();
        with_rfft_plan(out_n, |plan| {
            let wr = &plan.wr;
            let wi = &plan.wi;
            for k in 1..m {
                let xr = re[k];
                let xi = im[k];
                let xmr = re[m - k];
                let xmi = im[m - k];
                let er = 0.5 * (xr + xmr);
                let ei = 0.5 * (xi - xmi);
                let dr = 0.5 * (xr - xmr);
                let di = 0.5 * (xi + xmi);
                if er != 0.0 || ei != 0.0 || !dr.is_finite() || !di.is_finite() {
                    even_all_zero = false;
                }
                if dr != 0.0 || di != 0.0 || !er.is_finite() || !ei.is_finite() {
                    odd_all_zero = false;
                }
                let c = wr[k];
                let s = -wi[k]; // sin(+pi * k / m) = -sin(-pi * k / m)
                let or = dr * c - di * s;
                let oi = dr * s + di * c;
                // Z[k] = E[k] + i * O[k] = (er - oi) + i*(ei + or)
                zr[k] = er - oi;
                zi[k] = ei + or;
            }
        });
        ifft_inplace_f64(&mut zr, &mut zi);
        let mut out = Vec::with_capacity(out_n);
        for k in 0..m {
            out.push(if even_all_zero { 0.0 } else { zr[k] });
            out.push(if odd_all_zero { 0.0 } else { zi[k] });
        }
        out
    } else {
        let mut full_r = vec![0.0_f64; out_n];
        let mut full_i = vec![0.0_f64; out_n];
        let limit = re.len().min(out_n);
        full_r[..limit].copy_from_slice(&re[..limit]);
        full_i[..limit].copy_from_slice(&im[..limit]);
        for k in 1..out_n {
            let src = out_n - k;
            if k >= limit && src < re.len() {
                full_r[k] = re[src];
                full_i[k] = -im[src];
            }
        }
        ifft_inplace_f64(&mut full_r, &mut full_i);
        full_r
    }
}

fn transpose_pair(
    src_r: &[f64],
    src_i: &[f64],
    rows: usize,
    cols: usize,
    dst_r: &mut [f64],
    dst_i: &mut [f64],
) {
    const BLK: usize = 32;
    for r0 in (0..rows).step_by(BLK) {
        let r1 = (r0 + BLK).min(rows);
        for c0 in (0..cols).step_by(BLK) {
            let c1 = (c0 + BLK).min(cols);
            for r in r0..r1 {
                for c in c0..c1 {
                    let s = r * cols + c;
                    let d = c * rows + r;
                    dst_r[d] = src_r[s];
                    dst_i[d] = src_i[s];
                }
            }
        }
    }
}

/// 2D forward DFT matching `scipy.fft.fft2`.
pub fn fft2_f64(re: &[f64], im: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(re.len(), rows * cols);
    assert_eq!(im.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut r1 = re.to_vec();
    let mut i1 = im.to_vec();
    for r in 0..rows {
        fft_inplace_f64(
            &mut r1[r * cols..(r + 1) * cols],
            &mut i1[r * cols..(r + 1) * cols],
        );
    }
    let mut tr = vec![0.0_f64; rows * cols];
    let mut ti = vec![0.0_f64; rows * cols];
    transpose_pair(&r1, &i1, rows, cols, &mut tr, &mut ti);
    for c in 0..cols {
        fft_inplace_f64(
            &mut tr[c * rows..(c + 1) * rows],
            &mut ti[c * rows..(c + 1) * rows],
        );
    }
    transpose_pair(&tr, &ti, cols, rows, &mut r1, &mut i1);
    (r1, i1)
}

/// 2D inverse DFT matching `scipy.fft.ifft2`.
pub fn ifft2_f64(re: &[f64], im: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(re.len(), rows * cols);
    assert_eq!(im.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut r1 = re.to_vec();
    let mut i1 = im.to_vec();
    for r in 0..rows {
        ifft_inplace_f64(
            &mut r1[r * cols..(r + 1) * cols],
            &mut i1[r * cols..(r + 1) * cols],
        );
    }
    let mut tr = vec![0.0_f64; rows * cols];
    let mut ti = vec![0.0_f64; rows * cols];
    transpose_pair(&r1, &i1, rows, cols, &mut tr, &mut ti);
    for c in 0..cols {
        ifft_inplace_f64(
            &mut tr[c * rows..(c + 1) * rows],
            &mut ti[c * rows..(c + 1) * rows],
        );
    }
    transpose_pair(&tr, &ti, cols, rows, &mut r1, &mut i1);
    (r1, i1)
}

/// Type-II 1D Discrete Cosine Transform matching `scipy.fft.dct(x, type=2, norm=...)`.
///
/// Uses Makhoul's $O(N \log N)$ real-FFT reduction.
pub fn dct_f64(x: &[f64], norm: DctNorm) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return match norm {
            DctNorm::Backward => vec![2.0 * x[0]],
            DctNorm::Ortho => vec![x[0]],
        };
    }

    // Fast zero-intermediate path for n % 4 == 0: pack Makhoul permutation directly
    // into thread-local anti-aliased (zr, zi) scratch, run N/2 FFT, and fuse RFFT unpack
    // + DCT twiddle + ortho normalization in one pass into `out`.
    if n.is_multiple_of(4) {
        let m = n / 2;
        let q = m / 2;
        let mut out = vec![0.0_f64; n];
        let (s0, sk) = match norm {
            DctNorm::Backward => (1.0_f64, 1.0_f64),
            DctNorm::Ortho => (
                1.0 / (4.0 * (n as f64)).sqrt(),
                1.0 / (2.0 * (n as f64)).sqrt(),
            ),
        };
        DCT_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let need = 2 * m + SCRATCH_SET_PAD;
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (left, right) = scratch.split_at_mut(m + SCRATCH_SET_PAD);
            let zr = &mut left[..m];
            let zi = &mut right[..m];

            // v[0..m] = x[0, 2, 4, ...], v[m..2m] = x[n-1, n-3, ..., 1]
            // zr[k] = v[2k], zi[k] = v[2k+1]
            for k in 0..q {
                zr[k] = x[4 * k];
                zi[k] = x[4 * k + 2];
                let rev = n - 1 - 4 * k;
                zr[q + k] = x[rev];
                zi[q + k] = x[rev - 2];
            }

            let mut finish_dct = |fr: &[f64], fi: &[f64]| {
                with_rfft_plan(n, |rplan| {
                    with_dct_plan(n, |dplan| {
                        let rwr = &rplan.wr;
                        let rwi = &rplan.wi;
                        let dwr = &dplan.wr;
                        let dwi = &dplan.wi;

                        // k = 0 and k = m (= n/2)
                        let v0r = fr[0] + fi[0];
                        let vmr = fr[0] - fi[0];
                        out[0] = (v0r * dwr[0]) * s0;
                        out[m] = (vmr * dwr[m]) * sk;

                        // k = q (= m/2 = n/4) and n - q (= 3*n/4)
                        if q > 0 {
                            let vqr = fr[q];
                            let vqi = -fi[q];
                            out[q] = (vqr * dwr[q] - vqi * dwi[q]) * sk;
                            out[n - q] = (vqr * dwr[n - q] + vqi * dwi[n - q]) * sk;
                        }

                        // Pairs (k, m-k, m+k, n-k) for k in 1..q
                        for k in 1..q {
                            let mk = m - k;
                            let zkr = fr[k];
                            let zki = fi[k];
                            let zmkr = fr[mk];
                            let zmki = fi[mk];
                            let er = 0.5 * (zkr + zmkr);
                            let ei = 0.5 * (zki - zmki);
                            let or = 0.5 * (zki + zmki);
                            let oi = 0.5 * (zmkr - zkr);
                            let c = rwr[k];
                            let s = rwi[k];
                            let tr = or * c - oi * s;
                            let ti = or * s + oi * c;

                            let vr_k = er + tr;
                            let vi_k = ei + ti;
                            let vr_mk = er - tr;
                            let vi_mk = ti - ei;

                            let nk = n - k;
                            let mpk = m + k;
                            out[k] = (vr_k * dwr[k] - vi_k * dwi[k]) * sk;
                            out[nk] = (vr_k * dwr[nk] + vi_k * dwi[nk]) * sk;
                            out[mk] = (vr_mk * dwr[mk] - vi_mk * dwi[mk]) * sk;
                            out[mpk] = (vr_mk * dwr[mpk] + vi_mk * dwi[mpk]) * sk;
                        }
                    });
                });
            };

            if m.is_power_of_two() {
                fft_pow2_with_result(zr, zi, false, finish_dct);
            } else {
                fft_inplace_f64(zr, zi);
                finish_dct(zr, zi);
            }
        });
        return out;
    }

    // General Makhoul permutation for n not divisible by 4.
    let mut v = vec![0.0_f64; n];
    let mut left = 0usize;
    let mut right = n;
    let mut i = 0usize;
    while i < n {
        v[left] = x[i];
        left += 1;
        if i + 1 < n {
            right -= 1;
            v[right] = x[i + 1];
        }
        i += 2;
    }

    let (vr, vi) = rfft_f64(&v);
    let mut out = vec![0.0_f64; n];
    with_dct_plan(n, |plan| {
        let half_len = vr.len();
        for k in 0..half_len {
            out[k] = vr[k] * plan.wr[k] - vi[k] * plan.wi[k];
        }
        for k in half_len..n {
            out[k] = vr[n - k] * plan.wr[k] + vi[n - k] * plan.wi[k];
        }
    });

    if norm == DctNorm::Ortho {
        let s0 = 1.0 / (4.0 * (n as f64)).sqrt();
        let sk = 1.0 / (2.0 * (n as f64)).sqrt();
        out[0] *= s0;
        for val in &mut out[1..] {
            *val *= sk;
        }
    }
    out
}

/// Inverse Type-II (i.e. Type-III) 1D DCT matching `scipy.fft.idct(x, type=2, norm=...)`.
pub fn idct_f64(x: &[f64], norm: DctNorm) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return match norm {
            DctNorm::Backward => vec![0.5 * x[0]],
            DctNorm::Ortho => vec![x[0]],
        };
    }

    // Build half-spectrum V[k] for k = 0..n/2+1 (with V[n-k] = conj(V[k])).
    // Type-III inverse: y = irfft(V), then invert Makhoul permutation.
    let mut scaled = x.to_vec();
    match norm {
        DctNorm::Backward => {
            // Backward idct divides by 2N; rfft/irfft already divides by N, so scale by 0.5.
            scaled[0] *= 0.5;
            for v in &mut scaled[1..] {
                *v *= 0.5;
            }
        }
        DctNorm::Ortho => {
            scaled[0] *= (n as f64).sqrt();
            let sk = (0.5 * (n as f64)).sqrt();
            for v in &mut scaled[1..] {
                *v *= sk;
            }
        }
    }

    let m = n / 2 + 1;
    let mut vr = vec![0.0_f64; m];
    let mut vi = vec![0.0_f64; m];
    let step = PI / (2.0 * (n as f64));
    vr[0] = scaled[0];
    vi[0] = 0.0;
    for k in 1..m {
        let (s, c) = (step * (k as f64)).sin_cos();
        let xk = scaled[k];
        let xnk = scaled[n - k];
        // V[k] = (X[k] - i*X[N-k]) * exp(+i*pi*k/(2N))
        // Note: for k == N/2 (even N), xnk == xk gives (x - i*x)*(cos(pi/4) + i*sin(pi/4)) = sqrt(2)*x + 0i.
        vr[k] = xk * c + xnk * s;
        vi[k] = xk * s - xnk * c;
    }

    let v = irfft_f64(&vr, &vi, Some(n));
    let mut out = vec![0.0_f64; n];
    let mut left = 0usize;
    let mut right = n;
    let mut i = 0usize;
    while i < n {
        out[i] = v[left];
        left += 1;
        if i + 1 < n {
            right -= 1;
            out[i + 1] = v[right];
        }
        i += 2;
    }
    out
}

/// DFT sample frequencies matching `scipy.fft.fftfreq(n, d)`.
pub fn fftfreq(n: usize, d: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let scale = 1.0 / ((n as f64) * d);
    let pos_len = n.div_ceil(2);
    let mut out = Vec::with_capacity(n);
    for k in 0..pos_len {
        out.push((k as f64) * scale);
    }
    let neg_start = -((n / 2) as isize);
    for k in neg_start..0 {
        out.push((k as f64) * scale);
    }
    out
}

/// Real-FFT sample frequencies matching `scipy.fft.rfftfreq(n, d)`.
pub fn rfftfreq(n: usize, d: f64) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let scale = 1.0 / ((n as f64) * d);
    (0..=(n / 2)).map(|k| (k as f64) * scale).collect()
}

/// Smallest 5-smooth length (`2^a * 3^b * 5^c >= target`) matching `scipy.fft.next_fast_len`.
pub fn next_fast_len(target: usize) -> usize {
    if target <= 1 {
        return target.max(1);
    }
    let mut best = target.next_power_of_two();
    let mut p5 = 1usize;
    while p5 < best {
        let mut p35 = p5;
        while p35 < best {
            let mut val = p35;
            while val < target {
                val = match val.checked_mul(2) {
                    Some(v) => v,
                    None => break,
                };
            }
            if val >= target && val < best {
                best = val;
            }
            p35 = match p35.checked_mul(3) {
                Some(v) => v,
                None => break,
            };
        }
        p5 = match p5.checked_mul(5) {
            Some(v) => v,
            None => break,
        };
    }
    best
}

/// 2D real-input forward DFT matching `scipy.fft.rfft2` (returns `(re, im, rows, cols/2 + 1)`).
pub fn rfft2_f64(x: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>, usize, usize) {
    assert_eq!(x.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return (Vec::new(), Vec::new(), 0, 0);
    }
    let h_cols = cols / 2 + 1;
    let mut tr = vec![0.0_f64; h_cols * rows];
    let mut ti = vec![0.0_f64; h_cols * rows];
    for r in 0..rows {
        let (rr, ri) = rfft_f64(&x[r * cols..(r + 1) * cols]);
        for c in 0..h_cols {
            tr[c * rows + r] = rr[c];
            ti[c * rows + r] = ri[c];
        }
    }
    let mut col_r = vec![0.0_f64; rows];
    let mut col_i = vec![0.0_f64; rows];
    for c in 0..h_cols {
        let base = c * rows;
        fft_into_f64(
            &tr[base..base + rows],
            &ti[base..base + rows],
            &mut col_r,
            &mut col_i,
        );
        tr[base..base + rows].copy_from_slice(&col_r);
        ti[base..base + rows].copy_from_slice(&col_i);
    }
    let mut out_r = vec![0.0_f64; rows * h_cols];
    let mut out_i = vec![0.0_f64; rows * h_cols];
    transpose_pair(&tr, &ti, h_cols, rows, &mut out_r, &mut out_i);
    (out_r, out_i, rows, h_cols)
}

/// 2D real-output inverse DFT matching `scipy.fft.irfft2`.
pub fn irfft2_f64(
    re: &[f64],
    im: &[f64],
    rows: usize,
    h_cols: usize,
    out_cols: Option<usize>,
) -> Vec<f64> {
    assert_eq!(re.len(), rows * h_cols);
    assert_eq!(im.len(), rows * h_cols);
    let cols = out_cols.unwrap_or_else(|| 2 * (h_cols - 1));
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    let mut tr = vec![0.0_f64; h_cols * rows];
    let mut ti = vec![0.0_f64; h_cols * rows];
    transpose_pair(re, im, rows, h_cols, &mut tr, &mut ti);
    for c in 0..h_cols {
        let base = c * rows;
        ifft_inplace_f64(&mut tr[base..base + rows], &mut ti[base..base + rows]);
    }
    let mut row_r = vec![0.0_f64; rows * h_cols];
    let mut row_i = vec![0.0_f64; rows * h_cols];
    transpose_pair(&tr, &ti, h_cols, rows, &mut row_r, &mut row_i);
    let mut out = vec![0.0_f64; rows * cols];
    for r in 0..rows {
        let row = irfft_f64(
            &row_r[r * h_cols..(r + 1) * h_cols],
            &row_i[r * h_cols..(r + 1) * h_cols],
            Some(cols),
        );
        out[r * cols..(r + 1) * cols].copy_from_slice(&row);
    }
    out
}

/// 1D Type-II Discrete Sine Transform matching `scipy.fft.dst(x, type=2, norm=...)`.
/// Uses the exact sign-alternating Makhoul reduction to `dct_f64`.
pub fn dst_f64(x: &[f64], norm: DctNorm) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut alt = Vec::with_capacity(n);
    for (i, &v) in x.iter().enumerate() {
        alt.push(if i.is_multiple_of(2) { v } else { -v });
    }
    let mut out = dct_f64(&alt, norm);
    out.reverse();
    out
}

/// 1D Inverse Type-II Discrete Sine Transform (DST-III) matching `scipy.fft.idst(x, type=2, norm=...)`.
pub fn idst_f64(x: &[f64], norm: DctNorm) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let rev: Vec<f64> = x.iter().rev().copied().collect();
    let mut out = idct_f64(&rev, norm);
    for (i, v) in out.iter_mut().enumerate() {
        if !i.is_multiple_of(2) {
            *v = -*v;
        }
    }
    out
}

/// Shift zero-frequency component to center of spectrum (`scipy.fft.fftshift`).
pub fn fftshift<T: Copy>(x: &[T]) -> Vec<T> {
    let n = x.len();
    if n <= 1 {
        return x.to_vec();
    }
    let mid = n.div_ceil(2);
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&x[mid..]);
    out.extend_from_slice(&x[..mid]);
    out
}

/// Inverse of `fftshift` (`scipy.fft.ifftshift`).
pub fn ifftshift<T: Copy>(x: &[T]) -> Vec<T> {
    let n = x.len();
    if n <= 1 {
        return x.to_vec();
    }
    let mid = n / 2;
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&x[mid..]);
    out.extend_from_slice(&x[..mid]);
    out
}
