//! Extended `scipy.fft` surface:
//! - Fast-length helpers (`is_7smooth`, `next_fast_len_scipy`, `prev_fast_len`)
//! - Mixed-radix `{2, 3, 4, 5, 7, 8}` Stockham FFT (`fft_stockham_radix7_group_f64_rust`,
//!   `fft_7smooth_f64`, `ifft_7smooth_f64`)
//! - Arbitrary-rank N-D complex and real FFTs (`fftn_f64`, `ifftn_f64`, `rfftn_f64`, `irfftn_f64`)
//! - 1D / 2D / N-D Hermitian FFTs (`hfft_f64`, `ihfft_f64`, `hfft2_f64`, `ihfft2_f64`,
//!   `hfftn_f64`, `ihfftn_f64`)
//! - Complete DCT & DST Types I–IV with Backward / Ortho / Forward normalizations in 1D & N-D
//! - Fast Hankel Transform / FFTLog (`fhtoffset`, `fht_f64`, `ifht_f64`)
//!
//! Pure Rust, `std`-only, zero `unsafe`, non-contracted IEEE-754 arithmetic (no `mul_add`).

use std::cell::RefCell;
use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI, SQRT_2};

use crate::fft::{
    DctNorm, dct_f64, dst_f64, fft_f64, fft_inplace_f64, idct_f64, idst_f64, ifft_f64,
    ifft_inplace_f64, irfft_f64, is_5smooth, rfft_f64,
};
use crate::rattle_ffi::{
    cmul_split_f64, fft_stockham_radix3_stage_f64, fft_stockham_radix4_stage_f64,
    fft_stockham_radix5_stage_f64, fft_stockham_radix7_stage_f64, fft_stockham_radix8_m1_f64,
    fft_stockham_radix8_stage_f64,
};

// ============================================================================
// Constants for mixed-radix Stockham (exact non-FMA IEEE-754)
// ============================================================================

const C3: f64 = -0.5;
const S3_MAG: f64 = 0.866_025_403_784_438_6; // sqrt(3) / 2
const C51: f64 = 0.309_016_994_374_947_45; // cos(2*pi/5)
const C52: f64 = -0.809_016_994_374_947_3; // cos(4*pi/5)
const S51_MAG: f64 = 0.951_056_516_295_153_5; // sin(2*pi/5)
const S52_MAG: f64 = 0.587_785_252_292_473_1; // sin(4*pi/5)

// Radix-7 trigonometric constants: cos/sin(2*pi*k/7) for k = 1, 2, 3
const C71: f64 = 0.623_489_801_858_733_5; // cos(2*pi/7)
const C72: f64 = -0.222_520_933_956_314_4; // cos(4*pi/7)
const C73: f64 = -0.900_968_867_902_419_1; // cos(6*pi/7)
const S71_MAG: f64 = 0.781_831_482_468_029_8; // sin(2*pi/7)
const S72_MAG: f64 = 0.974_927_912_181_823_6; // sin(4*pi/7)
const S73_MAG: f64 = 0.433_883_739_117_558_1; // sin(6*pi/7)

const SCRATCH_SET_PAD: usize = 56;

// ============================================================================
// 1. Fast Length Helpers & Radix-7 Stockham FFT
// ============================================================================

/// Returns `true` iff `n > 0` factors solely into primes `{2, 3, 5, 7}`.
#[inline]
pub fn is_7smooth(mut n: usize) -> bool {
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
    while n.is_multiple_of(7) {
        n /= 7;
    }
    n == 1
}

/// Exact match to `scipy.fft.next_fast_len(target, real)` in SciPy 1.18.1 (DUCC/PocketFFT):
/// - `target == 0` returns `0`; `target == 1` returns `1`.
/// - `real == true`: smallest 5-smooth integer (`2^a * 3^b * 5^c`) `>= target`.
/// - `real == false`: smallest 11-smooth integer (`2^a * 3^b * 5^c * 7^d * 11^e`) `>= target`.
pub fn next_fast_len_scipy(target: usize, real: bool) -> usize {
    if target <= 1 {
        return target;
    }
    let mut best = target.checked_next_power_of_two().unwrap_or(usize::MAX);

    let update = |base: usize, best: &mut usize| {
        if base >= *best {
            return;
        }
        let q = target.div_ceil(base);
        if let Some(pow2) = q.checked_next_power_of_two()
            && let Some(val) = base.checked_mul(pow2)
            && val >= target
            && val < *best
        {
            *best = val;
        }
    };

    if real {
        let mut p5 = 1usize;
        while p5 < best {
            let mut p35 = p5;
            while p35 < best {
                update(p35, &mut best);
                if best == target {
                    return target;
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
    } else {
        let mut p11 = 1usize;
        while p11 < best {
            let mut p7 = p11;
            while p7 < best {
                let mut p5 = p7;
                while p5 < best {
                    let mut p3 = p5;
                    while p3 < best {
                        update(p3, &mut best);
                        if best == target {
                            return target;
                        }
                        p3 = match p3.checked_mul(3) {
                            Some(v) => v,
                            None => break,
                        };
                    }
                    p5 = match p5.checked_mul(5) {
                        Some(v) => v,
                        None => break,
                    };
                }
                p7 = match p7.checked_mul(7) {
                    Some(v) => v,
                    None => break,
                };
            }
            p11 = match p11.checked_mul(11) {
                Some(v) => v,
                None => break,
            };
        }
    }
    best
}

/// Exact match to `scipy.fft.prev_fast_len(target, real)` in SciPy 1.18.1:
/// - `target == 0` returns `0`; `target == 1` returns `1`.
/// - `real == true`: largest 5-smooth integer `<= target`.
/// - `real == false`: largest 11-smooth integer `<= target`.
pub fn prev_fast_len(target: usize, real: bool) -> usize {
    if target <= 1 {
        return target;
    }
    let mut best = 1usize;

    let update = |base: usize, best: &mut usize| {
        let q = target / base;
        // Largest power of two <= q (q >= 1 since base <= target).
        let pow2 = 1usize << (usize::BITS - 1 - q.leading_zeros());
        let val = base * pow2;
        if val > *best {
            *best = val;
        }
    };

    if real {
        let mut p5 = 1usize;
        while p5 <= target {
            let mut p35 = p5;
            while p35 <= target {
                update(p35, &mut best);
                if best == target {
                    return target;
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
    } else {
        let mut p11 = 1usize;
        while p11 <= target {
            let mut p7 = p11;
            while p7 <= target {
                let mut p5 = p7;
                while p5 <= target {
                    let mut p3 = p5;
                    while p3 <= target {
                        update(p3, &mut best);
                        if best == target {
                            return target;
                        }
                        p3 = match p3.checked_mul(3) {
                            Some(v) => v,
                            None => break,
                        };
                    }
                    p5 = match p5.checked_mul(5) {
                        Some(v) => v,
                        None => break,
                    };
                }
                p7 = match p7.checked_mul(7) {
                    Some(v) => v,
                    None => break,
                };
            }
            p11 = match p11.checked_mul(11) {
                Some(v) => v,
                None => break,
            };
        }
    }
    best
}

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

#[inline(always)]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn radix7_notwiddle_scalar(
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
    t5r: f64,
    t5i: f64,
    t6r: f64,
    t6i: f64,
    c71: f64,
    c72: f64,
    c73: f64,
    s71: f64,
    ns71: f64,
    s72: f64,
    ns72: f64,
    s73: f64,
    ns73: f64,
) -> (
    (f64, f64, f64, f64, f64, f64, f64, f64),
    (f64, f64, f64, f64, f64, f64),
) {
    let s1r = t1r + t6r;
    let s1i = t1i + t6i;
    let d1r = t1r - t6r;
    let d1i = t1i - t6i;

    let s2r = t2r + t5r;
    let s2i = t2i + t5i;
    let d2r = t2r - t5r;
    let d2i = t2i - t5i;

    let s3r = t3r + t4r;
    let s3i = t3i + t4i;
    let d3r = t3r - t4r;
    let d3i = t3i - t4i;

    let y0r = x0r + (s1r + s2r + s3r);
    let y0i = x0i + (s1i + s2i + s3i);

    let m1r = x0r + (c71 * s1r + c72 * s2r + c73 * s3r);
    let m1i = x0i + (c71 * s1i + c72 * s2i + c73 * s3i);
    let i1r = ns71 * d1i + ns72 * d2i + ns73 * d3i;
    let i1i = s71 * d1r + s72 * d2r + s73 * d3r;

    let m2r = x0r + (c72 * s1r + c73 * s2r + c71 * s3r);
    let m2i = x0i + (c72 * s1i + c73 * s2i + c71 * s3i);
    let i2r = ns72 * d1i - ns73 * d2i - ns71 * d3i;
    let i2i = s72 * d1r - s73 * d2r - s71 * d3r;

    let m3r = x0r + (c73 * s1r + c71 * s2r + c72 * s3r);
    let m3i = x0i + (c73 * s1i + c71 * s2i + c72 * s3i);
    let i3r = ns73 * d1i - ns71 * d2i + ns72 * d3i;
    let i3i = s73 * d1r - s71 * d2r + s72 * d3r;

    (
        (
            y0r,
            y0i,
            m1r + i1r,
            m1i + i1i,
            m2r + i2r,
            m2i + i2i,
            m3r + i3r,
            m3i + i3i,
        ),
        (
            m3r - i3r,
            m3i - i3i,
            m2r - i2r,
            m2i - i2i,
            m1r - i1r,
            m1i - i1i,
        ),
    )
}

/// Pure-Rust Stockham radix-7 group pass in exact non-FMA Regime B arithmetic order.
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix7_group_f64_rust(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    c71: f64,
    c72: f64,
    c73: f64,
    s71: f64,
    ns71: f64,
    s72: f64,
    ns72: f64,
    s73: f64,
    ns73: f64,
) {
    assert!(m <= qm);
    assert!(in_r.len() >= 6 * qm + m);
    assert!(in_i.len() >= 6 * qm + m);
    assert_eq!(out_r.len(), 7 * m);
    assert_eq!(out_i.len(), 7 * m);
    assert_eq!(wr.len(), 6 * m);
    assert_eq!(wi.len(), 6 * m);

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

    let (o0r, r1) = out_r.split_at_mut(m);
    let (o1r, r2) = r1.split_at_mut(m);
    let (o2r, r3) = r2.split_at_mut(m);
    let (o3r, r4) = r3.split_at_mut(m);
    let (o4r, r5) = r4.split_at_mut(m);
    let (o5r, o6r) = r5.split_at_mut(m);

    let (o0i, i1) = out_i.split_at_mut(m);
    let (o1i, i2) = i1.split_at_mut(m);
    let (o2i, i3) = i2.split_at_mut(m);
    let (o3i, i4) = i3.split_at_mut(m);
    let (o4i, i5) = i4.split_at_mut(m);
    let (o5i, o6i) = i5.split_at_mut(m);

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

        let ((y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i), (y4r, y4i, y5r, y5i, y6r, y6i)) =
            radix7_notwiddle_scalar(
                x0r[j], x0i[j], t1r, t1i, t2r, t2i, t3r, t3i, t4r, t4i, t5r, t5i, t6r, t6i, c71,
                c72, c73, s71, ns71, s72, ns72, s73, ns73,
            );
        o0r[j] = y0r;
        o1r[j] = y1r;
        o2r[j] = y2r;
        o3r[j] = y3r;
        o4r[j] = y4r;
        o5r[j] = y5r;
        o6r[j] = y6r;
        o0i[j] = y0i;
        o1i[j] = y1i;
        o2i[j] = y2i;
        o3i[j] = y3i;
        o4i[j] = y4i;
        o5i[j] = y5i;
        o6i[j] = y6i;
    }
}

struct Stockham7Stage {
    radix: usize,
    m: usize,
    q: usize,
    wr: Vec<f64>,
    wi: Vec<f64>,
}

struct Stockham7Plan {
    n: usize,
    inverse: bool,
    stages: Vec<Stockham7Stage>,
}

impl Stockham7Plan {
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
        let mut pow7 = 0usize;
        while rem.is_multiple_of(7) {
            rem /= 7;
            pow7 += 1;
        }
        debug_assert_eq!(rem, 1, "Stockham7Plan requires 7-smooth length");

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
        radices.extend(std::iter::repeat_n(7, pow7));
        radices.extend(std::iter::repeat_n(5, pow5));
        radices.extend(std::iter::repeat_n(3, pow3));

        let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
        let mut stages = Vec::with_capacity(radices.len());
        let mut m = 1usize;
        for &radix in &radices {
            let q = n / (radix * m);
            let (wr, wi) = if m == 1 {
                (Vec::new(), Vec::new())
            } else {
                let mut wr = Vec::with_capacity((radix - 1) * m);
                let mut wi = Vec::with_capacity((radix - 1) * m);
                let step = sign * 2.0 * PI / ((radix * m) as f64);
                for p in 1..radix {
                    let p_step = step * (p as f64);
                    for j in 0..m {
                        let (s_val, c_val) = (p_step * (j as f64)).sin_cos();
                        wr.push(c_val);
                        wi.push(s_val);
                    }
                }
                (wr, wi)
            };
            stages.push(Stockham7Stage {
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

thread_local! {
    static STOCKHAM7_CACHE: RefCell<Vec<Stockham7Plan>> = const { RefCell::new(Vec::new()) };
    static STOCKHAM7_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn with_stockham7_plan<R>(n: usize, inverse: bool, f: impl FnOnce(&Stockham7Plan) -> R) -> R {
    STOCKHAM7_CACHE.with(|cell| {
        let mut cache = cell.borrow_mut();
        if let Some(pos) = cache.iter().position(|p| p.n == n && p.inverse == inverse) {
            return f(&cache[pos]);
        }
        if cache.len() >= 16 {
            cache.remove(0);
        }
        cache.push(Stockham7Plan::new(n, inverse));
        let last = cache.len() - 1;
        f(&cache[last])
    })
}

fn stockham7_stage_m1(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    stage: &Stockham7Stage,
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
        4 => {
            for k in 0..q {
                let (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i) = radix4_notwiddle_scalar(
                    src_r[k],
                    src_i[k],
                    src_r[q + k],
                    src_i[q + k],
                    src_r[2 * q + k],
                    src_i[2 * q + k],
                    src_r[3 * q + k],
                    src_i[3 * q + k],
                    s,
                    ns,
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
        7 => {
            let s71 = s * S71_MAG;
            let ns71 = -s71;
            let s72 = s * S72_MAG;
            let ns72 = -s72;
            let s73 = s * S73_MAG;
            let ns73 = -s73;
            for k in 0..q {
                let ((y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i), (y4r, y4i, y5r, y5i, y6r, y6i)) =
                    radix7_notwiddle_scalar(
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
                        src_r[5 * q + k],
                        src_i[5 * q + k],
                        src_r[6 * q + k],
                        src_i[6 * q + k],
                        C71,
                        C72,
                        C73,
                        s71,
                        ns71,
                        s72,
                        ns72,
                        s73,
                        ns73,
                    );
                let o = k * 7;
                dst_r[o] = y0r;
                dst_r[o + 1] = y1r;
                dst_r[o + 2] = y2r;
                dst_r[o + 3] = y3r;
                dst_r[o + 4] = y4r;
                dst_r[o + 5] = y5r;
                dst_r[o + 6] = y6r;
                dst_i[o] = y0i;
                dst_i[o + 1] = y1i;
                dst_i[o + 2] = y2i;
                dst_i[o + 3] = y3i;
                dst_i[o + 4] = y4i;
                dst_i[o + 5] = y5i;
                dst_i[o + 6] = y6i;
            }
        }
        8 => {
            if fft_stockham_radix8_m1_f64(src_r, src_i, dst_r, dst_i, q, s, ns, FRAC_1_SQRT_2) {
                return;
            }
            for k in 0..q {
                let (
                    (y0r, y0i, y1r, y1i, y2r, y2i, y3r, y3i),
                    (y4r, y4i, y5r, y5i, y6r, y6i, y7r, y7i),
                ) = radix8_notwiddle_scalar(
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
                    src_r[5 * q + k],
                    src_i[5 * q + k],
                    src_r[6 * q + k],
                    src_i[6 * q + k],
                    src_r[7 * q + k],
                    src_i[7 * q + k],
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
            }
        }
        _ => unreachable!(),
    }
}

fn stockham7_stage_run(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    stage: &Stockham7Stage,
    s: f64,
    ns: f64,
) {
    if stage.m == 1 {
        stockham7_stage_m1(src_r, src_i, dst_r, dst_i, stage, s, ns);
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
        7 => {
            let s71 = s * S71_MAG;
            let ns71 = -s71;
            let s72 = s * S72_MAG;
            let ns72 = -s72;
            let s73 = s * S73_MAG;
            let ns73 = -s73;
            fft_stockham_radix7_stage_f64(
                src_r, src_i, dst_r, dst_i, &stage.wr, &stage.wi, q, m, C71, C72, C73, s71, ns71,
                s72, ns72, s73, ns73,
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

fn fft_7smooth_outofplace(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    inverse: bool,
) {
    let n = src_r.len();
    debug_assert!(is_7smooth(n));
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

    with_stockham7_plan(n, inverse, |plan| {
        STOCKHAM7_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let need = 2 * n + SCRATCH_SET_PAD;
            if scratch.len() < need {
                scratch.resize(need, 0.0);
            }
            let (left, right) = scratch.split_at_mut(n + SCRATCH_SET_PAD);
            let br = &mut left[..n];
            let bi = &mut right[..n];

            let odd_stages = !plan.stages.len().is_multiple_of(2);
            let mut in_dst = if odd_stages {
                stockham7_stage_run(src_r, src_i, dst_r, dst_i, &plan.stages[0], s, ns);
                true
            } else {
                stockham7_stage_run(src_r, src_i, br, bi, &plan.stages[0], s, ns);
                false
            };

            for stage in &plan.stages[1..] {
                if in_dst {
                    stockham7_stage_run(dst_r, dst_i, br, bi, stage, s, ns);
                } else {
                    stockham7_stage_run(br, bi, dst_r, dst_i, stage, s, ns);
                }
                in_dst = !in_dst;
            }
            debug_assert!(in_dst);
        });
    });
}

fn fft_7smooth_inplace(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n <= 1 {
        return;
    }
    if !is_7smooth(n) {
        if inverse {
            ifft_inplace_f64(re, im);
        } else {
            fft_inplace_f64(re, im);
        }
        return;
    }
    if is_5smooth(n) {
        if inverse {
            ifft_inplace_f64(re, im);
        } else {
            fft_inplace_f64(re, im);
        }
        return;
    }
    let s = if inverse { 1.0_f64 } else { -1.0_f64 };
    let ns = -s;
    with_stockham7_plan(n, inverse, |plan| {
        STOCKHAM7_SCRATCH.with(|cell| {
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
                    stockham7_stage_run(re, im, br, bi, stage, s, ns);
                } else {
                    stockham7_stage_run(br, bi, re, im, stage, s, ns);
                }
                in_main = !in_main;
            }
            if !in_main {
                re.copy_from_slice(br);
                im.copy_from_slice(bi);
            }
        });
    });
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= inv_n;
            *i *= inv_n;
        }
    }
}

/// 1D forward DFT using mixed-radix `{2, 3, 4, 5, 7, 8}` Stockham for 7-smooth lengths
/// (falling back to Bluestein for non-7-smooth lengths), matching `scipy.fft.fft`.
pub fn fft_7smooth_f64(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    assert_eq!(im.len(), n);
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![re[0]], vec![im[0]]);
    }
    if is_7smooth(n) {
        let mut out_r = vec![0.0_f64; n];
        let mut out_i = vec![0.0_f64; n];
        fft_7smooth_outofplace(re, im, &mut out_r, &mut out_i, false);
        (out_r, out_i)
    } else {
        fft_f64(re, im)
    }
}

/// 1D inverse DFT (`1/N` normalized) using mixed-radix `{2, 3, 4, 5, 7, 8}` Stockham
/// for 7-smooth lengths (falling back to Bluestein otherwise), matching `scipy.fft.ifft`.
pub fn ifft_7smooth_f64(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    assert_eq!(im.len(), n);
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![re[0]], vec![im[0]]);
    }
    if is_7smooth(n) {
        let mut out_r = vec![0.0_f64; n];
        let mut out_i = vec![0.0_f64; n];
        fft_7smooth_outofplace(re, im, &mut out_r, &mut out_i, true);
        let inv_n = 1.0 / (n as f64);
        for (r, i) in out_r.iter_mut().zip(out_i.iter_mut()) {
            *r *= inv_n;
            *i *= inv_n;
        }
        (out_r, out_i)
    } else {
        ifft_f64(re, im)
    }
}

// ============================================================================
// Internal 1D helpers (exact SciPy truncation/zero-padding semantics)
// ============================================================================

/// Exact SciPy `irfft(c, n)` semantics: truncates or zero-pads `(re, im)` to `out_n / 2 + 1`
/// before Hermitian reconstruction so extra trailing bins never leak into negative frequencies.
fn irfft_exact_f64(re: &[f64], im: &[f64], out_n: usize) -> Vec<f64> {
    assert_eq!(re.len(), im.len());
    if out_n == 0 {
        return Vec::new();
    }
    if out_n == 1 {
        return vec![if re.is_empty() { 0.0 } else { re[0] }];
    }
    let h_len = out_n / 2 + 1;
    if re.len() == h_len {
        if out_n.is_multiple_of(2) || !is_7smooth(out_n) {
            return irfft_f64(re, im, Some(out_n));
        }
        // Odd 7-smooth length: use our 7-smooth Stockham IFFT directly.
        let mut full_r = vec![0.0_f64; out_n];
        let mut full_i = vec![0.0_f64; out_n];
        full_r[..h_len].copy_from_slice(re);
        full_i[..h_len].copy_from_slice(im);
        for k in h_len..out_n {
            let src = out_n - k;
            full_r[k] = re[src];
            full_i[k] = -im[src];
        }
        fft_7smooth_inplace(&mut full_r, &mut full_i, true);
        return full_r;
    }
    let mut hr = vec![0.0_f64; h_len];
    let mut hi = vec![0.0_f64; h_len];
    let copy_len = re.len().min(h_len);
    hr[..copy_len].copy_from_slice(&re[..copy_len]);
    hi[..copy_len].copy_from_slice(&im[..copy_len]);
    irfft_f64(&hr, &hi, Some(out_n))
}

/// 1D real FFT using 7-smooth Stockham when advantageous.
fn rfft_ext_f64(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![x[0]], vec![0.0]);
    }
    if !n.is_multiple_of(2) && is_7smooth(n) && !is_5smooth(n) {
        let im = vec![0.0_f64; n];
        let (fr, fi) = fft_7smooth_f64(x, &im);
        let out_len = n / 2 + 1;
        return (fr[..out_len].to_vec(), fi[..out_len].to_vec());
    }
    rfft_f64(x)
}

// ============================================================================
// 2. N-D Complex & Real FFTs (arbitrary rank)
// ============================================================================

fn shape_product(shape: &[usize]) -> usize {
    shape.iter().copied().product()
}

/// Apply 1D complex FFT or IFFT in place along a single axis `ax` of a C-contiguous N-D array.
fn fft_along_axis_inplace(
    re: &mut [f64],
    im: &mut [f64],
    shape: &[usize],
    ax: usize,
    inverse: bool,
) {
    let n = shape[ax];
    if n <= 1 {
        return;
    }
    let outer: usize = shape[..ax].iter().copied().product();
    let inner: usize = shape[ax + 1..].iter().copied().product();

    if inner == 1 {
        for o in 0..outer {
            let start = o * n;
            fft_7smooth_inplace(
                &mut re[start..start + n],
                &mut im[start..start + n],
                inverse,
            );
        }
    } else {
        let mut buf_r = vec![0.0_f64; n];
        let mut buf_i = vec![0.0_f64; n];
        let stride_outer = n * inner;
        for o in 0..outer {
            let o_base = o * stride_outer;
            for j in 0..inner {
                let base = o_base + j;
                for i in 0..n {
                    let idx = base + i * inner;
                    buf_r[i] = re[idx];
                    buf_i[i] = im[idx];
                }
                fft_7smooth_inplace(&mut buf_r, &mut buf_i, inverse);
                for i in 0..n {
                    let idx = base + i * inner;
                    re[idx] = buf_r[i];
                    im[idx] = buf_i[i];
                }
            }
        }
    }
}

/// Arbitrary-rank N-D forward complex DFT matching `scipy.fft.fftn`.
pub fn fftn_f64(re: &[f64], im: &[f64], shape: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let total = shape_product(shape);
    if shape.is_empty() {
        assert_eq!(re.len(), im.len());
        return (re.to_vec(), im.to_vec());
    }
    assert_eq!(re.len(), total);
    assert_eq!(im.len(), total);
    if total == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut out_r = re.to_vec();
    let mut out_i = im.to_vec();
    for ax in (0..shape.len()).rev() {
        fft_along_axis_inplace(&mut out_r, &mut out_i, shape, ax, false);
    }
    (out_r, out_i)
}

/// Arbitrary-rank N-D inverse complex DFT (`1/prod(shape)` normalized) matching `scipy.fft.ifftn`.
pub fn ifftn_f64(re: &[f64], im: &[f64], shape: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let total = shape_product(shape);
    if shape.is_empty() {
        assert_eq!(re.len(), im.len());
        return (re.to_vec(), im.to_vec());
    }
    assert_eq!(re.len(), total);
    assert_eq!(im.len(), total);
    if total == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut out_r = re.to_vec();
    let mut out_i = im.to_vec();
    for ax in (0..shape.len()).rev() {
        fft_along_axis_inplace(&mut out_r, &mut out_i, shape, ax, true);
    }
    (out_r, out_i)
}

/// Arbitrary-rank N-D real-input forward DFT matching `scipy.fft.rfftn`.
///
/// Returns `(re, im, out_shape)` where `out_shape` equals `shape` except its last axis is
/// `shape[rank - 1] / 2 + 1`.
pub fn rfftn_f64(x: &[f64], shape: &[usize]) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    assert!(!shape.is_empty(), "rfftn_f64 requires at least 1 axis");
    let total = shape_product(shape);
    assert_eq!(x.len(), total);
    let n_last = *shape.last().unwrap();
    let mut out_shape = shape.to_vec();
    if total == 0 {
        *out_shape.last_mut().unwrap() = if n_last == 0 { 0 } else { n_last / 2 + 1 };
        return (Vec::new(), Vec::new(), out_shape);
    }
    let h_last = n_last / 2 + 1;
    *out_shape.last_mut().unwrap() = h_last;
    let outer = total / n_last;
    let out_total = outer * h_last;
    let mut out_r = vec![0.0_f64; out_total];
    let mut out_i = vec![0.0_f64; out_total];
    for o in 0..outer {
        let (rr, ri) = rfft_ext_f64(&x[o * n_last..(o + 1) * n_last]);
        out_r[o * h_last..(o + 1) * h_last].copy_from_slice(&rr);
        out_i[o * h_last..(o + 1) * h_last].copy_from_slice(&ri);
    }
    for ax in (0..out_shape.len() - 1).rev() {
        fft_along_axis_inplace(&mut out_r, &mut out_i, &out_shape, ax, false);
    }
    (out_r, out_i, out_shape)
}

/// Arbitrary-rank N-D real-output inverse DFT matching `scipy.fft.irfftn`.
pub fn irfftn_f64(re: &[f64], im: &[f64], in_shape: &[usize], last_len: Option<usize>) -> Vec<f64> {
    assert!(!in_shape.is_empty(), "irfftn_f64 requires at least 1 axis");
    let total = shape_product(in_shape);
    assert_eq!(re.len(), total);
    assert_eq!(im.len(), total);
    let h_last = *in_shape.last().unwrap();
    let n_last = last_len.unwrap_or_else(|| if h_last > 0 { 2 * (h_last - 1) } else { 0 });
    if total == 0 || n_last == 0 {
        return Vec::new();
    }
    let mut wr = re.to_vec();
    let mut wi = im.to_vec();
    for ax in (0..in_shape.len() - 1).rev() {
        fft_along_axis_inplace(&mut wr, &mut wi, in_shape, ax, true);
    }
    let outer = total / h_last;
    let mut out = vec![0.0_f64; outer * n_last];
    for o in 0..outer {
        let row = irfft_exact_f64(
            &wr[o * h_last..(o + 1) * h_last],
            &wi[o * h_last..(o + 1) * h_last],
            n_last,
        );
        out[o * n_last..(o + 1) * n_last].copy_from_slice(&row);
    }
    out
}

// ============================================================================
// 3. Hermitian FFTs (1D, 2D, N-D)
// ============================================================================

/// 1D forward DFT of a Hermitian-symmetric signal (real output), matching `scipy.fft.hfft`.
pub fn hfft_f64(re: &[f64], im: &[f64], n: Option<usize>) -> Vec<f64> {
    assert_eq!(re.len(), im.len());
    if re.is_empty() {
        return Vec::new();
    }
    let out_n = n.unwrap_or_else(|| 2 * (re.len() - 1));
    if out_n == 0 {
        return Vec::new();
    }
    let h_len = out_n / 2 + 1;
    let copy_len = re.len().min(h_len);
    let mut cr = vec![0.0_f64; h_len];
    let mut ci = vec![0.0_f64; h_len];
    for k in 0..copy_len {
        cr[k] = re[k];
        ci[k] = -im[k];
    }
    let mut out = irfft_exact_f64(&cr, &ci, out_n);
    let scale = out_n as f64;
    for v in &mut out {
        *v *= scale;
    }
    out
}

/// 1D inverse DFT of a real signal (Hermitian-symmetric half-spectrum output),
/// matching `scipy.fft.ihfft`.
pub fn ihfft_f64(x: &[f64], n: Option<usize>) -> (Vec<f64>, Vec<f64>) {
    let eff_n = n.unwrap_or(x.len());
    if eff_n == 0 {
        return (Vec::new(), Vec::new());
    }
    let (mut rr, mut ri) = if eff_n == x.len() {
        rfft_ext_f64(x)
    } else if eff_n < x.len() {
        rfft_ext_f64(&x[..eff_n])
    } else {
        let mut padded = vec![0.0_f64; eff_n];
        padded[..x.len()].copy_from_slice(x);
        rfft_ext_f64(&padded)
    };
    let inv_n = 1.0 / (eff_n as f64);
    for (r, i) in rr.iter_mut().zip(ri.iter_mut()) {
        *r *= inv_n;
        *i = -(*i) * inv_n;
    }
    (rr, ri)
}

/// Arbitrary-rank N-D forward Hermitian DFT (real output) matching `scipy.fft.hfftn`.
pub fn hfftn_f64(re: &[f64], im: &[f64], in_shape: &[usize], last_len: Option<usize>) -> Vec<f64> {
    assert!(!in_shape.is_empty(), "hfftn_f64 requires at least 1 axis");
    let total = shape_product(in_shape);
    assert_eq!(re.len(), total);
    assert_eq!(im.len(), total);
    let h_last = *in_shape.last().unwrap();
    let n_last = last_len.unwrap_or_else(|| if h_last > 0 { 2 * (h_last - 1) } else { 0 });
    if total == 0 || n_last == 0 {
        return Vec::new();
    }
    let mut wr = re.to_vec();
    let mut wi = im.to_vec();
    for ax in (0..in_shape.len() - 1).rev() {
        fft_along_axis_inplace(&mut wr, &mut wi, in_shape, ax, false);
    }
    let outer = total / h_last;
    let mut out = vec![0.0_f64; outer * n_last];
    for o in 0..outer {
        let row = hfft_f64(
            &wr[o * h_last..(o + 1) * h_last],
            &wi[o * h_last..(o + 1) * h_last],
            Some(n_last),
        );
        out[o * n_last..(o + 1) * n_last].copy_from_slice(&row);
    }
    out
}

/// Arbitrary-rank N-D inverse Hermitian DFT matching `scipy.fft.ihfftn`.
///
/// Returns `(re, im, out_shape)` where `out_shape` equals `shape` except its last axis is
/// `shape[rank - 1] / 2 + 1`.
pub fn ihfftn_f64(x: &[f64], shape: &[usize]) -> (Vec<f64>, Vec<f64>, Vec<usize>) {
    assert!(!shape.is_empty(), "ihfftn_f64 requires at least 1 axis");
    let total = shape_product(shape);
    assert_eq!(x.len(), total);
    let n_last = *shape.last().unwrap();
    let mut out_shape = shape.to_vec();
    if total == 0 {
        *out_shape.last_mut().unwrap() = if n_last == 0 { 0 } else { n_last / 2 + 1 };
        return (Vec::new(), Vec::new(), out_shape);
    }
    let h_last = n_last / 2 + 1;
    *out_shape.last_mut().unwrap() = h_last;
    let outer = total / n_last;
    let out_total = outer * h_last;
    let mut out_r = vec![0.0_f64; out_total];
    let mut out_i = vec![0.0_f64; out_total];
    for o in 0..outer {
        let (rr, ri) = ihfft_f64(&x[o * n_last..(o + 1) * n_last], None);
        out_r[o * h_last..(o + 1) * h_last].copy_from_slice(&rr);
        out_i[o * h_last..(o + 1) * h_last].copy_from_slice(&ri);
    }
    for ax in (0..out_shape.len() - 1).rev() {
        fft_along_axis_inplace(&mut out_r, &mut out_i, &out_shape, ax, true);
    }
    (out_r, out_i, out_shape)
}

/// 2D forward Hermitian DFT matching `scipy.fft.hfft2`.
pub fn hfft2_f64(
    re: &[f64],
    im: &[f64],
    rows: usize,
    cols: usize,
    out_cols: Option<usize>,
) -> Vec<f64> {
    assert_eq!(re.len(), rows * cols);
    assert_eq!(im.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    hfftn_f64(re, im, &[rows, cols], out_cols)
}

/// 2D inverse Hermitian DFT matching `scipy.fft.ihfft2`.
///
/// Returns `(re, im, rows, cols / 2 + 1)`.
pub fn ihfft2_f64(x: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>, usize, usize) {
    assert_eq!(x.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return (Vec::new(), Vec::new(), 0, 0);
    }
    let (re, im, out_shape) = ihfftn_f64(x, &[rows, cols]);
    (re, im, out_shape[0], out_shape[1])
}

// ============================================================================
// 4. Complete DCT & DST (Types I, II, III, IV + Backward/Ortho/Forward + N-D)
// ============================================================================

/// Discrete Cosine / Sine Transform type (Types I–IV) matching `scipy.fft.dct` / `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DctType {
    /// Type-I transform.
    Type1,
    /// Type-II transform (default in SciPy).
    Type2,
    /// Type-III transform (unnormalized inverse of Type-II).
    Type3,
    /// Type-IV transform (self-inverse up to scaling).
    Type4,
}

/// Extended normalization mode matching `scipy.fft` (`"backward"`, `"ortho"`, `"forward"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DctNormExt {
    /// Unnormalized forward (`norm=None` / `"backward"`), `1/S` on inverse.
    Backward,
    /// Orthonormal scaling (`norm="ortho"`, with orthogonalized endpoints for DCT-I/II/III and DST-II/III).
    Ortho,
    /// Forward-normalized (`1/S` on forward, unnormalized on inverse).
    Forward,
}

impl DctType {
    #[inline]
    fn dual(self) -> Self {
        match self {
            DctType::Type1 => DctType::Type1,
            DctType::Type2 => DctType::Type3,
            DctType::Type3 => DctType::Type2,
            DctType::Type4 => DctType::Type4,
        }
    }
}

impl DctNormExt {
    #[inline]
    fn dual(self) -> Self {
        match self {
            DctNormExt::Backward => DctNormExt::Forward,
            DctNormExt::Ortho => DctNormExt::Ortho,
            DctNormExt::Forward => DctNormExt::Backward,
        }
    }
}

/// Unnormalized 1D DCT-I via real FFT of length `2 * (n - 1)`.
fn dct1_raw_f64(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    assert!(n >= 2, "DCT-I requires input length >= 2 (got {n})");
    let m = 2 * (n - 1);
    let mut v = vec![0.0_f64; m];
    v[0] = x[0];
    for j in 1..(n - 1) {
        v[j] = x[j];
        v[m - j] = x[j];
    }
    v[n - 1] = x[n - 1];
    let (vr, _vi) = rfft_ext_f64(&v);
    vr
}

/// Unnormalized 1D DCT-IV via complex FFT of length `2 * n`.
fn dct4_raw_f64(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![SQRT_2 * x[0]];
    }
    let m = 2 * n;
    let mut zr = vec![0.0_f64; m];
    let mut zi = vec![0.0_f64; m];
    let pre_step = -PI / (2.0 * (n as f64));
    for j in 0..n {
        let (s, c) = (pre_step * (j as f64)).sin_cos();
        zr[j] = x[j] * c;
        zi[j] = x[j] * s;
    }
    fft_7smooth_inplace(&mut zr, &mut zi, false);
    let mut out = vec![0.0_f64; n];
    let post_step = -PI / (4.0 * (n as f64));
    for k in 0..n {
        let (s, c) = (post_step * ((2 * k + 1) as f64)).sin_cos();
        out[k] = 2.0 * (zr[k] * c - zi[k] * s);
    }
    out
}

/// Unnormalized 1D DST-I via real FFT of length `2 * (n + 1)`.
fn dst1_raw_f64(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let m = 2 * (n + 1);
    let mut v = vec![0.0_f64; m];
    for j in 0..n {
        v[j + 1] = x[j];
        v[m - 1 - j] = -x[j];
    }
    let (_vr, vi) = rfft_ext_f64(&v);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        out.push(-vi[k + 1]);
    }
    out
}

/// 1D Discrete Cosine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.dct(x, type=..., norm=...)`.
pub fn dct_type_f64(x: &[f64], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    match kind {
        DctType::Type1 => {
            assert!(n >= 2, "DCT-I requires input length >= 2 (got {n})");
            let s = (2 * (n - 1)) as f64;
            match norm {
                DctNormExt::Backward => dct1_raw_f64(x),
                DctNormExt::Forward => {
                    let inv = 1.0 / s;
                    let mut out = dct1_raw_f64(x);
                    for v in &mut out {
                        *v *= inv;
                    }
                    out
                }
                DctNormExt::Ortho => {
                    let mut scaled_in = x.to_vec();
                    scaled_in[0] *= SQRT_2;
                    scaled_in[n - 1] *= SQRT_2;
                    let mut out = dct1_raw_f64(&scaled_in);
                    out[0] *= FRAC_1_SQRT_2;
                    out[n - 1] *= FRAC_1_SQRT_2;
                    let inv_sqrt = 1.0 / s.sqrt();
                    for v in &mut out {
                        *v *= inv_sqrt;
                    }
                    out
                }
            }
        }
        DctType::Type2 => match norm {
            DctNormExt::Backward => dct_f64(x, DctNorm::Backward),
            DctNormExt::Ortho => dct_f64(x, DctNorm::Ortho),
            DctNormExt::Forward => {
                let mut out = dct_f64(x, DctNorm::Backward);
                let inv = 1.0 / (2.0 * (n as f64));
                for v in &mut out {
                    *v *= inv;
                }
                out
            }
        },
        DctType::Type3 => match norm {
            DctNormExt::Backward => {
                let mut out = idct_f64(x, DctNorm::Backward);
                let scale = 2.0 * (n as f64);
                for v in &mut out {
                    *v *= scale;
                }
                out
            }
            DctNormExt::Ortho => idct_f64(x, DctNorm::Ortho),
            DctNormExt::Forward => idct_f64(x, DctNorm::Backward),
        },
        DctType::Type4 => {
            let mut out = dct4_raw_f64(x);
            let s = 2.0 * (n as f64);
            match norm {
                DctNormExt::Backward => out,
                DctNormExt::Ortho => {
                    let inv_sqrt = 1.0 / s.sqrt();
                    for v in &mut out {
                        *v *= inv_sqrt;
                    }
                    out
                }
                DctNormExt::Forward => {
                    let inv = 1.0 / s;
                    for v in &mut out {
                        *v *= inv;
                    }
                    out
                }
            }
        }
    }
}

/// 1D Inverse Discrete Cosine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.idct(x, type=..., norm=...)`.
pub fn idct_type_f64(x: &[f64], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    dct_type_f64(x, kind.dual(), norm.dual())
}

/// 1D Discrete Sine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.dst(x, type=..., norm=...)`.
pub fn dst_type_f64(x: &[f64], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    match kind {
        DctType::Type1 => {
            let mut out = dst1_raw_f64(x);
            let s = (2 * (n + 1)) as f64;
            match norm {
                DctNormExt::Backward => out,
                DctNormExt::Ortho => {
                    let inv_sqrt = 1.0 / s.sqrt();
                    for v in &mut out {
                        *v *= inv_sqrt;
                    }
                    out
                }
                DctNormExt::Forward => {
                    let inv = 1.0 / s;
                    for v in &mut out {
                        *v *= inv;
                    }
                    out
                }
            }
        }
        DctType::Type2 => match norm {
            DctNormExt::Backward => dst_f64(x, DctNorm::Backward),
            DctNormExt::Ortho => dst_f64(x, DctNorm::Ortho),
            DctNormExt::Forward => {
                let mut out = dst_f64(x, DctNorm::Backward);
                let inv = 1.0 / (2.0 * (n as f64));
                for v in &mut out {
                    *v *= inv;
                }
                out
            }
        },
        DctType::Type3 => match norm {
            DctNormExt::Backward => {
                let mut out = idst_f64(x, DctNorm::Backward);
                let scale = 2.0 * (n as f64);
                for v in &mut out {
                    *v *= scale;
                }
                out
            }
            DctNormExt::Ortho => idst_f64(x, DctNorm::Ortho),
            DctNormExt::Forward => idst_f64(x, DctNorm::Backward),
        },
        DctType::Type4 => {
            let mut alt = Vec::with_capacity(n);
            for (j, &v) in x.iter().enumerate() {
                alt.push(if j.is_multiple_of(2) { v } else { -v });
            }
            let mut out = dct_type_f64(&alt, DctType::Type4, norm);
            out.reverse();
            out
        }
    }
}

/// 1D Inverse Discrete Sine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.idst(x, type=..., norm=...)`.
pub fn idst_type_f64(x: &[f64], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    dst_type_f64(x, kind.dual(), norm.dual())
}

/// Apply an arbitrary 1D real-to-real transform along every axis of a C-contiguous N-D array.
fn real_transform_nd(x: &[f64], shape: &[usize], f1d: impl Fn(&[f64]) -> Vec<f64>) -> Vec<f64> {
    if shape.is_empty() {
        return x.to_vec();
    }
    let total = shape_product(shape);
    assert_eq!(x.len(), total);
    if total == 0 {
        return Vec::new();
    }
    let mut data = x.to_vec();
    for ax in (0..shape.len()).rev() {
        let n = shape[ax];
        let outer: usize = shape[..ax].iter().copied().product();
        let inner: usize = shape[ax + 1..].iter().copied().product();
        if inner == 1 {
            for o in 0..outer {
                let start = o * n;
                let res = f1d(&data[start..start + n]);
                data[start..start + n].copy_from_slice(&res);
            }
        } else {
            let mut buf = vec![0.0_f64; n];
            let stride_outer = n * inner;
            for o in 0..outer {
                let o_base = o * stride_outer;
                for j in 0..inner {
                    let base = o_base + j;
                    for i in 0..n {
                        buf[i] = data[base + i * inner];
                    }
                    let res = f1d(&buf);
                    for i in 0..n {
                        data[base + i * inner] = res[i];
                    }
                }
            }
        }
    }
    data
}

/// N-D Discrete Cosine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.dctn`.
pub fn dctn_f64(x: &[f64], shape: &[usize], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    real_transform_nd(x, shape, |slice| dct_type_f64(slice, kind, norm))
}

/// N-D Inverse Discrete Cosine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.idctn`.
pub fn idctn_f64(x: &[f64], shape: &[usize], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    dctn_f64(x, shape, kind.dual(), norm.dual())
}

/// N-D Discrete Sine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.dstn`.
pub fn dstn_f64(x: &[f64], shape: &[usize], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    real_transform_nd(x, shape, |slice| dst_type_f64(slice, kind, norm))
}

/// N-D Inverse Discrete Sine Transform (Types I–IV, Backward / Ortho / Forward)
/// matching `scipy.fft.idstn`.
pub fn idstn_f64(x: &[f64], shape: &[usize], kind: DctType, norm: DctNormExt) -> Vec<f64> {
    dstn_f64(x, shape, kind.dual(), norm.dual())
}

// ============================================================================
// 5. Fast Hankel Transform (FFTLog): complex loggamma, fhtoffset, fht, ifht
// ============================================================================

const LANCZOS_G: f64 = 7.0;
const LANCZOS_C: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

#[inline]
fn clog(re: f64, im: f64) -> (f64, f64) {
    (re.hypot(im).ln(), im.atan2(re))
}

#[inline]
fn cexp(re: f64, im: f64) -> (f64, f64) {
    let r = re.exp();
    let (s, c) = im.sin_cos();
    (r * c, r * s)
}

#[inline]
fn cmul(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

#[inline]
fn cdiv(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    // Smith's overflow-safe complex division
    if br.abs() >= bi.abs() {
        let r = bi / br;
        let d = br + bi * r;
        ((ar + ai * r) / d, (ai - ar * r) / d)
    } else {
        let r = br / bi;
        let d = bi + br * r;
        ((ar * r + ai) / d, (ai * r - ar) / d)
    }
}

/// Complex `loggamma(z)` for `Re(z) >= 0.5` using Lanczos (`g = 7`, 9-term Godfrey series).
fn cloggamma_pos(zr: f64, zi: f64) -> (f64, f64) {
    let zm1r = zr - 1.0;
    let zm1i = zi;

    let mut xr = LANCZOS_C[0];
    let mut xi = 0.0_f64;
    for (i, &c) in LANCZOS_C.iter().enumerate().skip(1) {
        let dr = zm1r + (i as f64);
        let di = zm1i;
        let (qr, qi) = cdiv(c, 0.0, dr, di);
        xr += qr;
        xi += qi;
    }

    let tr = zm1r + (LANCZOS_G + 0.5);
    let ti = zm1i;
    let (log_tr, log_ti) = clog(tr, ti);
    let (pr, pi) = cmul(zm1r + 0.5, zm1i, log_tr, log_ti);
    let (log_xr, log_xi) = clog(xr, xi);

    let half_ln_2pi = 0.5 * (2.0 * PI).ln();
    (half_ln_2pi + pr - tr + log_xr, pi - ti + log_xi)
}

/// Principal branch of complex `loggamma(z)` matching `scipy.special.loggamma(z)`.
fn cloggamma(zr: f64, zi: f64) -> (f64, f64) {
    if zi < 0.0 {
        let (r, i) = cloggamma(zr, -zi);
        return (r, -i);
    }
    if zr >= 0.5 {
        return cloggamma_pos(zr, zi);
    }
    // Non-positive integers on the real axis are poles of Gamma(z).
    if zi == 0.0 && zr <= 0.0 && zr == zr.floor() {
        return (f64::INFINITY, 0.0);
    }
    // Reflection formula: loggamma(z) = ln(pi) - log(sin(pi*z)) - loggamma(1 - z).
    let (log_sin_r, log_sin_i) = if zi >= 0.5 {
        // sin(pi*z) = (i/2) * exp(pi*y - i*pi*x) * (1 - exp(-2*pi*y + i*2*pi*x))
        let (er, ei) = cexp(-2.0 * PI * zi, 2.0 * PI * zr);
        let (corr_r, corr_i) = clog(1.0 - er, -ei);
        (PI * zi - LN_2 + corr_r, PI * (0.5 - zr) + corr_i)
    } else {
        let k = zr.floor();
        let xf = zr - k;
        let sr = (PI * xf).sin() * (PI * zi).cosh();
        let si = (PI * xf).cos() * (PI * zi).sinh();
        let (lr, li) = clog(sr, si);
        (lr, li - k * PI)
    };
    let (ref_r, ref_i) = cloggamma_pos(1.0 - zr, -zi);
    (PI.ln() - log_sin_r - ref_r, -log_sin_i - ref_i)
}

/// Real `lgamma(x)` for positive `x` using `cloggamma_pos`.
#[inline]
fn lgamma_real_pos(x: f64) -> f64 {
    cloggamma(x, 0.0).0
}

#[inline]
fn is_nonpositive_integer(x: f64) -> bool {
    x.is_finite() && x <= 0.0 && x == x.floor()
}

/// Real Pochhammer symbol `Gamma(xm + m) / Gamma(xm) = Gamma(xp) / Gamma(xm)`
/// handling non-positive integer poles identically to `scipy.special.poch(xm, xp - xm)`.
fn poch_real(xm: f64, xp: f64) -> f64 {
    let xm_pole = is_nonpositive_integer(xm);
    let xp_pole = is_nonpositive_integer(xp);
    if xm_pole && xp_pole {
        let a = (-xp) as i64;
        let b = (-xm) as i64;
        let sign = if (a - b) % 2 == 0 { 1.0 } else { -1.0 };
        sign * (lgamma_real_pos((b + 1) as f64) - lgamma_real_pos((a + 1) as f64)).exp()
    } else if xm_pole {
        0.0
    } else if xp_pole {
        f64::INFINITY
    } else {
        let (lp_r, lp_i) = cloggamma(xp, 0.0);
        let (lm_r, lm_i) = cloggamma(xm, 0.0);
        let (er, _ei) = cexp(lp_r - lm_r, lp_i - lm_i);
        er
    }
}

/// Optimal low-ringing logarithmic offset for `fht_f64` / `ifht_f64`,
/// matching `scipy.fft.fhtoffset(dln, mu, initial, bias)`.
pub fn fhtoffset(dln: f64, mu: f64, initial: f64, bias: f64) -> f64 {
    let xp = (mu + 1.0 + bias) * 0.5;
    let xm = (mu + 1.0 - bias) * 0.5;
    let y = PI / (2.0 * dln);
    let (_zpr, zpi) = cloggamma(xp, y);
    let (_zmr, zmi) = cloggamma(xm, y);
    let arg = (LN_2 - initial) / dln + (zpi + zmi) / PI;
    initial + (arg - arg.round_ties_even()) * dln
}

/// Compute FFTLog transform coefficients `u[0..=n/2]` matching `scipy.fft._fftlog_backend.fhtcoeff`.
fn fhtcoeff(
    n: usize,
    dln: f64,
    mu: f64,
    offset: f64,
    bias: f64,
    inverse: bool,
) -> (Vec<f64>, Vec<f64>) {
    let half = n / 2;
    let m = half + 1;
    let xp = (mu + 1.0 + bias) * 0.5;
    let xm = (mu + 1.0 - bias) * 0.5;
    let y_max = PI * (half as f64) / ((n as f64) * dln);
    let y_scale = 2.0 * (LN_2 - offset);

    let mut ur = Vec::with_capacity(m);
    let mut ui = Vec::with_capacity(m);
    for k in 0..m {
        let y = if half == 0 {
            0.0
        } else {
            y_max * (k as f64) / (half as f64)
        };
        let (vr, vi) = cloggamma(xm, y);
        let (pr, pi) = cloggamma(xp, y);
        let re_exp = (pr - vr) + LN_2 * bias;
        let im_exp = (pi + vi) + y * y_scale;
        let (er, ei) = cexp(re_exp, im_exp);
        ur.push(er);
        ui.push(ei);
    }

    if n.is_multiple_of(2) && !ui.is_empty() {
        ui[m - 1] = 0.0;
    }

    if !ur[0].is_finite() || !ui[0].is_finite() {
        ur[0] = 2.0_f64.powf(bias) * poch_real(xm, xp);
        ui[0] = 0.0;
    }

    if ur[0].is_infinite() && !inverse {
        ur[0] = 0.0;
        ui[0] = 0.0;
    } else if ur[0] == 0.0 && ui[0] == 0.0 && inverse {
        ur[0] = f64::INFINITY;
        ui[0] = 0.0;
    }

    (ur, ui)
}

fn fhtq(a: &[f64], ur: &[f64], ui: &[f64], inverse: bool) -> Vec<f64> {
    let n = a.len();
    let (mut ar, mut ai) = rfft_ext_f64(a);
    let m = ar.len();
    if !inverse {
        let mut pr = vec![0.0_f64; m];
        let mut pi = vec![0.0_f64; m];
        cmul_split_f64(&ar, &ai, ur, ui, &mut pr, &mut pi);
        ar = pr;
        ai = pi;
    } else {
        for k in 0..m {
            // Divide by conj(u) = (ur[k], -ui[k]); handle infinite u[0] cleanly (0 / inf -> 0).
            if ur[k].is_infinite() {
                ar[k] = 0.0;
                ai[k] = 0.0;
            } else {
                let (qr, qi) = cdiv(ar[k], ai[k], ur[k], -ui[k]);
                ar[k] = qr;
                ai[k] = qi;
            }
        }
    }
    let mut out = irfft_exact_f64(&ar, &ai, n);
    out.reverse();
    out
}

/// 1D Fast Hankel Transform (FFTLog) matching `scipy.fft.fht(a, dln, mu, offset, bias)`.
pub fn fht_f64(a: &[f64], dln: f64, mu: f64, offset: f64, bias: f64) -> Vec<f64> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let j_c = ((n - 1) as f64) * 0.5;
    let biased_in: Vec<f64>;
    let work: &[f64] = if bias != 0.0 {
        biased_in = a
            .iter()
            .enumerate()
            .map(|(j, &v)| v * (-bias * ((j as f64) - j_c) * dln).exp())
            .collect();
        &biased_in
    } else {
        a
    };
    let (ur, ui) = fhtcoeff(n, dln, mu, offset, bias, false);
    let mut out = fhtq(work, &ur, &ui, false);
    if bias != 0.0 {
        for (j, v) in out.iter_mut().enumerate() {
            *v *= (-bias * (((j as f64) - j_c) * dln + offset)).exp();
        }
    }
    out
}

/// 1D Inverse Fast Hankel Transform (FFTLog) matching `scipy.fft.ifht(a, dln, mu, offset, bias)`.
pub fn ifht_f64(a: &[f64], dln: f64, mu: f64, offset: f64, bias: f64) -> Vec<f64> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let j_c = ((n - 1) as f64) * 0.5;
    let biased_in: Vec<f64>;
    let work: &[f64] = if bias != 0.0 {
        biased_in = a
            .iter()
            .enumerate()
            .map(|(j, &v)| v * (bias * (((j as f64) - j_c) * dln + offset)).exp())
            .collect();
        &biased_in
    } else {
        a
    };
    let (ur, ui) = fhtcoeff(n, dln, mu, offset, bias, true);
    let mut out = fhtq(work, &ur, &ui, true);
    if bias != 0.0 {
        for (j, v) in out.iter_mut().enumerate() {
            *v /= (-bias * ((j as f64) - j_c) * dln).exp();
        }
    }
    out
}
