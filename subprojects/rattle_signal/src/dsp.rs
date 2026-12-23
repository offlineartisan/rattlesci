//! Pure-Rust DSP engine (`rattle-signal`).
//!
//! Zero external crates (`std` only), zero `unsafe`, zero Rattle dependency.
//! Implements high-throughput portable Rust versions of SciPy's hot `scipy.signal` kernels:
//!   - 4-section & 2-section fused single-channel SOS cascades in registers
//!   - L1-tiled 4-ch (`f64`) & 8-ch (`f32`) SoA fused 2-section SOS banks
//!   - L1-tiled 4-ch (`f64`) & 8-ch (`f32`) SoA biquad `lfilter` banks + arbitrary-order DF2T
//!   - 4-wide (`f64`) & 8-wide (`f32`) output-vectorized FIR row accumulation
//!   - 4-channel simultaneous rational `upfirdn` and Kaiser-windowed `resample_poly`
//!   - 2D direct `convolve2d` and `correlate2d` (`Full`/`Same`/`Valid` × `Fill`/`Symm`/`Wrap`)
//!
//! Preserves exact Regime B IEEE-754 operation order (no `mul_add` contraction).
//! Note: Formal Rattle proofs cover `rattle_opt/` (`--features rattle`) only;
//! this pure-Rust implementation is validated against the frozen SciPy 1.18.1 oracle.

use std::f64::consts::PI;

const TILE_1CH: usize = 512;
const TILE_BANK: usize = 132;

/// Edge extension strategy for [`sosfiltfilt_f64_with`], matching `scipy.signal.sosfiltfilt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadType {
    Odd,
    Even,
    Constant,
    None,
}

/// Output sizing mode for 2D convolution/correlation, matching `scipy.signal.convolve2d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvMode {
    Full,
    Same,
    Valid,
}

/// Boundary condition for 2D convolution/correlation, matching `scipy.signal.convolve2d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvBoundary {
    Fill,
    Symm,
    Wrap,
}

// ============================================================================
// sosfilt & sosfilt_zi & sosfiltfilt (SciPy `_sosfilt.pyx` op order)
// ============================================================================

#[inline]
fn sos_section_1ch_f64(c: &[f64; 5], st: &mut [f64; 2], input: &[f64], output: &mut [f64]) {
    let [b0, b1, b2, a1, a2] = *c;
    let mut r1 = st[0];
    let mut r2 = st[1];
    for (&x, y_out) in input.iter().zip(output.iter_mut()) {
        let y = b0 * x + r1;
        r1 = (b1 * x - a1 * y) + r2;
        r2 = b2 * x - a2 * y;
        *y_out = y;
    }
    st[0] = r1;
    st[1] = r2;
}

#[inline]
fn sos_cascade2_1ch_f64(c: &[f64], st: &mut [f64], input: &[f64], output: &mut [f64]) {
    let (b0a, b1a, b2a, a1a, a2a) = (c[0], c[1], c[2], c[3], c[4]);
    let (b0b, b1b, b2b, a1b, a2b) = (c[5], c[6], c[7], c[8], c[9]);
    let (mut r1a, mut r2a) = (st[0], st[1]);
    let (mut r1b, mut r2b) = (st[2], st[3]);
    for (&x, y_out) in input.iter().zip(output.iter_mut()) {
        let y0 = b0a * x + r1a;
        r1a = (b1a * x - a1a * y0) + r2a;
        r2a = b2a * x - a2a * y0;
        let y1 = b0b * y0 + r1b;
        r1b = (b1b * y0 - a1b * y1) + r2b;
        r2b = b2b * y0 - a2b * y1;
        *y_out = y1;
    }
    st[0] = r1a;
    st[1] = r2a;
    st[2] = r1b;
    st[3] = r2b;
}

#[inline]
fn sos_cascade4_1ch_f64(c: &[f64], st: &mut [f64], input: &[f64], output: &mut [f64]) {
    let (b0a, b1a, b2a, a1a, a2a) = (c[0], c[1], c[2], c[3], c[4]);
    let (b0b, b1b, b2b, a1b, a2b) = (c[5], c[6], c[7], c[8], c[9]);
    let (b0c, b1c, b2c, a1c, a2c) = (c[10], c[11], c[12], c[13], c[14]);
    let (b0d, b1d, b2d, a1d, a2d) = (c[15], c[16], c[17], c[18], c[19]);
    let (mut r1a, mut r2a) = (st[0], st[1]);
    let (mut r1b, mut r2b) = (st[2], st[3]);
    let (mut r1c, mut r2c) = (st[4], st[5]);
    let (mut r1d, mut r2d) = (st[6], st[7]);
    for (&x, y_out) in input.iter().zip(output.iter_mut()) {
        let y0 = b0a * x + r1a;
        r1a = (b1a * x - a1a * y0) + r2a;
        r2a = b2a * x - a2a * y0;
        let y1 = b0b * y0 + r1b;
        r1b = (b1b * y0 - a1b * y1) + r2b;
        r2b = b2b * y0 - a2b * y1;
        let y2 = b0c * y1 + r1c;
        r1c = (b1c * y1 - a1c * y2) + r2c;
        r2c = b2c * y1 - a2c * y2;
        let y3 = b0d * y2 + r1d;
        r1d = (b1d * y2 - a1d * y3) + r2d;
        r2d = b2d * y2 - a2d * y3;
        *y_out = y3;
    }
    st[0] = r1a;
    st[1] = r2a;
    st[2] = r1b;
    st[3] = r2b;
    st[4] = r1c;
    st[5] = r2c;
    st[6] = r1d;
    st[7] = r2d;
}

fn sosfilt_1ch_f64_fast(sos: &[[f64; 6]], x: &[f64], out: &mut [f64], zi: &mut [f64]) {
    let n_sections = sos.len();
    let n_samples = x.len();
    if n_samples == 0 || n_sections == 0 {
        if n_samples > 0 {
            out.copy_from_slice(x);
        }
        return;
    }
    let mut c_flat = Vec::with_capacity(n_sections * 5);
    for s in sos {
        c_flat.extend_from_slice(&[s[0], s[1], s[2], s[4], s[5]]);
    }
    if n_sections == 4 {
        sos_cascade4_1ch_f64(&c_flat, zi, x, out);
        return;
    }
    if n_sections == 2 {
        sos_cascade2_1ch_f64(&c_flat, zi, x, out);
        return;
    }
    if n_sections == 1 {
        let c: [f64; 5] = c_flat[..5].try_into().unwrap();
        let mut st = [zi[0], zi[1]];
        sos_section_1ch_f64(&c, &mut st, x, out);
        zi[0] = st[0];
        zi[1] = st[1];
        return;
    }

    let mut buf_a = [0.0_f64; TILE_1CH];
    let mut buf_b = [0.0_f64; TILE_1CH];
    let mut t = 0usize;
    while t < n_samples {
        let len = (n_samples - t).min(TILE_1CH);
        let mut s = 0usize;
        let mut ping = false;
        let mut first = true;
        while s < n_sections {
            let rem = n_sections - s;
            let step = if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            let is_last = s + step == n_sections;
            let st_slice = &mut zi[s * 2..(s + step) * 2];
            let c_slice = &c_flat[s * 5..(s + step) * 5];
            match (first, is_last, ping) {
                (true, true, _) => run_1ch_step_f64(
                    step,
                    c_slice,
                    st_slice,
                    &x[t..t + len],
                    &mut out[t..t + len],
                ),
                (true, false, _) => {
                    run_1ch_step_f64(step, c_slice, st_slice, &x[t..t + len], &mut buf_a[..len])
                }
                (false, true, true) => {
                    run_1ch_step_f64(step, c_slice, st_slice, &buf_a[..len], &mut out[t..t + len])
                }
                (false, true, false) => {
                    run_1ch_step_f64(step, c_slice, st_slice, &buf_b[..len], &mut out[t..t + len])
                }
                (false, false, true) => {
                    run_1ch_step_f64(step, c_slice, st_slice, &buf_a[..len], &mut buf_b[..len])
                }
                (false, false, false) => {
                    run_1ch_step_f64(step, c_slice, st_slice, &buf_b[..len], &mut buf_a[..len])
                }
            }
            first = false;
            ping = !ping;
            s += step;
        }
        t += len;
    }
}

#[inline]
fn run_1ch_step_f64(step: usize, c: &[f64], st: &mut [f64], inp: &[f64], out: &mut [f64]) {
    match step {
        4 => sos_cascade4_1ch_f64(c, st, inp, out),
        2 => sos_cascade2_1ch_f64(c, st, inp, out),
        _ => {
            let c5: [f64; 5] = c[..5].try_into().unwrap();
            let mut s2 = [st[0], st[1]];
            sos_section_1ch_f64(&c5, &mut s2, inp, out);
            st[0] = s2[0];
            st[1] = s2[1];
        }
    }
}

#[inline]
fn sos_cascade2_bank4_f64(
    c: &[f64],
    states: &mut [[f64; 4]],
    input: &[[f64; 4]],
    output: &mut [[f64; 4]],
) {
    let (b0a, b1a, b2a, a1a, a2a) = (c[0], c[1], c[2], c[3], c[4]);
    let (b0b, b1b, b2b, a1b, a2b) = (c[5], c[6], c[7], c[8], c[9]);
    let mut r1a = states[0];
    let mut r2a = states[1];
    let mut r1b = states[2];
    let mut r2b = states[3];
    for (xi, yi) in input.iter().zip(output.iter_mut()) {
        for ch in 0..4 {
            let x = xi[ch];
            let y0 = b0a * x + r1a[ch];
            r1a[ch] = (b1a * x - a1a * y0) + r2a[ch];
            r2a[ch] = b2a * x - a2a * y0;
            let y1 = b0b * y0 + r1b[ch];
            r1b[ch] = (b1b * y0 - a1b * y1) + r2b[ch];
            r2b[ch] = b2b * y0 - a2b * y1;
            yi[ch] = y1;
        }
    }
    states[0] = r1a;
    states[1] = r2a;
    states[2] = r1b;
    states[3] = r2b;
}

#[inline]
fn sos_section_bank4_f64(
    c: &[f64],
    states: &mut [[f64; 4]],
    input: &[[f64; 4]],
    output: &mut [[f64; 4]],
) {
    let (b0, b1, b2, a1, a2) = (c[0], c[1], c[2], c[3], c[4]);
    let mut r1 = states[0];
    let mut r2 = states[1];
    for (xi, yi) in input.iter().zip(output.iter_mut()) {
        for ch in 0..4 {
            let x = xi[ch];
            let y = b0 * x + r1[ch];
            r1[ch] = (b1 * x - a1 * y) + r2[ch];
            r2[ch] = b2 * x - a2 * y;
            yi[ch] = y;
        }
    }
    states[0] = r1;
    states[1] = r2;
}

/// Pure-Rust SOS DF2T (`f64`): L1-tiled 4-ch SoA fused 2-sec banks + 4-sec 1-ch cascade.
pub fn sosfilt_f64_rust(
    sos: &[[f64; 6]],
    x: &[f64],
    out: &mut [f64],
    zi: &mut [f64],
    n_signals: usize,
    n_samples: usize,
) {
    let n_sections = sos.len();
    if n_signals == 0 || n_samples == 0 {
        return;
    }
    if n_sections == 0 {
        out[..n_signals * n_samples].copy_from_slice(&x[..n_signals * n_samples]);
        return;
    }
    let mut sig = 0usize;
    if n_signals >= 4 {
        let mut sec_coeffs = Vec::with_capacity(n_sections * 5);
        for s in sos {
            sec_coeffs.extend_from_slice(&[s[0], s[1], s[2], s[4], s[5]]);
        }
        let mut sec_states = vec![[0.0_f64; 4]; n_sections * 2];
        let mut tile_a = [[0.0_f64; 4]; TILE_BANK];
        let mut tile_b = [[0.0_f64; 4]; TILE_BANK];

        while sig + 4 <= n_signals {
            for s in 0..n_sections {
                for ch in 0..4 {
                    sec_states[s * 2][ch] = zi[((sig + ch) * n_sections + s) * 2];
                    sec_states[s * 2 + 1][ch] = zi[((sig + ch) * n_sections + s) * 2 + 1];
                }
            }
            let x0 = &x[(sig) * n_samples..(sig + 1) * n_samples];
            let x1 = &x[(sig + 1) * n_samples..(sig + 2) * n_samples];
            let x2 = &x[(sig + 2) * n_samples..(sig + 3) * n_samples];
            let x3 = &x[(sig + 3) * n_samples..(sig + 4) * n_samples];

            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_BANK);
                for k in 0..len {
                    tile_a[k] = [x0[t + k], x1[t + k], x2[t + k], x3[t + k]];
                }
                let mut src_is_a = true;
                let mut s = 0usize;
                while s + 2 <= n_sections {
                    if src_is_a {
                        sos_cascade2_bank4_f64(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 4],
                            &tile_a[..len],
                            &mut tile_b[..len],
                        );
                    } else {
                        sos_cascade2_bank4_f64(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 4],
                            &tile_b[..len],
                            &mut tile_a[..len],
                        );
                    }
                    src_is_a = !src_is_a;
                    s += 2;
                }
                if s < n_sections {
                    if src_is_a {
                        sos_section_bank4_f64(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 2],
                            &tile_a[..len],
                            &mut tile_b[..len],
                        );
                    } else {
                        sos_section_bank4_f64(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 2],
                            &tile_b[..len],
                            &mut tile_a[..len],
                        );
                    }
                    src_is_a = !src_is_a;
                }
                let res = if src_is_a {
                    &tile_a[..len]
                } else {
                    &tile_b[..len]
                };
                for ch in 0..4 {
                    let dst =
                        &mut out[(sig + ch) * n_samples + t..(sig + ch) * n_samples + t + len];
                    for k in 0..len {
                        dst[k] = res[k][ch];
                    }
                }
                t += len;
            }
            for s in 0..n_sections {
                for ch in 0..4 {
                    zi[((sig + ch) * n_sections + s) * 2] = sec_states[s * 2][ch];
                    zi[((sig + ch) * n_sections + s) * 2 + 1] = sec_states[s * 2 + 1][ch];
                }
            }
            sig += 4;
        }
    }
    while sig < n_signals {
        sosfilt_1ch_f64_fast(
            sos,
            &x[sig * n_samples..(sig + 1) * n_samples],
            &mut out[sig * n_samples..(sig + 1) * n_samples],
            &mut zi[sig * n_sections * 2..(sig + 1) * n_sections * 2],
        );
        sig += 1;
    }
}

#[inline]
fn sos_cascade2_bank8_f32(
    c: &[f32],
    states: &mut [[f32; 8]],
    input: &[[f32; 8]],
    output: &mut [[f32; 8]],
) {
    let (b0a, b1a, b2a, a1a, a2a) = (c[0], c[1], c[2], c[3], c[4]);
    let (b0b, b1b, b2b, a1b, a2b) = (c[5], c[6], c[7], c[8], c[9]);
    let mut r1a = states[0];
    let mut r2a = states[1];
    let mut r1b = states[2];
    let mut r2b = states[3];
    for (xi, yi) in input.iter().zip(output.iter_mut()) {
        for ch in 0..8 {
            let x = xi[ch];
            let y0 = b0a * x + r1a[ch];
            r1a[ch] = (b1a * x - a1a * y0) + r2a[ch];
            r2a[ch] = b2a * x - a2a * y0;
            let y1 = b0b * y0 + r1b[ch];
            r1b[ch] = (b1b * y0 - a1b * y1) + r2b[ch];
            r2b[ch] = b2b * y0 - a2b * y1;
            yi[ch] = y1;
        }
    }
    states[0] = r1a;
    states[1] = r2a;
    states[2] = r1b;
    states[3] = r2b;
}

#[inline]
fn sos_section_bank8_f32(
    c: &[f32],
    states: &mut [[f32; 8]],
    input: &[[f32; 8]],
    output: &mut [[f32; 8]],
) {
    let (b0, b1, b2, a1, a2) = (c[0], c[1], c[2], c[3], c[4]);
    let mut r1 = states[0];
    let mut r2 = states[1];
    for (xi, yi) in input.iter().zip(output.iter_mut()) {
        for ch in 0..8 {
            let x = xi[ch];
            let y = b0 * x + r1[ch];
            r1[ch] = (b1 * x - a1 * y) + r2[ch];
            r2[ch] = b2 * x - a2 * y;
            yi[ch] = y;
        }
    }
    states[0] = r1;
    states[1] = r2;
}

/// Pure-Rust SOS DF2T (`f32`): L1-tiled 8-ch SoA fused 2-sec banks.
pub fn sosfilt_f32_rust(
    sos: &[[f32; 6]],
    x: &[f32],
    out: &mut [f32],
    zi: &mut [f32],
    n_signals: usize,
    n_samples: usize,
) {
    let n_sections = sos.len();
    if n_signals == 0 || n_samples == 0 {
        return;
    }
    if n_sections == 0 {
        out[..n_signals * n_samples].copy_from_slice(&x[..n_signals * n_samples]);
        return;
    }
    let mut sig = 0usize;
    if n_signals >= 8 {
        let mut sec_coeffs = Vec::with_capacity(n_sections * 5);
        for s in sos {
            sec_coeffs.extend_from_slice(&[s[0], s[1], s[2], s[4], s[5]]);
        }
        let mut sec_states = vec![[0.0_f32; 8]; n_sections * 2];
        let mut tile_a = [[0.0_f32; 8]; TILE_BANK];
        let mut tile_b = [[0.0_f32; 8]; TILE_BANK];

        while sig + 8 <= n_signals {
            for s in 0..n_sections {
                for ch in 0..8 {
                    sec_states[s * 2][ch] = zi[((sig + ch) * n_sections + s) * 2];
                    sec_states[s * 2 + 1][ch] = zi[((sig + ch) * n_sections + s) * 2 + 1];
                }
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_BANK);
                for k in 0..len {
                    for ch in 0..8 {
                        tile_a[k][ch] = x[(sig + ch) * n_samples + t + k];
                    }
                }
                let mut src_is_a = true;
                let mut s = 0usize;
                while s + 2 <= n_sections {
                    if src_is_a {
                        sos_cascade2_bank8_f32(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 4],
                            &tile_a[..len],
                            &mut tile_b[..len],
                        );
                    } else {
                        sos_cascade2_bank8_f32(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 4],
                            &tile_b[..len],
                            &mut tile_a[..len],
                        );
                    }
                    src_is_a = !src_is_a;
                    s += 2;
                }
                if s < n_sections {
                    if src_is_a {
                        sos_section_bank8_f32(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 2],
                            &tile_a[..len],
                            &mut tile_b[..len],
                        );
                    } else {
                        sos_section_bank8_f32(
                            &sec_coeffs[s * 5..],
                            &mut sec_states[s * 2..s * 2 + 2],
                            &tile_b[..len],
                            &mut tile_a[..len],
                        );
                    }
                    src_is_a = !src_is_a;
                }
                let res = if src_is_a {
                    &tile_a[..len]
                } else {
                    &tile_b[..len]
                };
                for ch in 0..8 {
                    let dst =
                        &mut out[(sig + ch) * n_samples + t..(sig + ch) * n_samples + t + len];
                    for k in 0..len {
                        dst[k] = res[k][ch];
                    }
                }
                t += len;
            }
            for s in 0..n_sections {
                for ch in 0..8 {
                    zi[((sig + ch) * n_sections + s) * 2] = sec_states[s * 2][ch];
                    zi[((sig + ch) * n_sections + s) * 2 + 1] = sec_states[s * 2 + 1][ch];
                }
            }
            sig += 8;
        }
    }
    while sig < n_signals {
        let xs = &x[sig * n_samples..(sig + 1) * n_samples];
        let ys = &mut out[sig * n_samples..(sig + 1) * n_samples];
        let zs = &mut zi[sig * n_sections * 2..(sig + 1) * n_sections * 2];
        for k in 0..n_samples {
            let mut val = xs[k];
            for s in 0..n_sections {
                let sec = &sos[s];
                let r1 = zs[s * 2];
                let r2 = zs[s * 2 + 1];
                let y = sec[0] * val + r1;
                zs[s * 2] = (sec[1] * val - sec[4] * y) + r2;
                zs[s * 2 + 1] = sec[2] * val - sec[5] * y;
                val = y;
            }
            ys[k] = val;
        }
        sig += 1;
    }
}

/// Compute initial step-response steady-state `zi` for an arbitrary-order filter `(b, a)`,
/// matching `scipy.signal.lfilter_zi`.
pub fn lfilter_zi(b_in: &[f64], a_in: &[f64]) -> Vec<f64> {
    assert!(!b_in.is_empty(), "b must be non-empty");
    assert!(!a_in.is_empty() && a_in[0] != 0.0, "a[0] must be non-zero");
    let n = b_in.len().max(a_in.len());
    let m = n - 1;
    if m == 0 {
        return Vec::new();
    }
    let a0 = a_in[0];
    let mut b = vec![0.0_f64; n];
    let mut a = vec![0.0_f64; n];
    for (dst, &src) in b.iter_mut().zip(b_in.iter()) {
        *dst = src / a0;
    }
    for (dst, &src) in a.iter_mut().zip(a_in.iter()) {
        *dst = src / a0;
    }
    let mut rhs = vec![0.0_f64; m];
    let mut sum_rhs = 0.0_f64;
    let mut sum_a_tail = 0.0_f64;
    for k in 0..m {
        rhs[k] = b[k + 1] - a[k + 1] * b[0];
        sum_rhs += rhs[k];
        sum_a_tail += a[k + 1];
    }
    let mut z = vec![0.0_f64; m];
    z[0] = sum_rhs / (1.0 + sum_a_tail);
    if m > 1 {
        z[m - 1] = rhs[m - 1] - a[m] * z[0];
        for k in (1..m - 1).rev() {
            z[k] = z[k + 1] + rhs[k] - a[k + 1] * z[0];
        }
    }
    z
}

/// Compute initial step-response steady-state `zi` for one biquad `[b0, b1, b2]` / `[a0, a1, a2]`.
pub fn lfilter_zi_biquad(b: [f64; 3], a: [f64; 3]) -> [f64; 2] {
    let a0 = a[0];
    let b0 = b[0] / a0;
    let b1 = b[1] / a0;
    let b2 = b[2] / a0;
    let a1 = a[1] / a0;
    let a2 = a[2] / a0;
    let denom = 1.0 + a1 + a2;
    let rhs0 = b1 - a1 * b0;
    let rhs1 = b2 - a2 * b0;
    let z0 = (rhs0 + rhs1) / denom;
    let z1 = rhs1 - a2 * z0;
    [z0, z1]
}

/// Compute initial state for `sosfilt` matching `scipy.signal.sosfilt_zi`.
pub fn sosfilt_zi(sos: &[[f64; 6]]) -> Vec<[f64; 2]> {
    let mut zi = Vec::with_capacity(sos.len());
    let mut scale = 1.0_f64;
    for sec in sos {
        let b = [sec[0], sec[1], sec[2]];
        let a = [sec[3], sec[4], sec[5]];
        let z = lfilter_zi_biquad(b, a);
        zi.push([scale * z[0], scale * z[1]]);
        let sum_b = b[0] + b[1] + b[2];
        let sum_a = a[0] + a[1] + a[2];
        scale *= sum_b / sum_a;
    }
    zi
}

/// Forward-backward zero-phase SOS filtering (`f64`), matching `scipy.signal.sosfiltfilt`.
pub fn sosfiltfilt_f64_with<F>(
    sos: &[[f64; 6]],
    x: &[f64],
    n_signals: usize,
    n_samples: usize,
    padtype: PadType,
    padlen: Option<usize>,
    mut run_sos: F,
) -> Vec<f64>
where
    F: FnMut(&[[f64; 6]], &[f64], &mut [f64], &mut [f64], usize, usize),
{
    let n_sections = sos.len();
    if n_signals == 0 || n_samples == 0 {
        return Vec::new();
    }
    let zeros_b2 = sos.iter().filter(|s| s[2] == 0.0).count();
    let zeros_a2 = sos.iter().filter(|s| s[5] == 0.0).count();
    let ntaps = 2 * n_sections + 1 - zeros_b2.min(zeros_a2);
    let edge = match padtype {
        PadType::None => 0,
        _ => padlen.unwrap_or(3 * ntaps),
    };
    if edge > 0 {
        assert!(
            n_samples > edge,
            "input length ({n_samples}) must exceed padlen ({edge})"
        );
    }

    let ext_len = n_samples + 2 * edge;
    let mut ext = vec![0.0_f64; n_signals * ext_len];
    for sig in 0..n_signals {
        let src = &x[sig * n_samples..(sig + 1) * n_samples];
        let dst = &mut ext[sig * ext_len..(sig + 1) * ext_len];
        let left_end = src[0];
        let right_end = src[n_samples - 1];
        match padtype {
            PadType::Odd => {
                for k in 0..edge {
                    dst[k] = 2.0 * left_end - src[edge - k];
                }
                dst[edge..edge + n_samples].copy_from_slice(src);
                for k in 0..edge {
                    dst[edge + n_samples + k] = 2.0 * right_end - src[n_samples - 2 - k];
                }
            }
            PadType::Even => {
                for k in 0..edge {
                    dst[k] = src[edge - k];
                }
                dst[edge..edge + n_samples].copy_from_slice(src);
                for k in 0..edge {
                    dst[edge + n_samples + k] = src[n_samples - 2 - k];
                }
            }
            PadType::Constant => {
                dst[..edge].fill(left_end);
                dst[edge..edge + n_samples].copy_from_slice(src);
                dst[edge + n_samples..edge + n_samples + edge].fill(right_end);
            }
            PadType::None => {
                dst.copy_from_slice(src);
            }
        }
    }

    let zi_unit = sosfilt_zi(sos);
    let mut zi = vec![0.0_f64; n_signals * n_sections * 2];
    for sig in 0..n_signals {
        let x0 = ext[sig * ext_len];
        for s in 0..n_sections {
            zi[(sig * n_sections + s) * 2] = zi_unit[s][0] * x0;
            zi[(sig * n_sections + s) * 2 + 1] = zi_unit[s][1] * x0;
        }
    }

    let mut y_fwd = vec![0.0_f64; n_signals * ext_len];
    run_sos(sos, &ext, &mut y_fwd, &mut zi, n_signals, ext_len);

    for sig in 0..n_signals {
        let fwd = &y_fwd[sig * ext_len..(sig + 1) * ext_len];
        let rev = &mut ext[sig * ext_len..(sig + 1) * ext_len];
        for k in 0..ext_len {
            rev[k] = fwd[ext_len - 1 - k];
        }
        let y0 = rev[0];
        for s in 0..n_sections {
            zi[(sig * n_sections + s) * 2] = zi_unit[s][0] * y0;
            zi[(sig * n_sections + s) * 2 + 1] = zi_unit[s][1] * y0;
        }
    }

    run_sos(sos, &ext, &mut y_fwd, &mut zi, n_signals, ext_len);

    let mut out = vec![0.0_f64; n_signals * n_samples];
    for sig in 0..n_signals {
        let back = &y_fwd[sig * ext_len..(sig + 1) * ext_len];
        let dst = &mut out[sig * n_samples..(sig + 1) * n_samples];
        for k in 0..n_samples {
            dst[k] = back[ext_len - 1 - (edge + k)];
        }
    }
    out
}

// ============================================================================
// lfilter (SciPy `_lfilter.cc` DF2T op order, 4-ch f64 & 8-ch f32 SoA banks)
// ============================================================================

/// Pure-Rust DF2T `lfilter` (`f64`).
pub fn lfilter_f64_rust(
    b_in: &[f64],
    a_in: &[f64],
    x: &[f64],
    out: &mut [f64],
    z: &mut [f64],
    n_signals: usize,
    n_samples: usize,
) {
    let len_b = b_in.len().max(a_in.len());
    if n_signals == 0 || n_samples == 0 || len_b == 0 {
        return;
    }
    let a0 = a_in[0];
    let mut b = vec![0.0_f64; len_b];
    let mut a = vec![0.0_f64; len_b];
    for i in 0..b_in.len() {
        b[i] = b_in[i] / a0;
    }
    for i in 0..a_in.len() {
        a[i] = a_in[i] / a0;
    }
    if len_b == 1 {
        let b0 = b[0];
        for (xi, yi) in x[..n_signals * n_samples].iter().zip(out.iter_mut()) {
            *yi = *xi * b0;
        }
        return;
    }
    if len_b == 3 {
        let (b0, b1, b2, a1, a2) = (b[0], b[1], b[2], a[1], a[2]);
        let mut sig = 0usize;
        if sig + 4 <= n_signals {
            let mut tile_in = [[0.0_f64; 4]; TILE_BANK];
            let mut tile_out = [[0.0_f64; 4]; TILE_BANK];
            while sig + 4 <= n_signals {
                let mut s1 = [
                    z[sig * 2],
                    z[(sig + 1) * 2],
                    z[(sig + 2) * 2],
                    z[(sig + 3) * 2],
                ];
                let mut s2 = [
                    z[sig * 2 + 1],
                    z[(sig + 1) * 2 + 1],
                    z[(sig + 2) * 2 + 1],
                    z[(sig + 3) * 2 + 1],
                ];
                let mut t = 0usize;
                while t < n_samples {
                    let len = (n_samples - t).min(TILE_BANK);
                    for k in 0..len {
                        for ch in 0..4 {
                            tile_in[k][ch] = x[(sig + ch) * n_samples + t + k];
                        }
                    }
                    for (xi, yi) in tile_in[..len].iter().zip(tile_out[..len].iter_mut()) {
                        for ch in 0..4 {
                            let xk = xi[ch];
                            let yk = s1[ch] + b0 * xk;
                            s1[ch] = (s2[ch] + b1 * xk) - a1 * yk;
                            s2[ch] = b2 * xk - a2 * yk;
                            yi[ch] = yk;
                        }
                    }
                    for ch in 0..4 {
                        let dst =
                            &mut out[(sig + ch) * n_samples + t..(sig + ch) * n_samples + t + len];
                        for k in 0..len {
                            dst[k] = tile_out[k][ch];
                        }
                    }
                    t += len;
                }
                for ch in 0..4 {
                    z[(sig + ch) * 2] = s1[ch];
                    z[(sig + ch) * 2 + 1] = s2[ch];
                }
                sig += 4;
            }
        }
        while sig < n_signals {
            let xs = &x[sig * n_samples..(sig + 1) * n_samples];
            let ys = &mut out[sig * n_samples..(sig + 1) * n_samples];
            let mut s1 = z[sig * 2];
            let mut s2 = z[sig * 2 + 1];
            for (&xk, y_out) in xs.iter().zip(ys.iter_mut()) {
                let yk = s1 + b0 * xk;
                s1 = (s2 + b1 * xk) - a1 * yk;
                s2 = b2 * xk - a2 * yk;
                *y_out = yk;
            }
            z[sig * 2] = s1;
            z[sig * 2 + 1] = s2;
            sig += 1;
        }
        return;
    }

    let zlen = len_b - 1;
    for sig in 0..n_signals {
        let xs = &x[sig * n_samples..(sig + 1) * n_samples];
        let ys = &mut out[sig * n_samples..(sig + 1) * n_samples];
        let zs = &mut z[sig * zlen..(sig + 1) * zlen];
        for k in 0..n_samples {
            let xk = xs[k];
            let yk = zs[0] + b[0] * xk;
            ys[k] = yk;
            for n in 0..len_b - 2 {
                zs[n] = (zs[n + 1] + xk * b[n + 1]) - yk * a[n + 1];
            }
            zs[len_b - 2] = xk * b[len_b - 1] - yk * a[len_b - 1];
        }
    }
}

/// Pure-Rust DF2T `lfilter` (`f32`).
pub fn lfilter_f32_rust(
    b_in: &[f32],
    a_in: &[f32],
    x: &[f32],
    out: &mut [f32],
    z: &mut [f32],
    n_signals: usize,
    n_samples: usize,
) {
    let len_b = b_in.len().max(a_in.len());
    if n_signals == 0 || n_samples == 0 || len_b == 0 {
        return;
    }
    let a0 = a_in[0];
    let mut b = vec![0.0_f32; len_b];
    let mut a = vec![0.0_f32; len_b];
    for i in 0..b_in.len() {
        b[i] = b_in[i] / a0;
    }
    for i in 0..a_in.len() {
        a[i] = a_in[i] / a0;
    }
    if len_b == 1 {
        let b0 = b[0];
        for (xi, yi) in x[..n_signals * n_samples].iter().zip(out.iter_mut()) {
            *yi = *xi * b0;
        }
        return;
    }
    if len_b == 3 {
        let (b0, b1, b2, a1, a2) = (b[0], b[1], b[2], a[1], a[2]);
        let mut sig = 0usize;
        if n_signals >= 8 {
            let mut tile_in = [[0.0_f32; 8]; TILE_BANK];
            let mut tile_out = [[0.0_f32; 8]; TILE_BANK];
            while sig + 8 <= n_signals {
                let mut s1 = [0.0_f32; 8];
                let mut s2 = [0.0_f32; 8];
                for ch in 0..8 {
                    s1[ch] = z[(sig + ch) * 2];
                    s2[ch] = z[(sig + ch) * 2 + 1];
                }
                let mut t = 0usize;
                while t < n_samples {
                    let len = (n_samples - t).min(TILE_BANK);
                    for k in 0..len {
                        for ch in 0..8 {
                            tile_in[k][ch] = x[(sig + ch) * n_samples + t + k];
                        }
                    }
                    for (xi, yi) in tile_in[..len].iter().zip(tile_out[..len].iter_mut()) {
                        for ch in 0..8 {
                            let xk = xi[ch];
                            let yk = s1[ch] + b0 * xk;
                            s1[ch] = (s2[ch] + b1 * xk) - a1 * yk;
                            s2[ch] = b2 * xk - a2 * yk;
                            yi[ch] = yk;
                        }
                    }
                    for ch in 0..8 {
                        let dst =
                            &mut out[(sig + ch) * n_samples + t..(sig + ch) * n_samples + t + len];
                        for k in 0..len {
                            dst[k] = tile_out[k][ch];
                        }
                    }
                    t += len;
                }
                for ch in 0..8 {
                    z[(sig + ch) * 2] = s1[ch];
                    z[(sig + ch) * 2 + 1] = s2[ch];
                }
                sig += 8;
            }
        }
        while sig < n_signals {
            let xs = &x[sig * n_samples..(sig + 1) * n_samples];
            let ys = &mut out[sig * n_samples..(sig + 1) * n_samples];
            let mut s1 = z[sig * 2];
            let mut s2 = z[sig * 2 + 1];
            for (&xk, y_out) in xs.iter().zip(ys.iter_mut()) {
                let yk = s1 + b0 * xk;
                s1 = (s2 + b1 * xk) - a1 * yk;
                s2 = b2 * xk - a2 * yk;
                *y_out = yk;
            }
            z[sig * 2] = s1;
            z[sig * 2 + 1] = s2;
            sig += 1;
        }
        return;
    }

    let zlen = len_b - 1;
    for sig in 0..n_signals {
        let xs = &x[sig * n_samples..(sig + 1) * n_samples];
        let ys = &mut out[sig * n_samples..(sig + 1) * n_samples];
        let zs = &mut z[sig * zlen..(sig + 1) * zlen];
        for k in 0..n_samples {
            let xk = xs[k];
            let yk = zs[0] + b[0] * xk;
            ys[k] = yk;
            for n in 0..len_b - 2 {
                zs[n] = (zs[n + 1] + xk * b[n + 1]) - yk * a[n + 1];
            }
            zs[len_b - 2] = xk * b[len_b - 1] - yk * a[len_b - 1];
        }
    }
}

// ============================================================================
// Output-vectorized FIR row accumulation (`f64` 4-wide & `f32` 8-wide)
// ============================================================================

#[inline]
fn fir_row_accum_f64_fast(x: &[f64], h: &[f64], out: &mut [f64]) {
    let n_out = out.len();
    let mut j = 0usize;
    while j + 16 <= n_out {
        let mut a0 = [out[j], out[j + 1], out[j + 2], out[j + 3]];
        let mut a1 = [out[j + 4], out[j + 5], out[j + 6], out[j + 7]];
        let mut a2 = [out[j + 8], out[j + 9], out[j + 10], out[j + 11]];
        let mut a3 = [out[j + 12], out[j + 13], out[j + 14], out[j + 15]];
        for (m, &hm) in h.iter().enumerate() {
            let base = j + m;
            let x0 = &x[base..base + 16];
            for l in 0..4 {
                a0[l] += x0[l] * hm;
                a1[l] += x0[4 + l] * hm;
                a2[l] += x0[8 + l] * hm;
                a3[l] += x0[12 + l] * hm;
            }
        }
        out[j..j + 4].copy_from_slice(&a0);
        out[j + 4..j + 8].copy_from_slice(&a1);
        out[j + 8..j + 12].copy_from_slice(&a2);
        out[j + 12..j + 16].copy_from_slice(&a3);
        j += 16;
    }
    while j + 4 <= n_out {
        let mut acc = [out[j], out[j + 1], out[j + 2], out[j + 3]];
        for (m, &hm) in h.iter().enumerate() {
            let base = j + m;
            let xv = [x[base], x[base + 1], x[base + 2], x[base + 3]];
            for l in 0..4 {
                acc[l] += xv[l] * hm;
            }
        }
        out[j..j + 4].copy_from_slice(&acc);
        j += 4;
    }
    while j < n_out {
        let mut acc = out[j];
        for (m, &hm) in h.iter().enumerate() {
            acc += x[j + m] * hm;
        }
        out[j] = acc;
        j += 1;
    }
}

#[inline]
fn fir_row_accum_f32_fast(x: &[f32], h: &[f32], out: &mut [f32]) {
    let n_out = out.len();
    let mut j = 0usize;
    while j + 32 <= n_out {
        let mut a0 = [0.0_f32; 8];
        let mut a1 = [0.0_f32; 8];
        let mut a2 = [0.0_f32; 8];
        let mut a3 = [0.0_f32; 8];
        a0.copy_from_slice(&out[j..j + 8]);
        a1.copy_from_slice(&out[j + 8..j + 16]);
        a2.copy_from_slice(&out[j + 16..j + 24]);
        a3.copy_from_slice(&out[j + 24..j + 32]);
        for (m, &hm) in h.iter().enumerate() {
            let base = j + m;
            let xs = &x[base..base + 32];
            for l in 0..8 {
                a0[l] += xs[l] * hm;
                a1[l] += xs[8 + l] * hm;
                a2[l] += xs[16 + l] * hm;
                a3[l] += xs[24 + l] * hm;
            }
        }
        out[j..j + 8].copy_from_slice(&a0);
        out[j + 8..j + 16].copy_from_slice(&a1);
        out[j + 16..j + 24].copy_from_slice(&a2);
        out[j + 24..j + 32].copy_from_slice(&a3);
        j += 32;
    }
    while j + 8 <= n_out {
        let mut acc = [
            out[j],
            out[j + 1],
            out[j + 2],
            out[j + 3],
            out[j + 4],
            out[j + 5],
            out[j + 6],
            out[j + 7],
        ];
        for (m, &hm) in h.iter().enumerate() {
            let base = j + m;
            let xv = [
                x[base],
                x[base + 1],
                x[base + 2],
                x[base + 3],
                x[base + 4],
                x[base + 5],
                x[base + 6],
                x[base + 7],
            ];
            for l in 0..8 {
                acc[l] += xv[l] * hm;
            }
        }
        out[j..j + 8].copy_from_slice(&acc);
        j += 8;
    }
    while j < n_out {
        let mut acc = out[j];
        for (m, &hm) in h.iter().enumerate() {
            acc += x[j + m] * hm;
        }
        out[j] = acc;
        j += 1;
    }
}

// ============================================================================
// upfirdn & resample_poly (SciPy `_upfirdn_apply.pyx` op order)
// ============================================================================

/// Build SciPy's transposed & flipped polyphase filter bank `[up][h_per_phase]` (`f64`).
pub fn pad_h_scipy_f64(h: &[f64], up: usize) -> (Vec<f64>, usize) {
    let rem = h.len() % up;
    let h_padlen = if rem == 0 {
        h.len()
    } else {
        h.len() + (up - rem)
    };
    let h_per_phase = h_padlen / up;
    let mut h_tf = vec![0.0_f64; up * h_per_phase];
    for p in 0..up {
        for m in 0..h_per_phase {
            let orig = (h_per_phase - 1 - m) * up + p;
            if orig < h.len() {
                h_tf[p * h_per_phase + m] = h[orig];
            }
        }
    }
    (h_tf, h_per_phase)
}

/// Build SciPy's transposed & flipped polyphase filter bank `[up][h_per_phase]` (`f32`).
pub fn pad_h_scipy_f32(h: &[f32], up: usize) -> (Vec<f32>, usize) {
    let rem = h.len() % up;
    let h_padlen = if rem == 0 {
        h.len()
    } else {
        h.len() + (up - rem)
    };
    let h_per_phase = h_padlen / up;
    let mut h_tf = vec![0.0_f32; up * h_per_phase];
    for p in 0..up {
        for m in 0..h_per_phase {
            let orig = (h_per_phase - 1 - m) * up + p;
            if orig < h.len() {
                h_tf[p * h_per_phase + m] = h[orig];
            }
        }
    }
    (h_tf, h_per_phase)
}

/// Output length formula matching `scipy.signal.upfirdn`.
pub fn upfirdn_out_len(len_x: usize, len_h: usize, up: usize, down: usize) -> usize {
    if len_x == 0 {
        return 0;
    }
    (((len_x - 1) * up + len_h) - 1) / down + 1
}

/// Pure-Rust polyphase `upfirdn` (`f64`).
pub fn upfirdn_f64_rust(
    h: &[f64],
    x: &[f64],
    n_signals: usize,
    len_x: usize,
    up: usize,
    down: usize,
) -> Vec<f64> {
    if n_signals == 0 || len_x == 0 || h.is_empty() {
        return Vec::new();
    }
    let (h_tf, h_per_phase) = pad_h_scipy_f64(h, up);
    let len_out = upfirdn_out_len(len_x, h.len(), up, down);
    let pad_left = h_per_phase - 1;
    let max_x_idx = ((len_out - 1) * down) / up;
    let pad_right = max_x_idx.saturating_sub(len_x - 1);
    let stride = pad_left + len_x + pad_right;

    let mut x_pad = vec![0.0_f64; n_signals * stride];
    for s in 0..n_signals {
        x_pad[s * stride + pad_left..s * stride + pad_left + len_x]
            .copy_from_slice(&x[s * len_x..(s + 1) * len_x]);
    }

    let mut out = vec![0.0_f64; n_signals * len_out];
    if up == 1 && down == 1 {
        for s in 0..n_signals {
            let xs = &x_pad[s * stride..(s + 1) * stride];
            let ys = &mut out[s * len_out..(s + 1) * len_out];
            fir_row_accum_f64_fast(xs, &h_tf, ys);
        }
        return out;
    }

    // 4-channel simultaneous rational polyphase FIR
    let mut s = 0usize;
    while s + 4 <= n_signals {
        let xs0 = &x_pad[(s) * stride..(s + 1) * stride];
        let xs1 = &x_pad[(s + 1) * stride..(s + 2) * stride];
        let xs2 = &x_pad[(s + 2) * stride..(s + 3) * stride];
        let xs3 = &x_pad[(s + 3) * stride..(s + 4) * stride];
        let mut x_idx = 0usize;
        let mut t = 0usize;
        for y_idx in 0..len_out {
            let hp = &h_tf[t * h_per_phase..(t + 1) * h_per_phase];
            let off = pad_left + x_idx - (h_per_phase - 1);
            let xp0 = &xs0[off..off + h_per_phase];
            let xp1 = &xs1[off..off + h_per_phase];
            let xp2 = &xs2[off..off + h_per_phase];
            let xp3 = &xs3[off..off + h_per_phase];
            let mut acc0 = 0.0_f64;
            let mut acc1 = 0.0_f64;
            let mut acc2 = 0.0_f64;
            let mut acc3 = 0.0_f64;
            for m in 0..h_per_phase {
                let hm = hp[m];
                acc0 += xp0[m] * hm;
                acc1 += xp1[m] * hm;
                acc2 += xp2[m] * hm;
                acc3 += xp3[m] * hm;
            }
            out[(s) * len_out + y_idx] = acc0;
            out[(s + 1) * len_out + y_idx] = acc1;
            out[(s + 2) * len_out + y_idx] = acc2;
            out[(s + 3) * len_out + y_idx] = acc3;
            t += down;
            x_idx += t / up;
            t %= up;
        }
        s += 4;
    }
    while s < n_signals {
        let xs = &x_pad[s * stride..(s + 1) * stride];
        let ys = &mut out[s * len_out..(s + 1) * len_out];
        let mut x_idx = 0usize;
        let mut t = 0usize;
        for y_slot in ys.iter_mut().take(len_out) {
            let hp = &h_tf[t * h_per_phase..(t + 1) * h_per_phase];
            let xp = &xs[pad_left + x_idx - (h_per_phase - 1)..];
            let mut acc = 0.0_f64;
            for m in 0..h_per_phase {
                acc += xp[m] * hp[m];
            }
            *y_slot = acc;
            t += down;
            x_idx += t / up;
            t %= up;
        }
        s += 1;
    }
    out
}

/// Pure-Rust polyphase `upfirdn` (`f32`).
pub fn upfirdn_f32_rust(
    h: &[f32],
    x: &[f32],
    n_signals: usize,
    len_x: usize,
    up: usize,
    down: usize,
) -> Vec<f32> {
    if n_signals == 0 || len_x == 0 || h.is_empty() {
        return Vec::new();
    }
    let (h_tf, h_per_phase) = pad_h_scipy_f32(h, up);
    let len_out = upfirdn_out_len(len_x, h.len(), up, down);
    let pad_left = h_per_phase - 1;
    let max_x_idx = ((len_out - 1) * down) / up;
    let pad_right = max_x_idx.saturating_sub(len_x - 1);
    let stride = pad_left + len_x + pad_right;

    let mut x_pad = vec![0.0_f32; n_signals * stride];
    for s in 0..n_signals {
        x_pad[s * stride + pad_left..s * stride + pad_left + len_x]
            .copy_from_slice(&x[s * len_x..(s + 1) * len_x]);
    }

    let mut out = vec![0.0_f32; n_signals * len_out];
    if up == 1 && down == 1 {
        for s in 0..n_signals {
            let xs = &x_pad[s * stride..(s + 1) * stride];
            let ys = &mut out[s * len_out..(s + 1) * len_out];
            fir_row_accum_f32_fast(xs, &h_tf, ys);
        }
        return out;
    }

    let mut s = 0usize;
    while s + 4 <= n_signals {
        let xs0 = &x_pad[(s) * stride..(s + 1) * stride];
        let xs1 = &x_pad[(s + 1) * stride..(s + 2) * stride];
        let xs2 = &x_pad[(s + 2) * stride..(s + 3) * stride];
        let xs3 = &x_pad[(s + 3) * stride..(s + 4) * stride];
        let mut x_idx = 0usize;
        let mut t = 0usize;
        for y_idx in 0..len_out {
            let hp = &h_tf[t * h_per_phase..(t + 1) * h_per_phase];
            let off = pad_left + x_idx - (h_per_phase - 1);
            let xp0 = &xs0[off..off + h_per_phase];
            let xp1 = &xs1[off..off + h_per_phase];
            let xp2 = &xs2[off..off + h_per_phase];
            let xp3 = &xs3[off..off + h_per_phase];
            let mut acc0 = 0.0_f32;
            let mut acc1 = 0.0_f32;
            let mut acc2 = 0.0_f32;
            let mut acc3 = 0.0_f32;
            for m in 0..h_per_phase {
                let hm = hp[m];
                acc0 += xp0[m] * hm;
                acc1 += xp1[m] * hm;
                acc2 += xp2[m] * hm;
                acc3 += xp3[m] * hm;
            }
            out[(s) * len_out + y_idx] = acc0;
            out[(s + 1) * len_out + y_idx] = acc1;
            out[(s + 2) * len_out + y_idx] = acc2;
            out[(s + 3) * len_out + y_idx] = acc3;
            t += down;
            x_idx += t / up;
            t %= up;
        }
        s += 4;
    }
    while s < n_signals {
        let xs = &x_pad[s * stride..(s + 1) * stride];
        let ys = &mut out[s * len_out..(s + 1) * len_out];
        let mut x_idx = 0usize;
        let mut t = 0usize;
        for y_slot in ys.iter_mut().take(len_out) {
            let hp = &h_tf[t * h_per_phase..(t + 1) * h_per_phase];
            let xp = &xs[pad_left + x_idx - (h_per_phase - 1)..];
            let mut acc = 0.0_f32;
            for m in 0..h_per_phase {
                acc += xp[m] * hp[m];
            }
            *y_slot = acc;
            t += down;
            x_idx += t / up;
            t %= up;
        }
        s += 1;
    }
    out
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..=32 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Kaiser-windowed sinc lowpass FIR (`firwin(numtaps, cutoff, window=('kaiser', beta))`).
pub fn firwin_kaiser(numtaps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps as f64 - 1.0);
    let denom_i0 = bessel_i0(beta);
    let mut h = Vec::with_capacity(numtaps);
    let mut sum = 0.0_f64;
    for i in 0..numtaps {
        let m = i as f64 - alpha;
        let sinc = if m == 0.0 {
            1.0
        } else {
            let pix = PI * cutoff * m;
            pix.sin() / pix
        };
        let r = if alpha == 0.0 { 0.0 } else { m / alpha };
        let arg = (1.0 - r * r).max(0.0).sqrt();
        let w = bessel_i0(beta * arg) / denom_i0;
        let v = cutoff * sinc * w;
        h.push(v);
        sum += v;
    }
    for v in &mut h {
        *v /= sum;
    }
    h
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Polyphase resampling matching `scipy.signal.resample_poly(x, up, down, axis=-1)` (Kaiser beta=5.0).
pub fn resample_poly_f64_with<F>(
    x: &[f64],
    n_signals: usize,
    n_in: usize,
    up: usize,
    down: usize,
    mut run_upfirdn: F,
) -> (Vec<f64>, usize)
where
    F: FnMut(&[f64], &[f64], usize, usize, usize, usize) -> Vec<f64>,
{
    let g = gcd(up, down);
    let up = up / g;
    let down = down / g;
    if up == 1 && down == 1 {
        return (x[..n_signals * n_in].to_vec(), n_in);
    }
    let n_out = (n_in * up).div_ceil(down);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let mut h = firwin_kaiser(2 * half_len + 1, 1.0 / (max_rate as f64), 5.0);
    for v in &mut h {
        *v *= up as f64;
    }
    let n_pre_pad = down - (half_len % down);
    let mut n_post_pad = 0usize;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    while (h.len() + n_pre_pad + n_post_pad - 1) / down - n_pre_remove
        < n_out - (n_in - 1) * up / down
    {
        n_post_pad += 1;
    }
    let mut h_pad = vec![0.0_f64; n_pre_pad + h.len() + n_post_pad];
    h_pad[n_pre_pad..n_pre_pad + h.len()].copy_from_slice(&h);

    let full = run_upfirdn(&h_pad, x, n_signals, n_in, up, down);
    let full_len = upfirdn_out_len(n_in, h_pad.len(), up, down);
    let mut out = vec![0.0_f64; n_signals * n_out];
    for s in 0..n_signals {
        out[s * n_out..(s + 1) * n_out].copy_from_slice(
            &full[s * full_len + n_pre_remove..s * full_len + n_pre_remove + n_out],
        );
    }
    (out, n_out)
}

// ============================================================================
// convolve2d & correlate2d (Full/Same/Valid × Fill/Symm/Wrap)
// ============================================================================

#[inline]
fn reflect_symm_index(idx: isize, m: usize) -> usize {
    let m2 = (2 * m) as isize;
    let k = if idx >= 0 {
        idx % m2
    } else {
        (-(idx + 1)) % m2
    } as usize;
    if k >= m { 2 * m - k - 1 } else { k }
}

pub(crate) fn conv2d_layout(
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    mode: ConvMode,
    convolve: bool,
) -> (usize, usize, usize, usize, usize, usize) {
    match mode {
        ConvMode::Full => (h + kh - 1, w + kw - 1, kh - 1, kh - 1, kw - 1, kw - 1),
        ConvMode::Same => {
            if convolve {
                let pad_bottom = (kh - 1) / 2;
                let pad_top = kh - 1 - pad_bottom;
                let pad_right = (kw - 1) / 2;
                let pad_left = kw - 1 - pad_right;
                (h, w, pad_top, pad_bottom, pad_left, pad_right)
            } else {
                let pad_top = (kh - 1) / 2;
                let pad_bottom = kh - 1 - pad_top;
                let pad_left = (kw - 1) / 2;
                let pad_right = kw - 1 - pad_left;
                (h, w, pad_top, pad_bottom, pad_left, pad_right)
            }
        }
        ConvMode::Valid => {
            assert!(
                h >= kh && w >= kw,
                "in1 ({h}x{w}) must be at least as large as in2 ({kh}x{kw}) for Valid mode"
            );
            (h - kh + 1, w - kw + 1, 0, 0, 0, 0)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pad_2d<T: Copy>(
    img: &[T],
    h: usize,
    w: usize,
    pad_top: usize,
    pad_bottom: usize,
    pad_left: usize,
    pad_right: usize,
    boundary: ConvBoundary,
    fillvalue: T,
) -> (Vec<T>, usize) {
    let pad_h = h + pad_top + pad_bottom;
    let pad_w = w + pad_left + pad_right;
    if pad_top == 0 && pad_bottom == 0 && pad_left == 0 && pad_right == 0 {
        return (img[..h * w].to_vec(), w);
    }
    match boundary {
        ConvBoundary::Fill => {
            let mut padded = vec![fillvalue; pad_h * pad_w];
            for r in 0..h {
                let src = &img[r * w..(r + 1) * w];
                let dst = &mut padded
                    [(r + pad_top) * pad_w + pad_left..(r + pad_top) * pad_w + pad_left + w];
                dst.copy_from_slice(src);
            }
            (padded, pad_w)
        }
        ConvBoundary::Symm => {
            let mut padded = vec![fillvalue; pad_h * pad_w];
            let col_map: Vec<usize> = (0..pad_w)
                .map(|c| reflect_symm_index(c as isize - pad_left as isize, w))
                .collect();
            for r in 0..pad_h {
                let sr = reflect_symm_index(r as isize - pad_top as isize, h);
                let src_row = &img[sr * w..(sr + 1) * w];
                let dst_row = &mut padded[r * pad_w..(r + 1) * pad_w];
                for (c, &sc) in col_map.iter().enumerate() {
                    dst_row[c] = src_row[sc];
                }
            }
            (padded, pad_w)
        }
        ConvBoundary::Wrap => {
            let mut padded = vec![fillvalue; pad_h * pad_w];
            let col_map: Vec<usize> = (0..pad_w)
                .map(|c| (c as isize - pad_left as isize).rem_euclid(w as isize) as usize)
                .collect();
            for r in 0..pad_h {
                let sr = (r as isize - pad_top as isize).rem_euclid(h as isize) as usize;
                let src_row = &img[sr * w..(sr + 1) * w];
                let dst_row = &mut padded[r * pad_w..(r + 1) * pad_w];
                for (c, &sc) in col_map.iter().enumerate() {
                    dst_row[c] = src_row[sc];
                }
            }
            (padded, pad_w)
        }
    }
}

pub(crate) fn prepare_kernel_2d<T: Copy>(
    ker: &[T],
    kh: usize,
    kw: usize,
    convolve: bool,
) -> Vec<T> {
    if !convolve {
        return ker[..kh * kw].to_vec();
    }
    let mut flipped = Vec::with_capacity(kh * kw);
    for r in 0..kh {
        for c in 0..kw {
            flipped.push(ker[(kh - 1 - r) * kw + (kw - 1 - c)]);
        }
    }
    flipped
}

/// Pure-Rust general 2D direct convolution (`f64`), returning `(data, out_h, out_w)`.
#[allow(clippy::too_many_arguments)]
pub fn convolve2d_f64_rust(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f64,
) -> (Vec<f64>, usize, usize) {
    conv_corr_2d_f64_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue, true)
}

/// Pure-Rust general 2D direct cross-correlation (`f64`), returning `(data, out_h, out_w)`.
#[allow(clippy::too_many_arguments)]
pub fn correlate2d_f64_rust(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f64,
) -> (Vec<f64>, usize, usize) {
    conv_corr_2d_f64_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue, false)
}

#[allow(clippy::too_many_arguments)]
fn conv_corr_2d_f64_rust(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f64,
    convolve: bool,
) -> (Vec<f64>, usize, usize) {
    if h == 0 || w == 0 || kh == 0 || kw == 0 {
        return (Vec::new(), 0, 0);
    }
    let (out_h, out_w, pad_top, pad_bottom, pad_left, pad_right) =
        conv2d_layout(h, w, kh, kw, mode, convolve);
    let k_eff = prepare_kernel_2d(ker, kh, kw, convolve);
    let (padded, pad_w) = pad_2d(
        img, h, w, pad_top, pad_bottom, pad_left, pad_right, boundary, fillvalue,
    );
    let mut out = vec![0.0_f64; out_h * out_w];
    for r in 0..out_h {
        let out_row = &mut out[r * out_w..(r + 1) * out_w];
        for kr in 0..kh {
            let in_row = &padded[(r + kr) * pad_w..(r + kr + 1) * pad_w];
            let k_row = &k_eff[kr * kw..(kr + 1) * kw];
            fir_row_accum_f64_fast(in_row, k_row, out_row);
        }
    }
    (out, out_h, out_w)
}

/// Pure-Rust general 2D direct convolution (`f32`), returning `(data, out_h, out_w)`.
#[allow(clippy::too_many_arguments)]
pub fn convolve2d_f32_rust(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f32,
) -> (Vec<f32>, usize, usize) {
    conv_corr_2d_f32_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue, true)
}

/// Pure-Rust general 2D direct cross-correlation (`f32`), returning `(data, out_h, out_w)`.
#[allow(clippy::too_many_arguments)]
pub fn correlate2d_f32_rust(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f32,
) -> (Vec<f32>, usize, usize) {
    conv_corr_2d_f32_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue, false)
}

#[allow(clippy::too_many_arguments)]
fn conv_corr_2d_f32_rust(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f32,
    convolve: bool,
) -> (Vec<f32>, usize, usize) {
    if h == 0 || w == 0 || kh == 0 || kw == 0 {
        return (Vec::new(), 0, 0);
    }
    let (out_h, out_w, pad_top, pad_bottom, pad_left, pad_right) =
        conv2d_layout(h, w, kh, kw, mode, convolve);
    let k_eff = prepare_kernel_2d(ker, kh, kw, convolve);
    let (padded, pad_w) = pad_2d(
        img, h, w, pad_top, pad_bottom, pad_left, pad_right, boundary, fillvalue,
    );
    let mut out = vec![0.0_f32; out_h * out_w];
    for r in 0..out_h {
        let out_row = &mut out[r * out_w..(r + 1) * out_w];
        for kr in 0..kh {
            let in_row = &padded[(r + kr) * pad_w..(r + kr + 1) * pad_w];
            let k_row = &k_eff[kr * kw..(kr + 1) * kw];
            fir_row_accum_f32_fast(in_row, k_row, out_row);
        }
    }
    (out, out_h, out_w)
}

/// Pure-Rust direct 2D convolution (`mode="same"`, zero-fill boundary, `f64`).
pub fn convolve2d_same_f64_rust(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
) -> Vec<f64> {
    convolve2d_f64_rust(
        img,
        h,
        w,
        ker,
        kh,
        kw,
        ConvMode::Same,
        ConvBoundary::Fill,
        0.0,
    )
    .0
}

/// Pure-Rust direct 2D convolution (`mode="same"`, zero-fill boundary, `f32`).
pub fn convolve2d_same_f32_rust(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
) -> Vec<f32> {
    convolve2d_f32_rust(
        img,
        h,
        w,
        ker,
        kh,
        kw,
        ConvMode::Same,
        ConvBoundary::Fill,
        0.0,
    )
    .0
}
