//! Pure-Rust, zero-dependency, zero-`unsafe` implementation of `scipy.ndimage.vectorized_filter`.
//!
//! Provides 1D and 2D sliding-window filtering with arbitrary user closures, supporting all
//! `NdMode` boundary conditions plus `Valid` (unpadded) mode, custom `footprint` masks, and
//! `origin` offsets matching SciPy 1.18.1.

use crate::ndimage::NdMode;

/// Boundary mode for [`vectorized_filter_1d_f64`] and [`vectorized_filter_2d_f64`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VecFilterMode {
    /// Standard `scipy.ndimage` boundary extension (`reflect`, `constant`, `nearest`, `mirror`, `wrap`).
    Nd(NdMode),
    /// No boundary extension; output shrinks by `window_size - 1` along each axis.
    Valid,
}

#[inline]
fn sample_1d(input: &[f64], idx: isize, mode: NdMode) -> f64 {
    let n = input.len() as isize;
    if idx >= 0 && idx < n {
        return input[idx as usize];
    }
    match mode {
        NdMode::Constant(c) => c,
        NdMode::Nearest => {
            if idx < 0 {
                input[0]
            } else {
                input[(n - 1) as usize]
            }
        }
        NdMode::Wrap => {
            let m = idx.rem_euclid(n);
            input[m as usize]
        }
        NdMode::Reflect => {
            if n == 1 {
                return input[0];
            }
            let p = 2 * n;
            let mut m = idx.rem_euclid(p);
            if m >= n {
                m = p - 1 - m;
            }
            input[m as usize]
        }
        NdMode::Mirror => {
            if n == 1 {
                return input[0];
            }
            let p = 2 * (n - 1);
            let mut m = idx.rem_euclid(p);
            if m >= n {
                m = p - m;
            }
            input[m as usize]
        }
    }
}

/// 1D sliding-window filter matching `scipy.ndimage.vectorized_filter`.
pub fn vectorized_filter_1d_f64<F>(
    input: &[f64],
    size: usize,
    mode: VecFilterMode,
    origin: isize,
    mut func: F,
) -> Vec<f64>
where
    F: FnMut(&[f64]) -> f64,
{
    assert!(size >= 1, "vectorized_filter_1d_f64: size must be >= 1");
    let n = input.len();
    if n == 0 {
        return Vec::new();
    }
    let mut win = vec![0.0_f64; size];
    match mode {
        VecFilterMode::Valid => {
            if n < size {
                return Vec::new();
            }
            let out_len = n - size + 1;
            let mut out = Vec::with_capacity(out_len);
            for i in 0..out_len {
                win.copy_from_slice(&input[i..i + size]);
                out.push(func(&win));
            }
            out
        }
        VecFilterMode::Nd(nd_mode) => {
            let half = (size / 2) as isize;
            let start_off = -half - origin;
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let base = i as isize + start_off;
                for (k, slot) in win.iter_mut().enumerate() {
                    *slot = sample_1d(input, base + k as isize, nd_mode);
                }
                out.push(func(&win));
            }
            out
        }
    }
}

/// 2D sliding-window filter matching `scipy.ndimage.vectorized_filter`.
///
/// When `footprint` is `Some(fp)`, `fp.len()` must equal `size.0 * size.1`, and only elements
/// where `fp[r * size.1 + c]` is `true` are passed to `func` in row-major order.
/// Returns `(output, out_rows, out_cols)`.
#[allow(clippy::too_many_arguments)]
pub fn vectorized_filter_2d_f64<F>(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    mode: VecFilterMode,
    origin: (isize, isize),
    mut func: F,
) -> (Vec<f64>, usize, usize)
where
    F: FnMut(&[f64]) -> f64,
{
    assert_eq!(input.len(), rows * cols);
    let (kr, kc) = size;
    assert!(
        kr >= 1 && kc >= 1,
        "vectorized_filter_2d_f64: size must be >= 1"
    );
    if let Some(fp) = footprint {
        assert_eq!(fp.len(), kr * kc);
    }
    if rows == 0 || cols == 0 {
        return (Vec::new(), 0, 0);
    }

    let active_offsets: Vec<(usize, usize)> = match footprint {
        Some(fp) => {
            let mut offs = Vec::new();
            for r in 0..kr {
                for c in 0..kc {
                    if fp[r * kc + c] {
                        offs.push((r, c));
                    }
                }
            }
            offs
        }
        None => {
            let mut offs = Vec::with_capacity(kr * kc);
            for r in 0..kr {
                for c in 0..kc {
                    offs.push((r, c));
                }
            }
            offs
        }
    };

    let mut win = vec![0.0_f64; active_offsets.len()];

    match mode {
        VecFilterMode::Valid => {
            if rows < kr || cols < kc {
                return (Vec::new(), 0, 0);
            }
            let out_r = rows - kr + 1;
            let out_c = cols - kc + 1;
            let mut out = Vec::with_capacity(out_r * out_c);
            for r in 0..out_r {
                for c in 0..out_c {
                    for (idx, &(dr, dc)) in active_offsets.iter().enumerate() {
                        win[idx] = input[(r + dr) * cols + (c + dc)];
                    }
                    out.push(func(&win));
                }
            }
            (out, out_r, out_c)
        }
        VecFilterMode::Nd(nd_mode) => {
            let r_off = -((kr / 2) as isize) - origin.0;
            let c_off = -((kc / 2) as isize) - origin.1;
            let mut out = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let r_base = r as isize + r_off;
                for c in 0..cols {
                    let c_base = c as isize + c_off;
                    for (idx, &(dr, dc)) in active_offsets.iter().enumerate() {
                        let rr = r_base + dr as isize;
                        let cc = c_base + dc as isize;
                        let val = sample_2d(input, rows, cols, rr, cc, nd_mode);
                        win[idx] = val;
                    }
                    out.push(func(&win));
                }
            }
            (out, rows, cols)
        }
    }
}

#[inline]
fn map_index_1d(idx: isize, n: usize, mode: NdMode) -> Option<usize> {
    let ni = n as isize;
    if idx >= 0 && idx < ni {
        return Some(idx as usize);
    }
    match mode {
        NdMode::Constant(_) => None,
        NdMode::Nearest => Some(if idx < 0 { 0 } else { n - 1 }),
        NdMode::Wrap => Some(idx.rem_euclid(ni) as usize),
        NdMode::Reflect => {
            if n == 1 {
                return Some(0);
            }
            let p = 2 * ni;
            let mut m = idx.rem_euclid(p);
            if m >= ni {
                m = p - 1 - m;
            }
            Some(m as usize)
        }
        NdMode::Mirror => {
            if n == 1 {
                return Some(0);
            }
            let p = 2 * (ni - 1);
            let mut m = idx.rem_euclid(p);
            if m >= ni {
                m = p - m;
            }
            Some(m as usize)
        }
    }
}

#[inline]
fn sample_2d(input: &[f64], rows: usize, cols: usize, r: isize, c: isize, mode: NdMode) -> f64 {
    let (Some(rr), Some(cc)) = (map_index_1d(r, rows, mode), map_index_1d(c, cols, mode)) else {
        return match mode {
            NdMode::Constant(v) => v,
            _ => 0.0,
        };
    };
    input[rr * cols + cc]
}
