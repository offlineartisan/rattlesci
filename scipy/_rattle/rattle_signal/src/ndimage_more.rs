//! Remaining `scipy.ndimage` surface: Gaussian derivatives, affine / rotate / callback geometric
//! transforms, Fourier-domain filters, N-D footprint correlation, rank and generic filters, full
//! binary and greyscale morphology, chamfer / brute-force distance transforms, IFT watershed, and
//! labeled measurements.
//!
//! Semantics follow the SciPy 1.18.1 C and Python sources and are checked against frozen oracle
//! vectors in `tests/w7_ndimage_more_parity.rs`. Images are row-major `rows × cols` slices.
//!
//! Zero external crates, zero `unsafe`. Gaussian derivatives, spline prefilters, coordinate
//! interpolation, flat min/max, median, and the Euclidean distance transform reuse
//! [`crate::ndimage`] and [`crate::ndimage_ext`], so they dispatch to the same proved kernels.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::ndimage::{
    NdMode, Separable, correlate1d_f64, gaussian_kernel1d, map_coordinates_2d_f64,
    separable_sum_2d_into, spline_filter2d_f64, strip_rows,
};
use crate::ndimage_ext::{
    distance_transform_edt_2d, maximum_filter2d_f64, median_filter2d_f64, minimum_filter2d_f64,
};
use crate::rattle_ffi::{
    add_slice_f64, fir_row_accum_f64, gradmag_sq_accum_f64, scale_complex_real_f64, sub_slice_f64,
    sym_pair_mac_f64,
};

// ============================================================================
// Boundary extension helpers
// ============================================================================

/// Source index for a possibly out-of-range `idx`, or `None` where the constant value applies.
fn extend_index(idx: isize, len: usize, mode: NdMode) -> Option<usize> {
    let n = len as isize;
    if (0..n).contains(&idx) {
        return Some(idx as usize);
    }
    if n == 0 {
        return None;
    }
    let mapped = match mode {
        NdMode::Constant(_) => return None,
        NdMode::Nearest => idx.clamp(0, n - 1),
        NdMode::Wrap => idx.rem_euclid(n),
        NdMode::Reflect => {
            let m = idx.rem_euclid(2 * n);
            m.min(2 * n - 1 - m)
        }
        NdMode::Mirror if n == 1 => 0,
        NdMode::Mirror => {
            let period = 2 * n - 2;
            let m = idx.rem_euclid(period);
            m.min(period - m)
        }
    };
    Some(mapped as usize)
}

fn constant_value(mode: NdMode) -> f64 {
    match mode {
        NdMode::Constant(c) => c,
        _ => 0.0,
    }
}

/// An image extended on all four sides so window loops need no boundary checks.
struct Padded {
    data: Vec<f64>,
    width: usize,
}

impl Padded {
    /// Extend `input` by `top` / `left` and enough on the far sides for a `kr × kc` window.
    fn new(
        input: &[f64],
        rows: usize,
        cols: usize,
        (kr, kc): (usize, usize),
        (top, left): (usize, usize),
        mode: NdMode,
    ) -> Self {
        let height = rows + kr - 1;
        let width = cols + kc - 1;
        let col_map: Vec<Option<usize>> = (0..width)
            .map(|c| extend_index(c as isize - left as isize, cols, mode))
            .collect();
        let mut data = vec![constant_value(mode); height * width];
        for (r, dst) in data.chunks_exact_mut(width).enumerate() {
            let Some(sr) = extend_index(r as isize - top as isize, rows, mode) else {
                continue;
            };
            let src = &input[sr * cols..(sr + 1) * cols];
            for (d, m) in dst.iter_mut().zip(&col_map) {
                if let Some(sc) = *m {
                    *d = src[sc];
                }
            }
        }
        Self { data, width }
    }

    /// `len` samples starting at padded coordinates `(r, c)`.
    fn row(&self, r: usize, c: usize, len: usize) -> &[f64] {
        let start = r * self.width + c;
        &self.data[start..start + len]
    }
}

/// Offset of a window's first element before the output pixel, validating SciPy's origin range.
fn window_lead(size: usize, origin: isize) -> usize {
    let lead = (size / 2) as isize + origin;
    assert!(
        size > 0 && lead >= 0 && lead < size as isize,
        "invalid origin {origin} for window size {size}"
    );
    lead as usize
}

fn reversed<T: Copy>(values: &[T]) -> Vec<T> {
    values.iter().rev().copied().collect()
}

// ============================================================================
// 1. Gaussian derivatives
// ============================================================================

/// Correlate the middle axis of an `outer × n × inner` array with an odd-length kernel that is
/// symmetric (`antisymmetric = false`) or antisymmetric, folding pairs outermost-first like
/// `NI_Correlate1D`.
fn correlate_axis(
    input: &[f64],
    (outer, n, inner): (usize, usize, usize),
    weights: &[f64],
    antisymmetric: bool,
    mode: NdMode,
) -> Vec<f64> {
    if inner == 1 {
        return input
            .chunks_exact(n)
            .flat_map(|line| correlate1d_f64(line, weights, mode, 0))
            .collect();
    }
    let radius = weights.len() / 2;
    let const_row = vec![constant_value(mode); inner];
    let mut out = vec![0.0_f64; outer * n * inner];
    for (src, dst) in input
        .chunks_exact(n * inner)
        .zip(out.chunks_exact_mut(n * inner))
    {
        let row = |i: isize| match extend_index(i, n, mode) {
            Some(j) => &src[j * inner..(j + 1) * inner],
            None => &const_row[..],
        };
        for (i, acc) in dst.chunks_exact_mut(inner).enumerate() {
            let i = i as isize;
            for (a, &x) in acc.iter_mut().zip(row(i)) {
                *a = x * weights[radius];
            }
            for (k, &w) in weights[..radius].iter().enumerate() {
                let d = (radius - k) as isize;
                let (lo, hi) = (row(i - d), row(i + d));
                if antisymmetric {
                    for ((a, &l), &h) in acc.iter_mut().zip(lo).zip(hi) {
                        *a += (l - h) * w;
                    }
                } else {
                    sym_pair_mac_f64(lo, hi, w, acc);
                }
            }
        }
    }
    out
}

/// `scipy.ndimage.gaussian_filter` with per-axis derivative orders on a `[d, h, w]` array.
/// Axes with `sigma <= 1e-15` are skipped entirely, including their derivative.
fn gaussian_filter_orders(
    input: &[f64],
    dims: [usize; 3],
    sigmas: [f64; 3],
    orders: [usize; 3],
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    let mut out = input.to_vec();
    for axis in 0..3 {
        let sigma = sigmas[axis];
        if sigma <= 1e-15 {
            continue;
        }
        let radius = (truncate * sigma + 0.5) as usize;
        let mut weights = gaussian_kernel1d(sigma, orders[axis], radius);
        weights.reverse();
        let shape = (
            dims[..axis].iter().product(),
            dims[axis],
            dims[axis + 1..].iter().product(),
        );
        out = correlate_axis(&out, shape, &weights, orders[axis] % 2 == 1, mode);
    }
    out
}

/// Sum over `axes` of the second-order Gaussian derivative along each axis (using proved AVX2 `add_slice_f64`).
fn sum_axis_derivatives(
    input: &[f64],
    dims: [usize; 3],
    sigmas: [f64; 3],
    axes: std::ops::Range<usize>,
    (order, mode, truncate): (usize, NdMode, f64),
    _map: impl Fn(f64) -> f64,
) -> Vec<f64> {
    assert_eq!(input.len(), dims.iter().product::<usize>());
    let mut out = vec![0.0_f64; input.len()];
    if input.is_empty() {
        return out;
    }
    let first = axes.start;
    for axis in axes {
        let mut orders = [0; 3];
        orders[axis] = order;
        let deriv = gaussian_filter_orders(input, dims, sigmas, orders, mode, truncate);
        if axis == first {
            out.copy_from_slice(&deriv);
        } else {
            add_slice_f64(&deriv, &mut out);
        }
    }
    out
}

fn gaussian_gradient_magnitude(
    input: &[f64],
    dims: [usize; 3],
    sigmas: [f64; 3],
    axes: std::ops::Range<usize>,
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    assert_eq!(input.len(), dims.iter().product::<usize>());
    let mut out = vec![0.0_f64; input.len()];
    if input.is_empty() {
        return out;
    }
    for axis in axes {
        let mut orders = [0; 3];
        orders[axis] = 1;
        let deriv = gaussian_filter_orders(input, dims, sigmas, orders, mode, truncate);
        gradmag_sq_accum_f64(&deriv, &mut out);
    }
    for v in &mut out {
        *v = v.sqrt();
    }
    out
}

/// Laplacian of Gaussian on 1D data (`scipy.ndimage.gaussian_laplace`).
pub fn gaussian_laplace_1d_f64(input: &[f64], sigma: f64, mode: NdMode, truncate: f64) -> Vec<f64> {
    let dims = [1, 1, input.len()];
    let params = (2, mode, truncate);
    sum_axis_derivatives(input, dims, [0.0, 0.0, sigma], 2..3, params, |v| v)
}

/// Gaussian weights for the 2D passes that differentiate along each axis in turn: smoothing and
/// derivative weights per axis. An axis with `sigma <= 1e-15` is skipped, including its derivative.
fn derivative_weights(sigmas: [f64; 2], order: usize, truncate: f64) -> [[Option<Vec<f64>>; 2]; 2] {
    sigmas.map(|sigma| {
        [0, order].map(|order| {
            (sigma > 1e-15).then(|| {
                let radius = (truncate * sigma + 0.5) as usize;
                reversed(&gaussian_kernel1d(sigma, order, radius))
            })
        })
    })
}

fn derivative_passes(weights: &[[Option<Vec<f64>>; 2]; 2]) -> [Separable<'_>; 2] {
    [0, 1].map(|axis| Separable {
        axis0: weights[0][usize::from(axis == 0)].as_deref(),
        axis1: weights[1][usize::from(axis == 1)].as_deref(),
    })
}

/// Laplacian of Gaussian on a 2D image (`scipy.ndimage.gaussian_laplace`).
pub fn gaussian_laplace_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    gaussian_laplace_2d_f64_into(
        input, rows, cols, sigma_r, sigma_c, mode, truncate, &mut out,
    );
    out
}

/// [`gaussian_laplace_2d_f64`] into a caller-provided image.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_laplace_2d_f64_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: NdMode,
    truncate: f64,
    out: &mut [f64],
) {
    let weights = derivative_weights([sigma_r, sigma_c], 2, truncate);
    separable_sum_2d_into(input, rows, cols, &derivative_passes(&weights), mode, out);
}

/// Laplacian of Gaussian on a `[d, h, w]` volume (`scipy.ndimage.gaussian_laplace`).
pub fn gaussian_laplace_3d_f64(
    input: &[f64],
    d: usize,
    h: usize,
    w: usize,
    sigmas: [f64; 3],
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    let params = (2, mode, truncate);
    sum_axis_derivatives(input, [d, h, w], sigmas, 0..3, params, |v| v)
}

/// Gaussian gradient magnitude on 1D data (`scipy.ndimage.gaussian_gradient_magnitude`).
pub fn gaussian_gradient_magnitude_1d_f64(
    input: &[f64],
    sigma: f64,
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    let dims = [1, 1, input.len()];
    gaussian_gradient_magnitude(input, dims, [0.0, 0.0, sigma], 2..3, mode, truncate)
}

/// Gaussian gradient magnitude on a 2D image (`scipy.ndimage.gaussian_gradient_magnitude`).
pub fn gaussian_gradient_magnitude_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; input.len()];
    gaussian_gradient_magnitude_2d_f64_into(
        input, rows, cols, sigma_r, sigma_c, mode, truncate, &mut out,
    );
    out
}

/// [`gaussian_gradient_magnitude_2d_f64`] into a caller-provided image.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_gradient_magnitude_2d_f64_into(
    input: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: NdMode,
    truncate: f64,
    out: &mut [f64],
) {
    assert_eq!(input.len(), rows * cols);
    assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let weights = derivative_weights([sigma_r, sigma_c], 1, truncate);
    let step = strip_rows(cols).min(rows);
    let mut mid = vec![0.0_f64; step * cols];
    let mut deriv = vec![0.0_f64; step * cols];
    for (k, dst) in out.chunks_mut(step * cols).enumerate() {
        dst.fill(0.0);
        let deriv = &mut deriv[..dst.len()];
        for pass in derivative_passes(&weights) {
            pass.strip(input, (rows, cols), mode, k * step, &mut mid, deriv);
            gradmag_sq_accum_f64(deriv, dst);
        }
        for v in dst {
            *v = v.sqrt();
        }
    }
}

/// Gaussian gradient magnitude on a `[d, h, w]` volume
/// (`scipy.ndimage.gaussian_gradient_magnitude`).
pub fn gaussian_gradient_magnitude_3d_f64(
    input: &[f64],
    d: usize,
    h: usize,
    w: usize,
    sigmas: [f64; 3],
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    gaussian_gradient_magnitude(input, [d, h, w], sigmas, 0..3, mode, truncate)
}

// ============================================================================
// 2. Geometric transforms
// ============================================================================

/// SciPy's `wrap` coordinate mapping (`map_coordinate`, `NI_EXTEND_WRAP`, period `len - 1`).
fn wrap_coordinate(x: f64, len: usize) -> f64 {
    if len <= 1 {
        return 0.0;
    }
    let period = (len - 1) as f64;
    if x < 0.0 {
        x + period * ((-x / period).trunc() + 1.0)
    } else if x > period {
        x - period * (x / period).trunc()
    } else {
        x
    }
}

/// Spline-sample `input` at the given coordinates with `scipy.ndimage` boundary semantics.
///
/// [`map_coordinates_2d_f64`] already matches SciPy for `Constant`, `Mirror` and `Reflect`. SciPy
/// treats the other two specially: `wrap` maps coordinates with period `len - 1` over *mirror*
/// spline coefficients, and `nearest` edge-pads by 12 before prefiltering and clamps sample indices
/// rather than coordinates.
#[allow(clippy::too_many_arguments)]
fn resample_2d(
    input: &[f64],
    rows: usize,
    cols: usize,
    mut coords_r: Vec<f64>,
    mut coords_c: Vec<f64>,
    order: usize,
    mode: NdMode,
    prefilter: bool,
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    assert!(order <= 5, "spline order must be in 0..=5 (got {order})");
    assert!(
        coords_r.iter().chain(&coords_c).all(|c| c.is_finite()),
        "coordinates must be finite"
    );
    match mode {
        NdMode::Wrap => {
            for (coords, len) in [(&mut coords_r, rows), (&mut coords_c, cols)] {
                for c in coords.iter_mut() {
                    *c = wrap_coordinate(*c, len);
                }
            }
            let mode = NdMode::Mirror;
            map_coordinates_2d_f64(
                input, rows, cols, &coords_r, &coords_c, order, mode, prefilter,
            )
        }
        NdMode::Nearest if order > 1 && !input.is_empty() => {
            const SPLINE_PAD: usize = 12;
            let edge_pad = |src: &[f64], r: usize, c: usize, pad: usize| {
                let window = (2 * pad + 1, 2 * pad + 1);
                Padded::new(src, r, c, window, (pad, pad), NdMode::Nearest).data
            };
            let pre = if prefilter { SPLINE_PAD } else { 0 };
            let (pr, pc) = (rows + 2 * pre, cols + 2 * pre);
            let mut coeffs = edge_pad(input, rows, cols, pre);
            if prefilter {
                coeffs = spline_filter2d_f64(&coeffs, pr, pc, order, NdMode::Reflect);
            }
            // Extend the coefficients far enough that every clamped sample footprint is interior.
            let reach = (order + 1) as f64;
            let margin = 2 * order + 2;
            let (er, ec) = (pr + 2 * margin, pc + 2 * margin);
            let extended = edge_pad(&coeffs, pr, pc, margin);
            for (coords, len) in [(&mut coords_r, pr), (&mut coords_c, pc)] {
                for c in coords.iter_mut() {
                    *c = (*c + pre as f64).clamp(-reach, len as f64 + reach) + margin as f64;
                }
            }
            let mode = NdMode::Mirror;
            map_coordinates_2d_f64(&extended, er, ec, &coords_r, &coords_c, order, mode, false)
        }
        _ => map_coordinates_2d_f64(
            input, rows, cols, &coords_r, &coords_c, order, mode, prefilter,
        ),
    }
}

/// Resample an image through an arbitrary output-to-input coordinate mapping
/// (`scipy.ndimage.geometric_transform`).
///
/// # Panics
/// If `order > 5` or `mapping` returns a non-finite coordinate.
#[allow(clippy::too_many_arguments)]
pub fn geometric_transform_2d_f64<F: Fn(usize, usize) -> (f64, f64)>(
    input: &[f64],
    rows: usize,
    cols: usize,
    mapping: F,
    out_shape: (usize, usize),
    order: usize,
    mode: NdMode,
    prefilter: bool,
) -> Vec<f64> {
    let (out_rows, out_cols) = out_shape;
    let (coords_r, coords_c) = (0..out_rows)
        .flat_map(|r| (0..out_cols).map(move |c| (r, c)))
        .map(|(r, c)| mapping(r, c))
        .unzip();
    resample_2d(
        input, rows, cols, coords_r, coords_c, order, mode, prefilter,
    )
}

/// Affine transform `input[matrix · out + offset]` (`scipy.ndimage.affine_transform`).
/// `out_shape` defaults to the input shape.
#[allow(clippy::too_many_arguments)]
pub fn affine_transform_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    matrix: [[f64; 2]; 2],
    offset: [f64; 2],
    out_shape: Option<(usize, usize)>,
    order: usize,
    mode: NdMode,
    prefilter: bool,
) -> Vec<f64> {
    let mapping = |r: usize, c: usize| {
        let axis = |h: usize| offset[h] + r as f64 * matrix[h][0] + c as f64 * matrix[h][1];
        (axis(0), axis(1))
    };
    let out_shape = out_shape.unwrap_or((rows, cols));
    geometric_transform_2d_f64(
        input, rows, cols, mapping, out_shape, order, mode, prefilter,
    )
}

fn horner(x: f64, coeffs: &[f64]) -> f64 {
    coeffs.iter().fold(0.0, |acc, &c| acc * x + c)
}

/// Cephes `(sindg, cosdg)`: sine and cosine of an angle in degrees, exact at multiples of 90°.
#[allow(clippy::excessive_precision)]
fn sin_cos_deg(angle: f64) -> (f64, f64) {
    const SIN: [f64; 6] = [
        1.58962301572218447952E-10,
        -2.50507477628503540135E-8,
        2.75573136213856773549E-6,
        -1.98412698295895384658E-4,
        8.33333333332211858862E-3,
        -1.66666666666666307295E-1,
    ];
    const COS: [f64; 7] = [
        1.13678171382044553091E-11,
        -2.08758833757683644217E-9,
        2.75573155429816611547E-7,
        -2.48015872936186303776E-5,
        1.38888888888806666760E-3,
        -4.16666666666666348141E-2,
        4.99999999999999999798E-1,
    ];
    const PI180: f64 = 1.74532925199432957692E-2;

    let x = angle.abs();
    if x > 1.0e14 {
        return (0.0, 0.0);
    }
    let mut octants = (x / 45.0).floor();
    let mut j = (octants - (octants / 16.0).floor() * 16.0) as u32;
    if j & 1 == 1 {
        j += 1;
        octants += 1.0;
    }
    j &= 7;
    let z = (x - octants * 45.0) * PI180;
    let zz = z * z;
    let small_sin = z + z * (zz * horner(zz, &SIN));
    let small_cos = 1.0 - zz * horner(zz, &COS);
    let (sin, cos) = match j {
        0 => (small_sin, small_cos),
        2 => (small_cos, -small_sin),
        4 => (-small_sin, -small_cos),
        _ => (-small_cos, small_sin),
    };
    (if angle < 0.0 { -sin } else { sin }, cos)
}

/// Rotate an image by `angle_deg` in its plane (`scipy.ndimage.rotate` with default axes).
/// Returns `(output, out_rows, out_cols)`; with `reshape` the output is sized to hold the whole
/// rotated input.
#[allow(clippy::too_many_arguments)]
pub fn rotate_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    angle_deg: f64,
    reshape: bool,
    order: usize,
    mode: NdMode,
    prefilter: bool,
) -> (Vec<f64>, usize, usize) {
    let (s, c) = sin_cos_deg(angle_deg);
    let matrix = [[c, s], [-s, c]];
    let (iy, ix) = (rows as f64, cols as f64);
    let (out_rows, out_cols) = if reshape {
        let extent = |m: [f64; 2]| {
            let corners = [0.0, m[1] * ix, m[0] * iy, m[0] * iy + m[1] * ix];
            let max = corners.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let min = corners.into_iter().fold(f64::INFINITY, f64::min);
            (max - min + 0.5) as usize
        };
        (extent(matrix[0]), extent(matrix[1]))
    } else {
        (rows, cols)
    };
    let out_center = [(out_rows as f64 - 1.0) / 2.0, (out_cols as f64 - 1.0) / 2.0];
    let in_center = [(iy - 1.0) / 2.0, (ix - 1.0) / 2.0];
    let offset = [0, 1]
        .map(|h| in_center[h] - (matrix[h][0] * out_center[0] + matrix[h][1] * out_center[1]));
    let out_shape = Some((out_rows, out_cols));
    let out = affine_transform_2d_f64(
        input, rows, cols, matrix, offset, out_shape, order, mode, prefilter,
    );
    (out, out_rows, out_cols)
}

// ============================================================================
// 3. Fourier-domain filters
// ============================================================================

/// Per-bin values `f(k, len)` along one axis, where `k` is the signed frequency index and `len` the
/// real-space length. With `n_real` the axis holds the non-negative half of a real FFT.
fn frequency_table(dim: usize, n_real: Option<usize>, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let len = n_real.unwrap_or(dim) as f64;
    (0..dim)
        .map(|i| {
            let negative = n_real.is_none() && i >= dim.div_ceil(2);
            let k = if negative {
                i as f64 - dim as f64
            } else {
                i as f64
            };
            f(k, len)
        })
        .collect()
}

fn gaussian_table(dim: usize, sigma: f64, n_real: Option<usize>) -> Vec<f64> {
    if dim <= 1 {
        return vec![1.0; dim];
    }
    frequency_table(dim, n_real, |k, len| {
        let p = sigma * PI / len;
        let e = -2.0 * p * p * k * k;
        if e.abs() > 50.0 { 0.0 } else { e.exp() }
    })
}

fn uniform_table(dim: usize, size: f64, n_real: Option<usize>) -> Vec<f64> {
    if dim <= 1 {
        return vec![1.0; dim];
    }
    frequency_table(dim, n_real, |k, len| {
        let step = PI * size / len;
        if k == 0.0 {
            1.0
        } else if step > 0.0 {
            (step * k).sin() / (step * k)
        } else {
            0.0
        }
    })
}

/// Multiply a split-complex `row_table.len() × col_table.len()` spectrum by a real gain
/// (dispatches to proved AVX2 `scale_complex_real_f64` per row).
fn apply_spectrum_gain(
    re: &[f64],
    im: &[f64],
    row_table: &[f64],
    col_table: &[f64],
    gain: impl Fn(f64, f64) -> f64,
) -> (Vec<f64>, Vec<f64>) {
    let rows = row_table.len();
    let cols = col_table.len();
    let total = rows * cols;
    assert_eq!(re.len(), total);
    assert_eq!(im.len(), total);
    let mut out_re = vec![0.0_f64; total];
    let mut out_im = vec![0.0_f64; total];
    let mut row_gain = vec![0.0_f64; cols];
    for (r, &rv) in row_table.iter().enumerate() {
        for (c, &cv) in col_table.iter().enumerate() {
            row_gain[c] = gain(rv, cv);
        }
        let off = r * cols;
        scale_complex_real_f64(
            &re[off..off + cols],
            &im[off..off + cols],
            &row_gain,
            &mut out_re[off..off + cols],
            &mut out_im[off..off + cols],
        );
    }
    (out_re, out_im)
}

/// Gaussian low-pass on a 1D spectrum (`scipy.ndimage.fourier_gaussian`).
///
/// `n_real` is the original signal length when the input is a real FFT, `None` for a complex FFT.
pub fn fourier_gaussian_1d_f64(
    re: &[f64],
    im: &[f64],
    sigma: f64,
    n_real: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let table = gaussian_table(re.len(), sigma, n_real);
    apply_spectrum_gain(re, im, &[1.0], &table, |r, c| r * c)
}

/// Gaussian low-pass on a 2D spectrum (`scipy.ndimage.fourier_gaussian`). `n_real` applies to the
/// last axis.
pub fn fourier_gaussian_2d_f64(
    re: &[f64],
    im: &[f64],
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    n_real: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let row_table = gaussian_table(rows, sigma_r, None);
    let col_table = gaussian_table(cols, sigma_c, n_real);
    apply_spectrum_gain(re, im, &row_table, &col_table, |r, c| r * c)
}

/// Box filter on a 1D spectrum (`scipy.ndimage.fourier_uniform`).
pub fn fourier_uniform_1d_f64(
    re: &[f64],
    im: &[f64],
    size: f64,
    n_real: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let table = uniform_table(re.len(), size, n_real);
    apply_spectrum_gain(re, im, &[1.0], &table, |r, c| r * c)
}

/// Box filter on a 2D spectrum (`scipy.ndimage.fourier_uniform`). `n_real` applies to the last axis.
pub fn fourier_uniform_2d_f64(
    re: &[f64],
    im: &[f64],
    rows: usize,
    cols: usize,
    size_r: f64,
    size_c: f64,
    n_real: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let row_table = uniform_table(rows, size_r, None);
    let col_table = uniform_table(cols, size_c, n_real);
    apply_spectrum_gain(re, im, &row_table, &col_table, |r, c| r * c)
}

/// Cephes `J1(x)` for `x > 0`, with the coefficients used by `ni_fourier.c`.
#[allow(clippy::excessive_precision)]
fn bessel_j1(x: f64) -> f64 {
    const RP: [f64; 4] = [
        -8.99971225705559398224E8,
        4.52228297998194034323E11,
        -7.27494245221818276015E13,
        3.68295732863852883286E15,
    ];
    const RQ: [f64; 9] = [
        1.0,
        6.20836478118054335476E2,
        2.56987256757748830383E5,
        8.35146791431949253037E7,
        2.21511595479792499675E10,
        4.74914122079991414898E12,
        7.84369607876235854894E14,
        8.95222336184627338078E16,
        5.32278620332680085395E18,
    ];
    const PP: [f64; 7] = [
        7.62125616208173112003E-4,
        7.31397056940917570436E-2,
        1.12719608129684925192E0,
        5.11207951146807644818E0,
        8.42404590141772420927E0,
        5.21451598682361504063E0,
        1.00000000000000000254E0,
    ];
    const PQ: [f64; 7] = [
        5.71323128072548699714E-4,
        6.88455908754495404082E-2,
        1.10514232634061696926E0,
        5.07386386128601488557E0,
        8.39985554327604159757E0,
        5.20982848682361821619E0,
        9.99999999999999997461E-1,
    ];
    const QP: [f64; 8] = [
        5.10862594750176621635E-2,
        4.98213872951233449420E0,
        7.58238284132545283818E1,
        3.66779609360150777800E2,
        7.10856304998926107277E2,
        5.97489612400613639965E2,
        2.11688757100572135698E2,
        2.52070205858023719784E1,
    ];
    const QQ: [f64; 8] = [
        1.0,
        7.42373277035675149943E1,
        1.05644886038262816351E3,
        4.98641058337653607651E3,
        9.56231892404756170795E3,
        7.99704160447350683650E3,
        2.82619278517639096600E3,
        3.36093607810698293419E2,
    ];
    const Z1: f64 = 1.46819706421238932572E1;
    const Z2: f64 = 4.92184563216946036703E1;
    const THREE_PI_4: f64 = 2.35619449019234492885;
    const SQRT_2_PI: f64 = 0.79788456080286535588;

    if x <= 5.0 {
        let z = x * x;
        return horner(z, &RP) / horner(z, &RQ) * x * (z - Z1) * (z - Z2);
    }
    let w = 5.0 / x;
    let z = w * w;
    let p = horner(z, &PP) / horner(z, &PQ);
    let q = horner(z, &QP) / horner(z, &QQ);
    let (sin, cos) = (x - THREE_PI_4).sin_cos();
    (p * cos - w * q * sin) * SQRT_2_PI / x.sqrt()
}

/// Ellipsoid (disc) filter on a 2D spectrum (`scipy.ndimage.fourier_ellipsoid`): gain
/// `2·J1(ρ)/ρ`. `n_real` applies to the last axis.
pub fn fourier_ellipsoid_2d_f64(
    re: &[f64],
    im: &[f64],
    rows: usize,
    cols: usize,
    size_r: f64,
    size_c: f64,
    n_real: Option<usize>,
) -> (Vec<f64>, Vec<f64>) {
    let table = |dim, size: f64, n| {
        frequency_table(dim, n, |k, len| {
            let v = k * (PI * size / len);
            v * v
        })
    };
    let (row_table, col_table) = (table(rows, size_r, None), table(cols, size_c, n_real));
    apply_spectrum_gain(re, im, &row_table, &col_table, |r, c| {
        let rho = (r + c).sqrt();
        if rho > 0.0 {
            2.0 * bessel_j1(rho) / rho
        } else {
            1.0
        }
    })
}

// ============================================================================
// 4. N-D correlation, rank filters, generic filters
// ============================================================================

/// 2D correlation with an arbitrary `kr × kc` kernel (`scipy.ndimage.correlate`).
/// Bit-exact with SciPy, which drops weights of magnitude at most `f64::EPSILON`.
#[allow(clippy::too_many_arguments)]
pub fn correlate_2d_nd_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    weights: &[f64],
    kr: usize,
    kc: usize,
    mode: NdMode,
    origin: (isize, isize),
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    assert_eq!(weights.len(), kr * kc);
    let lead = (window_lead(kr, origin.0), window_lead(kc, origin.1));
    let mut out = vec![0.0_f64; rows * cols];
    if out.is_empty() {
        return out;
    }
    let padded = Padded::new(input, rows, cols, (kr, kc), lead, mode);
    let row_len = cols + kc - 1;
    let row_dense: Vec<bool> = (0..kr)
        .map(|kr_i| {
            weights[kr_i * kc..(kr_i + 1) * kc]
                .iter()
                .all(|&w| w.abs() > f64::EPSILON)
        })
        .collect();
    for (r, acc) in out.chunks_exact_mut(cols).enumerate() {
        for (kr_i, &is_dense) in row_dense.iter().enumerate() {
            let w_row = &weights[kr_i * kc..(kr_i + 1) * kc];
            if is_dense {
                fir_row_accum_f64(padded.row(r + kr_i, 0, row_len), w_row, acc);
            } else {
                for (c_k, &w) in w_row.iter().enumerate() {
                    if w.abs() > f64::EPSILON {
                        for (a, &x) in acc.iter_mut().zip(padded.row(r + kr_i, c_k, cols)) {
                            *a += w * x;
                        }
                    }
                }
            }
        }
    }
    out
}

/// 2D convolution with an arbitrary `kr × kc` kernel (`scipy.ndimage.convolve`).
#[allow(clippy::too_many_arguments)]
pub fn convolve_2d_nd_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    weights: &[f64],
    kr: usize,
    kc: usize,
    mode: NdMode,
    origin: (isize, isize),
) -> Vec<f64> {
    let flip = |o: isize, k: usize| -o - isize::from(k.is_multiple_of(2));
    let origin = (flip(origin.0, kr), flip(origin.1, kc));
    correlate_2d_nd_f64(input, rows, cols, &reversed(weights), kr, kc, mode, origin)
}

/// Apply `func` to the footprint-selected samples of the window around every pixel.
#[allow(clippy::too_many_arguments)]
fn window_filter_2d(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    mode: NdMode,
    origin: (isize, isize),
    mut func: impl FnMut(&mut [f64]) -> f64,
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    let lead = (window_lead(size.0, origin.0), window_lead(size.1, origin.1));
    let cells = footprint_cells(size, footprint);
    if input.is_empty() {
        return Vec::new();
    }
    let padded = Padded::new(input, rows, cols, size, lead, mode);
    let offsets: Vec<usize> = cells.iter().map(|(r, c)| r * padded.width + c).collect();
    let mut window = vec![0.0_f64; offsets.len()];
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let base = &padded.data[r * padded.width + c..];
            for (w, &o) in window.iter_mut().zip(&offsets) {
                *w = base[o];
            }
            out.push(func(&mut window));
        }
    }
    out
}

/// Window positions selected by `footprint` (all of them when `None`), in row-major order.
fn footprint_cells(size: (usize, usize), footprint: Option<&[bool]>) -> Vec<(usize, usize)> {
    let total = size.0 * size.1;
    if let Some(fp) = footprint {
        assert_eq!(fp.len(), total, "footprint length must equal the window");
    }
    let cells: Vec<_> = (0..total)
        .filter(|&k| footprint.is_none_or(|fp| fp[k]))
        .map(|k| (k / size.1, k % size.1))
        .collect();
    assert!(!cells.is_empty(), "footprint must select at least one cell");
    cells
}

/// 1D rank filter (`scipy.ndimage.rank_filter`). Negative ranks count from the largest.
pub fn rank_filter1d_f64(input: &[f64], rank: isize, size: usize, mode: NdMode) -> Vec<f64> {
    rank_filter2d_f64(input, 1, input.len(), rank, (1, size), mode)
}

/// 2D rank filter over a `size.0 × size.1` box (`scipy.ndimage.rank_filter`).
/// Negative ranks count from the largest.
///
/// # Panics
/// If `rank` is outside `-window..window`, where `window = size.0 * size.1`.
pub fn rank_filter2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    rank: isize,
    size: (usize, usize),
    mode: NdMode,
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    let window = size.0 * size.1;
    let rank = if rank < 0 {
        rank + window as isize
    } else {
        rank
    };
    assert!(
        rank >= 0 && rank < window as isize,
        "rank not within filter footprint size"
    );
    let rank = rank as usize;
    if rank == 0 {
        minimum_filter2d_f64(input, rows, cols, size.0, size.1, mode)
    } else if rank == window - 1 {
        maximum_filter2d_f64(input, rows, cols, size.0, size.1, mode)
    } else if rank == window / 2 {
        median_filter2d_f64(input, rows, cols, size.0, size.1, mode)
    } else {
        window_filter_2d(input, rows, cols, size, None, mode, (0, 0), |w| {
            *w.select_nth_unstable_by(rank, f64::total_cmp).1
        })
    }
}

/// Apply `func` to every length-`size` window of a 1D signal.
///
/// This is `scipy.ndimage.generic_filter` on 1D input. SciPy's `generic_filter1d` instead hands its
/// callback whole lines; a callback that evaluates each window independently gives this result.
pub fn generic_filter1d_f64<F: Fn(&[f64]) -> f64>(
    input: &[f64],
    func: F,
    size: usize,
    mode: NdMode,
    origin: isize,
) -> Vec<f64> {
    let (cols, size, origin) = (input.len(), (1, size), (0, origin));
    window_filter_2d(input, 1, cols, size, None, mode, origin, |w| func(w))
}

/// Apply `func` to the window around every pixel (`scipy.ndimage.generic_filter`).
///
/// `func` receives the samples selected by `footprint` (the whole box when `None`) in row-major
/// order.
#[allow(clippy::too_many_arguments)]
pub fn generic_filter2d_f64<F: Fn(&[f64]) -> f64>(
    input: &[f64],
    rows: usize,
    cols: usize,
    func: F,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    mode: NdMode,
    origin: (isize, isize),
) -> Vec<f64> {
    window_filter_2d(input, rows, cols, size, footprint, mode, origin, |w| {
        func(w)
    })
}

/// Sum of `derivative2(input, rows, cols, axis, mode)` over both axes
/// (`scipy.ndimage.generic_laplace`).
pub fn generic_laplace_2d_f64<F>(
    input: &[f64],
    rows: usize,
    cols: usize,
    derivative2: F,
    mode: NdMode,
) -> Vec<f64>
where
    F: Fn(&[f64], usize, usize, usize, NdMode) -> Vec<f64>,
{
    assert_eq!(input.len(), rows * cols);
    let mut out = derivative2(input, rows, cols, 0, mode);
    let other = derivative2(input, rows, cols, 1, mode);
    assert_eq!(out.len(), other.len());
    for (o, v) in out.iter_mut().zip(other) {
        *o += v;
    }
    out
}

/// Root sum of squares of `derivative(input, rows, cols, axis, mode)` over both axes
/// (`scipy.ndimage.generic_gradient_magnitude`).
pub fn generic_gradient_magnitude_2d_f64<F>(
    input: &[f64],
    rows: usize,
    cols: usize,
    derivative: F,
    mode: NdMode,
) -> Vec<f64>
where
    F: Fn(&[f64], usize, usize, usize, NdMode) -> Vec<f64>,
{
    let squared = |x: &[f64], r: usize, c: usize, axis: usize, m: NdMode| {
        let mut d = derivative(x, r, c, axis, m);
        for v in &mut d {
            *v *= *v;
        }
        d
    };
    let mut out = generic_laplace_2d_f64(input, rows, cols, squared, mode);
    for v in &mut out {
        *v = v.sqrt();
    }
    out
}

// ============================================================================
// 5a. Binary morphology
// ============================================================================

/// A row-major structuring element with its row and column counts.
pub type Structure2d<'a> = (&'a [bool], usize, usize);

/// 3×3 structuring element (`scipy.ndimage.generate_binary_structure(2, connectivity)`):
/// a cross for `connectivity <= 1`, the full square otherwise.
pub fn generate_binary_structure_2d(connectivity: usize) -> Vec<bool> {
    let reach = connectivity.max(1);
    (0..9usize)
        .map(|k| (k / 3).abs_diff(1) + (k % 3).abs_diff(1) <= reach)
        .collect()
}

/// Dilate a structuring element with itself `iterations - 1` times
/// (`scipy.ndimage.iterate_structure`). Returns `(structure, rows, cols)`.
pub fn iterate_structure_2d(
    structure: &[bool],
    sr: usize,
    sc: usize,
    iterations: usize,
) -> (Vec<bool>, usize, usize) {
    assert_eq!(structure.len(), sr * sc);
    assert!(!structure.is_empty(), "structure must not be empty");
    if iterations < 2 {
        return (structure.to_vec(), sr, sc);
    }
    let extra = iterations - 1;
    let (rows, cols) = (sr + extra * (sr - 1), sc + extra * (sc - 1));
    let (top, left) = (extra * (sr / 2), extra * (sc / 2));
    let mut seed = vec![false; rows * cols];
    for (r, src) in structure.chunks_exact(sc).enumerate() {
        let start = (top + r) * cols + left;
        seed[start..start + sc].copy_from_slice(src);
    }
    let element = Some((structure, sr, sc));
    let out = binary_dilation_2d_ext(&seed, rows, cols, element, extra as isize, false, None);
    (out, rows, cols)
}

/// One erosion pass. Pixels outside `region` keep their input value.
fn erode_once(
    input: &[bool],
    rows: usize,
    cols: usize,
    offsets: &[(isize, isize)],
    border: bool,
    region: Option<&[bool]>,
) -> Vec<bool> {
    let mut out = vec![true; rows * cols];
    for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
        for &(dr, dc) in offsets {
            let src = r
                .checked_add_signed(dr)
                .filter(|&sr| sr < rows)
                .map(|sr| &input[sr * cols..(sr + 1) * cols]);
            // Output columns whose sample `c + dc` lies inside the image.
            let start = dc.min(0).unsigned_abs().min(cols);
            let end = cols.saturating_sub(dc.max(0) as usize).max(start);
            match src {
                Some(src) if start < end => {
                    let shift = start.saturating_add_signed(dc);
                    for (d, &s) in dst[start..end].iter_mut().zip(&src[shift..]) {
                        *d &= s;
                    }
                    if !border {
                        dst[..start].fill(false);
                        dst[end..].fill(false);
                    }
                }
                _ if !border => dst.fill(false),
                _ => {}
            }
        }
    }
    if let Some(region) = region {
        for ((d, &inside), &x) in out.iter_mut().zip(region).zip(input) {
            if !inside {
                *d = x;
            }
        }
    }
    out
}

/// 2D binary erosion (`scipy.ndimage.binary_erosion`).
///
/// - `structure`: structuring element, or `None` for the 3×3 cross.
/// - `iterations`: number of passes; values below 1 repeat until nothing changes.
/// - `border_value`: value assumed outside the image.
/// - `region_mask`: when given, only pixels where it is `true` may change (SciPy's `mask`).
///
/// As in SciPy, a structure whose center is unset may never converge when `iterations < 1`.
pub fn binary_erosion_2d_ext(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure: Option<Structure2d<'_>>,
    iterations: isize,
    border_value: bool,
    region_mask: Option<&[bool]>,
) -> Vec<bool> {
    assert_eq!(mask.len(), rows * cols);
    if let Some(region) = region_mask {
        assert_eq!(region.len(), mask.len(), "mask and input must match");
    }
    let cross = generate_binary_structure_2d(1);
    let (element, sr, sc) = structure.unwrap_or((&cross, 3, 3));
    assert_eq!(element.len(), sr * sc);
    assert!(!element.is_empty(), "structure must not be empty");
    if mask.is_empty() {
        return Vec::new();
    }

    let (center_r, center_c) = (sr / 2, sc / 2);
    let offsets: Vec<(isize, isize)> = (0..sr * sc)
        .filter(|&k| element[k])
        .map(|k| {
            (
                (k / sc) as isize - center_r as isize,
                (k % sc) as isize - center_c as isize,
            )
        })
        .collect();
    let pass = |x: &[bool]| erode_once(x, rows, cols, &offsets, border_value, region_mask);

    let mut out = pass(mask);
    if iterations == 1 {
        return out;
    }

    if !element[center_r * sc + center_c] {
        let mut changed = out != mask;
        let mut done = 1;
        while done < iterations || (iterations < 1 && changed) {
            let next = pass(&out);
            changed = next != out;
            out = next;
            done += 1;
        }
        return out;
    }

    // With the center set, erosion is monotone: a pixel can only fall in pass `i` if one of its
    // neighbors fell in pass `i - 1`, so later passes just follow the changed front.
    let mut front: Vec<usize> = (0..out.len()).filter(|&i| out[i] != mask[i]).collect();
    let mut done = 1;
    while !front.is_empty() && (iterations < 1 || done < iterations) {
        let mut next = Vec::new();
        for i in front {
            for &(dr, dc) in &offsets {
                let r = (i / cols).checked_add_signed(-dr).filter(|&r| r < rows);
                let c = (i % cols).checked_add_signed(-dc).filter(|&c| c < cols);
                let (Some(r), Some(c)) = (r, c) else {
                    continue;
                };
                let j = r * cols + c;
                if out[j] && region_mask.is_none_or(|m| m[j]) {
                    out[j] = false;
                    next.push(j);
                }
            }
        }
        front = next;
        done += 1;
    }
    out
}

/// 2D binary dilation (`scipy.ndimage.binary_dilation`). Parameters as in
/// [`binary_erosion_2d_ext`].
pub fn binary_dilation_2d_ext(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure: Option<Structure2d<'_>>,
    iterations: isize,
    border_value: bool,
    region_mask: Option<&[bool]>,
) -> Vec<bool> {
    // Duality: dilation erodes the complement with the reflected element. Reflecting the image
    // instead of the element also yields SciPy's origin shift for even-sized elements.
    let flipped: Vec<bool> = mask.iter().rev().map(|&v| !v).collect();
    let region = region_mask.map(reversed);
    let eroded = binary_erosion_2d_ext(
        &flipped,
        rows,
        cols,
        structure,
        iterations,
        !border_value,
        region.as_deref(),
    );
    eroded.iter().rev().map(|&v| !v).collect()
}

/// Erosion followed by dilation (`scipy.ndimage.binary_opening`). Parameters as in
/// [`binary_erosion_2d_ext`], applied to both steps.
pub fn binary_opening_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure: Option<Structure2d<'_>>,
    iterations: isize,
    border_value: bool,
    region_mask: Option<&[bool]>,
) -> Vec<bool> {
    let (n, b, m) = (iterations, border_value, region_mask);
    let eroded = binary_erosion_2d_ext(mask, rows, cols, structure, n, b, m);
    binary_dilation_2d_ext(&eroded, rows, cols, structure, n, b, m)
}

/// Dilation followed by erosion (`scipy.ndimage.binary_closing`). Parameters as in
/// [`binary_erosion_2d_ext`], applied to both steps.
pub fn binary_closing_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure: Option<Structure2d<'_>>,
    iterations: isize,
    border_value: bool,
    region_mask: Option<&[bool]>,
) -> Vec<bool> {
    let (n, b, m) = (iterations, border_value, region_mask);
    let dilated = binary_dilation_2d_ext(mask, rows, cols, structure, n, b, m);
    binary_erosion_2d_ext(&dilated, rows, cols, structure, n, b, m)
}

/// Dilate `mask` within `region_mask` until stable (`scipy.ndimage.binary_propagation`).
pub fn binary_propagation_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure: Option<Structure2d<'_>>,
    region_mask: Option<&[bool]>,
    border_value: bool,
) -> Vec<bool> {
    binary_dilation_2d_ext(mask, rows, cols, structure, -1, border_value, region_mask)
}

/// Fill background regions not connected to the image border (`scipy.ndimage.binary_fill_holes`).
pub fn binary_fill_holes_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure: Option<Structure2d<'_>>,
) -> Vec<bool> {
    let background: Vec<bool> = mask.iter().map(|&v| !v).collect();
    let seed = vec![false; mask.len()];
    let mut out = binary_propagation_2d(&seed, rows, cols, structure, Some(&background), true);
    for v in &mut out {
        *v = !*v;
    }
    out
}

/// Pixels where `structure1` fits the foreground and `structure2` fits the background
/// (`scipy.ndimage.binary_hit_or_miss`). `structure1` defaults to the 3×3 cross and `structure2` to
/// the complement of `structure1`.
pub fn binary_hit_or_miss_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    structure1: Option<Structure2d<'_>>,
    structure2: Option<Structure2d<'_>>,
) -> Vec<bool> {
    let cross = generate_binary_structure_2d(1);
    let hit = structure1.unwrap_or((&cross, 3, 3));
    let complement: Vec<bool> = hit.0.iter().map(|&v| !v).collect();
    let miss = structure2.unwrap_or((&complement, hit.1, hit.2));
    let background: Vec<bool> = mask.iter().map(|&v| !v).collect();
    let mut out = binary_erosion_2d_ext(mask, rows, cols, Some(hit), 1, false, None);
    let clear = binary_erosion_2d_ext(&background, rows, cols, Some(miss), 1, true, None);
    for (o, c) in out.iter_mut().zip(clear) {
        *o &= c;
    }
    out
}

// ============================================================================
// 5b. Greyscale morphology
// ============================================================================

/// Windowed minimum of `x - structure`, or maximum of `x + structure`, over the footprint.
#[allow(clippy::too_many_arguments)]
fn grey_window_2d(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
    maximum: bool,
) -> Vec<f64> {
    assert_eq!(input.len(), rows * cols);
    let lead = (window_lead(size.0, 0), window_lead(size.1, 0));
    let cells = footprint_cells(size, footprint);
    if structure.is_none() && cells.len() == size.0 * size.1 {
        return if maximum {
            maximum_filter2d_f64(input, rows, cols, size.0, size.1, mode)
        } else {
            minimum_filter2d_f64(input, rows, cols, size.0, size.1, mode)
        };
    }
    if let Some(s) = structure {
        assert_eq!(s.len(), size.0 * size.1, "structure must match the window");
    }
    if input.is_empty() {
        return Vec::new();
    }
    let padded = Padded::new(input, rows, cols, size, lead, mode);
    let initial = if maximum {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let mut out = vec![initial; rows * cols];
    for (r, acc) in out.chunks_exact_mut(cols).enumerate() {
        for &(kr, kc) in &cells {
            let height = structure.map_or(0.0, |s| s[kr * size.1 + kc]);
            let samples = padded.row(r + kr, kc, cols);
            if maximum {
                for (a, &x) in acc.iter_mut().zip(samples) {
                    let v = x + height;
                    *a = if v > *a { v } else { *a };
                }
            } else {
                for (a, &x) in acc.iter_mut().zip(samples) {
                    let v = x - height;
                    *a = if v < *a { v } else { *a };
                }
            }
        }
    }
    out
}

/// Greyscale erosion of a 2D image (`scipy.ndimage.grey_erosion`).
///
/// `size` is the window shape and the shape of `footprint` and `structure` when given. A flat
/// `footprint` selects window cells; a non-flat `structure` is subtracted before taking the minimum.
pub fn grey_erosion_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    grey_window_2d(input, rows, cols, size, footprint, structure, mode, false)
}

/// Greyscale dilation of a 2D image (`scipy.ndimage.grey_dilation`). Parameters as in
/// [`grey_erosion_2d_f64`]; the footprint and structure are reflected and the structure is added
/// before taking the maximum.
pub fn grey_dilation_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    // Reflecting the image rather than the window also produces SciPy's origin shift for even
    // sizes, and lets flat boxes use the O(1)-per-pixel maximum filter.
    let flipped = reversed(input);
    let mut out = grey_window_2d(&flipped, rows, cols, size, footprint, structure, mode, true);
    out.reverse();
    out
}

/// Greyscale erosion of a 1D signal (`scipy.ndimage.grey_erosion`). Parameters as in
/// [`grey_erosion_2d_f64`].
pub fn grey_erosion_1d_f64(
    input: &[f64],
    size: usize,
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    grey_erosion_2d_f64(input, 1, input.len(), (1, size), footprint, structure, mode)
}

/// Greyscale dilation of a 1D signal (`scipy.ndimage.grey_dilation`). Parameters as in
/// [`grey_dilation_2d_f64`].
pub fn grey_dilation_1d_f64(
    input: &[f64],
    size: usize,
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    grey_dilation_2d_f64(input, 1, input.len(), (1, size), footprint, structure, mode)
}

/// Erosion followed by dilation (`scipy.ndimage.grey_opening`). Parameters as in
/// [`grey_erosion_2d_f64`].
pub fn grey_opening_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    let eroded = grey_erosion_2d_f64(input, rows, cols, size, footprint, structure, mode);
    grey_dilation_2d_f64(&eroded, rows, cols, size, footprint, structure, mode)
}

/// Dilation followed by erosion (`scipy.ndimage.grey_closing`). Parameters as in
/// [`grey_erosion_2d_f64`].
pub fn grey_closing_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    let dilated = grey_dilation_2d_f64(input, rows, cols, size, footprint, structure, mode);
    grey_erosion_2d_f64(&dilated, rows, cols, size, footprint, structure, mode)
}

/// Input minus its opening (`scipy.ndimage.white_tophat`). Parameters as in
/// [`grey_erosion_2d_f64`].
pub fn white_tophat_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    let opened = grey_opening_2d_f64(input, rows, cols, size, footprint, structure, mode);
    let mut out = vec![0.0_f64; input.len()];
    sub_slice_f64(input, &opened, &mut out);
    out
}

/// Closing minus the input (`scipy.ndimage.black_tophat`). Parameters as in
/// [`grey_erosion_2d_f64`].
pub fn black_tophat_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    let closed = grey_closing_2d_f64(input, rows, cols, size, footprint, structure, mode);
    let mut out = vec![0.0_f64; input.len()];
    sub_slice_f64(&closed, input, &mut out);
    out
}

/// Dilation minus erosion (`scipy.ndimage.morphological_gradient`). Parameters as in
/// [`grey_erosion_2d_f64`].
pub fn morphological_gradient_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    let dilated = grey_dilation_2d_f64(input, rows, cols, size, footprint, structure, mode);
    let eroded = grey_erosion_2d_f64(input, rows, cols, size, footprint, structure, mode);
    let mut out = vec![0.0_f64; input.len()];
    sub_slice_f64(&dilated, &eroded, &mut out);
    out
}

/// Dilation plus erosion minus twice the input (`scipy.ndimage.morphological_laplace`). Parameters
/// as in [`grey_erosion_2d_f64`].
pub fn morphological_laplace_2d_f64(
    input: &[f64],
    rows: usize,
    cols: usize,
    size: (usize, usize),
    footprint: Option<&[bool]>,
    structure: Option<&[f64]>,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = grey_dilation_2d_f64(input, rows, cols, size, footprint, structure, mode);
    let eroded = grey_erosion_2d_f64(input, rows, cols, size, footprint, structure, mode);
    for ((o, e), &x) in out.iter_mut().zip(eroded).zip(input) {
        *o = *o + e - x - x;
    }
    out
}

// ============================================================================
// 5c. Distance transforms & watershed
// ============================================================================

/// Distance metric for [`distance_transform_cdt_2d`] and [`distance_transform_bf_2d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DistMetric {
    /// City-block distance `|dr| + |dc|`.
    Taxicab,
    /// `max(|dr|, |dc|)`.
    Chessboard,
    /// `sqrt(dr² + dc²)`.
    Euclidean,
}

/// Two-pass chamfer distance to the nearest `false` pixel (`scipy.ndimage.distance_transform_cdt`).
///
/// If the image has no `false` pixel every distance is `u32::MAX`, the bit pattern of SciPy's `-1`.
///
/// # Panics
/// For [`DistMetric::Euclidean`], which SciPy's chamfer transform does not support either.
pub fn distance_transform_cdt_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    metric: DistMetric,
) -> Vec<u32> {
    assert_eq!(mask.len(), rows * cols);
    let diagonal = match metric {
        DistMetric::Taxicab => false,
        DistMetric::Chessboard => true,
        DistMetric::Euclidean => panic!("distance_transform_cdt_2d: metric must be a chamfer"),
    };
    let mut dist: Vec<u32> = mask.iter().map(|&m| if m { u32::MAX } else { 0 }).collect();
    // The second pass is the first one on the image rotated by 180°.
    for _ in 0..2 {
        for i in 0..dist.len() {
            let (r, c) = (i / cols, i % cols);
            let mut best = dist[i];
            let mut relax = |j: usize| best = best.min(dist[j].saturating_add(1));
            if c > 0 {
                relax(i - 1);
            }
            if r > 0 {
                relax(i - cols);
                if diagonal && c > 0 {
                    relax(i - cols - 1);
                }
                if diagonal && c + 1 < cols {
                    relax(i - cols + 1);
                }
            }
            dist[i] = best;
        }
        dist.reverse();
    }
    dist
}

/// Exact distance to the nearest `false` pixel (`scipy.ndimage.distance_transform_bf`).
///
/// Returns SciPy's brute-force values from linear-time transforms. If the image has no `false` pixel
/// every distance is SciPy's sentinel: `sqrt(f64::MAX)` for Euclidean, `u32::MAX` otherwise.
pub fn distance_transform_bf_2d(
    mask: &[bool],
    rows: usize,
    cols: usize,
    metric: DistMetric,
) -> Vec<f64> {
    if metric == DistMetric::Euclidean {
        if mask.iter().all(|&m| m) {
            return vec![f64::MAX.sqrt(); mask.len()];
        }
        return distance_transform_edt_2d(mask, rows, cols);
    }
    distance_transform_cdt_2d(mask, rows, cols, metric)
        .into_iter()
        .map(f64::from)
        .collect()
}

/// Intrusive doubly linked bucket queue, one list per cost, as used by `NI_WatershedIFT`.
struct BucketQueue {
    first: Vec<Option<usize>>,
    last: Vec<Option<usize>>,
    next: Vec<Option<usize>>,
    prev: Vec<Option<usize>>,
}

impl BucketQueue {
    fn push_front(&mut self, cost: usize, node: usize) {
        self.next[node] = self.first[cost];
        self.prev[node] = None;
        if let Some(f) = self.first[cost] {
            self.prev[f] = Some(node);
        }
        self.first[cost] = Some(node);
        if self.last[cost].is_none() {
            self.last[cost] = Some(node);
        }
    }

    fn push_back(&mut self, cost: usize, node: usize) {
        self.prev[node] = self.last[cost];
        self.next[node] = None;
        if let Some(l) = self.last[cost] {
            self.next[l] = Some(node);
        }
        self.last[cost] = Some(node);
        if self.first[cost].is_none() {
            self.first[cost] = Some(node);
        }
    }

    /// Dequeue the head. Like SciPy, this leaves `last` untouched.
    fn pop_front(&mut self, cost: usize) -> Option<usize> {
        let node = self.first[cost]?;
        self.first[cost] = self.next[node];
        if let Some(f) = self.first[cost] {
            self.prev[f] = None;
        }
        self.prev[node] = None;
        self.next[node] = None;
        Some(node)
    }

    /// Unlink a queued node. Like SciPy, a node that is alone in its list is not removed.
    fn unlink(&mut self, cost: usize, node: usize) {
        let (prev, next) = (self.prev[node], self.next[node]);
        if prev.is_none() && next.is_none() {
            return;
        }
        if self.first[cost] == Some(node) {
            self.first[cost] = next;
        }
        if self.last[cost] == Some(node) {
            self.last[cost] = prev;
        }
        if let Some(p) = prev {
            self.next[p] = next;
        }
        if let Some(n) = next {
            self.prev[n] = prev;
        }
    }
}

/// Watershed from markers by image foresting transform (`scipy.ndimage.watershed_ift`).
///
/// Positive markers are objects and negative ones background, which is processed last; zero is
/// unlabeled. `full_8conn` selects 8-connectivity instead of the default 4-connectivity.
///
/// Reproduces SciPy's output exactly, including two quirks of its C implementation: horizontal
/// neighbors are found by raster index, so floods continue from the end of one row to the start of
/// the next, and bucket-queue tails can go stale, which affects tie-breaking.
pub fn watershed_ift_2d(
    input: &[u8],
    markers: &[i32],
    rows: usize,
    cols: usize,
    full_8conn: bool,
) -> Vec<i32> {
    let total = rows * cols;
    assert_eq!(input.len(), total);
    assert_eq!(markers.len(), total);
    let mut labels = markers.to_vec();
    let Some(max_value) = input.iter().copied().max().map(usize::from) else {
        return labels;
    };

    let mut cost = vec![max_value + 1; total];
    let mut done = vec![false; total];
    let mut queue = BucketQueue {
        first: vec![None; max_value + 1],
        last: vec![None; max_value + 1],
        next: vec![None; total],
        prev: vec![None; total],
    };
    for (i, &label) in markers.iter().enumerate() {
        if label != 0 {
            cost[i] = 0;
            if label > 0 {
                queue.push_front(0, i);
            } else {
                queue.push_back(0, i);
            }
        }
    }

    let reach = if full_8conn { 2 } else { 1 };
    let steps: Vec<isize> = (-1..=1_isize)
        .flat_map(|dr| (-1..=1_isize).map(move |dc| (dr, dc)))
        .filter(|(dr, dc)| dr.abs() + dc.abs() <= reach)
        .map(|(dr, dc)| dr * cols as isize + dc)
        .filter(|&step| step != 0)
        .collect();

    for level in 0..=max_value {
        while let Some(v) = queue.pop_front(level) {
            done[v] = true;
            for &step in &steps {
                let Some(p) = v.checked_add_signed(step).filter(|&p| p < total) else {
                    continue;
                };
                if done[p] {
                    continue;
                }
                let path_cost = cost[v].max(usize::from(input[p].abs_diff(input[v])));
                if path_cost < cost[p] {
                    queue.unlink(cost[p], p);
                    cost[p] = path_cost;
                    labels[p] = labels[v];
                    if labels[p] < 0 {
                        queue.push_back(path_cost, p);
                    } else {
                        queue.push_front(path_cost, p);
                    }
                }
            }
        }
    }
    labels
}

// ============================================================================
// 6. Labeled measurements & reductions
// ============================================================================

/// Half-open bounding box `row_start..row_end × col_start..col_end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundingBox2d {
    /// First row.
    pub row_start: usize,
    /// One past the last row.
    pub row_end: usize,
    /// First column.
    pub col_start: usize,
    /// One past the last column.
    pub col_end: usize,
}

/// Bounding boxes of labels `1..=max` (`scipy.ndimage.find_objects`). Entry `i` describes label
/// `i + 1` and is `None` if that label does not occur.
pub fn find_objects_2d(labels: &[u32], rows: usize, cols: usize) -> Vec<Option<BoundingBox2d>> {
    assert_eq!(labels.len(), rows * cols);
    let count = labels.iter().copied().max().unwrap_or(0) as usize;
    let mut boxes: Vec<Option<BoundingBox2d>> = vec![None; count];
    for (i, &label) in labels.iter().enumerate() {
        if label == 0 {
            continue;
        }
        let (r, c) = (i / cols, i % cols);
        let b = boxes[label as usize - 1].get_or_insert(BoundingBox2d {
            row_start: r,
            row_end: r + 1,
            col_start: c,
            col_end: c + 1,
        });
        b.row_end = r + 1;
        b.col_start = b.col_start.min(c);
        b.col_end = b.col_end.max(c + 1);
    }
    boxes
}

/// Maps label values to dense slots, one per distinct entry of an index list.
struct LabelSlots {
    /// Distinct requested labels, ascending.
    unique: Vec<u32>,
    /// Direct table for small labels (`u32::MAX` = not requested); empty when labels are sparse.
    table: Vec<u32>,
}

impl LabelSlots {
    fn new(index: &[u32], pixels: usize) -> Self {
        let mut unique = index.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let mut table = Vec::new();
        if let Some(&max) = unique.last()
            && max as usize <= pixels.max(1024)
        {
            table = vec![u32::MAX; max as usize + 1];
            for (slot, &label) in unique.iter().enumerate() {
                table[label as usize] = slot as u32;
            }
        }
        Self { unique, table }
    }

    fn get(&self, label: u32) -> Option<usize> {
        if self.table.is_empty() {
            return self.unique.binary_search(&label).ok();
        }
        let slot = *self.table.get(label as usize)?;
        (slot != u32::MAX).then_some(slot as usize)
    }

    /// Fold every pixel into its label's accumulator, then read one result per `index` entry.
    fn reduce<A: Clone, T>(
        labels: &[u32],
        index: &[u32],
        init: A,
        mut fold: impl FnMut(&mut A, usize),
        finish: impl Fn(&A) -> T,
    ) -> Vec<T> {
        let slots = Self::new(index, labels.len());
        let mut acc = vec![init; slots.unique.len()];
        for (i, &label) in labels.iter().enumerate() {
            if let Some(s) = slots.get(label) {
                fold(&mut acc[s], i);
            }
        }
        index
            .iter()
            .map(|&label| finish(&acc[slots.get(label).expect("label was indexed")]))
            .collect()
    }
}

/// Sum per label (`scipy.ndimage.sum_labels`); 0 for labels that do not occur.
pub fn sum_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    assert_eq!(input.len(), labels.len());
    LabelSlots::reduce(labels, index, 0.0, |s, i| *s += input[i], |&s| s)
}

/// Pixel count per label, as `f64`.
fn count_labels(labels: &[u32], index: &[u32]) -> Vec<f64> {
    LabelSlots::reduce(labels, index, 0u64, |n, _| *n += 1, |&n| n as f64)
}

/// Mean per label (`scipy.ndimage.mean`); NaN for labels that do not occur.
pub fn mean_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    let sums = sum_labels_f64(input, labels, index);
    sums.iter()
        .zip(count_labels(labels, index))
        .map(|(s, n)| s / n)
        .collect()
}

/// Population variance per label (`scipy.ndimage.variance`); NaN for labels that do not occur.
pub fn variance_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    let slots = LabelSlots::new(index, labels.len());
    let means = mean_labels_f64(input, labels, &slots.unique);
    let deviations: Vec<f64> = input
        .iter()
        .zip(labels)
        .map(|(&x, &label)| {
            slots.get(label).map_or(0.0, |s| {
                let d = x - means[s];
                d * d
            })
        })
        .collect();
    mean_labels_f64(&deviations, labels, index)
}

/// Population standard deviation per label (`scipy.ndimage.standard_deviation`); NaN for labels
/// that do not occur.
pub fn standard_deviation_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    let mut out = variance_labels_f64(input, labels, index);
    for v in &mut out {
        *v = v.sqrt();
    }
    out
}

/// Centers of mass `(row, col)` per label (`scipy.ndimage.center_of_mass`); NaN for labels that do
/// not occur.
pub fn center_of_mass_2d(
    input: &[f64],
    labels: &[u32],
    index: &[u32],
    rows: usize,
    cols: usize,
) -> Vec<(f64, f64)> {
    assert_eq!(input.len(), rows * cols);
    let moment = |coord: &dyn Fn(usize) -> usize| {
        let weighted: Vec<f64> = input
            .iter()
            .enumerate()
            .map(|(i, &x)| x * coord(i) as f64)
            .collect();
        sum_labels_f64(&weighted, labels, index)
    };
    let mass = sum_labels_f64(input, labels, index);
    moment(&|i| i / cols)
        .into_iter()
        .zip(moment(&|i| i % cols))
        .zip(mass)
        .map(|((r, c), m)| (r / m, c / m))
        .collect()
}

/// Minima, maxima, and their raster positions per label.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtremaResult {
    /// Minimum of each requested label.
    pub mins: Vec<f64>,
    /// Maximum of each requested label.
    pub maxs: Vec<f64>,
    /// Flat row-major position of each minimum.
    pub min_pos: Vec<usize>,
    /// Flat row-major position of each maximum.
    pub max_pos: Vec<usize>,
}

/// Extrema and their positions per label (`scipy.ndimage.extrema`).
///
/// Ties resolve to the first occurrence in raster order, as SciPy does for a scalar `index`. (With
/// an array `index` SciPy's choice among ties depends on an unstable sort.) Labels that do not occur
/// give zero values and positions. NaN samples are ignored unless they come first.
pub fn extrema_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> ExtremaResult {
    assert_eq!(input.len(), labels.len());
    let found = LabelSlots::reduce(
        labels,
        index,
        None,
        |acc: &mut Option<(usize, usize)>, i| {
            let (lo, hi) = acc.get_or_insert((i, i));
            if input[i] < input[*lo] {
                *lo = i;
            }
            if input[i] > input[*hi] {
                *hi = i;
            }
        },
        |acc| *acc,
    );
    let value = |i: Option<usize>| i.map_or(0.0, |i| input[i]);
    let lo = || found.iter().map(|f| f.map(|p| p.0));
    let hi = || found.iter().map(|f| f.map(|p| p.1));
    ExtremaResult {
        mins: lo().map(value).collect(),
        maxs: hi().map(value).collect(),
        min_pos: lo().map(Option::unwrap_or_default).collect(),
        max_pos: hi().map(Option::unwrap_or_default).collect(),
    }
}

/// Minimum per label (`scipy.ndimage.minimum`); 0 for labels that do not occur.
pub fn minimum_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    extrema_labels_f64(input, labels, index).mins
}

/// Maximum per label (`scipy.ndimage.maximum`); 0 for labels that do not occur.
pub fn maximum_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    extrema_labels_f64(input, labels, index).maxs
}

/// Samples of each requested label in raster order.
fn group_by_label(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<Vec<f64>> {
    assert_eq!(input.len(), labels.len());
    LabelSlots::reduce(
        labels,
        index,
        Vec::new(),
        |group: &mut Vec<f64>, i| group.push(input[i]),
        Vec::clone,
    )
}

/// Median per label (`scipy.ndimage.median`), averaging the middle pair for even counts.
///
/// For a label that does not occur, SciPy returns the minimum over the smallest label present in
/// `labels`; this does the same.
pub fn median_labels_f64(input: &[f64], labels: &[u32], index: &[u32]) -> Vec<f64> {
    let absent = labels.iter().min().map_or(0.0, |&smallest| {
        minimum_labels_f64(input, labels, &[smallest])[0]
    });
    labeled_comprehension_f64(
        input,
        labels,
        index,
        |group| {
            let mut sorted = group.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            let step = (sorted.len() - 1) / 2;
            (sorted[step] + sorted[sorted.len() - 1 - step]) / 2.0
        },
        absent,
    )
}

/// Apply `func` to the samples of each label in raster order
/// (`scipy.ndimage.labeled_comprehension`), giving `default` for labels that do not occur.
pub fn labeled_comprehension_f64<F: Fn(&[f64]) -> f64>(
    input: &[f64],
    labels: &[u32],
    index: &[u32],
    func: F,
    default: f64,
) -> Vec<f64> {
    group_by_label(input, labels, index)
        .iter()
        .map(|group| {
            if group.is_empty() {
                default
            } else {
                func(group)
            }
        })
        .collect()
}

/// Histogram with `bins` equal bins over `[min, max]` (`scipy.ndimage.histogram`).
///
/// - no `labels`: one histogram of all samples;
/// - `labels` only: one histogram of samples with a nonzero label;
/// - `labels` and `index`: one histogram per entry, empty (SciPy's `None`) if the label is absent.
///
/// # Panics
/// If `index` is given without `labels`, or `min > max`.
pub fn histogram_labels_f64(
    input: &[f64],
    min: f64,
    max: f64,
    bins: usize,
    labels: Option<&[u32]>,
    index: Option<&[u32]>,
) -> Vec<Vec<u64>> {
    assert!(min <= max, "histogram range must be increasing");
    // `numpy.linspace(min, max, bins + 1)`.
    let step = (max - min) / bins as f64;
    let mut edges: Vec<f64> = (0..=bins).map(|i| i as f64 * step + min).collect();
    edges[bins] = max;
    let histogram = |samples: &mut dyn Iterator<Item = f64>| {
        let mut counts = vec![0u64; bins];
        for x in samples {
            if bins > 0 && x >= min && x <= max {
                let above = edges.partition_point(|&e| e <= x);
                counts[above.min(bins) - 1] += 1;
            }
        }
        counts
    };
    match (labels, index) {
        (None, None) => vec![histogram(&mut input.iter().copied())],
        (None, Some(_)) => panic!("index without defined labels"),
        (Some(labels), None) => {
            assert_eq!(input.len(), labels.len());
            let labeled = input.iter().zip(labels).filter(|(_, l)| **l > 0);
            vec![histogram(&mut labeled.map(|(x, _)| *x))]
        }
        (Some(labels), Some(index)) => group_by_label(input, labels, index)
            .into_iter()
            .map(|group| {
                if group.is_empty() {
                    Vec::new()
                } else {
                    histogram(&mut group.into_iter())
                }
            })
            .collect(),
    }
}

/// `(row, col)` positions of every distinct value in raster order (`scipy.ndimage.value_indices`).
pub fn value_indices_2d(
    arr: &[i32],
    rows: usize,
    cols: usize,
) -> BTreeMap<i32, Vec<(usize, usize)>> {
    assert_eq!(arr.len(), rows * cols);
    let mut out: BTreeMap<i32, Vec<(usize, usize)>> = BTreeMap::new();
    for (i, &v) in arr.iter().enumerate() {
        out.entry(v).or_default().push((i / cols, i % cols));
    }
    out
}
