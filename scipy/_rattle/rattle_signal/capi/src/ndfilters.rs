//! C ABI for the `ndfilters` area. Cython side: `scipy/_rattle/_c_ndfilters.pyx`.

use std::f64::consts::PI;

use rattle_signal::NdMode;

use crate::abi::{DECLINED, OK, guard, slice, slice_mut};
use crate::nd::{Strided, map_lines};

/// Convert SciPy's `_extend_mode_to_code` integer (`ni_support.py`) into `NdMode`.
/// Codes 5 (`grid-wrap`) and 6 (`grid-constant`) are declined.
#[inline]
fn decode_mode(mode: i32, cval: f64) -> Option<NdMode> {
    match mode {
        0 => Some(NdMode::Nearest),
        1 => Some(NdMode::Wrap),
        2 => Some(NdMode::Reflect),
        3 => Some(NdMode::Mirror),
        4 => Some(NdMode::Constant(cval)),
        _ => None,
    }
}

#[inline]
fn valid_origin(origin: isize, len: usize) -> bool {
    let half = (len / 2) as isize;
    let upper = ((len.saturating_sub(1)) / 2) as isize;
    len > 0 && origin >= -half && origin <= upper
}

#[inline]
fn valid_radius_for(sigma: f64, truncate: f64) -> bool {
    if sigma == 0.0 {
        return true;
    }
    if !(sigma.is_finite() && truncate.is_finite()) || sigma <= 1e-15 {
        return false;
    }
    let r = truncate * sigma + 0.5;
    r.is_finite() && r >= 0.0 && r < (i32::MAX as f64)
}

#[inline]
fn has_nan(data: &[f64]) -> bool {
    data.iter().any(|v| v.is_nan())
}

unsafe fn strided_has_nan(view: Strided<f64>) -> bool {
    let ndim = view.shape.len();
    let mut idx = vec![0isize; ndim];
    let mut off = 0isize;
    loop {
        unsafe {
            if (*view.ptr.byte_offset(off)).is_nan() {
                return true;
            }
        }
        let mut d = ndim;
        loop {
            if d == 0 {
                return false;
            }
            d -= 1;
            idx[d] += 1;
            off += view.strides[d];
            if idx[d] < view.shape[d] {
                break;
            }
            off -= idx[d] * view.strides[d];
            idx[d] = 0;
        }
    }
}

#[inline]
fn mode_cval_is_nan(mode: NdMode) -> bool {
    matches!(mode, NdMode::Constant(c) if c.is_nan())
}

#[inline]
fn is_disjoint<T>(a: *const T, a_len: usize, b: *const T, b_len: usize) -> bool {
    let a0 = a as usize;
    let a1 = a0.saturating_add(a_len.saturating_mul(std::mem::size_of::<T>()));
    let b0 = b as usize;
    let b1 = b0.saturating_add(b_len.saturating_mul(std::mem::size_of::<T>()));
    a1 <= b0 || b1 <= a0
}

/// Runs a filter from `input` straight into `out`. The input is copied only if the two overlap.
unsafe fn filter_into(
    input: *const f64,
    out: *mut f64,
    len: usize,
    filter: impl FnOnce(&[f64], &mut [f64]),
) {
    unsafe {
        let src = slice(input, len);
        if is_disjoint(input, len, out, len) {
            filter(src, slice_mut(out, len));
        } else {
            let copy = src.to_vec();
            filter(&copy, slice_mut(out, len));
        }
    }
}

/// Write a `Vec<f64>` result into `out`, which may alias `input`.
#[inline]
unsafe fn write_out(out: *mut f64, res: &[f64]) {
    unsafe {
        std::ptr::copy_nonoverlapping(res.as_ptr(), out, res.len());
    }
}

// ============================================================================
// 1. 1D strided filters (via `nd::map_lines`, aliasing-safe)
// ============================================================================

/// Strided N-D `correlate1d` (`f64`) along `axis`. Handles `output` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_correlate1d_f64(
    ndim: usize,
    shape: *const isize,
    input: *const f64,
    in_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    weights: *const f64,
    nw: usize,
    axis: usize,
    mode: i32,
    cval: f64,
    origin: isize,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || nw == 0 || !valid_origin(origin, nw) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let sh = slice(shape, ndim);
        if sh.iter().any(|&n| n <= 0) {
            return DECLINED;
        }
        let w = slice(weights, nw);
        if has_nan(w) || mode_cval_is_nan(nd_mode) {
            return DECLINED;
        }
        let in_view = Strided::new(input as *mut f64, ndim, shape, in_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::correlate1d_f64(line_in, w, nd_mode, origin);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

/// Strided N-D `gaussian_filter1d` (`f64`) along `axis`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_filter1d_f64(
    ndim: usize,
    shape: *const isize,
    input: *const f64,
    in_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    sigma: f64,
    order: usize,
    axis: usize,
    mode: i32,
    cval: f64,
    truncate: f64,
    has_radius: i32,
    radius: usize,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0
            || axis >= ndim
            || !sigma.is_finite()
            || sigma <= 1e-15
            || (has_radius == 0 && !truncate.is_finite())
        {
            return DECLINED;
        }
        if has_radius == 0 {
            let r = truncate * sigma + 0.5;
            if !(r.is_finite() && r >= 0.0 && r < (i32::MAX as f64)) {
                return DECLINED;
            }
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let sh = slice(shape, ndim);
        if sh.iter().any(|&n| n <= 0) {
            return DECLINED;
        }
        let in_view = Strided::new(input as *mut f64, ndim, shape, in_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        if has_radius != 0 {
            let mut weights = rattle_signal::gaussian_kernel1d(sigma, order, radius);
            weights.reverse();
            map_lines(in_view, out_view, axis, |line_in, line_out| {
                let y = rattle_signal::correlate1d_f64(line_in, &weights, nd_mode, 0);
                line_out.copy_from_slice(&y);
            });
        } else {
            map_lines(in_view, out_view, axis, |line_in, line_out| {
                let y =
                    rattle_signal::gaussian_filter1d_f64(line_in, sigma, order, nd_mode, truncate);
                line_out.copy_from_slice(&y);
            });
        }
        OK
    })
}

/// Strided N-D `uniform_filter1d` (`f64`) along `axis`. Handles `output` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_uniform_filter1d_f64(
    ndim: usize,
    shape: *const isize,
    input: *const f64,
    in_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    size: usize,
    axis: usize,
    mode: i32,
    cval: f64,
    origin: isize,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || size == 0 {
            return DECLINED;
        }
        let lead = (size / 2) as isize + origin;
        if lead < 0 || lead >= size as isize {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let sh = slice(shape, ndim);
        if sh.iter().any(|&n| n <= 0) {
            return DECLINED;
        }
        let in_view = Strided::new(input as *mut f64, ndim, shape, in_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::uniform_filter1d_f64(line_in, size, nd_mode, origin);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

/// Strided N-D `minimum_filter1d` (`f64`, `origin=0`) along `axis`. Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_minimum_filter1d_f64(
    ndim: usize,
    shape: *const isize,
    input: *const f64,
    in_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    size: usize,
    axis: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || size == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        if mode_cval_is_nan(nd_mode) {
            return DECLINED;
        }
        let sh = slice(shape, ndim);
        if sh.iter().any(|&n| n <= 0) {
            return DECLINED;
        }
        let in_view = Strided::new(input as *mut f64, ndim, shape, in_strides);
        if strided_has_nan(in_view) {
            return DECLINED;
        }
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::minimum_filter1d_f64(line_in, size, nd_mode);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

/// Strided N-D `maximum_filter1d` (`f64`, `origin=0`) along `axis`. Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_maximum_filter1d_f64(
    ndim: usize,
    shape: *const isize,
    input: *const f64,
    in_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    size: usize,
    axis: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || size == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        if mode_cval_is_nan(nd_mode) {
            return DECLINED;
        }
        let sh = slice(shape, ndim);
        if sh.iter().any(|&n| n <= 0) {
            return DECLINED;
        }
        let in_view = Strided::new(input as *mut f64, ndim, shape, in_strides);
        if strided_has_nan(in_view) {
            return DECLINED;
        }
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::maximum_filter1d_f64(line_in, size, nd_mode);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

// ============================================================================
// 2. 2D / 3D C-contiguous linear filters (f64)
// ============================================================================

/// 2D C-contiguous `correlate` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_correlate_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    weights: *const f64,
    kr: usize,
    kc: usize,
    mode: i32,
    cval: f64,
    origin_r: isize,
    origin_c: isize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || kr == 0
            || kc == 0
            || !valid_origin(origin_r, kr)
            || !valid_origin(origin_c, kc)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        let w = slice(weights, kr * kc);
        if has_nan(w) || mode_cval_is_nan(nd_mode) {
            return DECLINED;
        }
        let y = rattle_signal::correlate_2d_nd_f64(
            inp,
            rows,
            cols,
            w,
            kr,
            kc,
            nd_mode,
            (origin_r, origin_c),
        );
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `convolve` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_convolve_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    weights: *const f64,
    kr: usize,
    kc: usize,
    mode: i32,
    cval: f64,
    origin_r: isize,
    origin_c: isize,
) -> i32 {
    guard(|| unsafe {
        let flip = |o: isize, k: usize| -o - isize::from(k.is_multiple_of(2));
        let (or, oc) = (flip(origin_r, kr), flip(origin_c, kc));
        if rows == 0
            || cols == 0
            || kr == 0
            || kc == 0
            || !valid_origin(or, kr)
            || !valid_origin(oc, kc)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        let w = slice(weights, kr * kc);
        if has_nan(w) || mode_cval_is_nan(nd_mode) {
            return DECLINED;
        }
        let y = rattle_signal::convolve_2d_nd_f64(
            inp,
            rows,
            cols,
            w,
            kr,
            kc,
            nd_mode,
            (origin_r, origin_c),
        );
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `gaussian_filter` (`f64`, `order=0`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || !valid_radius_for(sigma_r, truncate)
            || !valid_radius_for(sigma_c, truncate)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::gaussian_filter2d_f64_into(
                inp, rows, cols, sigma_r, sigma_c, nd_mode, truncate, out,
            );
        });
        OK
    })
}

/// 3D C-contiguous `gaussian_filter` (`f64`, `order=0`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_filter3d_f64(
    input: *const f64,
    out: *mut f64,
    d: usize,
    h: usize,
    w: usize,
    sigma_d: f64,
    sigma_h: f64,
    sigma_w: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if d == 0
            || h == 0
            || w == 0
            || !valid_radius_for(sigma_d, truncate)
            || !valid_radius_for(sigma_h, truncate)
            || !valid_radius_for(sigma_w, truncate)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, d * h * w);
        let y = rattle_signal::gaussian_filter3d_f64(
            inp,
            d,
            h,
            w,
            [sigma_d, sigma_h, sigma_w],
            nd_mode,
            truncate,
        );
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `uniform_filter` (`f64`, `origin=0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_uniform_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || size_r == 0 || size_c == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::uniform_filter2d_f64_into(inp, rows, cols, size_r, size_c, nd_mode, out);
        });
        OK
    })
}

/// 3D C-contiguous `uniform_filter` (`f64`, `origin=0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_uniform_filter3d_f64(
    input: *const f64,
    out: *mut f64,
    d: usize,
    h: usize,
    w: usize,
    size_d: usize,
    size_h: usize,
    size_w: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if d == 0 || h == 0 || w == 0 || size_d == 0 || size_h == 0 || size_w == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, d * h * w);
        let y =
            rattle_signal::uniform_filter3d_f64(inp, d, h, w, [size_d, size_h, size_w], nd_mode);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `sobel` (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sobel_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    axis: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || axis > 1 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::sobel_2d_f64_into(inp, rows, cols, axis, nd_mode, out);
        });
        OK
    })
}

/// 2D C-contiguous `prewitt` (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_prewitt_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    axis: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || axis > 1 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::prewitt_2d_f64_into(inp, rows, cols, axis, nd_mode, out);
        });
        OK
    })
}

/// 2D C-contiguous `laplace` (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_laplace_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::laplace_2d_f64_into(inp, rows, cols, nd_mode, out);
        });
        OK
    })
}

/// 1D C-contiguous `gaussian_laplace` (`f64`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_laplace_1d_f64(
    input: *const f64,
    out: *mut f64,
    n: usize,
    sigma: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !valid_radius_for(sigma, truncate) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, n);
        let y = rattle_signal::gaussian_laplace_1d_f64(inp, sigma, nd_mode, truncate);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `gaussian_laplace` (`f64`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_laplace_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || !valid_radius_for(sigma_r, truncate)
            || !valid_radius_for(sigma_c, truncate)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::gaussian_laplace_2d_f64_into(
                inp, rows, cols, sigma_r, sigma_c, nd_mode, truncate, out,
            );
        });
        OK
    })
}

/// 3D C-contiguous `gaussian_laplace` (`f64`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_laplace_3d_f64(
    input: *const f64,
    out: *mut f64,
    d: usize,
    h: usize,
    w: usize,
    sigma_d: f64,
    sigma_h: f64,
    sigma_w: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if d == 0
            || h == 0
            || w == 0
            || !valid_radius_for(sigma_d, truncate)
            || !valid_radius_for(sigma_h, truncate)
            || !valid_radius_for(sigma_w, truncate)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, d * h * w);
        let y = rattle_signal::gaussian_laplace_3d_f64(
            inp,
            d,
            h,
            w,
            [sigma_d, sigma_h, sigma_w],
            nd_mode,
            truncate,
        );
        write_out(out, &y);
        OK
    })
}

/// 1D C-contiguous `gaussian_gradient_magnitude` (`f64`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_gradient_magnitude_1d_f64(
    input: *const f64,
    out: *mut f64,
    n: usize,
    sigma: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !valid_radius_for(sigma, truncate) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, n);
        let y = rattle_signal::gaussian_gradient_magnitude_1d_f64(inp, sigma, nd_mode, truncate);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `gaussian_gradient_magnitude` (`f64`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_gradient_magnitude_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || !valid_radius_for(sigma_r, truncate)
            || !valid_radius_for(sigma_c, truncate)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::gaussian_gradient_magnitude_2d_f64_into(
                inp, rows, cols, sigma_r, sigma_c, nd_mode, truncate, out,
            );
        });
        OK
    })
}

/// 3D C-contiguous `gaussian_gradient_magnitude` (`f64`, `radius=None`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gaussian_gradient_magnitude_3d_f64(
    input: *const f64,
    out: *mut f64,
    d: usize,
    h: usize,
    w: usize,
    sigma_d: f64,
    sigma_h: f64,
    sigma_w: f64,
    mode: i32,
    cval: f64,
    truncate: f64,
) -> i32 {
    guard(|| unsafe {
        if d == 0
            || h == 0
            || w == 0
            || !valid_radius_for(sigma_d, truncate)
            || !valid_radius_for(sigma_h, truncate)
            || !valid_radius_for(sigma_w, truncate)
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, d * h * w);
        let y = rattle_signal::gaussian_gradient_magnitude_3d_f64(
            inp,
            d,
            h,
            w,
            [sigma_d, sigma_h, sigma_w],
            nd_mode,
            truncate,
        );
        write_out(out, &y);
        OK
    })
}

// ============================================================================
// 3. Order-statistic / rank / median / min / max filters (f64, NaN-free)
// ============================================================================

/// 2D C-contiguous `minimum_filter` (`f64`, `origin=0`, full rectangular window). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_minimum_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || size_r == 0 || size_c == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::minimum_filter2d_f64_into(inp, rows, cols, size_r, size_c, nd_mode, out);
        });
        OK
    })
}

/// 2D C-contiguous `maximum_filter` (`f64`, `origin=0`, full rectangular window). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_maximum_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || size_r == 0 || size_c == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::maximum_filter2d_f64_into(inp, rows, cols, size_r, size_c, nd_mode, out);
        });
        OK
    })
}

/// 1D C-contiguous `median_filter` (`f64`, `origin=0`). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_median_filter1d_f64(
    input: *const f64,
    out: *mut f64,
    n: usize,
    size: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || size == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, n);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        let y = rattle_signal::median_filter1d_f64(inp, size, nd_mode);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `median_filter` (`f64`, `origin=0`, full rectangular window). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_median_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || size_r == 0 || size_c == 0 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        filter_into(input, out, rows * cols, |inp, out| {
            rattle_signal::median_filter2d_f64_into(inp, rows, cols, size_r, size_c, nd_mode, out);
        });
        OK
    })
}

/// 1D C-contiguous `percentile_filter` (`f64`, `origin=0`). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_percentile_filter1d_f64(
    input: *const f64,
    out: *mut f64,
    n: usize,
    percentile: f64,
    size: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || size == 0 || !percentile.is_finite() {
            return DECLINED;
        }
        let p = if percentile < 0.0 {
            percentile + 100.0
        } else {
            percentile
        };
        if !(0.0..=100.0).contains(&p) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, n);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        let y = rattle_signal::percentile_filter1d_f64(inp, percentile, size, nd_mode);
        write_out(out, &y);
        OK
    })
}

/// 1D C-contiguous `rank_filter` (`f64`, `origin=0`). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_rank_filter1d_f64(
    input: *const f64,
    out: *mut f64,
    n: usize,
    rank: isize,
    size: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || size == 0 {
            return DECLINED;
        }
        let r = if rank < 0 { rank + size as isize } else { rank };
        if r < 0 || r >= size as isize {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, n);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        let y = rattle_signal::rank_filter1d_f64(inp, rank, size, nd_mode);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `rank_filter` (`f64`, `origin=0`, full rectangular window). Declines NaNs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_rank_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    rank: isize,
    size_r: usize,
    size_c: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || size_r == 0 || size_c == 0 {
            return DECLINED;
        }
        let window = match size_r.checked_mul(size_c) {
            Some(w) if w > 0 => w,
            _ => return DECLINED,
        };
        let r = if rank < 0 {
            rank + window as isize
        } else {
            rank
        };
        if r < 0 || r >= window as isize {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        if mode_cval_is_nan(nd_mode) || has_nan(inp) {
            return DECLINED;
        }
        let y = rattle_signal::rank_filter2d_f64(inp, rows, cols, rank, (size_r, size_c), nd_mode);
        write_out(out, &y);
        OK
    })
}

// ============================================================================
// 4. Fourier-domain filters (complex128 interleaved C-contiguous)
// ============================================================================

fn shift_table(n: usize, shift: f64) -> (Vec<f64>, Vec<f64>) {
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

fn freq_table(dim: usize, n_real: Option<usize>, f: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let len = n_real.unwrap_or(dim) as f64;
    (0..dim)
        .map(|i| {
            let neg = n_real.is_none() && i >= dim.div_ceil(2);
            let k = if neg { i as f64 - dim as f64 } else { i as f64 };
            f(k, len)
        })
        .collect()
}

fn gauss_table(dim: usize, sigma: f64, n_real: Option<usize>) -> Vec<f64> {
    if dim <= 1 {
        return vec![1.0; dim];
    }
    freq_table(dim, n_real, |k, len| {
        let p = sigma * PI / len;
        let e = -2.0 * p * p * k * k;
        if e.abs() > 50.0 { 0.0 } else { e.exp() }
    })
}

fn unif_table(dim: usize, size: f64, n_real: Option<usize>) -> Vec<f64> {
    if dim <= 1 {
        return vec![1.0; dim];
    }
    freq_table(dim, n_real, |k, len| {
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

/// Cephes `J1(x)` for `x > 0` (matching `ni_fourier.c`).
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
    let horner = |x: f64, c: &[f64]| c.iter().fold(0.0, |acc, &v| acc * x + v);
    if x <= 5.0 {
        let z = x * x;
        return horner(z, &RP) / horner(z, &RQ) * x * (z - Z1) * (z - Z2);
    }
    let w = 5.0 / x;
    let z = w * w;
    let p = horner(z, &PP) / horner(z, &PQ);
    let q = horner(z, &QP) / horner(z, &QQ);
    let (s, c) = (x - THREE_PI_4).sin_cos();
    (p * c - w * q * s) * SQRT_2_PI / x.sqrt()
}

/// 1D C-contiguous `fourier_shift` (`complex128` -> `complex128`, `n < 0`). Safe for aliasing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_shift_1d_f64(
    input: *const f64,
    out: *mut f64,
    n: usize,
    shift: f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !shift.is_finite() {
            return DECLINED;
        }
        let total = 2 * n;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let inp = slice(input, total);
        let mut re = vec![0.0_f64; n];
        let mut im = vec![0.0_f64; n];
        for i in 0..n {
            re[i] = inp[2 * i];
            im[i] = inp[2 * i + 1];
        }
        let mut out_re = vec![0.0_f64; n];
        let mut out_im = vec![0.0_f64; n];
        rattle_signal::fourier_shift_1d_f64(&re, &im, shift, &mut out_re, &mut out_im);
        let dst = slice_mut(out, total);
        for i in 0..n {
            dst[2 * i] = out_re[i];
            dst[2 * i + 1] = out_im[i];
        }
        OK
    })
}

/// 2D C-contiguous `fourier_shift` (`complex128` -> `complex128`, `n < 0`).
/// Processes one row at a time via `fourier_shift_row_f64` to keep scratch L1-resident.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_shift_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    shift_r: f64,
    shift_c: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || !(shift_r.is_finite() && shift_c.is_finite()) {
            return DECLINED;
        }
        let total = 2 * rows * cols;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let (cos_r, sin_r) = shift_table(rows, shift_r);
        let (cos_c, sin_c) = shift_table(cols, shift_c);
        let mut re = vec![0.0_f64; cols];
        let mut im = vec![0.0_f64; cols];
        let mut out_re = vec![0.0_f64; cols];
        let mut out_im = vec![0.0_f64; cols];
        let stride = 2 * cols;
        for r in 0..rows {
            let src_row = slice(input.add(r * stride), stride);
            for c in 0..cols {
                re[c] = src_row[2 * c];
                im[c] = src_row[2 * c + 1];
            }
            rattle_signal::fourier_shift_row_f64(
                &re,
                &im,
                &cos_c,
                &sin_c,
                cos_r[r],
                sin_r[r],
                &mut out_re,
                &mut out_im,
            );
            let dst_row = slice_mut(out.add(r * stride), stride);
            for c in 0..cols {
                dst_row[2 * c] = out_re[c];
                dst_row[2 * c + 1] = out_im[c];
            }
        }
        OK
    })
}

/// Apply a separable real gain `row_table[r] * col_table[c]` row-by-row over interleaved
/// `complex128` buffers, reusing L1-resident scratch buffers.
unsafe fn apply_gain_interleaved_2d(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    row_table: &[f64],
    col_table: &[f64],
    gain: impl Fn(f64, f64) -> f64,
) {
    let mut re = vec![0.0_f64; cols];
    let mut im = vec![0.0_f64; cols];
    let mut out_re = vec![0.0_f64; cols];
    let mut out_im = vec![0.0_f64; cols];
    let mut row_gain = vec![0.0_f64; cols];
    let stride = 2 * cols;
    for (r, &rv) in row_table.iter().enumerate().take(rows) {
        for (c, &cv) in col_table.iter().enumerate() {
            row_gain[c] = gain(rv, cv);
        }
        unsafe {
            let src_row = slice(input.add(r * stride), stride);
            for c in 0..cols {
                re[c] = src_row[2 * c];
                im[c] = src_row[2 * c + 1];
            }
            rattle_signal::scale_complex_real_f64(&re, &im, &row_gain, &mut out_re, &mut out_im);
            let dst_row = slice_mut(out.add(r * stride), stride);
            for c in 0..cols {
                dst_row[2 * c] = out_re[c];
                dst_row[2 * c + 1] = out_im[c];
            }
        }
    }
}

/// 1D C-contiguous `fourier_gaussian` (`complex128` -> `complex128`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_gaussian_1d_f64(
    input: *const f64,
    out: *mut f64,
    len: usize,
    sigma: f64,
    n_real: isize,
) -> i32 {
    guard(|| unsafe {
        if len == 0 || n_real == 0 || !sigma.is_finite() {
            return DECLINED;
        }
        let total = 2 * len;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let nr = if n_real > 0 {
            Some(n_real as usize)
        } else {
            None
        };
        let col_table = gauss_table(len, sigma, nr);
        apply_gain_interleaved_2d(input, out, 1, len, &[1.0], &col_table, |r, c| r * c);
        OK
    })
}

/// 2D C-contiguous `fourier_gaussian` (`complex128` -> `complex128`, `n_real` on last axis).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_gaussian_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    sigma_r: f64,
    sigma_c: f64,
    n_real: isize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || n_real == 0 || !(sigma_r.is_finite() && sigma_c.is_finite()) {
            return DECLINED;
        }
        let total = 2 * rows * cols;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let nr = if n_real > 0 {
            Some(n_real as usize)
        } else {
            None
        };
        let row_table = gauss_table(rows, sigma_r, None);
        let col_table = gauss_table(cols, sigma_c, nr);
        apply_gain_interleaved_2d(input, out, rows, cols, &row_table, &col_table, |r, c| r * c);
        OK
    })
}

/// 1D C-contiguous `fourier_uniform` (`complex128` -> `complex128`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_uniform_1d_f64(
    input: *const f64,
    out: *mut f64,
    len: usize,
    size: f64,
    n_real: isize,
) -> i32 {
    guard(|| unsafe {
        if len == 0 || n_real == 0 || !size.is_finite() {
            return DECLINED;
        }
        let total = 2 * len;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let nr = if n_real > 0 {
            Some(n_real as usize)
        } else {
            None
        };
        let col_table = unif_table(len, size, nr);
        apply_gain_interleaved_2d(input, out, 1, len, &[1.0], &col_table, |r, c| r * c);
        OK
    })
}

/// 2D C-contiguous `fourier_uniform` (`complex128` -> `complex128`, `n_real` on last axis).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_uniform_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    size_r: f64,
    size_c: f64,
    n_real: isize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || n_real == 0 || !(size_r.is_finite() && size_c.is_finite()) {
            return DECLINED;
        }
        let total = 2 * rows * cols;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let nr = if n_real > 0 {
            Some(n_real as usize)
        } else {
            None
        };
        let row_table = unif_table(rows, size_r, None);
        let col_table = unif_table(cols, size_c, nr);
        apply_gain_interleaved_2d(input, out, rows, cols, &row_table, &col_table, |r, c| r * c);
        OK
    })
}

/// 2D C-contiguous `fourier_ellipsoid` (`complex128` -> `complex128`, `n_real` on last axis).
/// Declines `rows <= 1` or `cols <= 1` where `ni_fourier.c` sets `params[hh][0] = 1.0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fourier_ellipsoid_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    size_r: f64,
    size_c: f64,
    n_real: isize,
) -> i32 {
    guard(|| unsafe {
        if rows <= 1 || cols <= 1 || n_real == 0 || !(size_r.is_finite() && size_c.is_finite()) {
            return DECLINED;
        }
        let total = 2 * rows * cols;
        if input != out && !is_disjoint(input, total, out, total) {
            return DECLINED;
        }
        let nr = if n_real > 0 {
            Some(n_real as usize)
        } else {
            None
        };
        let sq = |dim, size: f64, n| {
            freq_table(dim, n, |k, len| {
                let v = k * (PI * size / len);
                v * v
            })
        };
        let row_table = sq(rows, size_r, None);
        let col_table = sq(cols, size_c, nr);
        apply_gain_interleaved_2d(input, out, rows, cols, &row_table, &col_table, |r, c| {
            let rho = (r + c).sqrt();
            if rho > 0.0 {
                2.0 * bessel_j1(rho) / rho
            } else {
                1.0
            }
        });
        OK
    })
}
