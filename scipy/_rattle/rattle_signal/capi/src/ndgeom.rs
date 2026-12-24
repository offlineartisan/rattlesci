//! C ABI for the `ndgeom` area. Cython side: `scipy/_rattle/_c_ndgeom.pyx`.

use rattle_signal::{DistMetric, NdMode};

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

/// Map SciPy's `_extend_mode_to_code` to the boundary condition `ni_splines.c` uses.
#[inline]
fn decode_spline_mode(mode: i32) -> Option<NdMode> {
    match mode {
        0 | 2 => Some(NdMode::Reflect), // nearest, reflect, grid-mirror
        1 | 3 | 4 | 6 => Some(NdMode::Mirror), // wrap, mirror, constant, grid-constant
        5 => Some(NdMode::Wrap),        // grid-wrap
        _ => None,
    }
}

#[inline]
fn has_nonfinite(data: &[f64]) -> bool {
    data.iter().any(|v| !v.is_finite())
}

#[inline]
fn has_nan(data: &[f64]) -> bool {
    data.iter().any(|v| v.is_nan())
}

#[inline]
fn mode_cval_is_nan(mode: NdMode) -> bool {
    matches!(mode, NdMode::Constant(c) if c.is_nan())
}

/// Write a slice into `out`, which may alias `input`.
#[inline]
unsafe fn write_out<T: Copy>(out: *mut T, res: &[T]) {
    unsafe {
        std::ptr::copy_nonoverlapping(res.as_ptr(), out, res.len());
    }
}

/// Wrap coordinate per SciPy's `NI_EXTEND_WRAP` (`map_coordinate`, period `len - 1`).
#[inline]
fn wrap_coord(x: f64, len: usize) -> f64 {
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

/// Check if a 3x3 bool structuring element is the 4-connected cross or full 8-connected box.
/// Returns `Some(false)` for cross, `Some(true)` for full 3x3, `None` otherwise.
#[inline]
fn classify_3x3_struct(s: &[bool]) -> Option<bool> {
    if s.len() != 9 {
        return None;
    }
    const CROSS: [bool; 9] = [false, true, false, true, true, true, false, true, false];
    const FULL: [bool; 9] = [true; 9];
    if s == CROSS {
        Some(false)
    } else if s == FULL {
        Some(true)
    } else {
        None
    }
}

/// Convert a `&[u8]` bool array pointer safely to `&[bool]` after validating all bytes are 0/1.
#[inline]
unsafe fn bool_slice<'a>(ptr: *const u8, len: usize) -> Option<&'a [bool]> {
    let raw = unsafe { slice(ptr, len) };
    if raw.iter().any(|&b| b > 1) {
        return None;
    }
    // Safety: verified every byte is 0 or 1, matching `bool` layout.
    Some(unsafe { std::slice::from_raw_parts(ptr as *const bool, len) })
}

// ============================================================================
// 1. Spline prefilters (`spline_filter1d`, `spline_filter`)
// ============================================================================

/// Strided N-D `spline_filter1d` (`f64`) along `axis`. Handles `output` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_spline_filter1d_f64(
    ndim: usize,
    shape: *const isize,
    input: *const f64,
    in_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    order: usize,
    axis: usize,
    mode: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || !(2..=5).contains(&order) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_spline_mode(mode) else {
            return DECLINED;
        };
        let sh = slice(shape, ndim);
        if sh.iter().any(|&n| n <= 0) {
            return DECLINED;
        }
        let in_view = Strided::new(input as *mut f64, ndim, shape, in_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = rattle_signal::spline_filter1d_f64(line_in, order, nd_mode);
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

/// 2D C-contiguous `spline_filter` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_spline_filter2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    order: usize,
    mode: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || !(2..=5).contains(&order) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_spline_mode(mode) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        let y = rattle_signal::spline_filter2d_f64(inp, rows, cols, order, nd_mode);
        write_out(out, &y);
        OK
    })
}

/// 3D C-contiguous `spline_filter` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_spline_filter3d_f64(
    input: *const f64,
    out: *mut f64,
    d: usize,
    h: usize,
    w: usize,
    order: usize,
    mode: i32,
) -> i32 {
    guard(|| unsafe {
        if d == 0 || h == 0 || w == 0 || !(2..=5).contains(&order) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_spline_mode(mode) else {
            return DECLINED;
        };
        // `ndimage_ext::spline_poles(5)` has a pole magnitude > 1 for the Mirror fast path.
        if order == 5 && matches!(nd_mode, NdMode::Mirror) {
            return DECLINED;
        }
        let inp = slice(input, d * h * w);
        let y = rattle_signal::spline_filter3d_f64(inp, d, h, w, order, nd_mode);
        write_out(out, &y);
        OK
    })
}

// ============================================================================
// 2. Geometric interpolation (`map_coordinates`, `shift`, `zoom`, `affine_transform`, `rotate`)
// ============================================================================

/// 2D C-contiguous `map_coordinates` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_map_coordinates_2d_f64(
    input: *const f64,
    rows: usize,
    cols: usize,
    coords_r: *const f64,
    coords_c: *const f64,
    n_pts: usize,
    out: *mut f64,
    order: usize,
    mode: i32,
    cval: f64,
    prefilter: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || n_pts == 0 || order > 5 {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        // `nearest` with order > 1 uses 12-sample edge prepadding in SciPy.
        if matches!(nd_mode, NdMode::Nearest) && order > 1 && prefilter != 0 {
            return DECLINED;
        }
        // `nearest` clamps indices rather than coordinates when order > 1.
        if matches!(nd_mode, NdMode::Nearest) && order > 1 {
            return DECLINED;
        }
        let inp = slice(input, rows * cols);
        let cr = slice(coords_r, n_pts);
        let cc = slice(coords_c, n_pts);
        if has_nonfinite(cr) || has_nonfinite(cc) {
            return DECLINED;
        }
        let y = if matches!(nd_mode, NdMode::Wrap) {
            let wr: Vec<f64> = cr.iter().map(|&x| wrap_coord(x, rows)).collect();
            let wc: Vec<f64> = cc.iter().map(|&x| wrap_coord(x, cols)).collect();
            rattle_signal::map_coordinates_2d_f64(
                inp,
                rows,
                cols,
                &wr,
                &wc,
                order,
                NdMode::Mirror,
                prefilter != 0,
            )
        } else {
            rattle_signal::map_coordinates_2d_f64(
                inp,
                rows,
                cols,
                cr,
                cc,
                order,
                nd_mode,
                prefilter != 0,
            )
        };
        write_out(out, &y);
        OK
    })
}

/// 3D C-contiguous `map_coordinates` (`f64`, orders 1 and 3, modes constant/mirror/reflect).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_map_coordinates_3d_f64(
    input: *const f64,
    d: usize,
    h: usize,
    w: usize,
    cz: *const f64,
    cy: *const f64,
    cx: *const f64,
    n_pts: usize,
    out: *mut f64,
    order: usize,
    mode: i32,
    cval: f64,
    prefilter: i32,
) -> i32 {
    guard(|| unsafe {
        // Order 0 uses `.round()` in crate vs `(x+0.5).floor()` in SciPy; decline order 0.
        // Only mirror/constant/reflect modes with order 1 or 3 match SciPy's 3D path.
        if d == 0 || h == 0 || w == 0 || n_pts == 0 || (order != 1 && order != 3) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        if !matches!(nd_mode, NdMode::Constant(_) | NdMode::Mirror) {
            return DECLINED;
        }
        if matches!(nd_mode, NdMode::Constant(_)) && order != 1 {
            return DECLINED;
        }
        let inp = slice(input, d * h * w);
        let z = slice(cz, n_pts);
        let y = slice(cy, n_pts);
        let x = slice(cx, n_pts);
        if has_nonfinite(z) || has_nonfinite(y) || has_nonfinite(x) {
            return DECLINED;
        }
        let res = rattle_signal::map_coordinates_3d_f64(
            inp,
            d,
            h,
            w,
            z,
            y,
            x,
            order,
            nd_mode,
            prefilter != 0,
        );
        write_out(out, &res);
        OK
    })
}

/// 2D C-contiguous `shift` (`f64`, `prefilter=True`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_shift_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    shift_r: f64,
    shift_c: f64,
    order: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || order > 5 || !shift_r.is_finite() || !shift_c.is_finite() {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        let y = if matches!(nd_mode, NdMode::Wrap | NdMode::Nearest) {
            rattle_signal::affine_transform_2d_f64(
                inp,
                rows,
                cols,
                [[1.0, 0.0], [0.0, 1.0]],
                [-shift_r, -shift_c],
                Some((rows, cols)),
                order,
                nd_mode,
                true,
            )
        } else {
            rattle_signal::shift_2d_f64(inp, rows, cols, shift_r, shift_c, order, nd_mode)
        };
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `zoom` (`f64`, `grid_mode=False`, `prefilter=True`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_zoom_2d_f64(
    input: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
    out_rows: usize,
    out_cols: usize,
    zoom_r: f64,
    zoom_c: f64,
    order: usize,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || out_rows == 0
            || out_cols == 0
            || order > 5
            || !zoom_r.is_finite()
            || !zoom_c.is_finite()
            || zoom_r <= 0.0
            || zoom_c <= 0.0
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let expected_r = ((rows as f64) * zoom_r).round() as usize;
        let expected_c = ((cols as f64) * zoom_c).round() as usize;
        if expected_r != out_rows || expected_c != out_cols {
            return DECLINED;
        }
        let inp = slice(input, rows * cols);
        let y = if matches!(nd_mode, NdMode::Wrap | NdMode::Nearest) {
            let sr = if out_rows > 1 {
                ((rows - 1) as f64) / ((out_rows - 1) as f64)
            } else {
                0.0
            };
            let sc = if out_cols > 1 {
                ((cols - 1) as f64) / ((out_cols - 1) as f64)
            } else {
                0.0
            };
            rattle_signal::affine_transform_2d_f64(
                inp,
                rows,
                cols,
                [[sr, 0.0], [0.0, sc]],
                [0.0, 0.0],
                Some((out_rows, out_cols)),
                order,
                nd_mode,
                true,
            )
        } else {
            let (res, er, ec) =
                rattle_signal::zoom_2d_f64(inp, rows, cols, zoom_r, zoom_c, order, nd_mode);
            if er != out_rows || ec != out_cols {
                return DECLINED;
            }
            res
        };
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `affine_transform` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_affine_transform_2d_f64(
    input: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
    out_rows: usize,
    out_cols: usize,
    m00: f64,
    m01: f64,
    m10: f64,
    m11: f64,
    off_r: f64,
    off_c: f64,
    order: usize,
    mode: i32,
    cval: f64,
    prefilter: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || out_rows == 0
            || out_cols == 0
            || order > 5
            || !m00.is_finite()
            || !m01.is_finite()
            || !m10.is_finite()
            || !m11.is_finite()
            || !off_r.is_finite()
            || !off_c.is_finite()
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        let y = rattle_signal::affine_transform_2d_f64(
            inp,
            rows,
            cols,
            [[m00, m01], [m10, m11]],
            [off_r, off_c],
            Some((out_rows, out_cols)),
            order,
            nd_mode,
            prefilter != 0,
        );
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `rotate` (`f64`). Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_rotate_2d_f64(
    input: *const f64,
    rows: usize,
    cols: usize,
    out: *mut f64,
    out_rows: usize,
    out_cols: usize,
    angle_deg: f64,
    reshape: i32,
    order: usize,
    mode: i32,
    cval: f64,
    prefilter: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || out_rows == 0
            || out_cols == 0
            || order > 5
            || !angle_deg.is_finite()
        {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        let inp = slice(input, rows * cols);
        let (y, er, ec) = rattle_signal::rotate_2d_f64(
            inp,
            rows,
            cols,
            angle_deg,
            reshape != 0,
            order,
            nd_mode,
            prefilter != 0,
        );
        if er != out_rows || ec != out_cols {
            return DECLINED;
        }
        write_out(out, &y);
        OK
    })
}

// ============================================================================
// 3. Binary & greyscale morphology
// ============================================================================

/// 2D C-contiguous `binary_erosion` (`bool`, `origin=0`).
/// Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_binary_erosion_2d(
    input: *const u8,
    out: *mut u8,
    rows: usize,
    cols: usize,
    structure: *const u8,
    sr: usize,
    sc: usize,
    iterations: isize,
    border_value: i32,
    mask: *const u8,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || sr == 0 || sc == 0 {
            return DECLINED;
        }
        let Some(inp) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let Some(st) = bool_slice(structure, sr * sc) else {
            return DECLINED;
        };
        // Avoid potential non-termination when iterations < 1 and center is unset.
        if iterations < 1 && !st[(sr / 2) * sc + (sc / 2)] {
            return DECLINED;
        }
        let bval = border_value != 0;
        let y = if mask.is_null() && iterations == 1 && !bval && sr == 3 && sc == 3 {
            if let Some(full_8conn) = classify_3x3_struct(st) {
                rattle_signal::binary_erosion_2d(inp, rows, cols, full_8conn)
            } else {
                rattle_signal::binary_erosion_2d_ext(
                    inp,
                    rows,
                    cols,
                    Some((st, sr, sc)),
                    iterations,
                    bval,
                    None,
                )
            }
        } else {
            let region = if mask.is_null() {
                None
            } else {
                let Some(m) = bool_slice(mask, rows * cols) else {
                    return DECLINED;
                };
                Some(m)
            };
            rattle_signal::binary_erosion_2d_ext(
                inp,
                rows,
                cols,
                Some((st, sr, sc)),
                iterations,
                bval,
                region,
            )
        };
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = u8::from(v);
        }
        OK
    })
}

/// 2D C-contiguous `binary_dilation` (`bool`, `origin=0`).
/// Safe for `out` aliasing `input`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_binary_dilation_2d(
    input: *const u8,
    out: *mut u8,
    rows: usize,
    cols: usize,
    structure: *const u8,
    sr: usize,
    sc: usize,
    iterations: isize,
    border_value: i32,
    mask: *const u8,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || sr == 0 || sc == 0 {
            return DECLINED;
        }
        let Some(inp) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let Some(st) = bool_slice(structure, sr * sc) else {
            return DECLINED;
        };
        if iterations < 1 && !st[(sr / 2) * sc + (sc / 2)] {
            return DECLINED;
        }
        let bval = border_value != 0;
        let y = if mask.is_null() && iterations == 1 && !bval && sr == 3 && sc == 3 {
            if let Some(full_8conn) = classify_3x3_struct(st) {
                rattle_signal::binary_dilation_2d(inp, rows, cols, full_8conn)
            } else {
                rattle_signal::binary_dilation_2d_ext(
                    inp,
                    rows,
                    cols,
                    Some((st, sr, sc)),
                    iterations,
                    bval,
                    None,
                )
            }
        } else {
            let region = if mask.is_null() {
                None
            } else {
                let Some(m) = bool_slice(mask, rows * cols) else {
                    return DECLINED;
                };
                Some(m)
            };
            rattle_signal::binary_dilation_2d_ext(
                inp,
                rows,
                cols,
                Some((st, sr, sc)),
                iterations,
                bval,
                region,
            )
        };
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = u8::from(v);
        }
        OK
    })
}

/// 2D C-contiguous `binary_opening` / `binary_closing` (`op`: 0=opening, 1=closing).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_binary_open_close_2d(
    input: *const u8,
    out: *mut u8,
    rows: usize,
    cols: usize,
    structure: *const u8,
    sr: usize,
    sc: usize,
    iterations: isize,
    border_value: i32,
    mask: *const u8,
    op: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || sr == 0 || sc == 0 || (op != 0 && op != 1) {
            return DECLINED;
        }
        let Some(inp) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let Some(st) = bool_slice(structure, sr * sc) else {
            return DECLINED;
        };
        if iterations < 1 && !st[(sr / 2) * sc + (sc / 2)] {
            return DECLINED;
        }
        let region = if mask.is_null() {
            None
        } else {
            let Some(m) = bool_slice(mask, rows * cols) else {
                return DECLINED;
            };
            Some(m)
        };
        let bval = border_value != 0;
        let y = if op == 0 {
            rattle_signal::binary_opening_2d(
                inp,
                rows,
                cols,
                Some((st, sr, sc)),
                iterations,
                bval,
                region,
            )
        } else {
            rattle_signal::binary_closing_2d(
                inp,
                rows,
                cols,
                Some((st, sr, sc)),
                iterations,
                bval,
                region,
            )
        };
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = u8::from(v);
        }
        OK
    })
}

/// 2D C-contiguous `binary_propagation` (`bool`, `origin=0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_binary_propagation_2d(
    input: *const u8,
    out: *mut u8,
    rows: usize,
    cols: usize,
    structure: *const u8,
    sr: usize,
    sc: usize,
    border_value: i32,
    mask: *const u8,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || sr == 0 || sc == 0 {
            return DECLINED;
        }
        let Some(inp) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let Some(st) = bool_slice(structure, sr * sc) else {
            return DECLINED;
        };
        if !st[(sr / 2) * sc + (sc / 2)] {
            return DECLINED;
        }
        let region = if mask.is_null() {
            None
        } else {
            let Some(m) = bool_slice(mask, rows * cols) else {
                return DECLINED;
            };
            Some(m)
        };
        let y = rattle_signal::binary_propagation_2d(
            inp,
            rows,
            cols,
            Some((st, sr, sc)),
            region,
            border_value != 0,
        );
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = u8::from(v);
        }
        OK
    })
}

/// 2D C-contiguous `binary_fill_holes` (`bool`, `origin=0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_binary_fill_holes_2d(
    input: *const u8,
    out: *mut u8,
    rows: usize,
    cols: usize,
    structure: *const u8,
    sr: usize,
    sc: usize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || sr == 0 || sc == 0 {
            return DECLINED;
        }
        let Some(inp) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let Some(st) = bool_slice(structure, sr * sc) else {
            return DECLINED;
        };
        if !st[(sr / 2) * sc + (sc / 2)] {
            return DECLINED;
        }
        let y = rattle_signal::binary_fill_holes_2d(inp, rows, cols, Some((st, sr, sc)));
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = u8::from(v);
        }
        OK
    })
}

/// 2D C-contiguous `binary_hit_or_miss` (`bool`, `origin1=origin2=0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_binary_hit_or_miss_2d(
    input: *const u8,
    out: *mut u8,
    rows: usize,
    cols: usize,
    s1: *const u8,
    s1r: usize,
    s1c: usize,
    s2: *const u8,
    s2r: usize,
    s2c: usize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || s1r == 0 || s1c == 0 || s2r == 0 || s2c == 0 {
            return DECLINED;
        }
        let Some(inp) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let Some(st1) = bool_slice(s1, s1r * s1c) else {
            return DECLINED;
        };
        let Some(st2) = bool_slice(s2, s2r * s2c) else {
            return DECLINED;
        };
        let y = rattle_signal::binary_hit_or_miss_2d(
            inp,
            rows,
            cols,
            Some((st1, s1r, s1c)),
            Some((st2, s2r, s2c)),
        );
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = u8::from(v);
        }
        OK
    })
}

/// 1D/2D greyscale morphology (`op`: 0=erosion, 1=dilation, 2=opening, 3=closing,
/// 4=white_tophat, 5=black_tophat, 6=gradient, 7=laplace).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_grey_morph_2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    sr: usize,
    sc: usize,
    footprint: *const u8,
    structure: *const f64,
    mode: i32,
    cval: f64,
    op: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || sr == 0 || sc == 0 || !(0..=7).contains(&op) {
            return DECLINED;
        }
        let Some(nd_mode) = decode_mode(mode, cval) else {
            return DECLINED;
        };
        if mode_cval_is_nan(nd_mode) {
            return DECLINED;
        }
        let inp = slice(input, rows * cols);
        if has_nan(inp) {
            return DECLINED;
        }
        let fp = if footprint.is_null() {
            None
        } else {
            let Some(b) = bool_slice(footprint, sr * sc) else {
                return DECLINED;
            };
            Some(b)
        };
        let st = if structure.is_null() {
            None
        } else {
            let s = slice(structure, sr * sc);
            if has_nan(s) {
                return DECLINED;
            }
            Some(s)
        };
        let y = if rows == 1 && (op == 0 || op == 1) && sr == 1 {
            if op == 0 {
                rattle_signal::grey_erosion_1d_f64(inp, sc, fp, st, nd_mode)
            } else {
                rattle_signal::grey_dilation_1d_f64(inp, sc, fp, st, nd_mode)
            }
        } else {
            match op {
                0 => rattle_signal::grey_erosion_2d_f64(inp, rows, cols, (sr, sc), fp, st, nd_mode),
                1 => {
                    rattle_signal::grey_dilation_2d_f64(inp, rows, cols, (sr, sc), fp, st, nd_mode)
                }
                2 => rattle_signal::grey_opening_2d_f64(inp, rows, cols, (sr, sc), fp, st, nd_mode),
                3 => rattle_signal::grey_closing_2d_f64(inp, rows, cols, (sr, sc), fp, st, nd_mode),
                4 => rattle_signal::white_tophat_2d_f64(inp, rows, cols, (sr, sc), fp, st, nd_mode),
                5 => rattle_signal::black_tophat_2d_f64(inp, rows, cols, (sr, sc), fp, st, nd_mode),
                6 => rattle_signal::morphological_gradient_2d_f64(
                    inp,
                    rows,
                    cols,
                    (sr, sc),
                    fp,
                    st,
                    nd_mode,
                ),
                7 => rattle_signal::morphological_laplace_2d_f64(
                    inp,
                    rows,
                    cols,
                    (sr, sc),
                    fp,
                    st,
                    nd_mode,
                ),
                _ => return DECLINED,
            }
        };
        write_out(out, &y);
        OK
    })
}

// ============================================================================
// 4. Distance transforms (`edt`, `cdt`, `bf`)
// ============================================================================

/// 2D C-contiguous `distance_transform_edt` (`bool` input, `f64` output, isotropic sampling).
/// Declines all-True inputs (no background pixel) because SciPy's Voronoi FT returns distance
/// from `(0, 0)` while the crate returns `0.0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_distance_transform_edt_2d(
    input: *const u8,
    out: *mut f64,
    rows: usize,
    cols: usize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let Some(mask) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        if !mask.iter().any(|&v| !v) {
            return DECLINED;
        }
        rattle_signal::distance_transform_edt_2d_into(
            mask,
            rows,
            cols,
            slice_mut(out, rows * cols),
        );
        OK
    })
}

/// 2D C-contiguous `distance_transform_cdt` (`bool` input, `u32`/`i32` output).
/// `metric`: 0=taxicab, 1=chessboard.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_distance_transform_cdt_2d(
    input: *const u8,
    out: *mut u32,
    rows: usize,
    cols: usize,
    metric: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let dm = match metric {
            0 => DistMetric::Taxicab,
            1 => DistMetric::Chessboard,
            _ => return DECLINED,
        };
        let Some(mask) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let y = rattle_signal::distance_transform_cdt_2d(mask, rows, cols, dm);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `distance_transform_bf` Euclidean (`bool` input, `f64` output).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_distance_transform_bf_euclid_2d(
    input: *const u8,
    out: *mut f64,
    rows: usize,
    cols: usize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let Some(mask) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let y = rattle_signal::distance_transform_bf_2d(mask, rows, cols, DistMetric::Euclidean);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `distance_transform_bf` chamfer (`bool` input, `u32` output).
/// `metric`: 0=taxicab, 1=chessboard.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_distance_transform_bf_int_2d(
    input: *const u8,
    out: *mut u32,
    rows: usize,
    cols: usize,
    metric: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let dm = match metric {
            0 => DistMetric::Taxicab,
            1 => DistMetric::Chessboard,
            _ => return DECLINED,
        };
        let Some(mask) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let y = rattle_signal::distance_transform_bf_2d(mask, rows, cols, dm);
        let dst = slice_mut(out, rows * cols);
        for (d, &v) in dst.iter_mut().zip(&y) {
            *d = v as u32;
        }
        OK
    })
}

// ============================================================================
// 5. Connected-component labeling, watershed, and labeled measurements
// ============================================================================

/// 2D C-contiguous `label` (`bool` input, `u32`/`i32` output, 3x3 cross or full 3x3).
/// Writes the number of features into `*num_features`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_label_2d(
    input: *const u8,
    out: *mut u32,
    rows: usize,
    cols: usize,
    full_8conn: i32,
    num_features: *mut u32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || num_features.is_null() {
            return DECLINED;
        }
        let Some(mask) = bool_slice(input, rows * cols) else {
            return DECLINED;
        };
        let (labels, n) = rattle_signal::label_2d(mask, rows, cols, full_8conn != 0);
        write_out(out, &labels);
        *num_features = n;
        OK
    })
}

/// 2D C-contiguous `watershed_ift` (`u8` input, `i32` markers, `i32` output).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_watershed_ift_2d(
    input: *const u8,
    markers: *const i32,
    out: *mut i32,
    rows: usize,
    cols: usize,
    full_8conn: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 {
            return DECLINED;
        }
        let inp = slice(input, rows * cols);
        let mk = slice(markers, rows * cols);
        let y = rattle_signal::watershed_ift_2d(inp, mk, rows, cols, full_8conn != 0);
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `find_objects` (`u32` labels or non-negative `i32`).
/// Writes `(row_start, row_end, col_start, col_end)` per label into `boxes` (length `4 * max_label`).
/// Missing labels are written with `-1`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_find_objects_2d(
    labels: *const u32,
    rows: usize,
    cols: usize,
    max_label: usize,
    boxes: *mut isize,
    signed: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || max_label == 0 {
            return DECLINED;
        }
        let lbl = slice(labels, rows * cols);
        if signed != 0 && lbl.iter().any(|&v| (v as i32) < 0) {
            return DECLINED;
        }
        if lbl.iter().copied().max().unwrap_or(0) > 1_000_000 {
            return DECLINED;
        }
        let found = rattle_signal::find_objects_2d(lbl, rows, cols);
        let out = slice_mut(boxes, max_label * 4);
        for k in 0..max_label {
            match found.get(k).and_then(|b| *b) {
                Some(b) => {
                    out[k * 4] = b.row_start as isize;
                    out[k * 4 + 1] = b.row_end as isize;
                    out[k * 4 + 2] = b.col_start as isize;
                    out[k * 4 + 3] = b.col_end as isize;
                }
                None => {
                    out[k * 4] = -1;
                    out[k * 4 + 1] = -1;
                    out[k * 4 + 2] = -1;
                    out[k * 4 + 3] = -1;
                }
            }
        }
        OK
    })
}

/// 1D/N-D flattened labeled reduction (`op`: 0=sum, 1=mean, 2=variance, 3=std, 4=min, 5=max, 6=median).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_labeled_stat_f64(
    input: *const f64,
    labels: *const u32,
    n: usize,
    index: *const u32,
    n_idx: usize,
    out: *mut f64,
    op: i32,
    labels_signed: i32,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || n_idx == 0 || !(0..=6).contains(&op) {
            return DECLINED;
        }
        let inp = slice(input, n);
        if op >= 4 && has_nan(inp) {
            return DECLINED;
        }
        let lbl = slice(labels, n);
        if labels_signed != 0 && lbl.iter().any(|&v| (v as i32) < 0) {
            return DECLINED;
        }
        let idx = slice(index, n_idx);
        let y = match op {
            0 => rattle_signal::sum_labels_f64(inp, lbl, idx),
            1 => rattle_signal::mean_labels_f64(inp, lbl, idx),
            2 => rattle_signal::variance_labels_f64(inp, lbl, idx),
            3 => rattle_signal::standard_deviation_labels_f64(inp, lbl, idx),
            4 => rattle_signal::minimum_labels_f64(inp, lbl, idx),
            5 => rattle_signal::maximum_labels_f64(inp, lbl, idx),
            6 => rattle_signal::median_labels_f64(inp, lbl, idx),
            _ => return DECLINED,
        };
        write_out(out, &y);
        OK
    })
}

/// 2D C-contiguous `center_of_mass` (`f64` input, `u32` or non-negative `i32` labels, `u32` index).
/// Writes `out_r[k]`, `out_c[k]` for each `k` in `0..n_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_center_of_mass_2d_f64(
    input: *const f64,
    labels: *const u32,
    rows: usize,
    cols: usize,
    index: *const u32,
    n_idx: usize,
    out_r: *mut f64,
    out_c: *mut f64,
    labels_signed: i32,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || n_idx == 0 {
            return DECLINED;
        }
        let inp = slice(input, rows * cols);
        let lbl = slice(labels, rows * cols);
        if labels_signed != 0 && lbl.iter().any(|&v| (v as i32) < 0) {
            return DECLINED;
        }
        let idx = slice(index, n_idx);
        let y = rattle_signal::center_of_mass_2d(inp, lbl, idx, rows, cols);
        let dr = slice_mut(out_r, n_idx);
        let dc = slice_mut(out_c, n_idx);
        for k in 0..n_idx {
            dr[k] = y[k].0;
            dc[k] = y[k].1;
        }
        OK
    })
}

/// 1D/N-D flattened `extrema` (`f64` input, `u32` or non-negative `i32` labels, `u32` index).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_extrema_labels_f64(
    input: *const f64,
    labels: *const u32,
    n: usize,
    index: *const u32,
    n_idx: usize,
    mins: *mut f64,
    maxs: *mut f64,
    min_pos: *mut usize,
    max_pos: *mut usize,
    labels_signed: i32,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || n_idx == 0 {
            return DECLINED;
        }
        let inp = slice(input, n);
        let lbl = slice(labels, n);
        if labels_signed != 0 && lbl.iter().any(|&v| (v as i32) < 0) {
            return DECLINED;
        }
        let idx = slice(index, n_idx);
        if has_nan(inp) {
            return DECLINED;
        }
        let res = rattle_signal::extrema_labels_f64(inp, lbl, idx);
        write_out(mins, &res.mins);
        write_out(maxs, &res.maxs);
        write_out(min_pos, &res.min_pos);
        write_out(max_pos, &res.max_pos);
        OK
    })
}

/// 1D/N-D flattened `histogram` (`f64` input, optional `u32` or non-negative `i32` labels,
/// optional `u32` index).
/// Writes `n_groups * bins` `u64` counts into `counts`, and `0`/`1` into `present` (length `n_groups`).
/// When `labels` is null, `n_groups == 1`. When `index` is null, `n_groups == 1` (nonzero labels).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_histogram_labels_f64(
    input: *const f64,
    n: usize,
    min: f64,
    max: f64,
    bins: usize,
    labels: *const u32,
    index: *const u32,
    n_idx: usize,
    counts: *mut u64,
    present: *mut u8,
    labels_signed: i32,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || bins == 0 || !min.is_finite() || !max.is_finite() || min > max {
            return DECLINED;
        }
        let inp = slice(input, n);
        let lbl = if labels.is_null() {
            None
        } else {
            let s = slice(labels, n);
            if labels_signed != 0 && s.iter().any(|&v| (v as i32) < 0) {
                return DECLINED;
            }
            Some(s)
        };
        let idx = if index.is_null() {
            None
        } else {
            if lbl.is_none() || n_idx == 0 {
                return DECLINED;
            }
            Some(slice(index, n_idx))
        };
        let res = rattle_signal::histogram_labels_f64(inp, min, max, bins, lbl, idx);
        let n_groups = res.len();
        let p_out = slice_mut(present, n_groups);
        let c_out = slice_mut(counts, n_groups * bins);
        for (g, row) in res.iter().enumerate() {
            if row.is_empty() {
                p_out[g] = 0;
            } else {
                p_out[g] = 1;
                c_out[g * bins..(g + 1) * bins].copy_from_slice(row);
            }
        }
        OK
    })
}
