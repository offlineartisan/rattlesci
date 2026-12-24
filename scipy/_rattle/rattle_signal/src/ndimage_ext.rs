//! 3D separable `scipy.ndimage` filters (`gaussian_filter3d`, `uniform_filter3d`,
//! `spline_filter3d`, `map_coordinates_3d`), 2D `zoom` / `shift`, O(1)-per-pixel van Herk
//! `minimum_filter` / `maximum_filter`, `median_filter` / `percentile_filter`, binary
//! morphology (`binary_erosion`, `binary_dilation`), connected-component `label_2d`, and
//! O(H·W) Felzenszwalb-Huttenlocher `distance_transform_edt_2d`.
//!
//! Zero external crates, zero `unsafe`, reusing proved Rattle AVX2 1D/row kernels wherever applicable.

use crate::ndimage::{
    NdMode, gaussian_kernel1d, map_coordinates_2d_f64, spline_filter1d_f64, strip_rows,
};
use crate::rattle_ffi::{
    correlate1d_sym_f64, max_slice_f64, min_slice_f64, spline_anticausal_bank4_f64,
    spline_anticausal_bank4x4_f64, spline_causal_bank4_f64, spline_causal_bank4x4_f64,
    sym_pair_mac_f64, uniform_col_step_f64,
};

#[inline]
fn map_index(idx: isize, len: usize, mode: NdMode) -> Option<usize> {
    let n = len as isize;
    if idx >= 0 && idx < n {
        return Some(idx as usize);
    }
    match mode {
        NdMode::Constant(_) => None,
        NdMode::Nearest => Some(idx.clamp(0, n - 1) as usize),
        NdMode::Wrap => Some(idx.rem_euclid(n) as usize),
        NdMode::Reflect => {
            if len == 1 {
                return Some(0);
            }
            let period = 2 * n;
            let mut m = idx.rem_euclid(period);
            if m >= n {
                m = period - 1 - m;
            }
            Some(m as usize)
        }
        NdMode::Mirror => {
            if len == 1 {
                return Some(0);
            }
            let period = 2 * (n - 1);
            let mut m = idx.rem_euclid(period);
            if m >= n {
                m = period - m;
            }
            Some(m as usize)
        }
    }
}

#[inline]
fn sample_1d(slice: &[f64], idx: isize, mode: NdMode) -> f64 {
    match map_index(idx, slice.len(), mode) {
        Some(i) => slice[i],
        None => match mode {
            NdMode::Constant(c) => c,
            _ => 0.0,
        },
    }
}

fn pad_1d_into(src: &[f64], pad_left: usize, pad_right: usize, mode: NdMode, dst: &mut [f64]) {
    let n = src.len();
    debug_assert_eq!(dst.len(), pad_left + n + pad_right);
    for (i, d) in dst.iter_mut().enumerate().take(pad_left) {
        *d = sample_1d(src, (i as isize) - (pad_left as isize), mode);
    }
    dst[pad_left..pad_left + n].copy_from_slice(src);
    for i in 0..pad_right {
        dst[pad_left + n + i] = sample_1d(src, (n + i) as isize, mode);
    }
}

// ============================================================================
// 1. 3D separable filters (`gaussian_filter3d`, `uniform_filter3d`, `spline_filter3d`, `map_coordinates_3d`)
// ============================================================================

/// Apply a symmetric 1D kernel along the outer axis of a contiguous `[outer, stride]` slab
/// using transpose-free proved AVX2 `sym_pair_mac_f64`.
fn apply_sym_axis(
    src: &[f64],
    outer: usize,
    stride: usize,
    w_center: f64,
    w_half: &[f64],
    mode: NdMode,
    dst: &mut [f64],
) {
    let cval = match mode {
        NdMode::Constant(c) => c,
        _ => 0.0,
    };
    let const_slab = if matches!(mode, NdMode::Constant(_)) {
        vec![cval; stride]
    } else {
        Vec::new()
    };
    for i in 0..outer {
        let out_row = &mut dst[i * stride..(i + 1) * stride];
        let cur_row = &src[i * stride..(i + 1) * stride];
        for (o, &v) in out_row.iter_mut().zip(cur_row.iter()) {
            *o = v * w_center;
        }
        for (k, &wk) in w_half.iter().enumerate() {
            let d = (k + 1) as isize;
            let row_m = match map_index(i as isize - d, outer, mode) {
                Some(idx) => &src[idx * stride..(idx + 1) * stride],
                None => &const_slab[..],
            };
            let row_p = match map_index(i as isize + d, outer, mode) {
                Some(idx) => &src[idx * stride..(idx + 1) * stride],
                None => &const_slab[..],
            };
            sym_pair_mac_f64(row_m, row_p, wk, out_row);
        }
    }
}

/// 3D separable Gaussian filter (`scipy.ndimage.gaussian_filter` on `[d, h, w]` volumes).
/// Uses proved AVX2 `correlate1d_sym_f64` along X and transpose-free `sym_pair_mac_f64` along Y and Z.
pub fn gaussian_filter3d_f64(
    vol: &[f64],
    d: usize,
    h: usize,
    w: usize,
    sigmas: [f64; 3],
    mode: NdMode,
    truncate: f64,
) -> Vec<f64> {
    assert_eq!(vol.len(), d * h * w);
    if d == 0 || h == 0 || w == 0 {
        return Vec::new();
    }
    let plane = h * w;
    let total = d * plane;

    // Pass 1: X axis (contiguous length-w rows using proved AVX2 `correlate1d_sym_f64`, zero per-row allocs)
    let mut tmp1 = vec![0.0_f64; total];
    if sigmas[2] > 0.0 {
        let radius = (truncate * sigmas[2] + 0.5) as usize;
        if radius == 0 {
            tmp1.copy_from_slice(vol);
        } else {
            let ker = gaussian_kernel1d(sigmas[2], 0, radius);
            let w_center = ker[radius];
            let w_half = &ker[..radius];
            let mut padded = vec![0.0_f64; w + 2 * radius];
            for zy in 0..(d * h) {
                pad_1d_into(
                    &vol[zy * w..(zy + 1) * w],
                    radius,
                    radius,
                    mode,
                    &mut padded,
                );
                correlate1d_sym_f64(&padded, w_center, w_half, &mut tmp1[zy * w..(zy + 1) * w]);
            }
        }
    } else {
        tmp1.copy_from_slice(vol);
    }

    // Pass 2: Y axis (transpose-free `sym_pair_mac_f64` per z-slice)
    let mut tmp2 = vec![0.0_f64; total];
    if sigmas[1] > 0.0 {
        let radius = (truncate * sigmas[1] + 0.5) as usize;
        if radius == 0 {
            tmp2.copy_from_slice(&tmp1);
        } else {
            let ker = gaussian_kernel1d(sigmas[1], 0, radius);
            let w_center = ker[radius];
            let w_half: Vec<f64> = (1..=radius).map(|k| ker[radius + k]).collect();
            for z in 0..d {
                apply_sym_axis(
                    &tmp1[z * plane..(z + 1) * plane],
                    h,
                    w,
                    w_center,
                    &w_half,
                    mode,
                    &mut tmp2[z * plane..(z + 1) * plane],
                );
            }
        }
    } else {
        tmp2.copy_from_slice(&tmp1);
    }

    // Pass 3: Z axis (transpose-free `sym_pair_mac_f64` across whole `h * w` slices!)
    if sigmas[0] > 0.0 {
        let radius = (truncate * sigmas[0] + 0.5) as usize;
        if radius == 0 {
            return tmp2;
        }
        let ker = gaussian_kernel1d(sigmas[0], 0, radius);
        let w_center = ker[radius];
        let w_half: Vec<f64> = (1..=radius).map(|k| ker[radius + k]).collect();
        apply_sym_axis(&tmp2, d, plane, w_center, &w_half, mode, &mut tmp1);
        tmp1
    } else {
        tmp2
    }
}

/// Apply 1D uniform boxcar filter along outer axis of `[outer, stride]` slab using proved
/// AVX2 `uniform_col_step_f64`.
fn apply_uniform_axis(
    src: &[f64],
    outer: usize,
    stride: usize,
    size: usize,
    mode: NdMode,
    dst: &mut [f64],
) {
    if size <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let left = size / 2;
    let inv_size = 1.0 / (size as f64);
    let cval = match mode {
        NdMode::Constant(c) => c,
        _ => 0.0,
    };
    let const_slab = if matches!(mode, NdMode::Constant(_)) {
        vec![cval; stride]
    } else {
        Vec::new()
    };

    let mut acc = vec![0.0_f64; stride];
    // Initial window centered at index 0: [-(left) .. size - left)
    for k in 0..size {
        let idx = (k as isize) - (left as isize);
        let row = match map_index(idx, outer, mode) {
            Some(r) => &src[r * stride..(r + 1) * stride],
            None => &const_slab[..],
        };
        for (a, &v) in acc.iter_mut().zip(row.iter()) {
            *a += v;
        }
    }
    for (o, &a) in dst[..stride].iter_mut().zip(acc.iter()) {
        *o = a * inv_size;
    }

    for i in 1..outer {
        let sub_idx = (i as isize) - 1 - (left as isize);
        let add_idx = sub_idx + (size as isize);
        let sub_row = match map_index(sub_idx, outer, mode) {
            Some(r) => &src[r * stride..(r + 1) * stride],
            None => &const_slab[..],
        };
        let add_row = match map_index(add_idx, outer, mode) {
            Some(r) => &src[r * stride..(r + 1) * stride],
            None => &const_slab[..],
        };
        uniform_col_step_f64(
            &mut acc,
            add_row,
            sub_row,
            inv_size,
            &mut dst[i * stride..(i + 1) * stride],
        );
    }
}

/// 3D separable uniform boxcar filter (`scipy.ndimage.uniform_filter` on `[d, h, w]` volumes).
/// Uses proved AVX2 `uniform_col_step_f64` for both Y and Z passes.
pub fn uniform_filter3d_f64(
    vol: &[f64],
    d: usize,
    h: usize,
    w: usize,
    sizes: [usize; 3],
    mode: NdMode,
) -> Vec<f64> {
    assert_eq!(vol.len(), d * h * w);
    if d == 0 || h == 0 || w == 0 {
        return Vec::new();
    }
    let plane = h * w;
    let total = d * plane;

    let mut tmp1 = vec![0.0_f64; total];
    if sizes[2] > 1 {
        let sz = sizes[2];
        let pl = sz / 2;
        let pr = sz - 1 - pl;
        let inv_sz = 1.0 / (sz as f64);
        let mut padded = vec![0.0_f64; w + sz - 1];
        for zy in 0..(d * h) {
            pad_1d_into(&vol[zy * w..(zy + 1) * w], pl, pr, mode, &mut padded);
            let dst = &mut tmp1[zy * w..(zy + 1) * w];
            let mut acc = 0.0_f64;
            for &v in &padded[..sz] {
                acc += v;
            }
            dst[0] = acc * inv_sz;
            for i in 1..w {
                acc += padded[i + sz - 1] - padded[i - 1];
                dst[i] = acc * inv_sz;
            }
        }
    } else {
        tmp1.copy_from_slice(vol);
    }

    let mut tmp2 = vec![0.0_f64; total];
    if sizes[1] > 1 {
        for z in 0..d {
            apply_uniform_axis(
                &tmp1[z * plane..(z + 1) * plane],
                h,
                w,
                sizes[1],
                mode,
                &mut tmp2[z * plane..(z + 1) * plane],
            );
        }
    } else {
        tmp2.copy_from_slice(&tmp1);
    }

    if sizes[0] > 1 {
        apply_uniform_axis(&tmp2, d, plane, sizes[0], mode, &mut tmp1);
        tmp1
    } else {
        tmp2
    }
}

/// Helper: spline poles matching SciPy `ni_splines.c` for orders 2..=5.
fn spline_poles(order: usize) -> Vec<f64> {
    match order {
        2 => vec![8.0_f64.sqrt() - 3.0],
        3 => vec![3.0_f64.sqrt() - 2.0],
        4 => vec![
            (664.0 - (438976.0_f64).sqrt()).sqrt() + (304.0_f64).sqrt() - 19.0,
            (664.0 + (438976.0_f64).sqrt()).sqrt() - (304.0_f64).sqrt() - 19.0,
        ],
        5 => vec![
            0.5 * (135.0_f64.sqrt() - 13.0) - (0.5 * (67.0 - 13.0 * 135.0_f64.sqrt())).abs().sqrt(),
            0.5 * (-135.0_f64.sqrt() - 13.0) + (0.5 * (67.0 + 13.0 * 135.0_f64.sqrt())).sqrt(),
        ],
        _ => Vec::new(),
    }
}

/// Apply 1D mirror-boundary B-spline causal/anticausal prefilter along outer axis of `[outer, stride]`
/// using proved AVX2 `spline_causal_bank4x4_f64` / `spline_anticausal_bank4x4_f64`.
fn spline_axis_mirror_inplace(data: &mut [f64], outer: usize, stride: usize, order: usize) {
    if order < 2 || outer <= 1 {
        return;
    }
    let poles = spline_poles(order);
    let mut gain = 1.0_f64;
    for &p in &poles {
        gain *= (1.0 - p) * (1.0 - 1.0 / p);
    }
    for v in data.iter_mut() {
        *v *= gain;
    }

    let mut b0 = vec![[0.0_f64; 4]; outer];
    let mut b1 = vec![[0.0_f64; 4]; outer];
    let mut b2 = vec![[0.0_f64; 4]; outer];
    let mut b3 = vec![[0.0_f64; 4]; outer];

    let init_causal_horizon = |pole: f64, n: usize| -> usize {
        let tol = 1e-15_f64;
        let max_k = (tol.ln() / pole.abs().ln()).ceil() as usize;
        max_k.min(n - 1)
    };

    let mut col = 0usize;
    while col + 16 <= stride {
        for r in 0..outer {
            let base = r * stride + col;
            b0[r].copy_from_slice(&data[base..base + 4]);
            b1[r].copy_from_slice(&data[base + 4..base + 8]);
            b2[r].copy_from_slice(&data[base + 8..base + 12]);
            b3[r].copy_from_slice(&data[base + 12..base + 16]);
        }
        for &pole in &poles {
            let h_end = init_causal_horizon(pole, outer);
            let p_n = pole.powi((outer - 1) as i32);
            for blk in [&mut b0, &mut b1, &mut b2, &mut b3] {
                let mut sum = blk[0];
                let mut z = pole;
                for row in blk.iter().take(h_end + 1).skip(1) {
                    for l in 0..4 {
                        sum[l] += z * row[l];
                    }
                    z *= pole;
                }
                if h_end == outer - 1 {
                    let denom = 1.0 - p_n * p_n;
                    let mut zn = p_n * pole;
                    for k in (1..outer - 1).rev() {
                        for l in 0..4 {
                            sum[l] += zn * blk[k][l];
                        }
                        zn *= pole;
                    }
                    for s in &mut sum {
                        *s /= denom;
                    }
                }
                blk[0] = sum;
            }
            spline_causal_bank4x4_f64(pole, &mut b0, &mut b1, &mut b2, &mut b3);
            let last = outer - 1;
            let anti_scale = pole / (pole * pole - 1.0);
            for blk in [&mut b0, &mut b1, &mut b2, &mut b3] {
                for l in 0..4 {
                    blk[last][l] = anti_scale * (pole * blk[last - 1][l] + blk[last][l]);
                }
            }
            spline_anticausal_bank4x4_f64(pole, &mut b0, &mut b1, &mut b2, &mut b3);
        }
        for r in 0..outer {
            let base = r * stride + col;
            data[base..base + 4].copy_from_slice(&b0[r]);
            data[base + 4..base + 8].copy_from_slice(&b1[r]);
            data[base + 8..base + 12].copy_from_slice(&b2[r]);
            data[base + 12..base + 16].copy_from_slice(&b3[r]);
        }
        col += 16;
    }
    while col + 4 <= stride {
        for (r, slot) in b0.iter_mut().enumerate().take(outer) {
            let base = r * stride + col;
            slot.copy_from_slice(&data[base..base + 4]);
        }
        for &pole in &poles {
            let h_end = init_causal_horizon(pole, outer);
            let p_n = pole.powi((outer - 1) as i32);
            let mut sum = b0[0];
            let mut z = pole;
            for row in b0.iter().take(h_end + 1).skip(1) {
                for l in 0..4 {
                    sum[l] += z * row[l];
                }
                z *= pole;
            }
            if h_end == outer - 1 {
                let denom = 1.0 - p_n * p_n;
                let mut zn = p_n * pole;
                for k in (1..outer - 1).rev() {
                    for l in 0..4 {
                        sum[l] += zn * b0[k][l];
                    }
                    zn *= pole;
                }
                for s in &mut sum {
                    *s /= denom;
                }
            }
            b0[0] = sum;
            spline_causal_bank4_f64(pole, &mut b0);
            let last = outer - 1;
            let anti_scale = pole / (pole * pole - 1.0);
            for l in 0..4 {
                b0[last][l] = anti_scale * (pole * b0[last - 1][l] + b0[last][l]);
            }
            spline_anticausal_bank4_f64(pole, &mut b0);
        }
        for (r, slot) in b0.iter().enumerate().take(outer) {
            let base = r * stride + col;
            data[base..base + 4].copy_from_slice(slot);
        }
        col += 4;
    }
    if col < stride {
        let mut line = vec![0.0_f64; outer];
        let inv_gain = 1.0 / gain;
        for c in col..stride {
            for r in 0..outer {
                line[r] = data[r * stride + c] * inv_gain;
            }
            let res = spline_filter1d_f64(&line, order, NdMode::Mirror);
            for r in 0..outer {
                data[r * stride + c] = res[r];
            }
        }
    }
}

/// 3D separable B-spline prefilter (`scipy.ndimage.spline_filter` on `[d, h, w]` volumes).
pub fn spline_filter3d_f64(
    vol: &[f64],
    d: usize,
    h: usize,
    w: usize,
    order: usize,
    mode: NdMode,
) -> Vec<f64> {
    assert_eq!(vol.len(), d * h * w);
    if order < 2 || d == 0 || h == 0 || w == 0 {
        return vol.to_vec();
    }
    let plane = h * w;
    let mut out = vec![0.0_f64; d * plane];
    // Axis 2 (X)
    for zy in 0..(d * h) {
        let row = spline_filter1d_f64(&vol[zy * w..(zy + 1) * w], order, mode);
        out[zy * w..(zy + 1) * w].copy_from_slice(&row);
    }
    if matches!(mode, NdMode::Mirror) {
        // Axis 1 (Y) per z-slice, then Axis 0 (Z) across slices — both AVX2 `bank4x4`!
        for z in 0..d {
            spline_axis_mirror_inplace(&mut out[z * plane..(z + 1) * plane], h, w, order);
        }
        spline_axis_mirror_inplace(&mut out, d, plane, order);
    } else {
        // General boundary mode fallback via `spline_filter1d_f64`
        let mut col_y = vec![0.0_f64; h];
        for z in 0..d {
            let base = z * plane;
            for x in 0..w {
                for y in 0..h {
                    col_y[y] = out[base + y * w + x];
                }
                let res = spline_filter1d_f64(&col_y, order, mode);
                for y in 0..h {
                    out[base + y * w + x] = res[y];
                }
            }
        }
        let mut col_z = vec![0.0_f64; d];
        for yx in 0..plane {
            for z in 0..d {
                col_z[z] = out[z * plane + yx];
            }
            let res = spline_filter1d_f64(&col_z, order, mode);
            for z in 0..d {
                out[z * plane + yx] = res[z];
            }
        }
    }
    out
}

#[inline]
fn cubic_bspline_weights(t: f64) -> [f64; 4] {
    let om = 1.0 - t;
    let w0 = (om * om * om) / 6.0;
    let w1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0;
    let w2 = (3.0 * om * om * om - 6.0 * om * om + 4.0) / 6.0;
    let w3 = (t * t * t) / 6.0;
    [w0, w1, w2, w3]
}

#[inline]
fn map_coord_f64(c: f64, len: usize, mode: NdMode) -> Option<f64> {
    let max_c = (len - 1) as f64;
    if c >= 0.0 && c <= max_c {
        return Some(c);
    }
    match mode {
        NdMode::Constant(_) => None,
        NdMode::Nearest => Some(c.clamp(0.0, max_c)),
        NdMode::Wrap => {
            let p = max_c;
            if p == 0.0 {
                return Some(0.0);
            }
            let mut m = c % p;
            if m < 0.0 {
                m += p;
            }
            Some(m)
        }
        NdMode::Reflect => {
            let n = len as f64;
            let period = 2.0 * n;
            let mut m = c.rem_euclid(period);
            if m >= n {
                m = period - 1.0 - m;
            }
            Some(m.clamp(0.0, max_c))
        }
        NdMode::Mirror => {
            if len == 1 {
                return Some(0.0);
            }
            let period = 2.0 * max_c;
            let mut m = c.rem_euclid(period);
            if m > max_c {
                m = period - m;
            }
            Some(m)
        }
    }
}

/// 3D B-spline interpolation at arbitrary coordinates (`scipy.ndimage.map_coordinates`, orders 0, 1, 3).
#[allow(clippy::too_many_arguments)]
pub fn map_coordinates_3d_f64(
    vol: &[f64],
    d: usize,
    h: usize,
    w: usize,
    cz: &[f64],
    cy: &[f64],
    cx: &[f64],
    order: usize,
    mode: NdMode,
    prefilter: bool,
) -> Vec<f64> {
    assert_eq!(vol.len(), d * h * w);
    let n = cz.len();
    assert_eq!(cy.len(), n);
    assert_eq!(cx.len(), n);
    let coeffs_owned;
    let src: &[f64] = if prefilter && order > 1 {
        coeffs_owned = spline_filter3d_f64(vol, d, h, w, order, mode);
        &coeffs_owned
    } else {
        vol
    };
    let cval = match mode {
        NdMode::Constant(c) => c,
        _ => 0.0,
    };
    let plane = h * w;
    let mut out = Vec::with_capacity(n);

    for i in 0..n {
        let (Some(z), Some(y), Some(x)) = (
            map_coord_f64(cz[i], d, mode),
            map_coord_f64(cy[i], h, mode),
            map_coord_f64(cx[i], w, mode),
        ) else {
            out.push(cval);
            continue;
        };

        let val = match order {
            0 => {
                let iz = z.round().clamp(0.0, (d - 1) as f64) as usize;
                let iy = y.round().clamp(0.0, (h - 1) as f64) as usize;
                let ix = x.round().clamp(0.0, (w - 1) as f64) as usize;
                src[iz * plane + iy * w + ix]
            }
            1 => {
                let z0 = z.floor() as isize;
                let y0 = y.floor() as isize;
                let x0 = x.floor() as isize;
                let tz = z - (z0 as f64);
                let ty = y - (y0 as f64);
                let tx = x - (x0 as f64);
                let wz = [1.0 - tz, tz];
                let wy = [1.0 - ty, ty];
                let wx = [1.0 - tx, tx];
                let mut sum = 0.0_f64;
                for (dz, &wzv) in wz.iter().enumerate() {
                    let iz = map_index(z0 + dz as isize, d, mode);
                    for (dy, &wyv) in wy.iter().enumerate() {
                        let iy = map_index(y0 + dy as isize, h, mode);
                        for (dx, &wxv) in wx.iter().enumerate() {
                            let ix = map_index(x0 + dx as isize, w, mode);
                            let s = match (iz, iy, ix) {
                                (Some(a), Some(b), Some(c)) => src[a * plane + b * w + c],
                                _ => cval,
                            };
                            sum += wzv * wyv * wxv * s;
                        }
                    }
                }
                sum
            }
            3 => {
                let z0 = z.floor() as isize;
                let y0 = y.floor() as isize;
                let x0 = x.floor() as isize;
                let wz = cubic_bspline_weights(z - (z0 as f64));
                let wy = cubic_bspline_weights(y - (y0 as f64));
                let wx = cubic_bspline_weights(x - (x0 as f64));
                let izs = [
                    map_index(z0 - 1, d, mode),
                    map_index(z0, d, mode),
                    map_index(z0 + 1, d, mode),
                    map_index(z0 + 2, d, mode),
                ];
                let iys = [
                    map_index(y0 - 1, h, mode),
                    map_index(y0, h, mode),
                    map_index(y0 + 1, h, mode),
                    map_index(y0 + 2, h, mode),
                ];
                let ixs = [
                    map_index(x0 - 1, w, mode),
                    map_index(x0, w, mode),
                    map_index(x0 + 1, w, mode),
                    map_index(x0 + 2, w, mode),
                ];
                let mut sum = 0.0_f64;
                for dz in 0..4 {
                    let mut sy = 0.0_f64;
                    for dy in 0..4 {
                        let mut sx = 0.0_f64;
                        for dx in 0..4 {
                            let s = match (izs[dz], iys[dy], ixs[dx]) {
                                (Some(a), Some(b), Some(c)) => src[a * plane + b * w + c],
                                _ => cval,
                            };
                            sx += wx[dx] * s;
                        }
                        sy += wy[dy] * sx;
                    }
                    sum += wz[dz] * sy;
                }
                sum
            }
            _ => panic!("map_coordinates_3d_f64 supports order 0, 1, or 3"),
        };
        out.push(val);
    }
    out
}

// ============================================================================
// 2. 2D geometric transforms (`zoom_2d_f64`, `shift_2d_f64`)
// ============================================================================

/// Zoom a 2D image by `(zoom_r, zoom_c)` (`scipy.ndimage.zoom`, `grid_mode=False`).
/// Returns `(out, out_rows, out_cols)`.
pub fn zoom_2d_f64(
    img: &[f64],
    rows: usize,
    cols: usize,
    zoom_r: f64,
    zoom_c: f64,
    order: usize,
    mode: NdMode,
) -> (Vec<f64>, usize, usize) {
    assert_eq!(img.len(), rows * cols);
    let out_r = ((rows as f64) * zoom_r).round() as usize;
    let out_c = ((cols as f64) * zoom_c).round() as usize;
    if out_r == 0 || out_c == 0 {
        return (Vec::new(), out_r, out_c);
    }
    let scale_r = if out_r > 1 {
        ((rows - 1) as f64) / ((out_r - 1) as f64)
    } else {
        0.0
    };
    let scale_c = if out_c > 1 {
        ((cols - 1) as f64) / ((out_c - 1) as f64)
    } else {
        0.0
    };
    let mut cr = Vec::with_capacity(out_r * out_c);
    let mut cc = Vec::with_capacity(out_r * out_c);
    for r in 0..out_r {
        let rr = (r as f64) * scale_r;
        for c in 0..out_c {
            cr.push(rr);
            cc.push((c as f64) * scale_c);
        }
    }
    let out = map_coordinates_2d_f64(img, rows, cols, &cr, &cc, order, mode, true);
    (out, out_r, out_c)
}

/// Shift a 2D image by `(shift_r, shift_c)` using B-spline interpolation (`scipy.ndimage.shift`).
pub fn shift_2d_f64(
    img: &[f64],
    rows: usize,
    cols: usize,
    shift_r: f64,
    shift_c: f64,
    order: usize,
    mode: NdMode,
) -> Vec<f64> {
    assert_eq!(img.len(), rows * cols);
    let mut cr = Vec::with_capacity(rows * cols);
    let mut cc = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let rr = (r as f64) - shift_r;
        for c in 0..cols {
            cr.push(rr);
            cc.push((c as f64) - shift_c);
        }
    }
    map_coordinates_2d_f64(img, rows, cols, &cr, &cc, order, mode, true)
}

// ============================================================================
// 3. O(1)-per-pixel van Herk / Gil-Werman `minimum_filter` & `maximum_filter`
// ============================================================================

/// Exact O(N) van Herk / Gil-Werman 1D sliding min or max (3 comparisons per element,
/// independent of window `size`).
fn van_herk_1d_into(
    padded: &[f64],
    n: usize,
    size: usize,
    is_max: bool,
    prefix: &mut [f64],
    suffix: &mut [f64],
    out: &mut [f64],
) {
    let m = padded.len(); // n + size - 1
    debug_assert_eq!(m, n + size - 1);
    debug_assert!(prefix.len() >= m && suffix.len() >= m && out.len() >= n);

    // Forward prefix within each block of length `size`
    for b_start in (0..m).step_by(size) {
        let b_end = (b_start + size).min(m);
        let mut acc = padded[b_start];
        prefix[b_start] = acc;
        if is_max {
            for i in (b_start + 1)..b_end {
                let v = padded[i];
                if v > acc {
                    acc = v;
                }
                prefix[i] = acc;
            }
        } else {
            for i in (b_start + 1)..b_end {
                let v = padded[i];
                if v < acc {
                    acc = v;
                }
                prefix[i] = acc;
            }
        }
    }

    // Backward suffix within each block of length `size`
    for b_start in (0..m).step_by(size) {
        let b_end = (b_start + size).min(m);
        let mut acc = padded[b_end - 1];
        suffix[b_end - 1] = acc;
        if is_max {
            for i in (b_start..b_end - 1).rev() {
                let v = padded[i];
                if v > acc {
                    acc = v;
                }
                suffix[i] = acc;
            }
        } else {
            for i in (b_start..b_end - 1).rev() {
                let v = padded[i];
                if v < acc {
                    acc = v;
                }
                suffix[i] = acc;
            }
        }
    }

    let off = size - 1;
    if is_max {
        max_slice_f64(&suffix[..n], &prefix[off..off + n], &mut out[..n]);
    } else {
        min_slice_f64(&suffix[..n], &prefix[off..off + n], &mut out[..n]);
    }
}

/// 1D minimum filter (`scipy.ndimage.minimum_filter1d`), O(N) via van Herk-Gil-Werman.
pub fn minimum_filter1d_f64(input: &[f64], size: usize, mode: NdMode) -> Vec<f64> {
    let n = input.len();
    if n == 0 || size <= 1 {
        return input.to_vec();
    }
    let pad_left = size / 2;
    let pad_right = size - 1 - pad_left;
    let m = n + size - 1;
    let mut padded = vec![0.0_f64; m];
    let mut prefix = vec![0.0_f64; m];
    let mut suffix = vec![0.0_f64; m];
    let mut out = vec![0.0_f64; n];
    pad_1d_into(input, pad_left, pad_right, mode, &mut padded);
    van_herk_1d_into(&padded, n, size, false, &mut prefix, &mut suffix, &mut out);
    out
}

/// 1D maximum filter (`scipy.ndimage.maximum_filter1d`), O(N) via van Herk-Gil-Werman.
pub fn maximum_filter1d_f64(input: &[f64], size: usize, mode: NdMode) -> Vec<f64> {
    let n = input.len();
    if n == 0 || size <= 1 {
        return input.to_vec();
    }
    let pad_left = size / 2;
    let pad_right = size - 1 - pad_left;
    let m = n + size - 1;
    let mut padded = vec![0.0_f64; m];
    let mut prefix = vec![0.0_f64; m];
    let mut suffix = vec![0.0_f64; m];
    let mut out = vec![0.0_f64; n];
    pad_1d_into(input, pad_left, pad_right, mode, &mut padded);
    van_herk_1d_into(&padded, n, size, true, &mut prefix, &mut suffix, &mut out);
    out
}

/// Separable 2D van Herk-Gil-Werman min/max filter: a row pass, then unit-stride passes over whole rows.
///
/// Works through blocks of `size_r` extended rows, and keeps two blocks instead of the whole image.
#[allow(clippy::too_many_arguments)]
fn minmax_filter2d_into(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
    is_max: bool,
    out: &mut [f64],
) {
    assert_eq!(img.len(), rows * cols);
    assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let pick = |a: &[f64], b: &[f64], dst: &mut [f64]| {
        if is_max {
            max_slice_f64(a, b, dst);
        } else {
            min_slice_f64(a, b, dst);
        }
    };

    let m = if size_c > 1 { cols + size_c - 1 } else { 0 };
    let mut padded = vec![0.0_f64; m];
    let mut line_prefix = vec![0.0_f64; m];
    let mut line_suffix = vec![0.0_f64; m];
    let mut horizontal = |r: usize, dst: &mut [f64]| {
        let src = &img[r * cols..(r + 1) * cols];
        if size_c <= 1 {
            dst.copy_from_slice(src);
            return;
        }
        let pl = size_c / 2;
        pad_1d_into(src, pl, size_c - 1 - pl, mode, &mut padded);
        van_herk_1d_into(
            &padded,
            cols,
            size_c,
            is_max,
            &mut line_prefix,
            &mut line_suffix,
            dst,
        );
    };
    if size_r <= 1 {
        for (r, dst) in out.chunks_exact_mut(cols).enumerate() {
            horizontal(r, dst);
        }
        return;
    }

    let lead = (size_r / 2) as isize;
    let m_rows = rows + size_r - 1;
    let mut extended = |i: usize, dst: &mut [f64]| match map_index(i as isize - lead, rows, mode) {
        Some(r) => horizontal(r, dst),
        None => dst.fill(match mode {
            NdMode::Constant(c) => c,
            _ => 0.0,
        }),
    };

    // `block` holds the rows of the current block. `suffix` runs backward from its end, and `prefix`
    // forward from its start: output row `r` is `suffix[r]` with `prefix[r + size_r - 1]`.
    let mut block = vec![0.0_f64; size_r * cols];
    let mut suffix = vec![0.0_f64; size_r * cols];
    let mut prefix = vec![0.0_f64; cols];
    let mut scratch = vec![0.0_f64; cols];
    for (i, row) in block.chunks_exact_mut(cols).enumerate() {
        extended(i, row);
        if i == 0 {
            prefix.copy_from_slice(row);
        } else {
            pick(row, &prefix, &mut scratch);
            std::mem::swap(&mut prefix, &mut scratch);
        }
    }
    for (b, dst) in out.chunks_mut(size_r * cols).enumerate() {
        let last = (size_r - 1) * cols;
        suffix[last..].copy_from_slice(&block[last..]);
        for i in (0..size_r - 1).rev() {
            let (cur, next) = suffix.split_at_mut((i + 1) * cols);
            let row = &block[i * cols..(i + 1) * cols];
            pick(row, &next[..cols], &mut cur[i * cols..]);
        }
        let next_start = (b + 1) * size_r;
        for (i, dst) in dst.chunks_exact_mut(cols).enumerate() {
            if i > 0 {
                let row = &mut block[(i - 1) * cols..i * cols];
                extended(next_start + i - 1, row);
                if i == 1 {
                    prefix.copy_from_slice(row);
                } else {
                    pick(row, &prefix, &mut scratch);
                    std::mem::swap(&mut prefix, &mut scratch);
                }
            }
            pick(&suffix[i * cols..(i + 1) * cols], &prefix, dst);
        }
        // The next block's last row completes its prefix.
        if next_start + size_r <= m_rows {
            let row = &mut block[last..];
            extended(next_start + size_r - 1, row);
            pick(row, &prefix, &mut scratch);
            std::mem::swap(&mut prefix, &mut scratch);
        }
    }
}

/// 2D minimum filter (`scipy.ndimage.minimum_filter`), O(H·W) independent of window size.
pub fn minimum_filter2d_f64(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; img.len()];
    minimum_filter2d_f64_into(img, rows, cols, size_r, size_c, mode, &mut out);
    out
}

/// [`minimum_filter2d_f64`] into a caller-provided image.
pub fn minimum_filter2d_f64_into(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
    out: &mut [f64],
) {
    minmax_filter2d_into(img, rows, cols, size_r, size_c, mode, false, out);
}

/// 2D maximum filter (`scipy.ndimage.maximum_filter`), O(H·W) independent of window size.
pub fn maximum_filter2d_f64(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; img.len()];
    maximum_filter2d_f64_into(img, rows, cols, size_r, size_c, mode, &mut out);
    out
}

/// [`maximum_filter2d_f64`] into a caller-provided image.
pub fn maximum_filter2d_f64_into(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
    out: &mut [f64],
) {
    minmax_filter2d_into(img, rows, cols, size_r, size_c, mode, true, out);
}

// ============================================================================
// 4. Rank, median & percentile filters (`median_filter1d`, `median_filter2d`, `percentile_filter1d`)
// ============================================================================

/// 1D rank/percentile filter (`scipy.ndimage.percentile_filter`).
pub fn percentile_filter1d_f64(
    input: &[f64],
    mut percentile: f64,
    size: usize,
    mode: NdMode,
) -> Vec<f64> {
    let n = input.len();
    if n == 0 || size <= 1 {
        return input.to_vec();
    }
    if percentile < 0.0 {
        percentile += 100.0;
    }
    assert!((0.0..=100.0).contains(&percentile), "invalid percentile");
    let rank = if percentile == 100.0 {
        size - 1
    } else {
        ((size as f64) * percentile / 100.0) as usize
    };
    let pl = size / 2;
    let pr = size - 1 - pl;
    let mut padded = vec![0.0_f64; n + size - 1];
    pad_1d_into(input, pl, pr, mode, &mut padded);
    let mut buf = vec![0.0_f64; size];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        buf.copy_from_slice(&padded[i..i + size]);
        let (_, med, _) = buf.select_nth_unstable_by(rank, |a, b| a.total_cmp(b));
        out.push(*med);
    }
    out
}

/// 1D median filter (`scipy.ndimage.median_filter` on 1D arrays).
pub fn median_filter1d_f64(input: &[f64], size: usize, mode: NdMode) -> Vec<f64> {
    let n = input.len();
    if n == 0 || size <= 1 {
        return input.to_vec();
    }
    let rank = size / 2;
    let pl = size / 2;
    let pr = size - 1 - pl;
    let mut padded = vec![0.0_f64; n + size - 1];
    pad_1d_into(input, pl, pr, mode, &mut padded);
    let mut buf = vec![0.0_f64; size];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        buf.copy_from_slice(&padded[i..i + size]);
        let (_, med, _) = buf.select_nth_unstable_by(rank, |a, b| a.total_cmp(b));
        out.push(*med);
    }
    out
}

/// 2D median filter (`scipy.ndimage.median_filter` with square/rectangular `size_r × size_c` window).
pub fn median_filter2d_f64(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; img.len()];
    median_filter2d_f64_into(img, rows, cols, size_r, size_c, mode, &mut out);
    out
}

/// [`median_filter2d_f64`] into a caller-provided image.
pub fn median_filter2d_f64_into(
    img: &[f64],
    rows: usize,
    cols: usize,
    size_r: usize,
    size_c: usize,
    mode: NdMode,
    out: &mut [f64],
) {
    assert_eq!(img.len(), rows * cols);
    assert_eq!(out.len(), rows * cols);
    if rows == 0 || cols == 0 || (size_r <= 1 && size_c <= 1) {
        out.copy_from_slice(img);
        return;
    }
    let k = size_r * size_c;
    let rank = k / 2;
    let lead_r = size_r / 2;
    let lead_c = size_c / 2;
    let pw = cols + size_c - 1;
    let cval = match mode {
        NdMode::Constant(c) => c,
        _ => 0.0,
    };

    // A strip of the image extended on all sides, so that the window loops have no boundary checks.
    let step = strip_rows(cols).min(rows);
    let mut padded = vec![0.0_f64; (step + size_r - 1) * pw];
    let mut win = vec![0.0_f64; k];
    for (s, out) in out.chunks_mut(step * cols).enumerate() {
        let n = out.len() / cols;
        for (r, line) in padded.chunks_exact_mut(pw).enumerate().take(n + size_r - 1) {
            match map_index((s * step + r) as isize - lead_r as isize, rows, mode) {
                Some(sr) => pad_1d_into(
                    &img[sr * cols..(sr + 1) * cols],
                    lead_c,
                    size_c - 1 - lead_c,
                    mode,
                    line,
                ),
                None => line.fill(cval),
            }
        }
        // Fixed-size path for the common 5×5 window.
        if size_r == 5 && size_c == 5 {
            let mut win = [0.0_f64; 25];
            for (r, out_row) in out.chunks_exact_mut(cols).enumerate() {
                let r0 = &padded[r * pw..];
                let r1 = &padded[(r + 1) * pw..];
                let r2 = &padded[(r + 2) * pw..];
                let r3 = &padded[(r + 3) * pw..];
                let r4 = &padded[(r + 4) * pw..];
                for (c, o) in out_row.iter_mut().enumerate() {
                    win[0..5].copy_from_slice(&r0[c..c + 5]);
                    win[5..10].copy_from_slice(&r1[c..c + 5]);
                    win[10..15].copy_from_slice(&r2[c..c + 5]);
                    win[15..20].copy_from_slice(&r3[c..c + 5]);
                    win[20..25].copy_from_slice(&r4[c..c + 5]);
                    let (_, med, _) = win.select_nth_unstable_by(12, |a, b| a.total_cmp(b));
                    *o = *med;
                }
            }
            continue;
        }
        for (r, out_row) in out.chunks_exact_mut(cols).enumerate() {
            for (c, o) in out_row.iter_mut().enumerate() {
                for (dr, w) in win.chunks_exact_mut(size_c).enumerate() {
                    let start = (r + dr) * pw + c;
                    w.copy_from_slice(&padded[start..start + size_c]);
                }
                let (_, med, _) = win.select_nth_unstable_by(rank, |a, b| a.total_cmp(b));
                *o = *med;
            }
        }
    }
}

// ============================================================================
// 5. Binary morphology, connected-component labeling, and O(H·W) Euclidean Distance Transform
// ============================================================================

/// 2D binary erosion (`scipy.ndimage.binary_erosion`, `border_value = false`).
/// `full_8conn = false` uses the default 3×3 cross (4-neighbors + center); `true` uses full 3×3.
pub fn binary_erosion_2d(mask: &[bool], rows: usize, cols: usize, full_8conn: bool) -> Vec<bool> {
    assert_eq!(mask.len(), rows * cols);
    let mut out = vec![false; rows * cols];
    if rows < 3 || cols < 3 {
        return out;
    }
    // Border pixels always erode to `false` under SciPy's default `border_value=0`.
    for r in 1..(rows - 1) {
        let up = &mask[(r - 1) * cols..r * cols];
        let cur = &mask[r * cols..(r + 1) * cols];
        let dn = &mask[(r + 1) * cols..(r + 2) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        if full_8conn {
            for c in 1..(cols - 1) {
                dst[c] = up[c - 1]
                    && up[c]
                    && up[c + 1]
                    && cur[c - 1]
                    && cur[c]
                    && cur[c + 1]
                    && dn[c - 1]
                    && dn[c]
                    && dn[c + 1];
            }
        } else {
            for c in 1..(cols - 1) {
                dst[c] = cur[c] && up[c] && dn[c] && cur[c - 1] && cur[c + 1];
            }
        }
    }
    out
}

/// 2D binary dilation (`scipy.ndimage.binary_dilation`, `border_value = false`).
pub fn binary_dilation_2d(mask: &[bool], rows: usize, cols: usize, full_8conn: bool) -> Vec<bool> {
    assert_eq!(mask.len(), rows * cols);
    let mut out = vec![false; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let mut v = mask[r * cols + c];
            if !v && r > 0 {
                v |= mask[(r - 1) * cols + c];
            }
            if !v && r + 1 < rows {
                v |= mask[(r + 1) * cols + c];
            }
            if !v && c > 0 {
                v |= mask[r * cols + (c - 1)];
            }
            if !v && c + 1 < cols {
                v |= mask[r * cols + (c + 1)];
            }
            if full_8conn && !v {
                if r > 0 && c > 0 {
                    v |= mask[(r - 1) * cols + (c - 1)];
                }
                if r > 0 && c + 1 < cols {
                    v |= mask[(r - 1) * cols + (c + 1)];
                }
                if r + 1 < rows && c > 0 {
                    v |= mask[(r + 1) * cols + (c - 1)];
                }
                if r + 1 < rows && c + 1 < cols {
                    v |= mask[(r + 1) * cols + (c + 1)];
                }
            }
            out[r * cols + c] = v;
        }
    }
    out
}

/// 2D connected-component labeling (`scipy.ndimage.label`).
/// Uses Wu's optimal decision tree for 8-connected components and pre-flattened Pass 2.
/// Assigns canonical `1..=num_features` IDs in row-major first-encounter order (matching SciPy).
pub fn label_2d(mask: &[bool], rows: usize, cols: usize, full_8conn: bool) -> (Vec<u32>, u32) {
    assert_eq!(mask.len(), rows * cols);
    let n = rows * cols;
    if n == 0 {
        return (Vec::new(), 0);
    }
    let mut labels = vec![0u32; n];
    let mut parent: Vec<u32> = Vec::with_capacity((n / 4).max(16));
    parent.push(0); // 1-indexed Union-Find

    #[inline(always)]
    fn find(parent: &mut [u32], mut x: u32) -> u32 {
        while parent[x as usize] != x {
            let p = parent[x as usize];
            parent[x as usize] = parent[p as usize];
            x = p;
        }
        x
    }
    #[inline(always)]
    fn union(parent: &mut [u32], a: u32, b: u32) -> u32 {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra < rb {
            parent[rb as usize] = ra;
            ra
        } else if rb < ra {
            parent[ra as usize] = rb;
            rb
        } else {
            ra
        }
    }

    // Row 0: only left neighbor exists for both 4-conn and 8-conn
    {
        let mrow = &mask[..cols];
        let lrow = &mut labels[..cols];
        let mut left = 0u32;
        for c in 0..cols {
            if mrow[c] {
                if left == 0 {
                    let new_id = parent.len() as u32;
                    parent.push(new_id);
                    left = new_id;
                }
                lrow[c] = left;
            } else {
                left = 0;
            }
        }
    }

    if full_8conn {
        // Wu-Otoo-Suzuki optimal 8-connected decision tree:
        // Neighbor layout around current pixel x=(r, c):
        //   a=(r-1,c-1)  b=(r-1,c)  c_n=(r-1,c+1)
        //   d=(r,c-1)    x
        for r in 1..rows {
            let mrow = &mask[r * cols..(r + 1) * cols];
            let (prev_part, cur_part) = labels.split_at_mut(r * cols);
            let prev = &prev_part[(r - 1) * cols..r * cols];
            let cur = &mut cur_part[..cols];

            // Column 0 (no a, no d)
            let mut left = 0u32;
            if mrow[0] {
                let b = prev[0];
                let cn = if cols > 1 { prev[1] } else { 0 };
                left = if b != 0 {
                    b
                } else if cn != 0 {
                    cn
                } else {
                    let new_id = parent.len() as u32;
                    parent.push(new_id);
                    new_id
                };
                cur[0] = left;
            }

            // Interior columns 1..cols-1 (zero boundary checks!)
            if cols >= 2 {
                let mut a = prev[0];
                let mut b = prev[1];
                for c in 1..(cols - 1) {
                    let cn = prev[c + 1];
                    if mrow[c] {
                        left = if b != 0 {
                            b
                        } else if cn != 0 {
                            if a != 0 {
                                union(&mut parent, cn, a)
                            } else if left != 0 {
                                union(&mut parent, cn, left)
                            } else {
                                cn
                            }
                        } else if a != 0 {
                            a
                        } else if left != 0 {
                            left
                        } else {
                            let new_id = parent.len() as u32;
                            parent.push(new_id);
                            new_id
                        };
                        cur[c] = left;
                    } else {
                        left = 0;
                    }
                    a = b;
                    b = cn;
                }

                // Last column cols-1 (no cn)
                let last = cols - 1;
                if mrow[last] {
                    cur[last] = if b != 0 {
                        b
                    } else if a != 0 {
                        a
                    } else if left != 0 {
                        left
                    } else {
                        let new_id = parent.len() as u32;
                        parent.push(new_id);
                        new_id
                    };
                }
            }
        }
    } else {
        // 4-connected: only up (b) and left (d)
        for r in 1..rows {
            let mrow = &mask[r * cols..(r + 1) * cols];
            let (prev_part, cur_part) = labels.split_at_mut(r * cols);
            let prev = &prev_part[(r - 1) * cols..r * cols];
            let cur = &mut cur_part[..cols];
            let mut left = 0u32;
            for c in 0..cols {
                if mrow[c] {
                    let up = prev[c];
                    left = if up != 0 {
                        if left != 0 && left != up {
                            union(&mut parent, up, left)
                        } else {
                            up
                        }
                    } else if left != 0 {
                        left
                    } else {
                        let new_id = parent.len() as u32;
                        parent.push(new_id);
                        new_id
                    };
                    cur[c] = left;
                } else {
                    left = 0;
                }
            }
        }
    }

    // Flatten Union-Find table in O(num_provisional) so Pass 2 has zero pointer-chasing!
    let mut remap = vec![0u32; parent.len()];
    let mut next_id = 0u32;
    for i in 1..parent.len() {
        let root = find(&mut parent, i as u32) as usize;
        parent[i] = root as u32;
    }

    // Pass 2: assign dense sequential IDs in row-major first-encounter order (matching SciPy).
    for lbl in &mut labels {
        let v = *lbl;
        if v != 0 {
            let root = parent[v as usize] as usize;
            let mapped = remap[root];
            if mapped == 0 {
                next_id += 1;
                remap[root] = next_id;
                *lbl = next_id;
            } else {
                *lbl = mapped;
            }
        }
    }
    (labels, next_id)
}

/// Exact O(H·W) 2D Euclidean Distance Transform (`scipy.ndimage.distance_transform_edt`)
/// using the Felzenszwalb-Huttenlocher separable lower-envelope parabola algorithm.
pub fn distance_transform_edt_2d(mask: &[bool], rows: usize, cols: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; mask.len()];
    distance_transform_edt_2d_into(mask, rows, cols, &mut out);
    out
}

/// [`distance_transform_edt_2d`] into a caller-provided image.
pub fn distance_transform_edt_2d_into(mask: &[bool], rows: usize, cols: usize, g: &mut [f64]) {
    assert_eq!(mask.len(), rows * cols);
    assert_eq!(g.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return;
    }
    let inf = ((rows * rows + cols * cols) as f64) + 1.0;

    // Pass 1: exact squared vertical distance to nearest `false` pixel (row-major!).
    // Top-down scan
    for c in 0..cols {
        g[c] = if mask[c] { inf } else { 0.0 };
    }
    for r in 1..rows {
        let (prev_part, cur_part) = g.split_at_mut(r * cols);
        let prev = &prev_part[(r - 1) * cols..r * cols];
        let cur = &mut cur_part[..cols];
        let mrow = &mask[r * cols..(r + 1) * cols];
        for c in 0..cols {
            cur[c] = if mrow[c] { prev[c] + 1.0 } else { 0.0 };
        }
    }
    // Bottom-up scan + square
    for r in (0..rows - 1).rev() {
        let (cur_part, next_part) = g.split_at_mut((r + 1) * cols);
        let cur = &mut cur_part[r * cols..(r + 1) * cols];
        let next = &next_part[..cols];
        for c in 0..cols {
            let cand = next[c] + 1.0;
            if cand < cur[c] {
                cur[c] = cand;
            }
        }
    }
    for v in g.iter_mut() {
        if *v < inf {
            *v *= *v;
        }
    }

    // Pass 2: exact 1D parabolic lower envelope along every row (Felzenszwalb-Huttenlocher).
    let mut f = vec![0.0_f64; cols];
    let mut v = vec![0usize; cols];
    let mut z = vec![0.0_f64; cols + 1];

    for dst in g.chunks_exact_mut(cols) {
        f.copy_from_slice(dst);
        let mut k = 0usize;
        v[0] = 0;
        z[0] = f64::NEG_INFINITY;
        z[1] = f64::INFINITY;

        for q in 1..cols {
            let fq = f[q];
            if fq >= inf {
                continue;
            }
            let qf = q as f64;
            loop {
                let vk = v[k];
                let fvk = f[vk];
                if fvk >= inf {
                    // Replace sentinel infinity parabola at v[0]
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                let vf = vk as f64;
                let s = ((fq + qf * qf) - (fvk + vf * vf)) / (2.0 * (qf - vf));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f64::NEG_INFINITY;
                        z[1] = f64::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f64::INFINITY;
                    break;
                }
            }
        }

        if f[v[0]] >= inf {
            dst.fill(0.0);
            continue;
        }
        let mut k_scan = 0usize;
        for (q, d) in dst.iter_mut().enumerate().take(cols) {
            let qf = q as f64;
            while z[k_scan + 1] < qf {
                k_scan += 1;
            }
            let vk = v[k_scan];
            let d_col = qf - (vk as f64);
            *d = (d_col * d_col + f[vk]).sqrt();
        }
    }
}
