//! C ABI for the `fft` area. Cython side: `scipy/_rattle/_c_fft.pyx`.

use crate::abi::{DECLINED, OK, guard, slice, slice_mut};
use crate::nd::{Strided, map_lines};
use rattle_signal::{
    DctNorm, DctNormExt, DctType, dct_f64, dct_type_f64, dctn_f64, dst_f64, dst_type_f64, dstn_f64,
    fft_7smooth_f64, fft_into_f64, fft2_f64, fftn_f64, fht_f64, fhtoffset, hfft_f64, hfft2_f64,
    hfftn_f64, idct_f64, idct_type_f64, idctn_f64, idst_f64, idst_type_f64, idstn_f64,
    ifft_7smooth_f64, ifft_inplace_f64, ifft2_f64, ifftn_f64, ifht_f64, ihfft_f64, ihfft2_f64,
    ihfftn_f64, irfft_f64, irfft2_f64, irfftn_f64, is_5smooth, is_7smooth, rfft_f64, rfft2_f64,
    rfftn_f64,
};

/// Interleaved complex128 layout matching NumPy (`complex128`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct C128 {
    re: f64,
    im: f64,
}

#[inline]
fn decode_dct_type(kind: i32) -> Option<DctType> {
    match kind {
        1 => Some(DctType::Type1),
        2 => Some(DctType::Type2),
        3 => Some(DctType::Type3),
        4 => Some(DctType::Type4),
        _ => None,
    }
}

#[inline]
fn decode_dct_norm(inorm: i32) -> Option<DctNormExt> {
    match inorm {
        0 => Some(DctNormExt::Backward),
        1 => Some(DctNormExt::Ortho),
        2 => Some(DctNormExt::Forward),
        _ => None,
    }
}

#[inline]
fn is_nonpositive_integer(x: f64) -> bool {
    x.is_finite() && x <= 0.0 && x == x.floor()
}

#[inline]
fn shape_product(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, &n| acc.checked_mul(n))
}

#[inline]
fn scale_c128_slice(out: &mut [C128], scale: f64, conj: bool) {
    if conj {
        if scale == 1.0 {
            for z in out {
                z.im = -z.im;
            }
        } else {
            for z in out {
                z.re *= scale;
                z.im = -z.im * scale;
            }
        }
    } else if scale != 1.0 {
        for z in out {
            z.re *= scale;
            z.im *= scale;
        }
    }
}

/// 1-D (or batched along `axis`) complex-to-complex or real-to-complex FFT/IFFT.
///
/// `inorm`: 0 = unscaled, 1 = `1/sqrt(n)`, 2 = `1/n`.
/// When `in_is_complex == 0`, `in_ptr` holds `f64`; otherwise interleaved `complex128`.
/// `out_ptr` always holds interleaved `complex128`. In-place is safe when `in_is_complex != 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_c2c_1d_f64(
    in_ptr: *const f64,
    in_is_complex: i32,
    out_ptr: *mut f64,
    ndim: usize,
    shape: *const isize,
    in_strides: *const isize,
    out_strides: *const isize,
    axis: usize,
    forward: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || !(0..=2).contains(&inorm) {
            return DECLINED;
        }
        let shape_s = slice(shape, ndim);
        if shape_s.iter().any(|&s| s <= 0) {
            return DECLINED;
        }
        let n = shape_s[axis] as usize;
        let fwd = forward != 0;
        let out_v = Strided::new(out_ptr.cast::<C128>(), ndim, shape, out_strides);

        if in_is_complex != 0 {
            let in_v = Strided::new(in_ptr.cast_mut().cast::<C128>(), ndim, shape, in_strides);
            let mut in_r = vec![0.0f64; n];
            let mut in_i = vec![0.0f64; n];
            let mut out_r = vec![0.0f64; n];
            let mut out_i = vec![0.0f64; n];
            let use_ifft = !fwd && inorm == 2;
            let conj = !fwd && inorm != 2;
            let scale = if use_ifft || inorm == 0 {
                1.0
            } else if inorm == 1 {
                1.0 / (n as f64).sqrt()
            } else {
                1.0 / (n as f64)
            };
            let is_5 = is_5smooth(n);
            let is_7_only = !is_5 && is_7smooth(n);

            map_lines(
                in_v,
                out_v,
                axis,
                |line_in: &[C128], line_out: &mut [C128]| {
                    if n == 1 {
                        line_out[0] = line_in[0];
                        return;
                    }
                    if conj {
                        for (k, z) in line_in.iter().enumerate() {
                            in_r[k] = z.re;
                            in_i[k] = -z.im;
                        }
                    } else {
                        for (k, z) in line_in.iter().enumerate() {
                            in_r[k] = z.re;
                            in_i[k] = z.im;
                        }
                    }
                    if use_ifft {
                        if is_7_only {
                            let (rr, ri) = ifft_7smooth_f64(&in_r, &in_i);
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = rr[k];
                                dst.im = ri[k];
                            }
                        } else {
                            ifft_inplace_f64(&mut in_r, &mut in_i);
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = in_r[k];
                                dst.im = in_i[k];
                            }
                        }
                    } else if is_7_only {
                        let (rr, ri) = fft_7smooth_f64(&in_r, &in_i);
                        if conj {
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = rr[k] * scale;
                                dst.im = -ri[k] * scale;
                            }
                        } else if scale == 1.0 {
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = rr[k];
                                dst.im = ri[k];
                            }
                        } else {
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = rr[k] * scale;
                                dst.im = ri[k] * scale;
                            }
                        }
                    } else {
                        fft_into_f64(&in_r, &in_i, &mut out_r, &mut out_i);
                        if conj {
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = out_r[k] * scale;
                                dst.im = -out_i[k] * scale;
                            }
                        } else if scale == 1.0 {
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = out_r[k];
                                dst.im = out_i[k];
                            }
                        } else {
                            for (k, dst) in line_out.iter_mut().enumerate() {
                                dst.re = out_r[k] * scale;
                                dst.im = out_i[k] * scale;
                            }
                        }
                    }
                },
            );
        } else {
            let in_v = Strided::new(in_ptr.cast_mut(), ndim, shape, in_strides);
            let scale = match inorm {
                0 => 1.0,
                1 => 1.0 / (n as f64).sqrt(),
                _ => 1.0 / (n as f64),
            };
            let conj = !fwd;
            map_lines(
                in_v,
                out_v,
                axis,
                |line_in: &[f64], line_out: &mut [C128]| {
                    if n == 1 {
                        line_out[0] = C128 {
                            re: line_in[0],
                            im: 0.0,
                        };
                        return;
                    }
                    let (rr, ri) = rfft_f64(line_in);
                    let h = rr.len();
                    if conj {
                        for k in 0..h {
                            line_out[k] = C128 {
                                re: rr[k] * scale,
                                im: -ri[k] * scale,
                            };
                        }
                        for (k, dst) in line_out.iter_mut().enumerate().take(n).skip(h) {
                            let s = n - k;
                            *dst = C128 {
                                re: rr[s] * scale,
                                im: ri[s] * scale,
                            };
                        }
                    } else if scale == 1.0 {
                        for k in 0..h {
                            line_out[k] = C128 {
                                re: rr[k],
                                im: ri[k],
                            };
                        }
                        for (k, dst) in line_out.iter_mut().enumerate().take(n).skip(h) {
                            let s = n - k;
                            *dst = C128 {
                                re: rr[s],
                                im: -ri[s],
                            };
                        }
                    } else {
                        for k in 0..h {
                            line_out[k] = C128 {
                                re: rr[k] * scale,
                                im: ri[k] * scale,
                            };
                        }
                        for (k, dst) in line_out.iter_mut().enumerate().take(n).skip(h) {
                            let s = n - k;
                            *dst = C128 {
                                re: rr[s] * scale,
                                im: -ri[s] * scale,
                            };
                        }
                    }
                },
            );
        }
        OK
    })
}

/// C-contiguous N-D (`ndim >= 2`) complex-to-complex or real-to-complex FFT/IFFT over all axes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_c2c_nd_f64(
    in_ptr: *const f64,
    in_is_complex: i32,
    out_ptr: *mut f64,
    ndim: usize,
    shape: *const usize,
    forward: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim < 2 || !(0..=2).contains(&inorm) {
            return DECLINED;
        }
        let shape_s = slice(shape, ndim);
        if shape_s.contains(&0) {
            return DECLINED;
        }
        let Some(total) = shape_product(shape_s) else {
            return DECLINED;
        };
        let fwd = forward != 0;
        let use_ifft = !fwd && inorm == 2;
        let conj = !fwd && inorm != 2;
        let scale = if use_ifft || inorm == 0 {
            1.0
        } else if inorm == 1 {
            1.0 / (total as f64).sqrt()
        } else {
            1.0 / (total as f64)
        };

        let mut re = Vec::with_capacity(total);
        let mut im = Vec::with_capacity(total);
        if in_is_complex != 0 {
            let src = slice(in_ptr.cast::<C128>(), total);
            if conj {
                for z in src {
                    re.push(z.re);
                    im.push(-z.im);
                }
            } else {
                for z in src {
                    re.push(z.re);
                    im.push(z.im);
                }
            }
        } else {
            let src = slice(in_ptr, total);
            re.extend_from_slice(src);
            im.resize(total, 0.0);
        }

        let (rr, ri) = if use_ifft {
            if ndim == 2 {
                ifft2_f64(&re, &im, shape_s[0], shape_s[1])
            } else {
                ifftn_f64(&re, &im, shape_s)
            }
        } else if ndim == 2 {
            fft2_f64(&re, &im, shape_s[0], shape_s[1])
        } else {
            fftn_f64(&re, &im, shape_s)
        };

        let dst = slice_mut(out_ptr.cast::<C128>(), total);
        for (k, z) in dst.iter_mut().enumerate() {
            z.re = rr[k];
            z.im = ri[k];
        }
        scale_c128_slice(dst, scale, conj);
        OK
    })
}

/// 1-D (or batched along `axis`) real-to-complex FFT (`rfft` / `ihfft`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_r2c_1d_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape_in: *const isize,
    in_strides: *const isize,
    shape_out: *const isize,
    out_strides: *const isize,
    axis: usize,
    forward: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || !(0..=2).contains(&inorm) {
            return DECLINED;
        }
        let s_in = slice(shape_in, ndim);
        let s_out = slice(shape_out, ndim);
        if s_in.iter().any(|&s| s <= 0) || s_out.iter().any(|&s| s <= 0) {
            return DECLINED;
        }
        let n = s_in[axis] as usize;
        if s_out[axis] as usize != n / 2 + 1 {
            return DECLINED;
        }
        let fwd = forward != 0;
        let use_ihfft = !fwd && inorm == 2;
        let conj = !fwd && inorm != 2;
        let scale = if use_ihfft || inorm == 0 {
            1.0
        } else if inorm == 1 {
            1.0 / (n as f64).sqrt()
        } else {
            1.0 / (n as f64)
        };

        let in_v = Strided::new(in_ptr.cast_mut(), ndim, shape_in, in_strides);
        let out_v = Strided::new(out_ptr.cast::<C128>(), ndim, shape_out, out_strides);

        map_lines(
            in_v,
            out_v,
            axis,
            |line_in: &[f64], line_out: &mut [C128]| {
                if use_ihfft {
                    let (rr, ri) = ihfft_f64(line_in, None);
                    for (k, dst) in line_out.iter_mut().enumerate() {
                        dst.re = rr[k];
                        dst.im = ri[k];
                    }
                } else {
                    let (rr, ri) = rfft_f64(line_in);
                    for (k, dst) in line_out.iter_mut().enumerate() {
                        dst.re = rr[k];
                        dst.im = ri[k];
                    }
                    scale_c128_slice(line_out, scale, conj);
                }
            },
        );
        OK
    })
}

/// C-contiguous N-D (`ndim >= 2`) real-to-complex FFT (`rfft2`/`rfftn`/`ihfft2`/`ihfftn`)
/// over all axes in ascending order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_r2c_nd_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape: *const usize,
    forward: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim < 2 || !(0..=2).contains(&inorm) {
            return DECLINED;
        }
        let shape_s = slice(shape, ndim);
        if shape_s.contains(&0) {
            return DECLINED;
        }
        let Some(total) = shape_product(shape_s) else {
            return DECLINED;
        };
        let n_last = shape_s[ndim - 1];
        let h_last = n_last / 2 + 1;
        let out_total = (total / n_last) * h_last;
        let fwd = forward != 0;
        let use_ihfft = !fwd && inorm == 2;
        let conj = !fwd && inorm != 2;
        let scale = if use_ihfft || inorm == 0 {
            1.0
        } else if inorm == 1 {
            1.0 / (total as f64).sqrt()
        } else {
            1.0 / (total as f64)
        };

        let src = slice(in_ptr, total);
        let (rr, ri) = if use_ihfft {
            if ndim == 2 {
                let (r, i, _, _) = ihfft2_f64(src, shape_s[0], shape_s[1]);
                (r, i)
            } else {
                let (r, i, _) = ihfftn_f64(src, shape_s);
                (r, i)
            }
        } else if ndim == 2 {
            let (r, i, _, _) = rfft2_f64(src, shape_s[0], shape_s[1]);
            (r, i)
        } else {
            let (r, i, _) = rfftn_f64(src, shape_s);
            (r, i)
        };

        let dst = slice_mut(out_ptr.cast::<C128>(), out_total);
        for (k, z) in dst.iter_mut().enumerate() {
            z.re = rr[k];
            z.im = ri[k];
        }
        scale_c128_slice(dst, scale, conj);
        OK
    })
}

/// 1-D (or batched along `axis`) complex-to-real FFT (`irfft` / `hfft`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_c2r_1d_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape_in: *const isize,
    in_strides: *const isize,
    shape_out: *const isize,
    out_strides: *const isize,
    axis: usize,
    lastsize: usize,
    forward: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || lastsize == 0 || !(0..=2).contains(&inorm) {
            return DECLINED;
        }
        let s_in = slice(shape_in, ndim);
        let s_out = slice(shape_out, ndim);
        if s_in.iter().any(|&s| s <= 0) || s_out.iter().any(|&s| s <= 0) {
            return DECLINED;
        }
        let h_in = s_in[axis] as usize;
        if s_out[axis] as usize != lastsize || lastsize / 2 + 1 != h_in {
            return DECLINED;
        }
        let fwd = forward != 0;
        // Exact duality: hfft(conj(z), n) = n * irfft(z, n).
        let use_irfft = inorm == 2;
        let conj = (fwd && inorm == 2) || (!fwd && inorm != 2);
        let scale = if inorm == 1 {
            1.0 / (lastsize as f64).sqrt()
        } else {
            1.0
        };

        let in_v = Strided::new(in_ptr.cast_mut().cast::<C128>(), ndim, shape_in, in_strides);
        let out_v = Strided::new(out_ptr, ndim, shape_out, out_strides);
        let mut in_r = vec![0.0f64; h_in];
        let mut in_i = vec![0.0f64; h_in];

        map_lines(
            in_v,
            out_v,
            axis,
            |line_in: &[C128], line_out: &mut [f64]| {
                if conj {
                    for (k, z) in line_in.iter().enumerate() {
                        in_r[k] = z.re;
                        in_i[k] = -z.im;
                    }
                } else {
                    for (k, z) in line_in.iter().enumerate() {
                        in_r[k] = z.re;
                        in_i[k] = z.im;
                    }
                }
                let res = if use_irfft {
                    irfft_f64(&in_r, &in_i, Some(lastsize))
                } else {
                    hfft_f64(&in_r, &in_i, Some(lastsize))
                };
                if scale == 1.0 {
                    line_out.copy_from_slice(&res);
                } else {
                    for (dst, &v) in line_out.iter_mut().zip(&res) {
                        *dst = v * scale;
                    }
                }
            },
        );
        OK
    })
}

/// C-contiguous N-D (`ndim >= 2`) complex-to-real FFT (`irfft2`/`irfftn`/`hfft2`/`hfftn`)
/// over all axes in ascending order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_c2r_nd_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape_in: *const usize,
    lastsize: usize,
    forward: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim < 2 || lastsize == 0 || !(0..=2).contains(&inorm) {
            return DECLINED;
        }
        let s_in = slice(shape_in, ndim);
        if s_in.contains(&0) {
            return DECLINED;
        }
        let h_last = s_in[ndim - 1];
        if lastsize / 2 + 1 != h_last {
            return DECLINED;
        }
        let Some(in_total) = shape_product(s_in) else {
            return DECLINED;
        };
        let outer = in_total / h_last;
        let Some(out_total) = outer.checked_mul(lastsize) else {
            return DECLINED;
        };
        let fwd = forward != 0;
        let use_irfft = inorm == 2;
        let conj = (fwd && inorm == 2) || (!fwd && inorm != 2);
        let scale = if inorm == 1 {
            1.0 / (out_total as f64).sqrt()
        } else {
            1.0
        };

        let src = slice(in_ptr.cast::<C128>(), in_total);
        let mut re = Vec::with_capacity(in_total);
        let mut im = Vec::with_capacity(in_total);
        if conj {
            for z in src {
                re.push(z.re);
                im.push(-z.im);
            }
        } else {
            for z in src {
                re.push(z.re);
                im.push(z.im);
            }
        }

        let res = if use_irfft {
            if ndim == 2 {
                irfft2_f64(&re, &im, s_in[0], s_in[1], Some(lastsize))
            } else {
                irfftn_f64(&re, &im, s_in, Some(lastsize))
            }
        } else if ndim == 2 {
            hfft2_f64(&re, &im, s_in[0], s_in[1], Some(lastsize))
        } else {
            hfftn_f64(&re, &im, s_in, Some(lastsize))
        };

        let dst = slice_mut(out_ptr, out_total);
        if scale == 1.0 {
            dst.copy_from_slice(&res);
        } else {
            for (d, &v) in dst.iter_mut().zip(&res) {
                *d = v * scale;
            }
        }
        OK
    })
}

/// 1-D (or batched along `axis`) DCT/DST Types I–IV with `orthogonalize=None`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_r2r_1d_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape: *const isize,
    in_strides: *const isize,
    out_strides: *const isize,
    axis: usize,
    is_dst: i32,
    kind: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim {
            return DECLINED;
        }
        let (Some(dct_kind), Some(dct_norm)) = (decode_dct_type(kind), decode_dct_norm(inorm))
        else {
            return DECLINED;
        };
        let shape_s = slice(shape, ndim);
        if shape_s.iter().any(|&s| s <= 0) {
            return DECLINED;
        }
        let n = shape_s[axis] as usize;
        let dst_flag = is_dst != 0;
        if !dst_flag && dct_kind == DctType::Type1 && n < 2 {
            return DECLINED;
        }
        let in_v = Strided::new(in_ptr.cast_mut(), ndim, shape, in_strides);
        let out_v = Strided::new(out_ptr, ndim, shape, out_strides);

        map_lines(
            in_v,
            out_v,
            axis,
            |line_in: &[f64], line_out: &mut [f64]| {
                let res = match (dst_flag, dct_kind, dct_norm) {
                    (false, DctType::Type2, DctNormExt::Backward) => {
                        dct_f64(line_in, DctNorm::Backward)
                    }
                    (false, DctType::Type2, DctNormExt::Ortho) => dct_f64(line_in, DctNorm::Ortho),
                    (false, DctType::Type3, DctNormExt::Forward) => {
                        idct_f64(line_in, DctNorm::Backward)
                    }
                    (false, DctType::Type3, DctNormExt::Ortho) => idct_f64(line_in, DctNorm::Ortho),
                    (true, DctType::Type2, DctNormExt::Backward) => {
                        dst_f64(line_in, DctNorm::Backward)
                    }
                    (true, DctType::Type2, DctNormExt::Ortho) => dst_f64(line_in, DctNorm::Ortho),
                    (true, DctType::Type3, DctNormExt::Forward) => {
                        idst_f64(line_in, DctNorm::Backward)
                    }
                    (true, DctType::Type3, DctNormExt::Ortho) => idst_f64(line_in, DctNorm::Ortho),
                    (false, DctType::Type3, _) => {
                        idct_type_f64(line_in, DctType::Type2, inorm_dual(dct_norm))
                    }
                    (true, DctType::Type3, _) => {
                        idst_type_f64(line_in, DctType::Type2, inorm_dual(dct_norm))
                    }
                    (false, _, _) => dct_type_f64(line_in, dct_kind, dct_norm),
                    (true, _, _) => dst_type_f64(line_in, dct_kind, dct_norm),
                };
                line_out.copy_from_slice(&res);
            },
        );
        OK
    })
}

#[inline]
fn inorm_dual(norm: DctNormExt) -> DctNormExt {
    match norm {
        DctNormExt::Backward => DctNormExt::Forward,
        DctNormExt::Ortho => DctNormExt::Ortho,
        DctNormExt::Forward => DctNormExt::Backward,
    }
}

/// C-contiguous N-D (`ndim >= 2`) DCT/DST Types I–IV over all axes with `orthogonalize=None`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_r2r_nd_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape: *const usize,
    is_dst: i32,
    kind: i32,
    inorm: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim < 2 {
            return DECLINED;
        }
        let (Some(dct_kind), Some(dct_norm)) = (decode_dct_type(kind), decode_dct_norm(inorm))
        else {
            return DECLINED;
        };
        let shape_s = slice(shape, ndim);
        if shape_s.contains(&0) {
            return DECLINED;
        }
        let dst_flag = is_dst != 0;
        if !dst_flag && dct_kind == DctType::Type1 && shape_s.iter().any(|&s| s < 2) {
            return DECLINED;
        }
        let Some(total) = shape_product(shape_s) else {
            return DECLINED;
        };
        let src = slice(in_ptr, total);
        let res = match (dst_flag, dct_kind) {
            (false, DctType::Type3) => {
                idctn_f64(src, shape_s, DctType::Type2, inorm_dual(dct_norm))
            }
            (true, DctType::Type3) => idstn_f64(src, shape_s, DctType::Type2, inorm_dual(dct_norm)),
            (false, _) => dctn_f64(src, shape_s, dct_kind, dct_norm),
            (true, _) => dstn_f64(src, shape_s, dct_kind, dct_norm),
        };
        slice_mut(out_ptr, total).copy_from_slice(&res);
        OK
    })
}

/// Fast Hankel Transform (`fht` / `ifht`) along `axis`. Declines on singular transforms so
/// SciPy emits its standard warning.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_fht_f64(
    in_ptr: *const f64,
    out_ptr: *mut f64,
    ndim: usize,
    shape: *const isize,
    in_strides: *const isize,
    out_strides: *const isize,
    axis: usize,
    dln: f64,
    mu: f64,
    offset: f64,
    bias: f64,
    inverse: i32,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0 || axis >= ndim || !dln.is_finite() || dln == 0.0 {
            return DECLINED;
        }
        if !mu.is_finite() || !offset.is_finite() || !bias.is_finite() {
            return DECLINED;
        }
        let xp = (mu + 1.0 + bias) * 0.5;
        let xm = (mu + 1.0 - bias) * 0.5;
        let xp_pole = is_nonpositive_integer(xp);
        let xm_pole = is_nonpositive_integer(xm);
        let inv = inverse != 0;
        if (!inv && xp_pole && !xm_pole) || (inv && xm_pole && !xp_pole) {
            return DECLINED;
        }
        let shape_s = slice(shape, ndim);
        if shape_s.iter().any(|&s| s <= 0) {
            return DECLINED;
        }
        let in_v = Strided::new(in_ptr.cast_mut(), ndim, shape, in_strides);
        let out_v = Strided::new(out_ptr, ndim, shape, out_strides);

        map_lines(
            in_v,
            out_v,
            axis,
            |line_in: &[f64], line_out: &mut [f64]| {
                let res = if inv {
                    ifht_f64(line_in, dln, mu, offset, bias)
                } else {
                    fht_f64(line_in, dln, mu, offset, bias)
                };
                line_out.copy_from_slice(&res);
            },
        );
        OK
    })
}

/// Optimal low-ringing logarithmic offset matching `scipy.fft.fhtoffset`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_fft_fhtoffset(
    dln: f64,
    mu: f64,
    initial: f64,
    bias: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if !dln.is_finite()
            || dln == 0.0
            || !mu.is_finite()
            || !initial.is_finite()
            || !bias.is_finite()
        {
            return DECLINED;
        }
        *out = fhtoffset(dln, mu, initial, bias);
        OK
    })
}
