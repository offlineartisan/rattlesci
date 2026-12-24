//! C ABI for the `sigfilt` area. Cython side: `scipy/_rattle/_c_sigfilt.pyx`.

use std::f64::consts::PI;
use std::mem::size_of;

use rattle_signal::PadType;

use crate::abi::{DECLINED, OK, guard, slice, slice_mut};
use crate::nd::{Strided, map_lines};

/// Channels filtered per call: the width of the crate's widest interleaved bank.
const BANK: usize = 8;

/// Samples of a strided line gathered per call. The filter state carries over between calls, so a
/// long line is never copied whole: that costs more in cache misses and page faults than it saves.
const TILE: usize = 2048;

type Sosfilt<T> = fn(&[[T; 6]], &[T], &mut [T], &mut [T], usize, usize);
type Lfilter<T> = fn(&[T], &[T], &[T], &mut [T], &mut [T], usize, usize);
type Upfirdn<T> = fn(&[T], &[T], usize, usize, usize, usize) -> Vec<T>;

/// The crate filters out of place and SciPy in place. Copying one bank at a time through a reused
/// buffer keeps the copy in cache; copying all of `x` first costs more than the filter saves.
unsafe fn sosfilt_in_place<T: Copy>(
    kernel: Sosfilt<T>,
    sos: *const T,
    n_sections: usize,
    x: *mut T,
    zi: *mut T,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    let (sos, x, zi) = unsafe {
        (
            slice(sos.cast::<[T; 6]>(), n_sections),
            slice_mut(x, n_signals * n_samples),
            slice_mut(zi, n_signals * n_sections * 2),
        )
    };
    let mut input = Vec::with_capacity(BANK.min(n_signals) * n_samples);
    for (x, zi) in x
        .chunks_mut(BANK * n_samples)
        .zip(zi.chunks_mut(BANK * n_sections * 2))
    {
        input.clear();
        input.extend_from_slice(x);
        kernel(sos, &input, x, zi, x.len() / n_samples, n_samples);
    }
    OK
}

/// `sos`: `n_sections * 6`. `x`: `n_signals * n_samples`, filtered in place. `zi`:
/// `n_signals * n_sections * 2`, updated in place. All C-contiguous; no length may be zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sosfilt_f64(
    sos: *const f64,
    n_sections: usize,
    x: *mut f64,
    zi: *mut f64,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        let kernel = rattle_signal::sosfilt_f64;
        sosfilt_in_place(kernel, sos, n_sections, x, zi, n_signals, n_samples)
    })
}

/// Single-precision [`rsci_sosfilt_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sosfilt_f32(
    sos: *const f32,
    n_sections: usize,
    x: *mut f32,
    zi: *mut f32,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        let kernel = rattle_signal::sosfilt_f32;
        sosfilt_in_place(kernel, sos, n_sections, x, zi, n_signals, n_samples)
    })
}

unsafe fn lfilter_contig<T: Copy + Default + PartialEq>(
    kernel: Lfilter<T>,
    b: *const T,
    nb: usize,
    a: *const T,
    na: usize,
    x: *const T,
    out: *mut T,
    zi: *const T,
    zf: *mut T,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    if nb == 0 || na == 0 || n_signals == 0 || n_samples == 0 {
        return DECLINED;
    }
    let nfilt = nb.max(na);
    if nfilt < 2 {
        return DECLINED;
    }
    let (b, a, x, out) = unsafe {
        (
            slice(b, nb),
            slice(a, na),
            slice(x, n_signals * n_samples),
            slice_mut(out, n_signals * n_samples),
        )
    };
    if a[0] == T::default() {
        return DECLINED;
    }
    let zlen = nfilt - 1;
    let has_zi = !zi.is_null() && !zf.is_null();
    if has_zi {
        let zi_s = unsafe { slice(zi, n_signals * zlen) };
        let zf_s = unsafe { slice_mut(zf, n_signals * zlen) };
        for (((xc, oc), zic), zfc) in x
            .chunks(BANK * n_samples)
            .zip(out.chunks_mut(BANK * n_samples))
            .zip(zi_s.chunks(BANK * zlen))
            .zip(zf_s.chunks_mut(BANK * zlen))
        {
            zfc.copy_from_slice(zic);
            kernel(b, a, xc, oc, zfc, xc.len() / n_samples, n_samples);
        }
    } else {
        let mut z_buf = vec![T::default(); BANK.min(n_signals) * zlen];
        for (xc, oc) in x
            .chunks(BANK * n_samples)
            .zip(out.chunks_mut(BANK * n_samples))
        {
            let sigs = xc.len() / n_samples;
            let zb = &mut z_buf[..sigs * zlen];
            zb.fill(T::default());
            kernel(b, a, xc, oc, zb, sigs, n_samples);
        }
    }
    OK
}

unsafe fn lfilter_strided<T: Copy + Default + PartialEq>(
    kernel: Lfilter<T>,
    b: *const T,
    nb: usize,
    a: *const T,
    na: usize,
    ndim: usize,
    shape: *const isize,
    x: *const T,
    x_strides: *const isize,
    out: *mut T,
    out_strides: *const isize,
    zi: *const T,
    zi_strides: *const isize,
    zf: *mut T,
    zf_strides: *const isize,
    axis: usize,
) -> i32 {
    if nb == 0 || na == 0 || ndim == 0 || axis >= ndim {
        return DECLINED;
    }
    let nfilt = nb.max(na);
    if nfilt < 2 {
        return DECLINED;
    }
    let (b, a, shape, x_strides, out_strides) = unsafe {
        (
            slice(b, nb),
            slice(a, na),
            slice(shape, ndim),
            slice(x_strides, ndim),
            slice(out_strides, ndim),
        )
    };
    if a[0] == T::default() {
        return DECLINED;
    }
    for &len in shape {
        if len <= 0 {
            return DECLINED;
        }
    }
    let n_samples = shape[axis] as usize;
    let zlen = nfilt - 1;
    let has_zi = !zi.is_null() && !zf.is_null() && !zi_strides.is_null() && !zf_strides.is_null();
    let (zi_st, zf_st) = if has_zi {
        unsafe { (slice(zi_strides, ndim), slice(zf_strides, ndim)) }
    } else {
        (&[][..], &[][..])
    };
    let s_in = x_strides[axis];
    let s_out = out_strides[axis];
    let elem = size_of::<T>() as isize;
    let direct_in = n_samples <= 1 || s_in == elem;
    let direct_out = n_samples <= 1 || s_out == elem;
    let tile = if direct_in && direct_out {
        n_samples
    } else {
        n_samples.min(TILE)
    };
    let mut buf_in = vec![T::default(); if direct_in { 0 } else { tile }];
    let mut buf_out = vec![T::default(); if direct_out { 0 } else { tile }];
    let mut z_line = vec![T::default(); zlen];

    let mut idx = vec![0isize; ndim];
    let (mut off_x, mut off_o, mut off_zi, mut off_zf) = (0isize, 0isize, 0isize, 0isize);
    loop {
        unsafe {
            let p_x = x.byte_offset(off_x);
            let p_o = out.byte_offset(off_o);
            if has_zi {
                let p_zi = zi.byte_offset(off_zi);
                let sz = zi_st[axis];
                for (i, v) in z_line.iter_mut().enumerate() {
                    *v = *p_zi.byte_offset(i as isize * sz);
                }
            } else {
                z_line.fill(T::default());
            }
            for start in (0..n_samples).step_by(tile) {
                let len = tile.min(n_samples - start);
                let p_x = p_x.byte_offset(start as isize * s_in);
                let p_o = p_o.byte_offset(start as isize * s_out);
                let line_in = if direct_in {
                    slice(p_x, len)
                } else {
                    for (i, v) in buf_in[..len].iter_mut().enumerate() {
                        *v = *p_x.byte_offset(i as isize * s_in);
                    }
                    &buf_in[..len]
                };
                if direct_out {
                    kernel(b, a, line_in, slice_mut(p_o, len), &mut z_line, 1, len);
                } else {
                    kernel(b, a, line_in, &mut buf_out[..len], &mut z_line, 1, len);
                    for (i, v) in buf_out[..len].iter().enumerate() {
                        *p_o.byte_offset(i as isize * s_out) = *v;
                    }
                }
            }
            if has_zi {
                let p_zf = zf.byte_offset(off_zf);
                let sz = zf_st[axis];
                for (i, v) in z_line.iter().enumerate() {
                    *p_zf.byte_offset(i as isize * sz) = *v;
                }
            }
        }
        let mut d = ndim;
        loop {
            if d == 0 {
                return OK;
            }
            d -= 1;
            if d == axis {
                continue;
            }
            idx[d] += 1;
            off_x += x_strides[d];
            off_o += out_strides[d];
            if has_zi {
                off_zi += zi_st[d];
                off_zf += zf_st[d];
            }
            if idx[d] < shape[d] {
                break;
            }
            off_x -= idx[d] * x_strides[d];
            off_o -= idx[d] * out_strides[d];
            if has_zi {
                off_zi -= idx[d] * zi_st[d];
                off_zf -= idx[d] * zf_st[d];
            }
            idx[d] = 0;
        }
    }
}

/// C-contiguous last-axis DF2T `lfilter` (`f64`). `zi`/`zf` may both be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_lfilter_f64(
    b: *const f64,
    nb: usize,
    a: *const f64,
    na: usize,
    x: *const f64,
    out: *mut f64,
    zi: *const f64,
    zf: *mut f64,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        lfilter_contig(
            rattle_signal::lfilter_f64,
            b,
            nb,
            a,
            na,
            x,
            out,
            zi,
            zf,
            n_signals,
            n_samples,
        )
    })
}

/// Single-precision [`rsci_lfilter_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_lfilter_f32(
    b: *const f32,
    nb: usize,
    a: *const f32,
    na: usize,
    x: *const f32,
    out: *mut f32,
    zi: *const f32,
    zf: *mut f32,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        lfilter_contig(
            rattle_signal::lfilter_f32,
            b,
            nb,
            a,
            na,
            x,
            out,
            zi,
            zf,
            n_signals,
            n_samples,
        )
    })
}

/// Strided N-D DF2T `lfilter` (`f64`) along `axis`. `x`/`out` must be disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_lfilter_strided_f64(
    b: *const f64,
    nb: usize,
    a: *const f64,
    na: usize,
    ndim: usize,
    shape: *const isize,
    x: *const f64,
    x_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    zi: *const f64,
    zi_strides: *const isize,
    zf: *mut f64,
    zf_strides: *const isize,
    axis: usize,
) -> i32 {
    guard(|| unsafe {
        lfilter_strided(
            rattle_signal::lfilter_f64,
            b,
            nb,
            a,
            na,
            ndim,
            shape,
            x,
            x_strides,
            out,
            out_strides,
            zi,
            zi_strides,
            zf,
            zf_strides,
            axis,
        )
    })
}

/// Single-precision [`rsci_lfilter_strided_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_lfilter_strided_f32(
    b: *const f32,
    nb: usize,
    a: *const f32,
    na: usize,
    ndim: usize,
    shape: *const isize,
    x: *const f32,
    x_strides: *const isize,
    out: *mut f32,
    out_strides: *const isize,
    zi: *const f32,
    zi_strides: *const isize,
    zf: *mut f32,
    zf_strides: *const isize,
    axis: usize,
) -> i32 {
    guard(|| unsafe {
        lfilter_strided(
            rattle_signal::lfilter_f32,
            b,
            nb,
            a,
            na,
            ndim,
            shape,
            x,
            x_strides,
            out,
            out_strides,
            zi,
            zi_strides,
            zf,
            zf_strides,
            axis,
        )
    })
}

unsafe fn upfirdn_contig<T: Copy>(
    kernel: Upfirdn<T>,
    h: *const T,
    nh: usize,
    x: *const T,
    out: *mut T,
    n_signals: usize,
    len_x: usize,
    len_out: usize,
    up: usize,
    down: usize,
) -> i32 {
    if nh == 0 || n_signals == 0 || len_x == 0 || len_out == 0 || up == 0 || down == 0 {
        return DECLINED;
    }
    if rattle_signal::upfirdn_out_len(len_x, nh, up, down) != len_out {
        return DECLINED;
    }
    let (h, x, out) = unsafe {
        (
            slice(h, nh),
            slice(x, n_signals * len_x),
            slice_mut(out, n_signals * len_out),
        )
    };
    for (xc, oc) in x.chunks(BANK * len_x).zip(out.chunks_mut(BANK * len_out)) {
        let sigs = xc.len() / len_x;
        let y = kernel(h, xc, sigs, len_x, up, down);
        oc.copy_from_slice(&y);
    }
    OK
}

unsafe fn upfirdn_strided<T: Copy + Default>(
    kernel: Upfirdn<T>,
    h: *const T,
    nh: usize,
    ndim: usize,
    x: *const T,
    x_shape: *const isize,
    x_strides: *const isize,
    out: *mut T,
    out_shape: *const isize,
    out_strides: *const isize,
    up: usize,
    down: usize,
    axis: usize,
) -> i32 {
    if nh == 0 || ndim == 0 || axis >= ndim || up == 0 || down == 0 {
        return DECLINED;
    }
    let (h, xs, os) = unsafe { (slice(h, nh), slice(x_shape, ndim), slice(out_shape, ndim)) };
    for d in 0..ndim {
        if xs[d] <= 0 || os[d] <= 0 || (d != axis && xs[d] != os[d]) {
            return DECLINED;
        }
    }
    let len_x = xs[axis] as usize;
    let len_out = os[axis] as usize;
    if rattle_signal::upfirdn_out_len(len_x, nh, up, down) != len_out {
        return DECLINED;
    }
    let in_view = unsafe { Strided::new(x as *mut T, ndim, x_shape, x_strides) };
    let out_view = unsafe { Strided::new(out, ndim, out_shape, out_strides) };
    unsafe {
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = kernel(h, line_in, 1, len_x, up, down);
            line_out.copy_from_slice(&y);
        });
    }
    OK
}

/// C-contiguous last-axis zero-padded `upfirdn` (`f64`, `mode='constant'`, `cval=0`).
/// Caller must ensure `h` is finite to avoid `0 * nan` boundary mismatch with SciPy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_upfirdn_f64(
    h: *const f64,
    nh: usize,
    x: *const f64,
    out: *mut f64,
    n_signals: usize,
    len_x: usize,
    len_out: usize,
    up: usize,
    down: usize,
) -> i32 {
    guard(|| unsafe {
        upfirdn_contig(
            rattle_signal::upfirdn_f64,
            h,
            nh,
            x,
            out,
            n_signals,
            len_x,
            len_out,
            up,
            down,
        )
    })
}

/// Single-precision [`rsci_upfirdn_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_upfirdn_f32(
    h: *const f32,
    nh: usize,
    x: *const f32,
    out: *mut f32,
    n_signals: usize,
    len_x: usize,
    len_out: usize,
    up: usize,
    down: usize,
) -> i32 {
    guard(|| unsafe {
        upfirdn_contig(
            rattle_signal::upfirdn_f32,
            h,
            nh,
            x,
            out,
            n_signals,
            len_x,
            len_out,
            up,
            down,
        )
    })
}

/// Strided N-D zero-padded `upfirdn` (`f64`, `mode='constant'`, `cval=0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_upfirdn_strided_f64(
    h: *const f64,
    nh: usize,
    ndim: usize,
    x: *const f64,
    x_shape: *const isize,
    x_strides: *const isize,
    out: *mut f64,
    out_shape: *const isize,
    out_strides: *const isize,
    up: usize,
    down: usize,
    axis: usize,
) -> i32 {
    guard(|| unsafe {
        upfirdn_strided(
            rattle_signal::upfirdn_f64,
            h,
            nh,
            ndim,
            x,
            x_shape,
            x_strides,
            out,
            out_shape,
            out_strides,
            up,
            down,
            axis,
        )
    })
}

/// Single-precision [`rsci_upfirdn_strided_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_upfirdn_strided_f32(
    h: *const f32,
    nh: usize,
    ndim: usize,
    x: *const f32,
    x_shape: *const isize,
    x_strides: *const isize,
    out: *mut f32,
    out_shape: *const isize,
    out_strides: *const isize,
    up: usize,
    down: usize,
    axis: usize,
) -> i32 {
    guard(|| unsafe {
        upfirdn_strided(
            rattle_signal::upfirdn_f32,
            h,
            nh,
            ndim,
            x,
            x_shape,
            x_strides,
            out,
            out_shape,
            out_strides,
            up,
            down,
            axis,
        )
    })
}

/// C-contiguous last-axis `sosfiltfilt` (`f64`).
/// `padtype`: 0=Odd, 1=Even, 2=Constant, 3=None.
/// Computes `zi` using SciPy's exact `lfilter_zi` recurrence order (to match bit-for-bit, since
/// `rattle_signal::lfilter_zi_biquad` differs by ~1e-14 on steep filters) and delegates both
/// passes to `rattle_signal::sosfilt_f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sosfiltfilt_f64(
    sos: *const f64,
    n_sections: usize,
    x: *const f64,
    out: *mut f64,
    n_signals: usize,
    n_samples: usize,
    padtype: i32,
    has_padlen: i32,
    padlen: usize,
) -> i32 {
    guard(|| unsafe {
        if n_sections == 0 || n_signals == 0 || n_samples == 0 {
            return DECLINED;
        }
        let pad = match padtype {
            0 => PadType::Odd,
            1 => PadType::Even,
            2 => PadType::Constant,
            3 => PadType::None,
            _ => return DECLINED,
        };
        let sos_s = slice(sos.cast::<[f64; 6]>(), n_sections);
        let mut zi_unit = Vec::with_capacity(n_sections);
        let mut scale = 1.0_f64;
        for s in sos_s {
            let a0 = s[3];
            if a0 == 0.0 || !a0.is_finite() {
                return DECLINED;
            }
            let (b0, b1, b2) = if a0 != 1.0 {
                (s[0] / a0, s[1] / a0, s[2] / a0)
            } else {
                (s[0], s[1], s[2])
            };
            let (a1, a2) = if a0 != 1.0 {
                (s[4] / a0, s[5] / a0)
            } else {
                (s[4], s[5])
            };
            let sum_a = 1.0 + a1 + a2;
            let raw_sum_a = s[3] + s[4] + s[5];
            if sum_a == 0.0 || raw_sum_a == 0.0 || !sum_a.is_finite() || !raw_sum_a.is_finite() {
                return DECLINED;
            }
            let y_inf = (b0 + b1 + b2) / sum_a;
            let z1 = b2 - y_inf * a2;
            let z0 = z1 + (b1 - y_inf * a1);
            zi_unit.push([scale * z0, scale * z1]);
            let raw_sum_b = s[0] + s[1] + s[2];
            scale *= raw_sum_b / raw_sum_a;
        }
        let zeros_b2 = sos_s.iter().filter(|s| s[2] == 0.0).count();
        let zeros_a2 = sos_s.iter().filter(|s| s[5] == 0.0).count();
        let ntaps = 2 * n_sections + 1 - zeros_b2.min(zeros_a2);
        let padlen_opt = if has_padlen != 0 { Some(padlen) } else { None };
        let edge = match pad {
            PadType::None => 0,
            _ => padlen_opt.unwrap_or(3 * ntaps),
        };
        if edge > 0 && n_samples <= edge {
            return DECLINED;
        }
        let x_s = slice(x, n_signals * n_samples);
        let out_s = slice_mut(out, n_signals * n_samples);
        let ext_len = n_samples + 2 * edge;
        let max_sigs = BANK.min(n_signals);
        let mut ext = vec![0.0_f64; max_sigs * ext_len];
        let mut y_fwd = vec![0.0_f64; max_sigs * ext_len];
        let mut zi = vec![0.0_f64; max_sigs * n_sections * 2];

        for (xc, oc) in x_s
            .chunks(BANK * n_samples)
            .zip(out_s.chunks_mut(BANK * n_samples))
        {
            let sigs = xc.len() / n_samples;
            let ext_c = &mut ext[..sigs * ext_len];
            let y_c = &mut y_fwd[..sigs * ext_len];
            let zi_c = &mut zi[..sigs * n_sections * 2];
            for sig in 0..sigs {
                let src = &xc[sig * n_samples..(sig + 1) * n_samples];
                let dst = &mut ext_c[sig * ext_len..(sig + 1) * ext_len];
                let left_end = src[0];
                let right_end = src[n_samples - 1];
                match pad {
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
                let x0 = dst[0];
                for s in 0..n_sections {
                    zi_c[(sig * n_sections + s) * 2] = zi_unit[s][0] * x0;
                    zi_c[(sig * n_sections + s) * 2 + 1] = zi_unit[s][1] * x0;
                }
            }
            rattle_signal::sosfilt_f64(sos_s, ext_c, y_c, zi_c, sigs, ext_len);
            for sig in 0..sigs {
                let fwd = &y_c[sig * ext_len..(sig + 1) * ext_len];
                let rev = &mut ext_c[sig * ext_len..(sig + 1) * ext_len];
                for k in 0..ext_len {
                    rev[k] = fwd[ext_len - 1 - k];
                }
                let y0 = rev[0];
                for s in 0..n_sections {
                    zi_c[(sig * n_sections + s) * 2] = zi_unit[s][0] * y0;
                    zi_c[(sig * n_sections + s) * 2 + 1] = zi_unit[s][1] * y0;
                }
            }
            rattle_signal::sosfilt_f64(sos_s, ext_c, y_c, zi_c, sigs, ext_len);
            for sig in 0..sigs {
                let back = &y_c[sig * ext_len..(sig + 1) * ext_len];
                let dst = &mut oc[sig * n_samples..(sig + 1) * n_samples];
                for k in 0..n_samples {
                    dst[k] = back[ext_len - 1 - (edge + k)];
                }
            }
        }
        OK
    })
}

/// C-contiguous 2-D separable mirror-symmetric FIR filter (`f64`).
/// Declines when the image is smaller than the filter along either axis (where SciPy 1.18.1 reads
/// out of bounds).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sepfir2d_f64(
    input: *const f64,
    out: *mut f64,
    rows: usize,
    cols: usize,
    hrow: *const f64,
    nhrow: usize,
    hcol: *const f64,
    nhcol: usize,
) -> i32 {
    guard(|| unsafe {
        if rows == 0
            || cols == 0
            || nhrow == 0
            || nhcol == 0
            || nhrow % 2 != 1
            || nhcol % 2 != 1
            || cols < nhrow
            || rows < nhcol
        {
            return DECLINED;
        }
        let inp = slice(input, rows * cols);
        let out_s = slice_mut(out, rows * cols);
        let hr = slice(hrow, nhrow);
        let hc = slice(hcol, nhcol);
        let y = rattle_signal::sepfir2d_f64(inp, rows, cols, hr, hc);
        out_s.copy_from_slice(&y);
        OK
    })
}

fn symiir_precision(precision: f64) -> f64 {
    if precision <= 0.0 || precision > 1.0 {
        1e-11
    } else {
        precision
    }
}

fn symiir_converges(n: usize, tol: f64, mut coef: impl FnMut(usize) -> f64) -> bool {
    for k in 0..n {
        let c = coef(k);
        if c * c <= tol && k + 1 < n {
            return true;
        }
    }
    false
}

fn symiir2_hc(k: usize, cs: f64, r: f64, omega: f64) -> f64 {
    let kf = k as f64;
    let base = cs * r.powf(kf);
    if omega == 0.0 {
        base * (kf + 1.0)
    } else if omega == PI {
        base * (kf + 1.0) * (1.0 - 2.0 * (k % 2) as f64)
    } else {
        base * (omega * (kf + 1.0)).sin() / omega.sin()
    }
}

fn symiir2_hs(k: isize, cs: f64, rsq: f64, omega: f64) -> f64 {
    let k = k.unsigned_abs();
    let kf = k as f64;
    let cssq = cs * cs;
    let rsupk = rsq.powf(kf / 2.0);
    if omega == 0.0 || omega == PI {
        let d = 1.0 - rsq;
        let c0 = (1.0 + rsq) / (d * d * d) * cssq;
        let sign = if omega == 0.0 {
            1.0
        } else {
            1.0 - 2.0 * (k % 2) as f64
        };
        let gamma = (1.0 - rsq) / (1.0 + rsq) * sign;
        return c0 * rsupk * (1.0 + gamma * kf);
    }
    let c0 = cssq * (1.0 + rsq) / (1.0 - rsq) / (1.0 - 2.0 * rsq * (2.0 * omega).cos() + rsq * rsq);
    let gamma = (1.0 - rsq) / (1.0 + rsq) / omega.tan();
    c0 * rsupk * ((omega * kf).cos() + gamma * (omega * kf).sin())
}

/// C-contiguous 1-D or batched 2-D `symiirorder1` (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_symiirorder1_f64(
    input: *const f64,
    out: *mut f64,
    n_signals: usize,
    n_samples: usize,
    c0: f64,
    z1: f64,
    precision: f64,
) -> i32 {
    guard(|| unsafe {
        if n_signals == 0
            || n_samples < 2
            || !c0.is_finite()
            || !z1.is_finite()
            || z1.abs() >= 1.0
            || precision.is_nan()
        {
            return DECLINED;
        }
        let prec = symiir_precision(precision);
        let mut pow = 1.0_f64;
        if !symiir_converges(n_samples, prec * prec, |_| {
            pow *= z1;
            pow
        }) {
            return DECLINED;
        }
        let inp = slice(input, n_signals * n_samples);
        let out_s = slice_mut(out, n_signals * n_samples);
        for (src, dst) in inp
            .chunks_exact(n_samples)
            .zip(out_s.chunks_exact_mut(n_samples))
        {
            let y = rattle_signal::symiirorder1_f64(src, c0, z1, precision);
            dst.copy_from_slice(&y);
        }
        OK
    })
}

/// C-contiguous 1-D or batched 2-D `symiirorder2` (`f64`).
/// Declines for `r < 0` because Rust's `f64::powf` returns NaN for negative bases.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_symiirorder2_f64(
    input: *const f64,
    out: *mut f64,
    n_signals: usize,
    n_samples: usize,
    r: f64,
    omega: f64,
    precision: f64,
) -> i32 {
    guard(|| unsafe {
        if n_signals == 0
            || n_samples < 3
            || !r.is_finite()
            || !(0.0..1.0).contains(&r)
            || !omega.is_finite()
            || precision.is_nan()
        {
            return DECLINED;
        }
        let rsq = r * r;
        let a2 = 2.0 * r * omega.cos();
        let cs = 1.0 - a2 + rsq;
        let prec = symiir_precision(precision);
        let (tol_fwd, tol_bwd) = (prec * prec, prec);
        let hc = |k: usize| symiir2_hc(k, cs, r, omega);
        let hs = |k: isize| symiir2_hs(k, cs, rsq, omega);
        if !symiir_converges(n_samples, tol_fwd, |k| hc(k + 1))
            || !symiir_converges(n_samples, tol_fwd, |k| hc(k + 2))
            || !symiir_converges(n_samples, tol_bwd, |k| hs(k as isize) + hs(k as isize + 1))
            || !symiir_converges(n_samples, tol_bwd, |k| {
                hs(k as isize - 1) + hs(k as isize + 2)
            })
        {
            return DECLINED;
        }
        let inp = slice(input, n_signals * n_samples);
        let out_s = slice_mut(out, n_signals * n_samples);
        for (src, dst) in inp
            .chunks_exact(n_samples)
            .zip(out_s.chunks_exact_mut(n_samples))
        {
            let y = rattle_signal::symiirorder2_f64(src, r, omega, precision);
            dst.copy_from_slice(&y);
        }
        OK
    })
}

/// 1-D `cspline1d` (`f64`). Declines for `n < 2` (SciPy omits `* 6.0` for `n == 1`) and
/// `lamb` in `(0, 1/144]` or `lamb < 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_cspline1d_f64(
    signal: *const f64,
    n: usize,
    lamb: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n < 2 || !lamb.is_finite() || (lamb != 0.0 && (lamb <= 1.0 / 144.0 || n < 3)) {
            return DECLINED;
        }
        let sig = slice(signal, n);
        let out_s = slice_mut(out, n);
        let y = rattle_signal::cspline1d(sig, lamb);
        out_s.copy_from_slice(&y);
        OK
    })
}

/// 1-D `qspline1d` (`f64`). Declines for `n < 2` (SciPy omits `* 8.0` for `n == 1`) and
/// `lamb != 0.0` (SciPy raises ValueError).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_qspline1d_f64(
    signal: *const f64,
    n: usize,
    lamb: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n < 2 || lamb != 0.0 {
            return DECLINED;
        }
        let sig = slice(signal, n);
        let out_s = slice_mut(out, n);
        let y = rattle_signal::qspline1d(sig, 0.0);
        out_s.copy_from_slice(&y);
        OK
    })
}

/// `cspline1d_eval` (`f64`). Declines if any scaled query coordinate is non-finite to avoid
/// non-termination in `mirror_coord`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_cspline1d_eval_f64(
    cj: *const f64,
    n_cj: usize,
    newx: *const f64,
    n_x: usize,
    dx: f64,
    x0: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_cj == 0 || n_x == 0 || !dx.is_finite() || dx == 0.0 || !x0.is_finite() {
            return DECLINED;
        }
        let cj_s = slice(cj, n_cj);
        let x_s = slice(newx, n_x);
        if x_s.iter().any(|&xv| !((xv - x0) / dx).is_finite()) {
            return DECLINED;
        }
        let out_s = slice_mut(out, n_x);
        let y = rattle_signal::cspline1d_eval(cj_s, x_s, dx, x0);
        out_s.copy_from_slice(&y);
        OK
    })
}

/// `qspline1d_eval` (`f64`). Declines if any scaled query coordinate is non-finite to avoid
/// non-termination in `mirror_coord`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_qspline1d_eval_f64(
    cj: *const f64,
    n_cj: usize,
    newx: *const f64,
    n_x: usize,
    dx: f64,
    x0: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_cj == 0 || n_x == 0 || !dx.is_finite() || dx == 0.0 || !x0.is_finite() {
            return DECLINED;
        }
        let cj_s = slice(cj, n_cj);
        let x_s = slice(newx, n_x);
        if x_s.iter().any(|&xv| !((xv - x0) / dx).is_finite()) {
            return DECLINED;
        }
        let out_s = slice_mut(out, n_x);
        let y = rattle_signal::qspline1d_eval(cj_s, x_s, dx, x0);
        out_s.copy_from_slice(&y);
        OK
    })
}

/// C-contiguous 2-D `cspline2d` (`f64`).
/// Calls `rattle_signal::symiirorder1_f64` / `symiirorder2_f64` separably (row pass then col pass)
/// with SciPy's exact default precision (`1e-6` when `precision < 0` or `>= 1`) and convergence
/// checks.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_cspline2d_f64(
    signal: *const f64,
    rows: usize,
    cols: usize,
    lamb: f64,
    precision: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if rows == 0 || cols == 0 || !lamb.is_finite() || precision.is_nan() {
            return DECLINED;
        }
        let prec = if !(0.0..1.0).contains(&precision) {
            1e-6
        } else {
            precision
        };
        let inp = slice(signal, rows * cols);
        let out_s = slice_mut(out, rows * cols);
        if lamb <= 1.0 / 144.0 {
            if rows < 2 || cols < 2 {
                return DECLINED;
            }
            let r = -2.0 + 3.0_f64.sqrt();
            let c0 = -r * 6.0;
            let mut pow = 1.0_f64;
            if !symiir_converges(cols, prec * prec, |_| {
                pow *= r;
                pow
            }) {
                return DECLINED;
            }
            let mut pow = 1.0_f64;
            if !symiir_converges(rows, prec * prec, |_| {
                pow *= r;
                pow
            }) {
                return DECLINED;
            }
            for (src, dst) in inp.chunks_exact(cols).zip(out_s.chunks_exact_mut(cols)) {
                let y = rattle_signal::symiirorder1_f64(src, c0, r, prec);
                dst.copy_from_slice(&y);
            }
            let mut col_in = vec![0.0_f64; rows];
            for c in 0..cols {
                for r_i in 0..rows {
                    col_in[r_i] = out_s[r_i * cols + c];
                }
                let y = rattle_signal::symiirorder1_f64(&col_in, c0, r, prec);
                for (r_i, &v) in y.iter().enumerate() {
                    out_s[r_i * cols + c] = v;
                }
            }
            OK
        } else {
            if rows < 3 || cols < 3 {
                return DECLINED;
            }
            let tmp = (3.0 + 144.0 * lamb).sqrt();
            let xi = 1.0 - 96.0 * lamb + 24.0 * lamb * tmp;
            let omega = ((144.0 * lamb - 1.0) / xi).sqrt().atan();
            let tmp2 = xi.sqrt();
            let r = ((24.0 * lamb - 1.0 - tmp2) / (24.0 * lamb))
                * ((48.0 * lamb + 24.0 * lamb * tmp).sqrt() / tmp2);
            if !r.is_finite() || !(0.0..1.0).contains(&r) || !omega.is_finite() {
                return DECLINED;
            }
            let rsq = r * r;
            let a2 = 2.0 * r * omega.cos();
            let cs = 1.0 - a2 + rsq;
            let hc = |k: usize| symiir2_hc(k, cs, r, omega);
            let hs = |k: isize| symiir2_hs(k, cs, rsq, omega);
            let (tol_fwd, tol_bwd) = (prec * prec, prec);
            for n in [cols, rows] {
                if !symiir_converges(n, tol_fwd, |k| hc(k + 1))
                    || !symiir_converges(n, tol_fwd, |k| hc(k + 2))
                    || !symiir_converges(n, tol_bwd, |k| hs(k as isize) + hs(k as isize + 1))
                    || !symiir_converges(n, tol_bwd, |k| hs(k as isize - 1) + hs(k as isize + 2))
                {
                    return DECLINED;
                }
            }
            for (src, dst) in inp.chunks_exact(cols).zip(out_s.chunks_exact_mut(cols)) {
                let y = rattle_signal::symiirorder2_f64(src, r, omega, prec);
                dst.copy_from_slice(&y);
            }
            let mut col_in = vec![0.0_f64; rows];
            for c in 0..cols {
                for r_i in 0..rows {
                    col_in[r_i] = out_s[r_i * cols + c];
                }
                let y = rattle_signal::symiirorder2_f64(&col_in, r, omega, prec);
                for (r_i, &v) in y.iter().enumerate() {
                    out_s[r_i * cols + c] = v;
                }
            }
            OK
        }
    })
}

/// C-contiguous 2-D `qspline2d` (`f64`).
/// Declines for `lamb > 0.0` (SciPy raises ValueError).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_qspline2d_f64(
    signal: *const f64,
    rows: usize,
    cols: usize,
    lamb: f64,
    precision: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if rows < 2 || cols < 2 || !lamb.is_finite() || lamb > 0.0 || precision.is_nan() {
            return DECLINED;
        }
        let prec = if !(0.0..1.0).contains(&precision) {
            1e-6
        } else {
            precision
        };
        let r = -3.0 + 2.0 * 2.0_f64.sqrt();
        let c0 = -r * 8.0;
        let mut pow = 1.0_f64;
        if !symiir_converges(cols, prec * prec, |_| {
            pow *= r;
            pow
        }) {
            return DECLINED;
        }
        let mut pow = 1.0_f64;
        if !symiir_converges(rows, prec * prec, |_| {
            pow *= r;
            pow
        }) {
            return DECLINED;
        }
        let inp = slice(signal, rows * cols);
        let out_s = slice_mut(out, rows * cols);
        for (src, dst) in inp.chunks_exact(cols).zip(out_s.chunks_exact_mut(cols)) {
            let y = rattle_signal::symiirorder1_f64(src, c0, r, prec);
            dst.copy_from_slice(&y);
        }
        let mut col_in = vec![0.0_f64; rows];
        for c in 0..cols {
            for r_i in 0..rows {
                col_in[r_i] = out_s[r_i * cols + c];
            }
            let y = rattle_signal::symiirorder1_f64(&col_in, c0, r, prec);
            for (r_i, &v) in y.iter().enumerate() {
                out_s[r_i * cols + c] = v;
            }
        }
        OK
    })
}

/// Elementwise `gauss_spline` (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gauss_spline_f64(
    x: *const f64,
    len: usize,
    n: usize,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if len == 0 {
            return DECLINED;
        }
        let x_s = slice(x, len);
        let out_s = slice_mut(out, len);
        let y = rattle_signal::gauss_spline(x_s, n);
        out_s.copy_from_slice(&y);
        OK
    })
}
