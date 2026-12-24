//! C ABI for the `design` area. Cython side: `scipy/_rattle/_c_design.pyx`.

use std::f64::consts::PI;
use std::mem::size_of;
use std::path::Path;

use rattle_signal::{
    C64, ChirpMethod, SavgolMode, StateSpace, WavFile, WavSamples, Zpk, barthann, bartlett,
    blackman, blackmanharris, bohman, chebwin, chirp_complex_f64, chirp_f64, cosine_window, dlsim,
    dpss, exponential_window, flattop, freqz, gaussian_window, gausspulse_f64, general_cosine,
    general_gaussian, general_hamming, hamming, hann, horner_complex_step_f64, kaiser,
    kaiser_bessel_derived, lanczos, lsim, nuttall, parzen, poly_root_mul_step_f64, read_wav_bytes,
    savgol_filter_f64, sawtooth_f64, sosfreqz, square_f64, sweep_poly_f64, taylor, triang, tukey,
    whittaker_henderson, write_wav,
};

use crate::abi::{DECLINED, OK, guard, slice, slice_mut};
use crate::nd::{Strided, map_lines};

/// Check that every element in a slice is finite.
#[inline]
fn all_finite(s: &[f64]) -> bool {
    s.iter().all(|v| v.is_finite())
}

// ============================================================================
// Frequency response & group delay
// ============================================================================

/// Evaluate digital filter frequency response `H(e^{j w})` at `wor_n` uniform frequencies.
/// Writes `w` (`wor_n`), `h_re` (`wor_n`), `h_im` (`wor_n`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_freqz_f64(
    b: *const f64,
    nb: usize,
    a: *const f64,
    na: usize,
    wor_n: usize,
    whole: i32,
    fs: f64,
    w_out: *mut f64,
    h_re_out: *mut f64,
    h_im_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if nb == 0 || na == 0 || wor_n == 0 || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let bs = slice(b, nb);
        let a_s = slice(a, na);
        if !all_finite(bs) || !all_finite(a_s) {
            return DECLINED;
        }
        let (w, re, im) = freqz(bs, a_s, wor_n, whole != 0);
        if !all_finite(&re) || !all_finite(&im) {
            return DECLINED;
        }
        let scale = fs / (2.0 * PI);
        let wo = slice_mut(w_out, wor_n);
        for (dst, src) in wo.iter_mut().zip(w.iter()) {
            *dst = *src * scale;
        }
        slice_mut(h_re_out, wor_n).copy_from_slice(&re);
        slice_mut(h_im_out, wor_n).copy_from_slice(&im);
        OK
    })
}

/// Evaluate digital SOS filter frequency response at `wor_n` uniform frequencies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sosfreqz_f64(
    sos: *const f64,
    n_sections: usize,
    wor_n: usize,
    whole: i32,
    fs: f64,
    w_out: *mut f64,
    h_re_out: *mut f64,
    h_im_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n_sections == 0 || wor_n == 0 || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let sos_flat = slice(sos, n_sections * 6);
        if !all_finite(sos_flat) {
            return DECLINED;
        }
        let sos_s = slice(sos.cast::<[f64; 6]>(), n_sections);
        let (w, re, im) = sosfreqz(sos_s, wor_n, whole != 0);
        if !all_finite(&re) || !all_finite(&im) {
            return DECLINED;
        }
        let scale = fs / (2.0 * PI);
        let wo = slice_mut(w_out, wor_n);
        for (dst, src) in wo.iter_mut().zip(w.iter()) {
            *dst = *src * scale;
        }
        slice_mut(h_re_out, wor_n).copy_from_slice(&re);
        slice_mut(h_im_out, wor_n).copy_from_slice(&im);
        OK
    })
}

/// Evaluate digital ZPK filter frequency response at `wor_n` uniform frequencies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_freqz_zpk_f64(
    z_re: *const f64,
    z_im: *const f64,
    nz: usize,
    p_re: *const f64,
    p_im: *const f64,
    np_len: usize,
    k: f64,
    wor_n: usize,
    whole: i32,
    fs: f64,
    w_out: *mut f64,
    h_re_out: *mut f64,
    h_im_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if wor_n == 0 || !k.is_finite() || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let zrs = slice(z_re, nz);
        let zis = slice(z_im, nz);
        let prs = slice(p_re, np_len);
        let pis = slice(p_im, np_len);
        if !all_finite(zrs) || !all_finite(zis) || !all_finite(prs) || !all_finite(pis) {
            return DECLINED;
        }
        let z: Vec<C64> = zrs
            .iter()
            .zip(zis.iter())
            .map(|(&r, &i)| C64::new(r, i))
            .collect();
        let p: Vec<C64> = prs
            .iter()
            .zip(pis.iter())
            .map(|(&r, &i)| C64::new(r, i))
            .collect();
        let (w, re, im) = rattle_signal::freqz_zpk(&Zpk { z, p, k }, wor_n, whole != 0);
        if !all_finite(&re) || !all_finite(&im) {
            return DECLINED;
        }
        let scale = fs / (2.0 * PI);
        let wo = slice_mut(w_out, wor_n);
        for (dst, src) in wo.iter_mut().zip(w.iter()) {
            *dst = *src * scale;
        }
        slice_mut(h_re_out, wor_n).copy_from_slice(&re);
        slice_mut(h_im_out, wor_n).copy_from_slice(&im);
        OK
    })
}

/// Evaluate analog filter frequency response `H(j*w)` at explicit frequencies `w`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_freqs_f64(
    b: *const f64,
    nb: usize,
    a: *const f64,
    na: usize,
    w: *const f64,
    nw: usize,
    h_re_out: *mut f64,
    h_im_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if nb == 0 || na == 0 || nw == 0 {
            return DECLINED;
        }
        let bs = slice(b, nb);
        let a_s = slice(a, na);
        let ws = slice(w, nw);
        if !all_finite(bs) || !all_finite(a_s) || !all_finite(ws) {
            return DECLINED;
        }
        let sr = vec![0.0_f64; nw];
        let mut num_r = vec![0.0_f64; nw];
        let mut num_i = vec![0.0_f64; nw];
        for &bk in bs {
            horner_complex_step_f64(&mut num_r, &mut num_i, &sr, ws, bk, 0.0);
        }
        let mut den_r = vec![0.0_f64; nw];
        let mut den_i = vec![0.0_f64; nw];
        for &ak in a_s {
            horner_complex_step_f64(&mut den_r, &mut den_i, &sr, ws, ak, 0.0);
        }
        let mut h_re = Vec::with_capacity(nw);
        let mut h_im = Vec::with_capacity(nw);
        for k in 0..nw {
            let num = C64::new(num_r[k], num_i[k]);
            let den = C64::new(den_r[k], den_i[k]);
            if den.norm_sq() == 0.0 {
                return DECLINED;
            }
            let h = num.div(den);
            if !h.re.is_finite() || !h.im.is_finite() {
                return DECLINED;
            }
            h_re.push(h.re);
            h_im.push(h.im);
        }
        slice_mut(h_re_out, nw).copy_from_slice(&h_re);
        slice_mut(h_im_out, nw).copy_from_slice(&h_im);
        OK
    })
}

/// Evaluate analog ZPK filter frequency response at explicit frequencies `w`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_freqs_zpk_f64(
    z_re: *const f64,
    z_im: *const f64,
    nz: usize,
    p_re: *const f64,
    p_im: *const f64,
    np_len: usize,
    k: f64,
    w: *const f64,
    nw: usize,
    h_re_out: *mut f64,
    h_im_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if nw == 0 || !k.is_finite() {
            return DECLINED;
        }
        let zrs = slice(z_re, nz);
        let zis = slice(z_im, nz);
        let prs = slice(p_re, np_len);
        let pis = slice(p_im, np_len);
        let ws = slice(w, nw);
        if !all_finite(zrs)
            || !all_finite(zis)
            || !all_finite(prs)
            || !all_finite(pis)
            || !all_finite(ws)
        {
            return DECLINED;
        }
        let sr = vec![0.0_f64; nw];
        let mut num_r = vec![1.0_f64; nw];
        let mut num_i = vec![0.0_f64; nw];
        for (&zr, &zi) in zrs.iter().zip(zis.iter()) {
            poly_root_mul_step_f64(&mut num_r, &mut num_i, &sr, ws, zr, zi);
        }
        let mut den_r = vec![1.0_f64; nw];
        let mut den_i = vec![0.0_f64; nw];
        for (&pr, &pi) in prs.iter().zip(pis.iter()) {
            poly_root_mul_step_f64(&mut den_r, &mut den_i, &sr, ws, pr, pi);
        }
        let mut h_re = Vec::with_capacity(nw);
        let mut h_im = Vec::with_capacity(nw);
        for idx in 0..nw {
            let den = C64::new(den_r[idx], den_i[idx]);
            if den.norm_sq() == 0.0 {
                return DECLINED;
            }
            let h = C64::new(num_r[idx], num_i[idx]).scale(k).div(den);
            if !h.re.is_finite() || !h.im.is_finite() {
                return DECLINED;
            }
            h_re.push(h.re);
            h_im.push(h.im);
        }
        slice_mut(h_re_out, nw).copy_from_slice(&h_re);
        slice_mut(h_im_out, nw).copy_from_slice(&h_im);
        OK
    })
}

/// Evaluate group delay at explicit frequencies `w` (or uniform grid if `w` is null).
/// Declines on singular or near-singular denominators (`|den| < 10 * EPSILON`) so SciPy
/// emits its exact warnings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_group_delay_f64(
    b: *const f64,
    nb: usize,
    a: *const f64,
    na: usize,
    w_in: *const f64,
    nw: usize,
    whole: i32,
    fs: f64,
    w_out: *mut f64,
    gd_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if nb == 0 || na == 0 || nw == 0 || !fs.is_finite() || fs <= 0.0 {
            return DECLINED;
        }
        let bs = slice(b, nb);
        let a_s = slice(a, na);
        if !all_finite(bs) || !all_finite(a_s) {
            return DECLINED;
        }
        let nc = nb + na - 1;
        let mut c = vec![0.0_f64; nc];
        for (i, &bi) in bs.iter().enumerate() {
            for (j, &aj) in a_s.iter().rev().enumerate() {
                c[i + j] += bi * aj;
            }
        }
        let cr: Vec<f64> = c
            .iter()
            .enumerate()
            .map(|(k, &ck)| ck * (k as f64))
            .collect();
        let a_shift = (na - 1) as f64;
        let scale_to_rad = 2.0 * PI / fs;
        let scale_from_rad = fs / (2.0 * PI);

        let mut zr = Vec::with_capacity(nw);
        let mut zi = Vec::with_capacity(nw);
        let mut w_res = Vec::with_capacity(nw);
        if w_in.is_null() {
            let end = if whole != 0 { 2.0 * PI } else { PI };
            for k in 0..nw {
                let w_rad = end * (k as f64) / (nw as f64);
                let z = C64::exp_i(-w_rad);
                w_res.push(w_rad * scale_from_rad);
                zr.push(z.re);
                zi.push(z.im);
            }
        } else {
            let ws = slice(w_in, nw);
            if !all_finite(ws) {
                return DECLINED;
            }
            for &wk in ws {
                let w_rad = wk * scale_to_rad;
                let z = C64::exp_i(-w_rad);
                w_res.push(w_rad * scale_from_rad);
                zr.push(z.re);
                zi.push(z.im);
            }
        }

        let mut num_r = vec![0.0_f64; nw];
        let mut num_i = vec![0.0_f64; nw];
        for &ck in cr.iter().rev() {
            horner_complex_step_f64(&mut num_r, &mut num_i, &zr, &zi, ck, 0.0);
        }
        let mut den_r = vec![0.0_f64; nw];
        let mut den_i = vec![0.0_f64; nw];
        for &ck in c.iter().rev() {
            horner_complex_step_f64(&mut den_r, &mut den_i, &zr, &zi, ck, 0.0);
        }

        let c_l1: f64 = c.iter().map(|v| v.abs()).sum();
        let near_sing = (10.0 * f64::EPSILON).max(1e-3 * c_l1);
        let near_sing_sq = near_sing * near_sing;
        let mut gd = Vec::with_capacity(nw);
        for k in 0..nw {
            let num = C64::new(num_r[k], num_i[k]);
            let den = C64::new(den_r[k], den_i[k]);
            if den.norm_sq() < near_sing_sq {
                return DECLINED;
            }
            let val = num.div(den).re - a_shift;
            if !val.is_finite() {
                return DECLINED;
            }
            gd.push(val);
        }
        slice_mut(w_out, nw).copy_from_slice(&w_res);
        slice_mut(gd_out, nw).copy_from_slice(&gd);
        OK
    })
}

// ============================================================================
// Savitzky-Golay 1-D filter
// ============================================================================

/// Strided N-D Savitzky-Golay filter (`f64`) along `axis`.
/// `mode`: 0=interp, 1=mirror, 2=nearest, 3=constant, 4=wrap.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_savgol_filter_f64(
    ndim: usize,
    shape: *const isize,
    x: *const f64,
    x_strides: *const isize,
    out: *mut f64,
    out_strides: *const isize,
    axis: usize,
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    mode: i32,
    cval: f64,
) -> i32 {
    guard(|| unsafe {
        if ndim == 0
            || axis >= ndim
            || window_length == 0
            || window_length.is_multiple_of(2)
            || polyorder >= window_length
            || polyorder > 10
            || !delta.is_finite()
            || delta == 0.0
            || !cval.is_finite()
        {
            return DECLINED;
        }
        let s_mode = match mode {
            0 => SavgolMode::Interp,
            1 => SavgolMode::Mirror,
            2 => SavgolMode::Nearest,
            3 => SavgolMode::Constant,
            4 => SavgolMode::Wrap,
            _ => return DECLINED,
        };
        let sh = slice(shape, ndim);
        for &d in sh {
            if d <= 0 {
                return DECLINED;
            }
        }
        let n_samples = sh[axis] as usize;
        if s_mode == SavgolMode::Interp && window_length > n_samples {
            return DECLINED;
        }
        let xs = slice(x_strides, ndim);
        // Check finiteness before writing when mode='interp' (normal equations can't handle NaN).
        if s_mode == SavgolMode::Interp {
            let mut idx = vec![0isize; ndim];
            let mut off = 0isize;
            'check: loop {
                if !(*x.byte_offset(off)).is_finite() {
                    return DECLINED;
                }
                let mut d = ndim;
                loop {
                    if d == 0 {
                        break 'check;
                    }
                    d -= 1;
                    idx[d] += 1;
                    off += xs[d];
                    if idx[d] < sh[d] {
                        break;
                    }
                    off -= idx[d] * xs[d];
                    idx[d] = 0;
                }
            }
        }
        let in_view = Strided::new(x as *mut f64, ndim, shape, x_strides);
        let out_view = Strided::new(out, ndim, shape, out_strides);
        map_lines(in_view, out_view, axis, |line_in, line_out| {
            let y = savgol_filter_f64(
                line_in,
                window_length,
                polyorder,
                deriv,
                delta,
                s_mode,
                cval,
            );
            line_out.copy_from_slice(&y);
        });
        OK
    })
}

// ============================================================================
// Waveforms
// ============================================================================

fn parse_chirp_method(method: i32) -> Option<ChirpMethod> {
    match method {
        0 => Some(ChirpMethod::Linear),
        1 => Some(ChirpMethod::Quadratic),
        2 => Some(ChirpMethod::Logarithmic),
        3 => Some(ChirpMethod::Hyperbolic),
        _ => None,
    }
}

/// Real chirp generator (`f64`). `method`: 0=linear, 1=quadratic, 2=logarithmic, 3=hyperbolic.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_chirp_f64(
    t: *const f64,
    n: usize,
    f0: f64,
    t1: f64,
    f1: f64,
    method: i32,
    phi: f64,
    vertex_zero: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !f0.is_finite() || !t1.is_finite() || !f1.is_finite() || !phi.is_finite() {
            return DECLINED;
        }
        if t1 == 0.0 {
            return DECLINED;
        }
        let Some(m) = parse_chirp_method(method) else {
            return DECLINED;
        };
        if m == ChirpMethod::Logarithmic && f0 * f1 <= 0.0 {
            return DECLINED;
        }
        if m == ChirpMethod::Hyperbolic && (f0 == 0.0 || f1 == 0.0) {
            return DECLINED;
        }
        let ts = slice(t, n);
        if m == ChirpMethod::Hyperbolic && f0 != f1 {
            let sing = -f1 * t1 / (f0 - f1);
            if ts.contains(&sing) {
                return DECLINED;
            }
        }
        let y = chirp_f64(ts, f0, t1, f1, m, phi, vertex_zero != 0);
        slice_mut(out, n).copy_from_slice(&y);
        OK
    })
}

/// Complex chirp generator (`f64`), writing split `re_out` and `im_out`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_chirp_complex_f64(
    t: *const f64,
    n: usize,
    f0: f64,
    t1: f64,
    f1: f64,
    method: i32,
    phi: f64,
    vertex_zero: i32,
    re_out: *mut f64,
    im_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !f0.is_finite() || !t1.is_finite() || !f1.is_finite() || !phi.is_finite() {
            return DECLINED;
        }
        if t1 == 0.0 {
            return DECLINED;
        }
        let Some(m) = parse_chirp_method(method) else {
            return DECLINED;
        };
        if m == ChirpMethod::Logarithmic && f0 * f1 <= 0.0 {
            return DECLINED;
        }
        if m == ChirpMethod::Hyperbolic && (f0 == 0.0 || f1 == 0.0) {
            return DECLINED;
        }
        let ts = slice(t, n);
        if m == ChirpMethod::Hyperbolic && f0 != f1 {
            let sing = -f1 * t1 / (f0 - f1);
            if ts.contains(&sing) {
                return DECLINED;
            }
        }
        let (re, im) = chirp_complex_f64(ts, f0, t1, f1, m, phi, vertex_zero != 0);
        slice_mut(re_out, n).copy_from_slice(&re);
        slice_mut(im_out, n).copy_from_slice(&im);
        OK
    })
}

/// Gaussian-modulated sinusoid (`f64`). `yq_out` and `yenv_out` may be null if not requested.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_gausspulse_f64(
    t: *const f64,
    n: usize,
    fc: f64,
    bw: f64,
    bwr: f64,
    yi_out: *mut f64,
    yq_out: *mut f64,
    yenv_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !fc.is_finite() || !bw.is_finite() || !bwr.is_finite() {
            return DECLINED;
        }
        if fc < 0.0 || bw <= 0.0 || bwr >= 0.0 {
            return DECLINED;
        }
        let ts = slice(t, n);
        let (yi, yq, yenv) = gausspulse_f64(ts, fc, bw, bwr);
        slice_mut(yi_out, n).copy_from_slice(&yi);
        if !yq_out.is_null() {
            slice_mut(yq_out, n).copy_from_slice(&yq);
        }
        if !yenv_out.is_null() {
            slice_mut(yenv_out, n).copy_from_slice(&yenv);
        }
        OK
    })
}

/// Sawtooth wave (`f64`). Declines `width` outside `[0, 1]` or `width == 0.0`/`1.0` where
/// boundary rounding can emit division warnings in SciPy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sawtooth_f64(
    t: *const f64,
    n: usize,
    width: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || !width.is_finite() || width <= 0.0 || width >= 1.0 {
            return DECLINED;
        }
        let ts = slice(t, n);
        let y = sawtooth_f64(ts, width);
        slice_mut(out, n).copy_from_slice(&y);
        OK
    })
}

/// Square wave (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_square_f64(t: *const f64, n: usize, duty: f64, out: *mut f64) -> i32 {
    guard(|| unsafe {
        if n == 0 || !duty.is_finite() || !(0.0..=1.0).contains(&duty) {
            return DECLINED;
        }
        let ts = slice(t, n);
        let y = square_f64(ts, duty);
        slice_mut(out, n).copy_from_slice(&y);
        OK
    })
}

/// Polynomial frequency sweep (`f64`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sweep_poly_f64(
    t: *const f64,
    n: usize,
    poly: *const f64,
    np_len: usize,
    phi: f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || np_len == 0 || !phi.is_finite() {
            return DECLINED;
        }
        let ps = slice(poly, np_len);
        if !all_finite(ps) {
            return DECLINED;
        }
        let ts = slice(t, n);
        let y = sweep_poly_f64(ts, ps, phi);
        slice_mut(out, n).copy_from_slice(&y);
        OK
    })
}

// ============================================================================
// LTI simulation (`dlsim`, `lsim`) & Whittaker-Henderson smoothing
// ============================================================================

/// Discrete-time state-space simulation (`dlsim`). All matrices row-major C-contiguous.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_dlsim_f64(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    d: *const f64,
    n: usize,
    m: usize,
    p: usize,
    u: *const f64,
    n_steps: usize,
    x0: *const f64,
    y_out: *mut f64,
    x_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || m == 0 || p == 0 || n_steps == 0 {
            return DECLINED;
        }
        let a_s = slice(a, n * n);
        let b_s = slice(b, n * m);
        let c_s = slice(c, p * n);
        let d_s = slice(d, p * m);
        let u_s = slice(u, n_steps * m);
        let x0_opt = if x0.is_null() {
            None
        } else {
            let s = slice(x0, n);
            if !all_finite(s) {
                return DECLINED;
            }
            Some(s)
        };
        if !all_finite(a_s)
            || !all_finite(b_s)
            || !all_finite(c_s)
            || !all_finite(d_s)
            || !all_finite(u_s)
        {
            return DECLINED;
        }
        let ss = StateSpace {
            a: a_s.to_vec(),
            b: b_s.to_vec(),
            c: c_s.to_vec(),
            d: d_s.to_vec(),
            n,
            m,
            p,
        };
        let (y, x) = dlsim(&ss, u_s, x0_opt);
        slice_mut(y_out, n_steps * p).copy_from_slice(&y);
        slice_mut(x_out, n_steps * n).copy_from_slice(&x);
        OK
    })
}

/// Continuous-time state-space simulation (`lsim`, `interp=True`).
/// Caller guarantees `t` is uniform and `n_steps >= 2`. `u` may be null if zero input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_lsim_f64(
    a: *const f64,
    b: *const f64,
    c: *const f64,
    d: *const f64,
    n: usize,
    m: usize,
    p: usize,
    u: *const f64,
    t: *const f64,
    n_steps: usize,
    x0: *const f64,
    y_out: *mut f64,
    x_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0 || m == 0 || p == 0 || n_steps < 2 || n + 2 * m > 64 {
            return DECLINED;
        }
        let a_s = slice(a, n * n);
        let b_s = slice(b, n * m);
        let c_s = slice(c, p * n);
        let d_s = slice(d, p * m);
        let t_s = slice(t, n_steps);
        if !all_finite(a_s)
            || !all_finite(b_s)
            || !all_finite(c_s)
            || !all_finite(d_s)
            || !all_finite(t_s)
            || t_s[0] < 0.0
        {
            return DECLINED;
        }
        let u_s = if u.is_null() {
            &[][..]
        } else {
            let s = slice(u, n_steps * m);
            if !all_finite(s) {
                return DECLINED;
            }
            s
        };
        let x0_opt = if x0.is_null() {
            None
        } else {
            let s = slice(x0, n);
            if !all_finite(s) {
                return DECLINED;
            }
            Some(s)
        };
        let ss = StateSpace {
            a: a_s.to_vec(),
            b: b_s.to_vec(),
            c: c_s.to_vec(),
            d: d_s.to_vec(),
            n,
            m,
            p,
        };
        let (y, x) = lsim(&ss, u_s, t_s, x0_opt);
        if !all_finite(&y) || !all_finite(&x) {
            return DECLINED;
        }
        slice_mut(y_out, n_steps * p).copy_from_slice(&y);
        slice_mut(x_out, n_steps * n).copy_from_slice(&x);
        OK
    })
}

/// Whittaker-Henderson smoother (`f64`, fixed `lamb > 0`, no logdet).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_whittaker_henderson_f64(
    y: *const f64,
    n: usize,
    lamb: f64,
    order: usize,
    weights: *const f64,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if n == 0
            || order == 0
            || order >= n
            || order > 8
            || !lamb.is_finite()
            || lamb <= 0.0
            || lamb > 1e10
        {
            return DECLINED;
        }
        let ys = slice(y, n);
        if !all_finite(ys) {
            return DECLINED;
        }
        let w_opt = if weights.is_null() {
            None
        } else {
            let ws = slice(weights, n);
            if !all_finite(ws) || ws.iter().any(|&v| v < 0.0) {
                return DECLINED;
            }
            // Ensure (W + lamb D^T D) is strictly positive definite before calling.
            if ws.iter().filter(|&&v| v > 0.0).count() < order {
                return DECLINED;
            }
            Some(ws)
        };
        // Check diagonal wouldn't lose precision against lambda.
        if lamb * f64::EPSILON > 1e-4 {
            return DECLINED;
        }
        let x = whittaker_henderson(ys, lamb, order, w_opt);
        if !all_finite(&x) {
            return DECLINED;
        }
        slice_mut(out, n).copy_from_slice(&x);
        OK
    })
}

// ============================================================================
// Window functions (`scipy.signal.windows`)
// ============================================================================

macro_rules! win_no_arg {
    ($name:ident, $func:path) => {
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name(m: usize, sym: i32, out: *mut f64) -> i32 {
            guard(|| unsafe {
                if m < 2 {
                    return DECLINED;
                }
                let w = $func(m, sym != 0);
                slice_mut(out, m).copy_from_slice(&w);
                OK
            })
        }
    };
}

win_no_arg!(rsci_win_hann, hann);
win_no_arg!(rsci_win_hamming, hamming);
win_no_arg!(rsci_win_blackman, blackman);
win_no_arg!(rsci_win_blackmanharris, blackmanharris);
win_no_arg!(rsci_win_flattop, flattop);
win_no_arg!(rsci_win_nuttall, nuttall);
win_no_arg!(rsci_win_bartlett, bartlett);
win_no_arg!(rsci_win_triang, triang);
win_no_arg!(rsci_win_parzen, parzen);
win_no_arg!(rsci_win_bohman, bohman);
win_no_arg!(rsci_win_barthann, barthann);
win_no_arg!(rsci_win_cosine, cosine_window);
win_no_arg!(rsci_win_lanczos, lanczos);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_general_cosine(
    m: usize,
    a: *const f64,
    na: usize,
    sym: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if m < 2 || na == 0 {
            return DECLINED;
        }
        let a_s = slice(a, na);
        if !all_finite(a_s) {
            return DECLINED;
        }
        let w = general_cosine(m, a_s, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_general_hamming(
    m: usize,
    alpha: f64,
    sym: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if m < 2 || !alpha.is_finite() {
            return DECLINED;
        }
        let w = general_hamming(m, alpha, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_kaiser(m: usize, beta: f64, sym: i32, out: *mut f64) -> i32 {
    guard(|| unsafe {
        if m < 2 || !beta.is_finite() || beta.abs() > 700.0 {
            return DECLINED;
        }
        let w = kaiser(m, beta, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_kaiser_bessel_derived(
    m: usize,
    beta: f64,
    sym: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if sym == 0 || m < 2 || !m.is_multiple_of(2) || !beta.is_finite() || beta.abs() > 700.0 {
            return DECLINED;
        }
        let w = kaiser_bessel_derived(m, beta, true);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_tukey(m: usize, alpha: f64, sym: i32, out: *mut f64) -> i32 {
    guard(|| unsafe {
        if m < 2 || !alpha.is_finite() {
            return DECLINED;
        }
        let w = tukey(m, alpha, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_gaussian(m: usize, std: f64, sym: i32, out: *mut f64) -> i32 {
    guard(|| unsafe {
        if m < 2 || !std.is_finite() || std == 0.0 {
            return DECLINED;
        }
        let w = gaussian_window(m, std, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_general_gaussian(
    m: usize,
    p: f64,
    sig: f64,
    sym: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if m < 2 || !p.is_finite() || !sig.is_finite() || sig == 0.0 {
            return DECLINED;
        }
        let w = general_gaussian(m, p, sig, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_exponential(
    m: usize,
    has_center: i32,
    center: f64,
    tau: f64,
    sym: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if m < 2 || (sym != 0 && has_center != 0) || !tau.is_finite() || tau == 0.0 {
            return DECLINED;
        }
        if has_center != 0 && !center.is_finite() {
            return DECLINED;
        }
        let c_opt = if has_center != 0 { Some(center) } else { None };
        let w = exponential_window(m, c_opt, tau, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_taylor(
    m: usize,
    nbar: usize,
    sll: f64,
    norm: i32,
    sym: i32,
    out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if m < 2 || nbar < 1 || !sll.is_finite() || sll <= 0.0 {
            return DECLINED;
        }
        let w = taylor(m, nbar, sll, norm != 0, sym != 0);
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_chebwin(m: usize, at: f64, sym: i32, out: *mut f64) -> i32 {
    guard(|| unsafe {
        if m < 2 || !at.is_finite() {
            return DECLINED;
        }
        let w = chebwin(m, at, sym != 0);
        if !all_finite(&w) {
            return DECLINED;
        }
        slice_mut(out, m).copy_from_slice(&w);
        OK
    })
}

/// DPSS (`norm = 2`, unit L2 norm). `win_out` has shape `(kmax, m)`. `ratios_out` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_win_dpss(
    m: usize,
    nw: f64,
    kmax: usize,
    sym: i32,
    win_out: *mut f64,
    ratios_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        if m < 2 || kmax == 0 || kmax > m || !nw.is_finite() || nw <= 0.0 || nw >= (m as f64) * 0.5
        {
            return DECLINED;
        }
        let (wins, ratios) = dpss(m, nw, kmax, sym != 0);
        let wo = slice_mut(win_out, kmax * m);
        for (k, w) in wins.iter().enumerate() {
            wo[k * m..(k + 1) * m].copy_from_slice(w);
        }
        if !ratios_out.is_null() {
            slice_mut(ratios_out, kmax).copy_from_slice(&ratios);
        }
        OK
    })
}

// ============================================================================
// WAV file I/O (`scipy.io.wavfile`)
// ============================================================================

/// Kind codes matching NumPy dtypes: 0=u8, 1=i16, 2=i32, 3=f32, 4=f64.
/// Writes a C-contiguous native-endian array directly to `path` via `rattle_signal::write_wav`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_wav_write_path(
    path: *const u8,
    path_len: usize,
    rate: u32,
    channels: u16,
    kind: i32,
    data: *const u8,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        if path.is_null() || path_len == 0 || channels == 0 {
            return DECLINED;
        }
        if !n_samples.is_multiple_of(usize::from(channels)) {
            return DECLINED;
        }
        let Ok(path_str) = std::str::from_utf8(slice(path, path_len)) else {
            return DECLINED;
        };
        let samples = match kind {
            0 => WavSamples::U8(slice(data, n_samples).to_vec()),
            1 => WavSamples::I16(slice(data.cast::<i16>(), n_samples).to_vec()),
            2 => WavSamples::I32(slice(data.cast::<i32>(), n_samples).to_vec()),
            3 => WavSamples::F32(slice(data.cast::<f32>(), n_samples).to_vec()),
            4 => WavSamples::F64(slice(data.cast::<f64>(), n_samples).to_vec()),
            _ => return DECLINED,
        };
        let wav = WavFile {
            sample_rate: rate,
            channels,
            samples,
        };
        if write_wav(Path::new(path_str), &wav).is_err() {
            return DECLINED;
        }
        OK
    })
}

/// Pre-validate that a WAV byte buffer has no unknown chunks, no premature EOF, and no
/// truncated chunks so `read_wav_bytes` never swallows a `WavFileWarning`.
/// When `only_24bit` is true, declines non-24-bit PCM files (where SciPy's zero-copy
/// `np.fromfile` is faster).
fn wav_is_clean_riff(data: &[u8], only_24bit: bool) -> bool {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return false;
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    let file_size = match riff_size.checked_add(8) {
        Some(s) if s <= data.len() => s,
        _ => return false,
    };
    let mut pos = 12usize;
    let mut saw_fmt = false;
    let mut saw_data = false;
    let mut is_24bit = false;
    while pos < file_size {
        if pos + 8 > file_size {
            return false;
        }
        let id = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]])
            as usize;
        pos += 8;
        let Some(end) = pos.checked_add(size) else {
            return false;
        };
        if end > data.len() {
            return false;
        }
        match id {
            b"fmt " => {
                if size >= 16 {
                    let tag = u16::from_le_bytes([data[pos], data[pos + 1]]);
                    let channels = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
                    let block_align = u16::from_le_bytes([data[pos + 12], data[pos + 13]]);
                    let bit_depth = u16::from_le_bytes([data[pos + 14], data[pos + 15]]);
                    is_24bit =
                        tag == 1 && channels > 0 && block_align / channels == 3 && bit_depth > 8;
                }
                saw_fmt = true;
            }
            b"data" => {
                if !saw_fmt {
                    return false;
                }
                saw_data = true;
            }
            b"fact" | b"LIST" | b"JUNK" | b"Fake" => {}
            _ => return false,
        }
        pos = match end.checked_add(size % 2) {
            Some(p) => p,
            None => return false,
        };
    }
    saw_fmt && saw_data && (!only_24bit || is_24bit)
}

/// Fast header check so `only_24bit` avoids reading non-24-bit WAV files into memory.
fn wav_header_is_24bit(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut hdr = [0u8; 36];
    if f.read_exact(&mut hdr).is_err() {
        return false;
    }
    if &hdr[0..4] != b"RIFF" || &hdr[8..12] != b"WAVE" || &hdr[12..16] != b"fmt " {
        return false;
    }
    let fmt_size = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    if fmt_size < 16 {
        return false;
    }
    let tag = u16::from_le_bytes([hdr[20], hdr[21]]);
    let channels = u16::from_le_bytes([hdr[22], hdr[23]]);
    let block_align = u16::from_le_bytes([hdr[32], hdr[33]]);
    let bit_depth = u16::from_le_bytes([hdr[34], hdr[35]]);
    tag == 1 && channels > 0 && block_align / channels == 3 && bit_depth > 8
}

/// Read a WAV file from `path`, allocating an owned buffer returned via `out_ptr`/`out_byte_len`.
/// Caller must release the buffer with [`rsci_wav_free_buf`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_wav_read_path(
    path: *const u8,
    path_len: usize,
    only_24bit: i32,
    out_rate: *mut u32,
    out_channels: *mut u16,
    out_kind: *mut i32,
    out_n_samples: *mut usize,
    out_ptr: *mut *mut u8,
    out_byte_len: *mut usize,
    out_cap: *mut usize,
) -> i32 {
    guard(|| unsafe {
        if path.is_null() || path_len == 0 {
            return DECLINED;
        }
        let Ok(path_str) = std::str::from_utf8(slice(path, path_len)) else {
            return DECLINED;
        };
        let p = Path::new(path_str);
        if only_24bit != 0 && !wav_header_is_24bit(p) {
            return DECLINED;
        }
        let Ok(data) = std::fs::read(p) else {
            return DECLINED;
        };
        if !wav_is_clean_riff(&data, only_24bit != 0) {
            return DECLINED;
        }
        let Ok(wav) = read_wav_bytes(&data) else {
            return DECLINED;
        };
        let (kind, ptr, byte_len, cap) = match wav.samples {
            WavSamples::U8(v) => {
                let mut v = std::mem::ManuallyDrop::new(v);
                (0, v.as_mut_ptr(), v.len(), v.capacity())
            }
            WavSamples::I16(v) => {
                let mut v = std::mem::ManuallyDrop::new(v);
                (
                    1,
                    v.as_mut_ptr().cast::<u8>(),
                    v.len() * size_of::<i16>(),
                    v.capacity() * size_of::<i16>(),
                )
            }
            WavSamples::I32(v) => {
                let mut v = std::mem::ManuallyDrop::new(v);
                (
                    2,
                    v.as_mut_ptr().cast::<u8>(),
                    v.len() * size_of::<i32>(),
                    v.capacity() * size_of::<i32>(),
                )
            }
            WavSamples::F32(v) => {
                let mut v = std::mem::ManuallyDrop::new(v);
                (
                    3,
                    v.as_mut_ptr().cast::<u8>(),
                    v.len() * size_of::<f32>(),
                    v.capacity() * size_of::<f32>(),
                )
            }
            WavSamples::F64(v) => {
                let mut v = std::mem::ManuallyDrop::new(v);
                (
                    4,
                    v.as_mut_ptr().cast::<u8>(),
                    v.len() * size_of::<f64>(),
                    v.capacity() * size_of::<f64>(),
                )
            }
        };
        let elem_size = match kind {
            0 => 1,
            1 => 2,
            2 | 3 => 4,
            4 => 8,
            _ => unreachable!(),
        };
        *out_rate = wav.sample_rate;
        *out_channels = wav.channels;
        *out_kind = kind;
        *out_n_samples = byte_len / elem_size;
        *out_ptr = ptr;
        *out_byte_len = byte_len;
        *out_cap = cap;
        OK
    })
}

/// Free a buffer allocated by [`rsci_wav_read_path`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_wav_free_buf(ptr: *mut u8, byte_len: usize, cap: usize, kind: i32) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        match kind {
            0 => drop(Vec::from_raw_parts(ptr, byte_len, cap)),
            1 => drop(Vec::from_raw_parts(
                ptr.cast::<i16>(),
                byte_len / size_of::<i16>(),
                cap / size_of::<i16>(),
            )),
            2 => drop(Vec::from_raw_parts(
                ptr.cast::<i32>(),
                byte_len / size_of::<i32>(),
                cap / size_of::<i32>(),
            )),
            3 => drop(Vec::from_raw_parts(
                ptr.cast::<f32>(),
                byte_len / size_of::<f32>(),
                cap / size_of::<f32>(),
            )),
            4 => drop(Vec::from_raw_parts(
                ptr.cast::<f64>(),
                byte_len / size_of::<f64>(),
                cap / size_of::<f64>(),
            )),
            _ => {}
        }
    }
}
