//! Extended IIR/FIR filter design, frequency responses, ZPK/TF/partial-fraction
//! conversions, and optimal FIR algorithms matching `scipy.signal` 1.18.1
//! (pure Rust, `std` only, zero external crates, zero `unsafe`).

use std::f64::consts::PI;

use crate::design::{
    BesselNorm, C64, FilterType, Zpk, besselap, bilinear_zpk, buttap, cheb1ap, cheb2ap, ellipap,
    firwin, lp2bp_zpk, lp2bs_zpk, lp2hp_zpk, lp2lp_zpk, zpk2sos, zpk2tf,
};
use crate::fft::{fft_f64, ifft_f64, irfft_f64};
use crate::rattle_ffi::{horner_complex_step_f64, poly_root_mul_step_f64};
use crate::windows::{WindowType, get_window};

// ============================================================================
// Public Enums
// ============================================================================

/// Comb filter type matching `scipy.signal.iircomb` (`ftype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CombType {
    Notch,
    Peak,
}

/// IIR filter family matching `scipy.signal.iirfilter` / `iirdesign` / `band_stop_obj`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IirFamily {
    Butter,
    Cheby1,
    Cheby2,
    Ellip,
    Bessel(BesselNorm),
}

/// Filter type for Parks-McClellan optimal FIR design (`scipy.signal.remez`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemezType {
    Bandpass,
    Differentiator,
    Hilbert,
}

/// Minimum-phase conversion method (`scipy.signal.minimum_phase`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinPhaseMethod {
    Homomorphic,
    Hilbert,
}

// ============================================================================
// 1. Notch, Peak, Comb IIR & Full Order Selection / Design
// ============================================================================

fn design_notch_peak(w0: f64, q: f64, is_notch: bool, fs: f64) -> ([f64; 3], [f64; 3]) {
    assert!(fs > 0.0, "fs must be positive");
    assert!(q > 0.0, "Q must be positive");
    let w0_norm = 2.0 * w0 / fs;
    assert!(
        w0_norm > 0.0 && w0_norm < 1.0,
        "w0 must satisfy 0 < w0 < fs/2"
    );
    let bw = (w0_norm / q) * PI;
    let w0_rad = w0_norm * PI;
    let beta = (bw * 0.5).tan();
    let gain = 1.0 / (1.0 + beta);
    let cos_w0 = w0_rad.cos();
    let b = if is_notch {
        [gain, -2.0 * gain * cos_w0, gain]
    } else {
        let g1 = 1.0 - gain;
        [g1, 0.0, -g1]
    };
    let a = [1.0, -2.0 * gain * cos_w0, 2.0 * gain - 1.0];
    (b, a)
}

/// Design a second-order IIR notch digital filter (`scipy.signal.iirnotch`).
pub fn iirnotch(w0: f64, q: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    design_notch_peak(w0, q, true, fs)
}

/// Design a second-order IIR peaking (resonant) digital filter (`scipy.signal.iirpeak`).
pub fn iirpeak(w0: f64, q: f64, fs: f64) -> ([f64; 3], [f64; 3]) {
    design_notch_peak(w0, q, false, fs)
}

/// Design an IIR notching or peaking comb digital filter (`scipy.signal.iircomb`).
pub fn iircomb(w0: f64, q: f64, ftype: CombType, fs: f64, pass_zero: bool) -> (Vec<f64>, Vec<f64>) {
    assert!(fs > 0.0, "fs must be positive");
    assert!(q > 0.0, "Q must be positive");
    assert!(w0 > 0.0 && w0 < fs * 0.5, "w0 must satisfy 0 < w0 < fs/2");
    let n_f = (fs / w0).round();
    assert!(n_f >= 1.0, "fs / w0 must be >= 1");
    assert!(
        (w0 - fs / n_f).abs() / fs <= 1e-14,
        "fs must be divisible by w0"
    );
    let n = n_f as usize;
    let w0_rad = 2.0 * PI * w0 / fs;
    let w_delta = w0_rad / q;
    let (g0, g) = match ftype {
        CombType::Notch => (1.0_f64, 0.0_f64),
        CombType::Peak => (0.0_f64, 1.0_f64),
    };
    let beta = (n_f * w_delta * 0.25).tan();
    let ax = (1.0 - beta) / (1.0 + beta);
    let bx = (g0 + g * beta) / (1.0 + beta);
    let cx = (g0 - g * beta) / (1.0 + beta);
    let negative_coef =
        (ftype == CombType::Peak && pass_zero) || (ftype == CombType::Notch && !pass_zero);
    let sgn = if negative_coef { -1.0 } else { 1.0 };
    let mut b = vec![0.0_f64; n + 1];
    let mut a = vec![0.0_f64; n + 1];
    b[0] = bx;
    b[n] = sgn * cx;
    a[0] = 1.0;
    a[n] = sgn * ax;
    (b, a)
}

/// Complete elliptic integral of the first kind `K(m)` via AGM.
fn ellipk_agm(m: f64) -> f64 {
    if m <= 0.0 {
        return PI * 0.5;
    }
    if m >= 1.0 {
        return f64::INFINITY;
    }
    let mut a = 1.0_f64;
    let mut b = (1.0 - m).sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
    }
    PI / (2.0 * a)
}

/// Complementary complete elliptic integral `K(1 - m)` (`scipy.special.ellipkm1`) via AGM
/// without cancellation when `m` is near `0`.
fn ellipkm1_agm(m: f64) -> f64 {
    if m <= 0.0 {
        return f64::INFINITY;
    }
    if m >= 1.0 {
        return PI * 0.5;
    }
    let mut a = 1.0_f64;
    let mut b = m.sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        a = an;
        b = bn;
        if (a - b).abs() <= 1e-16 * a {
            break;
        }
    }
    PI / (2.0 * a)
}

/// Compute `10^x - 1` accurately for small `x`.
#[inline]
fn pow10m1(x: f64) -> f64 {
    (x * 10.0_f64.ln()).exp_m1()
}

/// Bandstop filter order objective function (`scipy.signal.band_stop_obj`).
pub fn band_stop_obj(
    wp: f64,
    ind: usize,
    passb: &[f64; 2],
    stopb: &[f64; 2],
    gpass: f64,
    gstop: f64,
    filter_type: IirFamily,
) -> f64 {
    assert!(ind < 2, "ind must be 0 or 1");
    assert!(
        gpass > 0.0 && gstop > 0.0,
        "gpass and gstop must be positive"
    );
    let mut passb_c = *passb;
    passb_c[ind] = wp;
    let num0 = stopb[0] * (passb_c[0] - passb_c[1]);
    let den0 = stopb[0] * stopb[0] - passb_c[0] * passb_c[1];
    let num1 = stopb[1] * (passb_c[0] - passb_c[1]);
    let den1 = stopb[1] * stopb[1] - passb_c[0] * passb_c[1];
    let nat = (num0 / den0).abs().min((num1 / den1).abs());

    match filter_type {
        IirFamily::Butter => {
            let gstop_lin = 10.0_f64.powf(0.1 * gstop.abs());
            let gpass_lin = 10.0_f64.powf(0.1 * gpass.abs());
            ((gstop_lin - 1.0) / (gpass_lin - 1.0)).log10() / (2.0 * nat.log10())
        }
        IirFamily::Cheby1 | IirFamily::Cheby2 => {
            let gstop_lin = 10.0_f64.powf(0.1 * gstop.abs());
            let gpass_lin = 10.0_f64.powf(0.1 * gpass.abs());
            ((gstop_lin - 1.0) / (gpass_lin - 1.0)).sqrt().acosh() / nat.acosh()
        }
        IirFamily::Ellip => {
            let gstop_lin = 10.0_f64.powf(0.1 * gstop);
            let gpass_lin = 10.0_f64.powf(0.1 * gpass);
            let arg1_sq = (gpass_lin - 1.0) / (gstop_lin - 1.0);
            let arg0 = 1.0 / nat;
            let arg0_sq = arg0 * arg0;
            let d0_0 = ellipk_agm(arg0_sq);
            let d0_1 = ellipk_agm(1.0 - arg0_sq);
            let d1_0 = ellipk_agm(arg1_sq);
            let d1_1 = ellipk_agm(1.0 - arg1_sq);
            (d0_0 * d1_1) / (d0_1 * d1_0)
        }
        IirFamily::Bessel(_) => panic!("band_stop_obj does not support Bessel filters"),
    }
}

/// Brent's bounded scalar minimization matching `scipy.optimize.fminbound`.
fn brent_fminbound<F: Fn(f64) -> f64>(func: F, x1: f64, x2: f64, xatol: f64, maxfun: usize) -> f64 {
    let sqrt_eps = f64::EPSILON.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut a = x1;
    let mut b = x2;
    let mut fulc = a + golden_mean * (b - a);
    let mut nfc = fulc;
    let mut xf = fulc;
    let mut rat = 0.0_f64;
    let mut e = 0.0_f64;
    let mut x = xf;
    let mut fx = func(x);
    let mut num = 1usize;
    let mut ffulc = fx;
    let mut fnfc = fx;
    let mut xm = 0.5 * (a + b);
    let mut tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
    let mut tol2 = 2.0 * tol1;

    while (xf - xm).abs() > (tol2 - 0.5 * (b - a)) {
        let mut golden = true;
        if e.abs() > tol1 {
            golden = false;
            let r = (xf - nfc) * (fx - ffulc);
            let mut q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let r_old = e;
            e = rat;
            if p.abs() < (0.5 * q * r_old).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = p / q;
                x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    let si = if xm - xf >= 0.0 { 1.0 } else { -1.0 };
                    rat = tol1 * si;
                }
            } else {
                golden = true;
            }
        }
        if golden {
            if xf >= xm {
                e = a - xf;
            } else {
                e = b - xf;
            }
            rat = golden_mean * e;
        }
        let si = if rat >= 0.0 { 1.0 } else { -1.0 };
        x = xf + si * rat.abs().max(tol1);
        let fu = func(x);
        num += 1;

        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            fulc = nfc;
            ffulc = fnfc;
            nfc = xf;
            fnfc = fx;
            xf = x;
            fx = fu;
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                fulc = nfc;
                ffulc = fnfc;
                nfc = x;
                fnfc = fu;
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                fulc = x;
                ffulc = fu;
            }
        }
        xm = 0.5 * (a + b);
        tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        tol2 = 2.0 * tol1;
        if num >= maxfun {
            break;
        }
    }
    xf
}

/// Shared preprocessing for `buttord`, `cheb1ord`, `cheb2ord`, `ellipord`.
/// Returns `(filter_type, nat, passb_warped)` where `filter_type`: 1=LP, 2=HP, 3=BS, 4=BP.
fn ord_find_nat_freq(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    family: IirFamily,
) -> (usize, f64, Vec<f64>) {
    assert!(
        wp.len() == ws.len() && (wp.len() == 1 || wp.len() == 2),
        "wp and ws must have length 1 or 2 and match"
    );
    assert!(
        gpass > 0.0 && gstop > 0.0,
        "gpass and gstop must be positive"
    );
    let mut ftype = 2 * (wp.len() - 1) + 1;
    if wp[0] >= ws[0] {
        ftype += 1;
    }
    let mut passb: Vec<f64> = if analog {
        wp.to_vec()
    } else {
        wp.iter().map(|&w| (PI * w * 0.5).tan()).collect()
    };
    let stopb: Vec<f64> = if analog {
        ws.to_vec()
    } else {
        ws.iter().map(|&w| (PI * w * 0.5).tan()).collect()
    };

    let nat = match ftype {
        1 => (stopb[0] / passb[0]).abs(),
        2 => (passb[0] / stopb[0]).abs(),
        3 => {
            let pb = [passb[0], passb[1]];
            let sb = [stopb[0], stopb[1]];
            let wp0 = brent_fminbound(
                |x| band_stop_obj(x, 0, &pb, &sb, gpass, gstop, family),
                pb[0],
                sb[0] - 1e-12,
                1e-5,
                500,
            );
            let wp1 = brent_fminbound(
                |x| band_stop_obj(x, 1, &pb, &sb, gpass, gstop, family),
                sb[1] + 1e-12,
                pb[1],
                1e-5,
                500,
            );
            passb = vec![wp0, wp1];
            let n0 = (sb[0] * (wp0 - wp1) / (sb[0] * sb[0] - wp0 * wp1)).abs();
            let n1 = (sb[1] * (wp0 - wp1) / (sb[1] * sb[1] - wp0 * wp1)).abs();
            n0.min(n1)
        }
        4 => {
            let n0 = ((stopb[0] * stopb[0] - passb[0] * passb[1])
                / (stopb[0] * (passb[0] - passb[1])))
                .abs();
            let n1 = ((stopb[1] * stopb[1] - passb[0] * passb[1])
                / (stopb[1] * (passb[0] - passb[1])))
                .abs();
            n0.min(n1)
        }
        _ => unreachable!(),
    };
    (ftype, nat, passb)
}

fn postprocess_wn(wn_analog: &[f64], analog: bool) -> Vec<f64> {
    if analog {
        wn_analog.to_vec()
    } else {
        wn_analog.iter().map(|&w| w.atan() * (2.0 / PI)).collect()
    }
}

/// Butterworth filter order selection (`scipy.signal.buttord`), supporting LP/HP/BP/BS and analog/digital.
pub fn buttord(wp: &[f64], ws: &[f64], gpass: f64, gstop: f64, analog: bool) -> (usize, Vec<f64>) {
    let (ftype, nat, passb) = ord_find_nat_freq(wp, ws, gpass, gstop, analog, IirFamily::Butter);
    let gstop_lin = 10.0_f64.powf(0.1 * gstop.abs());
    let gpass_lin = 10.0_f64.powf(0.1 * gpass.abs());
    let ord =
        (((gstop_lin - 1.0) / (gpass_lin - 1.0)).log10() / (2.0 * nat.log10())).ceil() as usize;
    let w0 = if ord == 0 {
        1.0
    } else {
        (gpass_lin - 1.0).powf(-1.0 / (2.0 * (ord as f64)))
    };

    let wn_analog = match ftype {
        1 => vec![w0 * passb[0]],
        2 => vec![passb[0] / w0],
        3 => {
            let dp = passb[1] - passb[0];
            let discr = (dp * dp + 4.0 * w0 * w0 * passb[0] * passb[1]).sqrt();
            let mut v = vec![
                ((dp + discr) / (2.0 * w0)).abs(),
                ((dp - discr) / (2.0 * w0)).abs(),
            ];
            v.sort_by(|a, b| a.total_cmp(b));
            v
        }
        4 => {
            let dp = passb[1] - passb[0];
            let discr = (0.25 * w0 * w0 * dp * dp + passb[0] * passb[1]).sqrt();
            let mut v = vec![
                (0.5 * w0 * dp + discr).abs(),
                (-0.5 * w0 * dp + discr).abs(),
            ];
            v.sort_by(|a, b| a.total_cmp(b));
            v
        }
        _ => unreachable!(),
    };
    (ord, postprocess_wn(&wn_analog, analog))
}

/// Chebyshev Type I filter order selection (`scipy.signal.cheb1ord`), supporting LP/HP/BP/BS and analog/digital.
pub fn cheb1ord(wp: &[f64], ws: &[f64], gpass: f64, gstop: f64, analog: bool) -> (usize, Vec<f64>) {
    let (_ftype, nat, passb) = ord_find_nat_freq(wp, ws, gpass, gstop, analog, IirFamily::Cheby1);
    let gstop_lin = 10.0_f64.powf(0.1 * gstop.abs());
    let gpass_lin = 10.0_f64.powf(0.1 * gpass.abs());
    let v_pass_stop = ((gstop_lin - 1.0) / (gpass_lin - 1.0)).sqrt().acosh();
    let ord = (v_pass_stop / nat.acosh()).ceil() as usize;
    (ord, postprocess_wn(&passb, analog))
}

/// Chebyshev Type II filter order selection (`scipy.signal.cheb2ord`), supporting LP/HP/BP/BS and analog/digital.
pub fn cheb2ord(wp: &[f64], ws: &[f64], gpass: f64, gstop: f64, analog: bool) -> (usize, Vec<f64>) {
    let (ftype, nat, passb) = ord_find_nat_freq(wp, ws, gpass, gstop, analog, IirFamily::Cheby2);
    let gstop_lin = 10.0_f64.powf(0.1 * gstop.abs());
    let gpass_lin = 10.0_f64.powf(0.1 * gpass.abs());
    let v_pass_stop = ((gstop_lin - 1.0) / (gpass_lin - 1.0)).sqrt().acosh();
    let ord = (v_pass_stop / nat.acosh()).ceil() as usize;
    let new_freq = 1.0 / (v_pass_stop / (ord as f64)).cosh();
    let wn_analog = match ftype {
        1 => vec![passb[0] / new_freq],
        2 => vec![passb[0] * new_freq],
        3 => {
            let dp = passb[1] - passb[0];
            let nat0 = -0.5 * new_freq * dp
                + (0.25 * new_freq * new_freq * dp * dp + passb[0] * passb[1]).sqrt();
            let nat1 = passb[0] * passb[1] / nat0;
            vec![nat0, nat1]
        }
        4 => {
            let dp = passb[1] - passb[0];
            let nat0 = -dp / (2.0 * new_freq)
                + (dp * dp / (4.0 * new_freq * new_freq) + passb[0] * passb[1]).sqrt();
            let nat1 = passb[0] * passb[1] / nat0;
            vec![nat0, nat1]
        }
        _ => unreachable!(),
    };
    (ord, postprocess_wn(&wn_analog, analog))
}

/// Elliptic (Cauer) filter order selection (`scipy.signal.ellipord`), supporting LP/HP/BP/BS and analog/digital.
pub fn ellipord(wp: &[f64], ws: &[f64], gpass: f64, gstop: f64, analog: bool) -> (usize, Vec<f64>) {
    let (_ftype, nat, passb) = ord_find_nat_freq(wp, ws, gpass, gstop, analog, IirFamily::Ellip);
    let arg1_sq = pow10m1(0.1 * gpass) / pow10m1(0.1 * gstop);
    let arg0 = 1.0 / nat;
    let arg0_sq = arg0 * arg0;
    let d0_0 = ellipk_agm(arg0_sq);
    let d0_1 = ellipkm1_agm(arg0_sq);
    let d1_0 = ellipk_agm(arg1_sq);
    let d1_1 = ellipkm1_agm(arg1_sq);
    let ord = ((d0_0 * d1_1) / (d0_1 * d1_0)).ceil() as usize;
    (ord, postprocess_wn(&passb, analog))
}

/// Split roots into `(complex_upper_half, reals)` matching SciPy `_cplxreal`.
fn cplxreal(roots: &[C64]) -> Vec<C64> {
    let tol = 1e-12;
    let mut reals: Vec<f64> = Vec::new();
    let mut pos_im: Vec<C64> = Vec::new();
    for &r in roots {
        if r.im.abs() <= tol * r.abs().max(1.0) {
            reals.push(r.re);
        } else if r.im > 0.0 {
            pos_im.push(r);
        }
    }
    pos_im.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
    reals.sort_by(|a, b| a.total_cmp(b));
    let mut out = pos_im;
    out.extend(reals.into_iter().map(C64::from_real));
    out
}

#[inline]
fn is_real_c64(c: C64) -> bool {
    c.im == 0.0
}

fn single_zpksos(z: &[C64], p: &[C64], k: f64) -> [f64; 6] {
    let mut sos = [0.0_f64; 6];
    let (b, a) = zpk2tf(&Zpk {
        z: z.to_vec(),
        p: p.to_vec(),
        k,
    });
    let b_off = 3 - b.len();
    for (i, &v) in b.iter().enumerate() {
        sos[b_off + i] = v;
    }
    let a_off = 6 - a.len();
    for (i, &v) in a.iter().enumerate() {
        sos[a_off + i] = v;
    }
    sos
}

fn nearest_root_idx(fro: &[C64], to: C64, which: u8) -> Option<usize> {
    let mut best_i = None;
    let mut best_d = f64::INFINITY;
    for (i, &v) in fro.iter().enumerate() {
        let ok = match which {
            1 => is_real_c64(v),
            2 => !is_real_c64(v),
            _ => true,
        };
        if ok {
            let d = v.sub(to).abs();
            if d < best_d {
                best_d = d;
                best_i = Some(i);
            }
        }
    }
    best_i
}

/// Analog `zpk2sos` with `pairing='minimal'` matching `scipy.signal.zpk2sos(..., analog=True)`.
fn zpk2sos_analog(zpk: &Zpk) -> Vec<[f64; 6]> {
    if zpk.z.is_empty() && zpk.p.is_empty() {
        return vec![[0.0, 0.0, zpk.k, 0.0, 0.0, 1.0]];
    }
    assert!(
        zpk.p.len() >= zpk.z.len(),
        "for analog zpk2sos conversion, must have p.len() >= z.len()"
    );
    let n_sections = zpk.p.len().div_ceil(2);
    let mut z = cplxreal(&zpk.z);
    let mut p = cplxreal(&zpk.p);
    let mut sos = vec![[0.0_f64; 6]; n_sections];

    let idx_worst_analog = |poles: &[C64]| -> usize {
        let mut best_i = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &v) in poles.iter().enumerate() {
            let d = v.re.abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i
    };

    for si in (0..n_sections).rev() {
        let p1_idx = idx_worst_analog(&p);
        let p1 = p.remove(p1_idx);
        let p_reals = p.iter().filter(|&&v| is_real_c64(v)).count();
        let z_reals = z.iter().filter(|&&v| is_real_c64(v)).count();

        if is_real_c64(p1) && p_reals == 0 {
            if let Some(z1_idx) = nearest_root_idx(&z, p1, 1) {
                let z1 = z.remove(z1_idx);
                sos[si] = single_zpksos(&[z1], &[p1], 1.0);
            } else {
                sos[si] = single_zpksos(&[], &[p1], 1.0);
            }
        } else if p.len() + 1 == z.len() && !is_real_c64(p1) && p_reals == 1 && z_reals == 1 {
            let z1_idx = nearest_root_idx(&z, p1, 2).expect("expected complex zero");
            let z1 = z.remove(z1_idx);
            sos[si] = single_zpksos(&[z1, z1.conj()], &[p1, p1.conj()], 1.0);
        } else {
            let p2 = if is_real_c64(p1) {
                let real_indices: Vec<usize> = p
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| is_real_c64(v).then_some(i))
                    .collect();
                let real_vals: Vec<C64> = real_indices.iter().map(|&i| p[i]).collect();
                let rel = idx_worst_analog(&real_vals);
                p.remove(real_indices[rel])
            } else {
                p1.conj()
            };

            if !z.is_empty() {
                let z1_idx = nearest_root_idx(&z, p1, 0).unwrap();
                let z1 = z.remove(z1_idx);
                if !is_real_c64(z1) {
                    sos[si] = single_zpksos(&[z1, z1.conj()], &[p1, p2], 1.0);
                } else if let Some(z2_idx) = nearest_root_idx(&z, p1, 1) {
                    let z2 = z.remove(z2_idx);
                    sos[si] = single_zpksos(&[z1, z2], &[p1, p2], 1.0);
                } else {
                    sos[si] = single_zpksos(&[z1], &[p1, p2], 1.0);
                }
            } else {
                sos[si] = single_zpksos(&[], &[p1, p2], 1.0);
            }
        }
    }

    sos[0][0] *= zpk.k;
    sos[0][1] *= zpk.k;
    sos[0][2] *= zpk.k;
    sos
}

/// General IIR filter design returning ZPK (`scipy.signal.iirfilter(..., output='zpk')`).
pub fn iirfilter_zpk(
    order: usize,
    wn: &[f64],
    rp: Option<f64>,
    rs: Option<f64>,
    btype: FilterType,
    analog: bool,
    family: IirFamily,
) -> Zpk {
    let proto = match family {
        IirFamily::Butter => buttap(order),
        IirFamily::Cheby1 => {
            let rp_val = rp.expect("passband ripple rp must be provided for Cheby1");
            cheb1ap(order, rp_val)
        }
        IirFamily::Cheby2 => {
            let rs_val = rs.expect("stopband attenuation rs must be provided for Cheby2");
            cheb2ap(order, rs_val)
        }
        IirFamily::Ellip => {
            let rp_val = rp.expect("passband ripple rp must be provided for Ellip");
            let rs_val = rs.expect("stopband attenuation rs must be provided for Ellip");
            ellipap(order, rp_val, rs_val)
        }
        IirFamily::Bessel(norm) => besselap(order, norm),
    };

    let fs = 2.0_f64;
    let warped: Vec<f64> = if !analog {
        wn.iter()
            .map(|&w| {
                assert!(
                    w > 0.0 && w < 1.0,
                    "digital critical frequencies must satisfy 0 < Wn < 1"
                );
                2.0 * fs * (PI * w / fs).tan()
            })
            .collect()
    } else {
        wn.to_vec()
    };

    let transformed = match btype {
        FilterType::Lowpass => {
            assert_eq!(warped.len(), 1, "lowpass requires a single Wn");
            lp2lp_zpk(&proto, warped[0])
        }
        FilterType::Highpass => {
            assert_eq!(warped.len(), 1, "highpass requires a single Wn");
            lp2hp_zpk(&proto, warped[0])
        }
        FilterType::Bandpass => {
            assert_eq!(warped.len(), 2, "bandpass requires two Wn values");
            assert!(warped[0] < warped[1], "bandpass requires Wn[0] < Wn[1]");
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            lp2bp_zpk(&proto, wo, bw)
        }
        FilterType::Bandstop => {
            assert_eq!(warped.len(), 2, "bandstop requires two Wn values");
            assert!(warped[0] < warped[1], "bandstop requires Wn[0] < Wn[1]");
            let bw = warped[1] - warped[0];
            let wo = (warped[0] * warped[1]).sqrt();
            lp2bs_zpk(&proto, wo, bw)
        }
    };

    if analog {
        transformed
    } else {
        bilinear_zpk(&transformed, fs)
    }
}

/// General IIR filter design returning SOS (`scipy.signal.iirfilter(..., output='sos')`).
pub fn iirfilter_sos(
    order: usize,
    wn: &[f64],
    rp: Option<f64>,
    rs: Option<f64>,
    btype: FilterType,
    analog: bool,
    family: IirFamily,
) -> Vec<[f64; 6]> {
    let zpk = iirfilter_zpk(order, wn, rp, rs, btype, analog, family);
    if analog {
        zpk2sos_analog(&zpk)
    } else {
        zpk2sos(&zpk)
    }
}

/// Complete IIR filter design from passband/stopband specifications (`scipy.signal.iirdesign(..., output='sos')`).
pub fn iirdesign_sos(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    family: IirFamily,
) -> Vec<[f64; 6]> {
    assert!(
        wp.len() == ws.len() && (wp.len() == 1 || wp.len() == 2),
        "wp and ws must have length 1 or 2 and match"
    );
    assert!(
        gpass > 0.0 && gstop > 0.0,
        "gpass and gstop must be positive"
    );
    let btype = if wp.len() == 1 {
        if wp[0] < ws[0] {
            FilterType::Lowpass
        } else {
            FilterType::Highpass
        }
    } else if wp[0] < ws[0] {
        assert!(ws[1] < wp[1], "stopband must lie strictly inside passband");
        FilterType::Bandstop
    } else {
        assert!(wp[1] < ws[1], "passband must lie strictly inside stopband");
        FilterType::Bandpass
    };

    let (order, wn) = match family {
        IirFamily::Butter => buttord(wp, ws, gpass, gstop, analog),
        IirFamily::Cheby1 => cheb1ord(wp, ws, gpass, gstop, analog),
        IirFamily::Cheby2 => cheb2ord(wp, ws, gpass, gstop, analog),
        IirFamily::Ellip => ellipord(wp, ws, gpass, gstop, analog),
        IirFamily::Bessel(_) => {
            panic!("Bessel does not have order selection; use iirfilter_sos")
        }
    };

    iirfilter_sos(order, &wn, Some(gpass), Some(gstop), btype, analog, family)
}

// ============================================================================
// 2. Frequency Response, Group Delay & ZPK/TF/Partial-Fraction Conversions
// ============================================================================

/// Real polynomial convolution `p * q`.
fn poly_convolve_real(p: &[f64], q: &[f64]) -> Vec<f64> {
    if p.is_empty() || q.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0_f64; p.len() + q.len() - 1];
    for (i, &pi) in p.iter().enumerate() {
        for (j, &qj) in q.iter().enumerate() {
            out[i + j] += pi * qj;
        }
    }
    out
}

/// Compute group delay of a digital filter at explicit frequencies `w` (in same units as `fs`),
/// matching `scipy.signal.group_delay` (dispatches complex Horner steps to proved AVX2
/// `horner_complex_step_f64`).
pub fn group_delay(b: &[f64], a: &[f64], w: &[f64], fs: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(fs > 0.0, "fs must be positive");
    assert!(!b.is_empty() && !a.is_empty(), "b and a must be non-empty");
    let a_rev: Vec<f64> = a.iter().rev().copied().collect();
    let c = poly_convolve_real(b, &a_rev);
    let cr: Vec<f64> = c
        .iter()
        .enumerate()
        .map(|(k, &ck)| ck * (k as f64))
        .collect();
    let a_shift = (a.len() - 1) as f64;
    let scale_to_rad = 2.0 * PI / fs;
    let scale_from_rad = fs / (2.0 * PI);

    let m = w.len();
    let mut w_out = Vec::with_capacity(m);
    let mut zr = Vec::with_capacity(m);
    let mut zi = Vec::with_capacity(m);
    for &wk in w {
        let w_rad = wk * scale_to_rad;
        let z = C64::exp_i(-w_rad);
        w_out.push(w_rad * scale_from_rad);
        zr.push(z.re);
        zi.push(z.im);
    }

    let mut num_r = vec![0.0_f64; m];
    let mut num_i = vec![0.0_f64; m];
    for &ck in cr.iter().rev() {
        horner_complex_step_f64(&mut num_r, &mut num_i, &zr, &zi, ck, 0.0);
    }

    let mut den_r = vec![0.0_f64; m];
    let mut den_i = vec![0.0_f64; m];
    for &ck in c.iter().rev() {
        horner_complex_step_f64(&mut den_r, &mut den_i, &zr, &zi, ck, 0.0);
    }

    let mut gd_out = Vec::with_capacity(m);
    for k in 0..m {
        let num = C64::new(num_r[k], num_i[k]);
        let den = C64::new(den_r[k], den_i[k]);
        let gd_val = if den.norm_sq() == 0.0 {
            0.0
        } else {
            let val = num.div(den).re - a_shift;
            if val.is_finite() { val } else { 0.0 }
        };
        gd_out.push(gd_val);
    }
    (w_out, gd_out)
}

/// Compute group delay on a uniform frequency grid of `wor_n` points in `[0, fs/2)` (or `[0, fs)`
/// if `whole = true`), matching `scipy.signal.group_delay((b, a), w=wor_n, whole=whole, fs=fs)`.
pub fn group_delay_n(
    b: &[f64],
    a: &[f64],
    wor_n: usize,
    whole: bool,
    fs: f64,
) -> (Vec<f64>, Vec<f64>) {
    assert!(fs > 0.0, "fs must be positive");
    let end = if whole { fs } else { fs * 0.5 };
    let w: Vec<f64> = (0..wor_n)
        .map(|k| end * (k as f64) / (wor_n as f64))
        .collect();
    group_delay(b, a, &w, fs)
}

/// Evaluate digital filter frequency response from ZPK form (`scipy.signal.freqz_zpk`).
pub fn freqz_zpk(zpk: &Zpk, wor_n: usize, whole: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let end = if whole { 2.0 * PI } else { PI };
    let mut w = Vec::with_capacity(wor_n);
    let mut zr = Vec::with_capacity(wor_n);
    let mut zi = Vec::with_capacity(wor_n);
    for k in 0..wor_n {
        let wk = end * (k as f64) / (wor_n as f64);
        w.push(wk);
        let (s, c) = wk.sin_cos();
        zr.push(c);
        zi.push(s);
    }
    let mut num_r = vec![1.0_f64; wor_n];
    let mut num_i = vec![0.0_f64; wor_n];
    for &z in &zpk.z {
        poly_root_mul_step_f64(&mut num_r, &mut num_i, &zr, &zi, z.re, z.im);
    }
    let mut den_r = vec![1.0_f64; wor_n];
    let mut den_i = vec![0.0_f64; wor_n];
    for &p in &zpk.p {
        poly_root_mul_step_f64(&mut den_r, &mut den_i, &zr, &zi, p.re, p.im);
    }
    let mut h_re = Vec::with_capacity(wor_n);
    let mut h_im = Vec::with_capacity(wor_n);
    for k in 0..wor_n {
        let h = C64::new(num_r[k], num_i[k])
            .scale(zpk.k)
            .div(C64::new(den_r[k], den_i[k]));
        h_re.push(h.re);
        h_im.push(h.im);
    }
    (w, h_re, h_im)
}

/// Evaluate analog filter frequency response `H(j*w) = B(j*w) / A(j*w)` (`scipy.signal.freqs`).
pub fn freqs(b: &[f64], a: &[f64], wor_n: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let m = wor_n.len();
    let w = wor_n.to_vec();
    let sr = vec![0.0_f64; m];
    let mut num_r = vec![0.0_f64; m];
    let mut num_i = vec![0.0_f64; m];
    for &bk in b {
        horner_complex_step_f64(&mut num_r, &mut num_i, &sr, wor_n, bk, 0.0);
    }
    let mut den_r = vec![0.0_f64; m];
    let mut den_i = vec![0.0_f64; m];
    for &ak in a {
        horner_complex_step_f64(&mut den_r, &mut den_i, &sr, wor_n, ak, 0.0);
    }
    let mut h_re = Vec::with_capacity(m);
    let mut h_im = Vec::with_capacity(m);
    for k in 0..m {
        let h = C64::new(num_r[k], num_i[k]).div(C64::new(den_r[k], den_i[k]));
        h_re.push(h.re);
        h_im.push(h.im);
    }
    (w, h_re, h_im)
}

/// Evaluate analog filter frequency response from ZPK form (`scipy.signal.freqs_zpk`).
pub fn freqs_zpk(zpk: &Zpk, wor_n: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let m = wor_n.len();
    let w = wor_n.to_vec();
    let sr = vec![0.0_f64; m];
    let mut num_r = vec![1.0_f64; m];
    let mut num_i = vec![0.0_f64; m];
    for &z in &zpk.z {
        poly_root_mul_step_f64(&mut num_r, &mut num_i, &sr, wor_n, z.re, z.im);
    }
    let mut den_r = vec![1.0_f64; m];
    let mut den_i = vec![0.0_f64; m];
    for &p in &zpk.p {
        poly_root_mul_step_f64(&mut den_r, &mut den_i, &sr, wor_n, p.re, p.im);
    }
    let mut h_re = Vec::with_capacity(m);
    let mut h_im = Vec::with_capacity(m);
    for k in 0..m {
        let h = C64::new(num_r[k], num_i[k])
            .scale(zpk.k)
            .div(C64::new(den_r[k], den_i[k]));
        h_re.push(h.re);
        h_im.push(h.im);
    }
    (w, h_re, h_im)
}

/// Find a suitable log-spaced frequency array for computing a filter's response (`scipy.signal.findfreqs`).
pub fn findfreqs(num: &[f64], den: &[f64], n: usize, analog: bool) -> Vec<f64> {
    if n == 0 {
        return Vec::new();
    }
    let mut ep = polyroots(den);
    let mut tz = polyroots(num);
    if !analog {
        // Map non-zero z-plane roots to s = ln(z) for digital systems.
        ep = ep
            .into_iter()
            .filter(|r| r.abs() > 1e-10)
            .map(|r| C64::new(r.abs().ln(), r.im.atan2(r.re)))
            .collect();
        tz = tz
            .into_iter()
            .filter(|r| r.abs() > 1e-10)
            .map(|r| C64::new(r.abs().ln(), r.im.atan2(r.re)))
            .collect();
    }
    if ep.is_empty() {
        ep.push(C64::from_real(-1000.0));
    }
    let mut ez: Vec<C64> = Vec::new();
    for &r in &ep {
        if r.im >= 0.0 {
            ez.push(r);
        }
    }
    for &r in &tz {
        if r.abs() < 100_000.0 && r.im >= 0.0 {
            ez.push(r);
        }
    }
    if ez.is_empty() {
        ez.push(C64::from_real(-1000.0));
    }
    let mut max_v = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    for &r in &ez {
        let integ = if r.abs() < 1e-10 { 1.0 } else { 0.0 };
        let hi_val = 3.0 * (r.re + integ).abs() + 1.5 * r.im;
        let lo_val = (r.re + integ).abs() + 2.0 * r.im;
        if hi_val > max_v {
            max_v = hi_val;
        }
        if lo_val < min_v {
            min_v = lo_val;
        }
    }
    let mut hfreq = (max_v.log10() + 0.5).round();
    let lfreq = ((0.1 * min_v).log10() - 0.5).round();
    if !analog {
        hfreq = hfreq.min(PI.log10());
    }
    if n == 1 {
        return vec![10.0_f64.powf(lfreq)];
    }
    let step = (hfreq - lfreq) / ((n - 1) as f64);
    (0..n)
        .map(|i| 10.0_f64.powf(lfreq + (i as f64) * step))
        .collect()
}

// ============================================================================
// Robust Complex Polynomial Root Finder (`polyroots`) via Balanced Companion QR
// ============================================================================

/// Balance a square matrix `a` (row-major `n x n`) using Parlett-Reinsch powers-of-2 scaling.
fn balance_matrix(a: &mut [f64], n: usize) {
    let radix = 2.0_f64;
    let sqrdx = radix * radix;
    let mut converged = false;
    while !converged {
        converged = true;
        for i in 0..n {
            let mut r = 0.0_f64;
            let mut c = 0.0_f64;
            for j in 0..n {
                if j != i {
                    c += a[j * n + i].abs();
                    r += a[i * n + j].abs();
                }
            }
            if c == 0.0 || r == 0.0 {
                continue;
            }
            let mut g = r / radix;
            let mut f = 1.0_f64;
            let s = c + r;
            while c < g {
                f *= radix;
                c *= sqrdx;
            }
            g = r * radix;
            while c > g {
                f /= radix;
                c /= sqrdx;
            }
            if (c + r) / f < 0.95 * s {
                converged = false;
                let g_inv = 1.0 / f;
                for j in 0..n {
                    a[i * n + j] *= g_inv;
                }
                for j in 0..n {
                    a[j * n + i] *= f;
                }
            }
        }
    }
}

/// Francis implicit double-shift QR algorithm (`hqr`) on an `n x n` real upper Hessenberg matrix.
fn hessenberg_qr_eigenvalues(h: &mut [f64], n: usize) -> Vec<C64> {
    let mut eig = Vec::with_capacity(n);
    if n == 0 {
        return eig;
    }
    let eps = f64::EPSILON;

    // Matrix norm for deflation threshold.
    let mut anorm = 0.0_f64;
    for i in 0..n {
        let start = i.saturating_sub(1);
        for j in start..n {
            anorm += h[i * n + j].abs();
        }
    }

    let mut nn = n as isize - 1;
    let mut t = 0.0_f64;
    let mut total_iters = 0usize;
    let max_total_iters = 60 * n + 200;

    while nn >= 0 {
        let mut its = 0usize;
        let nn_u = nn as usize;
        loop {
            // Find single small subdiagonal element starting from nn.
            let mut l = nn_u;
            while l > 0 {
                let s_raw = h[(l - 1) * n + (l - 1)].abs() + h[l * n + l].abs();
                let s = if s_raw == 0.0 { anorm } else { s_raw };
                if h[l * n + (l - 1)].abs() <= eps * s {
                    h[l * n + (l - 1)] = 0.0;
                    break;
                }
                l -= 1;
            }

            let mut x = h[nn_u * n + nn_u];
            if l == nn_u {
                // One real root found.
                eig.push(C64::from_real(x + t));
                nn -= 1;
                break;
            }
            let mut y = h[(nn_u - 1) * n + (nn_u - 1)];
            let mut w = h[nn_u * n + (nn_u - 1)] * h[(nn_u - 1) * n + nn_u];
            if l == nn_u - 1 {
                // Two roots found (real pair or complex conjugate pair).
                let p = 0.5 * (y - x);
                let q = p * p + w;
                let z = q.abs().sqrt();
                x += t;
                if q >= 0.0 {
                    let z_signed = if p >= 0.0 { p + z } else { p - z };
                    let r1 = x + z_signed;
                    let r2 = if z_signed != 0.0 {
                        x - w / z_signed
                    } else {
                        r1
                    };
                    eig.push(C64::from_real(r1));
                    eig.push(C64::from_real(r2));
                } else {
                    eig.push(C64::new(x + p, z));
                    eig.push(C64::new(x + p, -z));
                }
                nn -= 2;
                break;
            }

            if total_iters >= max_total_iters {
                // Fallback: extract remaining diagonal entries.
                eig.push(C64::from_real(x + t));
                nn -= 1;
                break;
            }

            // Form shift.
            if its == 10 || its == 20 {
                t += x;
                for i in 0..=nn_u {
                    h[i * n + i] -= x;
                }
                let s = h[nn_u * n + (nn_u - 1)].abs() + h[(nn_u - 1) * n + (nn_u - 2)].abs();
                x = 0.75 * s;
                y = x;
                w = -0.4375 * s * s;
            }
            its += 1;
            total_iters += 1;

            // Look for two consecutive small subdiagonal elements.
            let mut m = nn_u - 2;
            let mut p;
            let mut q;
            let mut r;
            loop {
                let z = h[m * n + m];
                r = x - z;
                let s = y - z;
                p = (r * s - w) / h[(m + 1) * n + m] + h[m * n + (m + 1)];
                q = h[(m + 1) * n + (m + 1)] - z - r - s;
                r = h[(m + 2) * n + (m + 1)];
                let scale = p.abs() + q.abs() + r.abs();
                if scale != 0.0 {
                    p /= scale;
                    q /= scale;
                    r /= scale;
                }
                if m == l {
                    break;
                }
                let u_lhs = h[m * n + (m - 1)].abs() * (q.abs() + r.abs());
                let u_rhs = p.abs()
                    * (h[(m - 1) * n + (m - 1)].abs() + z.abs() + h[(m + 1) * n + (m + 1)].abs());
                if u_lhs <= eps * u_rhs {
                    break;
                }
                m -= 1;
            }

            for i in (m + 2)..=nn_u {
                h[i * n + (i - 2)] = 0.0;
                if i != m + 2 {
                    h[i * n + (i - 3)] = 0.0;
                }
            }

            // Double QR step involving rows l..=nn_u and columns m..=nn_u.
            for k in m..nn_u {
                if k != m {
                    p = h[k * n + (k - 1)];
                    q = h[(k + 1) * n + (k - 1)];
                    r = if k + 1 != nn_u {
                        h[(k + 2) * n + (k - 1)]
                    } else {
                        0.0
                    };
                    let x_norm = p.abs() + q.abs() + r.abs();
                    if x_norm == 0.0 {
                        continue;
                    }
                    p /= x_norm;
                    q /= x_norm;
                    r /= x_norm;
                }
                let mut s = (p * p + q * q + r * r).sqrt();
                if p < 0.0 {
                    s = -s;
                }
                if s != 0.0 {
                    if k == m {
                        if l != m {
                            h[k * n + (k - 1)] = -h[k * n + (k - 1)];
                        }
                    } else {
                        let x_scale = h[k * n + (k - 1)].abs()
                            + h[(k + 1) * n + (k - 1)].abs()
                            + if k + 1 != nn_u {
                                h[(k + 2) * n + (k - 1)].abs()
                            } else {
                                0.0
                            };
                        h[k * n + (k - 1)] = -s * x_scale;
                    }
                    p += s;
                    let x_h = p / s;
                    let y_h = q / s;
                    let z_h = r / s;
                    q /= p;
                    r /= p;

                    // Row modification.
                    for j in k..n {
                        let mut p_row = h[k * n + j] + q * h[(k + 1) * n + j];
                        if k + 1 != nn_u {
                            p_row += r * h[(k + 2) * n + j];
                            h[(k + 2) * n + j] -= p_row * z_h;
                        }
                        h[(k + 1) * n + j] -= p_row * y_h;
                        h[k * n + j] -= p_row * x_h;
                    }

                    // Column modification.
                    let mmin = nn_u.min(k + 3);
                    for i in 0..=mmin {
                        let mut p_col = x_h * h[i * n + k] + y_h * h[i * n + (k + 1)];
                        if k + 1 != nn_u {
                            p_col += z_h * h[i * n + (k + 2)];
                            h[i * n + (k + 2)] -= p_col * r;
                        }
                        h[i * n + (k + 1)] -= p_col * q;
                        h[i * n + k] -= p_col;
                    }
                }
            }
        }
    }
    eig
}

/// Find all complex roots of a real polynomial `coeffs[0]*x^n + ... + coeffs[n] = 0`
/// matching `numpy.roots`, using balanced companion-matrix Francis double-shift QR.
pub fn polyroots(coeffs: &[f64]) -> Vec<C64> {
    let first_nz = match coeffs.iter().position(|&c| c != 0.0) {
        Some(i) => i,
        None => return Vec::new(),
    };
    let last_nz = coeffs.iter().rposition(|&c| c != 0.0).unwrap();
    let n_zero_roots = coeffs.len() - 1 - last_nz;
    let trimmed = &coeffs[first_nz..=last_nz];
    let deg = trimmed.len() - 1;

    let mut roots = Vec::with_capacity(deg + n_zero_roots);
    if deg == 1 {
        roots.push(C64::from_real(-trimmed[1] / trimmed[0]));
    } else if deg == 2 {
        let a = trimmed[0];
        let b = trimmed[1] / a;
        let c = trimmed[2] / a;
        let disc = b * b - 4.0 * c;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            if b == 0.0 {
                roots.push(C64::from_real(0.5 * sd));
                roots.push(C64::from_real(-0.5 * sd));
            } else {
                let q = -0.5 * (b + b.signum() * sd);
                roots.push(C64::from_real(q));
                roots.push(C64::from_real(c / q));
            }
        } else {
            let im = 0.5 * (-disc).sqrt();
            roots.push(C64::new(-0.5 * b, im));
            roots.push(C64::new(-0.5 * b, -im));
        }
    } else if deg >= 3 {
        let lead = trimmed[0];
        let mut comp = vec![0.0_f64; deg * deg];
        for j in 0..deg {
            comp[j] = -trimmed[j + 1] / lead;
        }
        for i in 1..deg {
            comp[i * deg + (i - 1)] = 1.0;
        }
        balance_matrix(&mut comp, deg);
        let qr_roots = hessenberg_qr_eigenvalues(&mut comp, deg);
        roots.extend(qr_roots);
    }

    for _ in 0..n_zero_roots {
        roots.push(C64::default());
    }
    roots
}

/// Normalize numerator/denominator representation of a continuous-time transfer function
/// (`scipy.signal.normalize`).
pub fn normalize_tf(b: &[f64], a: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let first_nz_a = a
        .iter()
        .position(|&v| v != 0.0)
        .expect("denominator must have at least one nonzero element");
    let den_trim = &a[first_nz_a..];
    let a0 = den_trim[0];
    let den: Vec<f64> = den_trim.iter().map(|&v| v / a0).collect();
    let mut num: Vec<f64> = b.iter().map(|&v| v / a0).collect();
    if num.is_empty() {
        return (vec![0.0], den);
    }
    let mut leading_zeros = 0usize;
    for &v in &num {
        if v.abs() <= 1e-14 {
            leading_zeros += 1;
        } else {
            break;
        }
    }
    if leading_zeros > 0 {
        if leading_zeros == num.len() {
            leading_zeros -= 1;
        }
        num = num[leading_zeros..].to_vec();
    }
    (num, den)
}

/// Convert transfer function `(b, a)` to zero-pole-gain `(z, p, k)` (`scipy.signal.tf2zpk`).
pub fn tf2zpk(b: &[f64], a: &[f64]) -> Zpk {
    let (b_norm, a_norm) = normalize_tf(b, a);
    let k = b_norm[0];
    let b_monic: Vec<f64> = if k != 0.0 {
        b_norm.iter().map(|&v| v / k).collect()
    } else {
        b_norm
    };
    let z = polyroots(&b_monic);
    let p = polyroots(&a_norm);
    Zpk { z, p, k }
}

/// Convert digital transfer function `(b, a)` to second-order sections (`scipy.signal.tf2sos`).
pub fn tf2sos(b: &[f64], a: &[f64]) -> Vec<[f64; 6]> {
    let zpk = tf2zpk(b, a);
    zpk2sos(&zpk)
}

/// Convert second-order sections `sos` to zero-pole-gain `(z, p, k)` (`scipy.signal.sos2zpk`).
pub fn sos2zpk(sos: &[[f64; 6]]) -> Zpk {
    let n_sections = sos.len();
    let mut z = vec![C64::default(); n_sections * 2];
    let mut p = vec![C64::default(); n_sections * 2];
    let mut k = 1.0_f64;
    for (s, sec) in sos.iter().enumerate() {
        let sec_zpk = tf2zpk(&sec[0..3], &sec[3..6]);
        for (i, &zi) in sec_zpk.z.iter().enumerate() {
            z[2 * s + i] = zi;
        }
        for (i, &pi) in sec_zpk.p.iter().enumerate() {
            p[2 * s + i] = pi;
        }
        k *= sec_zpk.k;
    }
    Zpk { z, p, k }
}

/// Ascending-power polynomial multiplication `(c0 + c1*x + ...) * (d0 + d1*x + ...)`.
fn poly_pow_asc(base: &[f64], exp: usize) -> Vec<f64> {
    let mut acc = vec![1.0_f64];
    for _ in 0..exp {
        acc = poly_convolve_real(&acc, base);
    }
    acc
}

/// Bilinear s->z transform in transfer-function form (`scipy.signal.bilinear`).
pub fn bilinear_tf(b: &[f64], a: &[f64], fs: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(fs > 0.0, "fs must be positive");
    let b_trim = match b.iter().position(|&v| v != 0.0) {
        Some(i) => &b[i..],
        None => &[0.0][..],
    };
    let a_trim = match a.iter().position(|&v| v != 0.0) {
        Some(i) => &a[i..],
        None => panic!("denominator must be non-zero"),
    };
    let fac = (2.0 * fs).sqrt();
    let zp1 = [1.0 / fac, 1.0 / fac];
    let zm1 = [-fac, fac];
    let n = b_trim.len().max(a_trim.len()) - 1;

    let mut num = vec![0.0_f64; n + 1];
    for (q, &bq) in b_trim.iter().rev().enumerate() {
        let term = poly_convolve_real(&poly_pow_asc(&zp1, n - q), &poly_pow_asc(&zm1, q));
        for (i, &v) in term.iter().enumerate() {
            num[i] += bq * v;
        }
    }
    let mut den = vec![0.0_f64; n + 1];
    for (p, &ap) in a_trim.iter().rev().enumerate() {
        let term = poly_convolve_real(&poly_pow_asc(&zp1, n - p), &poly_pow_asc(&zm1, p));
        for (i, &v) in term.iter().enumerate() {
            den[i] += ap * v;
        }
    }
    num.reverse();
    den.reverse();
    normalize_tf(&num, &den)
}

/// Exact binomial coefficient `C(n, k)` as `f64`.
fn binom_f64(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    let mut num = 1.0_f64;
    for i in 1..=k {
        num = num * ((n - k + i) as f64) / (i as f64);
    }
    num
}

/// Transform analog lowpass `(b, a)` to lowpass with cutoff `wo` (`scipy.signal.lp2lp`).
pub fn lp2lp_tf(b: &[f64], a: &[f64], wo: f64) -> (Vec<f64>, Vec<f64>) {
    let d = a.len();
    let n = b.len();
    let m = d.max(n);
    let pwo: Vec<f64> = (0..m).map(|i| wo.powi((m - 1 - i) as i32)).collect();
    let start1 = n.saturating_sub(d);
    let start2 = d.saturating_sub(n);
    let b_out: Vec<f64> = b
        .iter()
        .enumerate()
        .map(|(i, &bi)| bi * pwo[start1] / pwo[start2 + i])
        .collect();
    let a_out: Vec<f64> = a
        .iter()
        .enumerate()
        .map(|(i, &ai)| ai * pwo[start1] / pwo[start1 + i])
        .collect();
    normalize_tf(&b_out, &a_out)
}

/// Transform analog lowpass `(b, a)` to highpass with cutoff `wo` (`scipy.signal.lp2hp`).
pub fn lp2hp_tf(b: &[f64], a: &[f64], wo: f64) -> (Vec<f64>, Vec<f64>) {
    let d = a.len();
    let n = b.len();
    let m = d.max(n);
    let pwo: Vec<f64> = (0..m).map(|i| wo.powi(i as i32)).collect();
    let (outb, outa) = if d >= n {
        let outa: Vec<f64> = a
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &ai)| ai * pwo[i])
            .collect();
        let mut outb = vec![0.0_f64; d];
        for (i, &bi) in b.iter().rev().enumerate() {
            outb[i] = bi * pwo[i];
        }
        (outb, outa)
    } else {
        let outb: Vec<f64> = b
            .iter()
            .rev()
            .enumerate()
            .map(|(i, &bi)| bi * pwo[i])
            .collect();
        let mut outa = vec![0.0_f64; n];
        for (i, &ai) in a.iter().rev().enumerate() {
            outa[i] = ai * pwo[i];
        }
        (outb, outa)
    };
    normalize_tf(&outb, &outa)
}

/// Transform analog lowpass `(b, a)` to bandpass with center `wo` and bandwidth `bw` (`scipy.signal.lp2bp`).
pub fn lp2bp_tf(b: &[f64], a: &[f64], wo: f64, bw: f64) -> (Vec<f64>, Vec<f64>) {
    let d = a.len() - 1;
    let n = b.len() - 1;
    let ma = n.max(d);
    let np = n + ma;
    let dp = d + ma;
    let mut bprime = vec![0.0_f64; np + 1];
    let mut aprime = vec![0.0_f64; dp + 1];
    let wosq = wo * wo;
    for j in 0..=np {
        let mut val = 0.0_f64;
        for i in 0..=n {
            for k in 0..=i {
                if ma - i + 2 * k == j {
                    val +=
                        binom_f64(i, k) * b[n - i] * wosq.powi((i - k) as i32) / bw.powi(i as i32);
                }
            }
        }
        bprime[np - j] = val;
    }
    for j in 0..=dp {
        let mut val = 0.0_f64;
        for i in 0..=d {
            for k in 0..=i {
                if ma - i + 2 * k == j {
                    val +=
                        binom_f64(i, k) * a[d - i] * wosq.powi((i - k) as i32) / bw.powi(i as i32);
                }
            }
        }
        aprime[dp - j] = val;
    }
    normalize_tf(&bprime, &aprime)
}

/// Transform analog lowpass `(b, a)` to bandstop with center `wo` and bandwidth `bw` (`scipy.signal.lp2bs`).
pub fn lp2bs_tf(b: &[f64], a: &[f64], wo: f64, bw: f64) -> (Vec<f64>, Vec<f64>) {
    let d = a.len() - 1;
    let n = b.len() - 1;
    let m = n.max(d);
    let np = 2 * m;
    let dp = 2 * m;
    let mut bprime = vec![0.0_f64; np + 1];
    let mut aprime = vec![0.0_f64; dp + 1];
    let wosq = wo * wo;
    for j in 0..=np {
        let mut val = 0.0_f64;
        for i in 0..=n {
            for k in 0..=(m - i) {
                if i + 2 * k == j {
                    val += binom_f64(m - i, k)
                        * b[n - i]
                        * wosq.powi((m - i - k) as i32)
                        * bw.powi(i as i32);
                }
            }
        }
        bprime[np - j] = val;
    }
    for j in 0..=dp {
        let mut val = 0.0_f64;
        for i in 0..=d {
            for k in 0..=(m - i) {
                if i + 2 * k == j {
                    val += binom_f64(m - i, k)
                        * a[d - i]
                        * wosq.powi((m - i - k) as i32)
                        * bw.powi(i as i32);
                }
            }
        }
        aprime[dp - j] = val;
    }
    normalize_tf(&bprime, &aprime)
}

// ============================================================================
// Partial-Fraction Expansion (`unique_roots`, `residue`, `invres`, `residuez`, `invresz`)
// ============================================================================

#[derive(Clone, Copy)]
enum RootReduce {
    Min,
    Avg,
}

fn reduce_root_group(group: &[C64], mode: RootReduce) -> C64 {
    match mode {
        RootReduce::Min => *group
            .iter()
            .min_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)))
            .unwrap(),
        RootReduce::Avg => {
            let mut sum = C64::default();
            for &g in group {
                sum = sum.add(g);
            }
            sum.scale(1.0 / (group.len() as f64))
        }
    }
}

fn unique_roots_with_mode(p: &[C64], tol: f64, mode: RootReduce) -> (Vec<C64>, Vec<usize>) {
    let mut used = vec![false; p.len()];
    let mut uniq = Vec::new();
    let mut mult = Vec::new();
    for i in 0..p.len() {
        if used[i] {
            continue;
        }
        let mut group = Vec::new();
        for j in 0..p.len() {
            if !used[j] && p[j].sub(p[i]).abs() <= tol {
                used[j] = true;
                group.push(p[j]);
            }
        }
        uniq.push(reduce_root_group(&group, mode));
        mult.push(group.len());
    }
    (uniq, mult)
}

/// Determine unique roots and their multiplicities (`scipy.signal.unique_roots`, `rtype='min'`).
pub fn unique_roots(p: &[C64], tol: f64) -> (Vec<C64>, Vec<usize>) {
    unique_roots_with_mode(p, tol, RootReduce::Min)
}

fn cpoly_mul(a: &[C64], b: &[C64]) -> Vec<C64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![C64::default(); a.len() + b.len() - 1];
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            out[i + j] = out[i + j].add(ai.mul(bj));
        }
    }
    out
}

fn cpoly_add(a: &[C64], b: &[C64]) -> Vec<C64> {
    let len = a.len().max(b.len());
    let mut out = vec![C64::default(); len];
    let a_off = len - a.len();
    let b_off = len - b.len();
    for (i, &v) in a.iter().enumerate() {
        out[a_off + i] = out[a_off + i].add(v);
    }
    for (i, &v) in b.iter().enumerate() {
        out[b_off + i] = out[b_off + i].add(v);
    }
    out
}

fn cpoly_sub(a: &[C64], b: &[C64]) -> Vec<C64> {
    let len = a.len().max(b.len());
    let mut out = vec![C64::default(); len];
    let a_off = len - a.len();
    let b_off = len - b.len();
    for (i, &v) in a.iter().enumerate() {
        out[a_off + i] = out[a_off + i].add(v);
    }
    for (i, &v) in b.iter().enumerate() {
        out[b_off + i] = out[b_off + i].sub(v);
    }
    out
}

fn cpoly_trim_front(p: &[C64]) -> Vec<C64> {
    match p.iter().position(|c| c.re != 0.0 || c.im != 0.0) {
        Some(i) => p[i..].to_vec(),
        None => vec![C64::default()],
    }
}

fn cpoly_div(u: &[C64], v: &[C64]) -> (Vec<C64>, Vec<C64>) {
    let mut rem = u.to_vec();
    let m = u.len();
    let n = v.len();
    if m < n {
        return (vec![C64::default()], cpoly_trim_front(&rem));
    }
    let scale = v[0];
    let mut q = vec![C64::default(); m - n + 1];
    for k in 0..=(m - n) {
        let d = rem[k].div(scale);
        q[k] = d;
        for j in 0..n {
            rem[k + j] = rem[k + j].sub(d.mul(v[j]));
        }
    }
    (cpoly_trim_front(&q), cpoly_trim_front(&rem))
}

fn cpoly_val(p: &[C64], x: C64) -> C64 {
    let mut acc = C64::default();
    for &c in p {
        acc = acc.mul(x).add(c);
    }
    acc
}

fn cpoly_pow_int(base: C64, exp: usize) -> C64 {
    let mut acc = C64::from_real(1.0);
    for _ in 0..exp {
        acc = acc.mul(base);
    }
    acc
}

fn compute_factors(
    roots: &[C64],
    multiplicity: &[usize],
    include_powers: bool,
) -> (Vec<Vec<C64>>, Vec<C64>) {
    let mut current = vec![C64::from_real(1.0)];
    let mut suffixes = vec![current.clone()];
    for (&pole, &mult) in roots
        .iter()
        .skip(1)
        .rev()
        .zip(multiplicity.iter().skip(1).rev())
    {
        let mono = [C64::from_real(1.0), pole.neg()];
        for _ in 0..mult {
            current = cpoly_mul(&current, &mono);
        }
        suffixes.push(current.clone());
    }
    suffixes.reverse();

    let mut factors = Vec::new();
    let mut cur = vec![C64::from_real(1.0)];
    for ((&pole, &mult), suffix) in roots.iter().zip(multiplicity.iter()).zip(suffixes.iter()) {
        let mono = [C64::from_real(1.0), pole.neg()];
        let mut block = Vec::new();
        for i in 0..mult {
            if i == 0 || include_powers {
                block.push(cpoly_mul(&cur, suffix));
            }
            cur = cpoly_mul(&cur, &mono);
        }
        block.reverse();
        factors.extend(block);
    }
    (factors, cur)
}

fn compute_residues(poles: &[C64], multiplicity: &[usize], numerator: &[C64]) -> Vec<C64> {
    let (denom_factors, _) = compute_factors(poles, multiplicity, false);
    let mut residues = Vec::new();
    for ((&pole, &mult), factor) in poles
        .iter()
        .zip(multiplicity.iter())
        .zip(denom_factors.iter())
    {
        if mult == 1 {
            residues.push(cpoly_val(numerator, pole).div(cpoly_val(factor, pole)));
        } else {
            let mut numer = numerator.to_vec();
            let mono = [C64::from_real(1.0), pole.neg()];
            let (fac_q, d_rem) = cpoly_div(factor, &mono);
            let d0 = d_rem[0];
            let mut block = Vec::with_capacity(mult);
            for _ in 0..mult {
                let (n_q, n_rem) = cpoly_div(&numer, &mono);
                let r = n_rem[0].div(d0);
                let r_fac: Vec<C64> = fac_q.iter().map(|&c| c.mul(r)).collect();
                numer = cpoly_sub(&n_q, &r_fac);
                block.push(r);
            }
            block.reverse();
            residues.extend(block);
        }
    }
    residues
}

fn cmplx_sort_indices(p: &[C64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&i, &j| p[i].abs().total_cmp(&p[j].abs()));
    idx
}

fn group_poles(poles: &[C64], tol: f64) -> (Vec<C64>, Vec<usize>) {
    if poles.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut unique = Vec::new();
    let mut mult = Vec::new();
    let mut pole = poles[0];
    let mut block = vec![pole];
    for &pi in poles.iter().skip(1) {
        if pi.sub(pole).abs() <= tol {
            block.push(pi);
        } else {
            unique.push(reduce_root_group(&block, RootReduce::Avg));
            mult.push(block.len());
            pole = pi;
            block = vec![pole];
        }
    }
    unique.push(reduce_root_group(&block, RootReduce::Avg));
    mult.push(block.len());
    (unique, mult)
}

/// Compute partial-fraction expansion of `b(s) / a(s)` (`scipy.signal.residue`).
pub fn residue(b: &[f64], a: &[f64], tol: f64) -> (Vec<C64>, Vec<C64>, Vec<f64>) {
    let a_trim = match a.iter().position(|&v| v != 0.0) {
        Some(i) => &a[i..],
        None => panic!("denominator a is zero"),
    };
    let b_trim = match b.iter().position(|&v| v != 0.0) {
        Some(i) => &b[i..],
        None => &[][..],
    };
    let mut poles = polyroots(a_trim);
    if b_trim.is_empty() {
        let ord = cmplx_sort_indices(&poles);
        let p_sorted: Vec<C64> = ord.into_iter().map(|i| poles[i]).collect();
        return (vec![C64::default(); p_sorted.len()], p_sorted, Vec::new());
    }
    let b_c: Vec<C64> = b_trim.iter().map(|&v| C64::from_real(v)).collect();
    let a_c: Vec<C64> = a_trim.iter().map(|&v| C64::from_real(v)).collect();
    let (k_vec, b_rem) = if b_c.len() < a_c.len() {
        (Vec::new(), b_c)
    } else {
        let (kq, br) = cpoly_div(&b_c, &a_c);
        (kq.into_iter().map(|c| c.re).collect(), br)
    };
    let (uniq_p, mult) = unique_roots_with_mode(&poles, tol, RootReduce::Avg);
    let order = cmplx_sort_indices(&uniq_p);
    let uniq_sorted: Vec<C64> = order.iter().map(|&i| uniq_p[i]).collect();
    let mult_sorted: Vec<usize> = order.iter().map(|&i| mult[i]).collect();
    let mut residues = compute_residues(&uniq_sorted, &mult_sorted, &b_rem);
    let a0 = a_trim[0];
    for r in &mut residues {
        *r = r.scale(1.0 / a0);
    }
    let mut idx = 0usize;
    for (&pole, &m) in uniq_sorted.iter().zip(mult_sorted.iter()) {
        for _ in 0..m {
            poles[idx] = pole;
            idx += 1;
        }
    }
    (residues, poles, k_vec)
}

/// Compute `b(s), a(s)` from partial-fraction expansion `(r, p, k)` (`scipy.signal.invres`).
pub fn invres(r: &[C64], p: &[C64], k: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k_trim = match k.iter().position(|&v| v != 0.0) {
        Some(i) => &k[i..],
        None => &[][..],
    };
    let (uniq_p, mult) = group_poles(p, 1e-3);
    let (factors, denominator) = compute_factors(&uniq_p, &mult, true);
    let mut numerator = if k_trim.is_empty() {
        vec![C64::default()]
    } else {
        let k_c: Vec<C64> = k_trim.iter().map(|&v| C64::from_real(v)).collect();
        cpoly_mul(&k_c, &denominator)
    };
    for (&res, fac) in r.iter().zip(factors.iter()) {
        let scaled: Vec<C64> = fac.iter().map(|&c| c.mul(res)).collect();
        numerator = cpoly_add(&numerator, &scaled);
    }
    let b_out: Vec<f64> = numerator.into_iter().map(|c| c.re).collect();
    let a_out: Vec<f64> = denominator.into_iter().map(|c| c.re).collect();
    (b_out, a_out)
}

/// Compute partial-fraction expansion of `b(z^{-1}) / a(z^{-1})` (`scipy.signal.residuez`).
pub fn residuez(b: &[f64], a: &[f64], tol: f64) -> (Vec<C64>, Vec<C64>, Vec<f64>) {
    let a_trim = match a.iter().rposition(|&v| v != 0.0) {
        Some(i) => &a[..=i],
        None => panic!("denominator a is zero"),
    };
    assert!(a_trim[0] != 0.0, "first coefficient of a must be non-zero");
    let b_trim = match b.iter().rposition(|&v| v != 0.0) {
        Some(i) => &b[..=i],
        None => &[][..],
    };
    let mut poles = polyroots(a_trim);
    if b_trim.is_empty() {
        let ord = cmplx_sort_indices(&poles);
        let p_sorted: Vec<C64> = ord.into_iter().map(|i| poles[i]).collect();
        return (vec![C64::default(); p_sorted.len()], p_sorted, Vec::new());
    }
    let b_rev: Vec<C64> = b_trim.iter().rev().map(|&v| C64::from_real(v)).collect();
    let a_rev: Vec<C64> = a_trim.iter().rev().map(|&v| C64::from_real(v)).collect();
    let (k_rev, b_rem) = if b_rev.len() < a_rev.len() {
        (Vec::new(), b_rev)
    } else {
        cpoly_div(&b_rev, &a_rev)
    };
    let (uniq_p, mult) = unique_roots_with_mode(&poles, tol, RootReduce::Avg);
    let order = cmplx_sort_indices(&uniq_p);
    let uniq_sorted: Vec<C64> = order.iter().map(|&i| uniq_p[i]).collect();
    let mult_sorted: Vec<usize> = order.iter().map(|&i| mult[i]).collect();
    let inv_poles: Vec<C64> = uniq_sorted
        .iter()
        .map(|&p| C64::from_real(1.0).div(p))
        .collect();
    let mut residues = compute_residues(&inv_poles, &mult_sorted, &b_rem);
    let a_rev0 = a_rev[0];
    let mut idx = 0usize;
    for (&pole, &m) in uniq_sorted.iter().zip(mult_sorted.iter()) {
        for power in 1..=m {
            poles[idx] = pole;
            let scale = cpoly_pow_int(pole.neg(), power).div(a_rev0);
            residues[idx] = residues[idx].mul(scale);
            idx += 1;
        }
    }
    let k_out: Vec<f64> = k_rev.into_iter().rev().map(|c| c.re).collect();
    (residues, poles, k_out)
}

/// Compute `b(z^{-1}), a(z^{-1})` from partial-fraction expansion `(r, p, k)` (`scipy.signal.invresz`).
pub fn invresz(r: &[C64], p: &[C64], k: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let k_trim = match k.iter().rposition(|&v| v != 0.0) {
        Some(i) => &k[..=i],
        None => &[][..],
    };
    let (uniq_p, mult) = group_poles(p, 1e-3);
    let (factors, denominator) = compute_factors(&uniq_p, &mult, true);
    let mut numerator = if k_trim.is_empty() {
        vec![C64::default()]
    } else {
        let k_rev: Vec<C64> = k_trim.iter().rev().map(|&v| C64::from_real(v)).collect();
        let d_rev: Vec<C64> = denominator.iter().rev().copied().collect();
        cpoly_mul(&k_rev, &d_rev)
    };
    for (&res, fac) in r.iter().zip(factors.iter()) {
        let scaled: Vec<C64> = fac.iter().rev().map(|&c| c.mul(res)).collect();
        numerator = cpoly_add(&numerator, &scaled);
    }
    let b_out: Vec<f64> = numerator.into_iter().rev().map(|c| c.re).collect();
    let a_out: Vec<f64> = denominator.into_iter().map(|c| c.re).collect();
    (b_out, a_out)
}

// ============================================================================
// 3. Optimal & Arbitrary FIR Design + Kaiser & Gammatone
// ============================================================================

/// Compute Kaiser window filter attenuation in dB (`scipy.signal.kaiser_atten`).
pub fn kaiser_atten(numtaps: usize, width: f64) -> f64 {
    2.285 * ((numtaps - 1) as f64) * PI * width + 7.95
}

/// Compute Kaiser window parameter `beta` from attenuation `a` in dB (`scipy.signal.kaiser_beta`).
pub fn kaiser_beta(a: f64) -> f64 {
    if a > 50.0 {
        0.1102 * (a - 8.7)
    } else if a > 21.0 {
        0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0)
    } else {
        0.0
    }
}

/// Determine Kaiser window FIR filter parameters `(numtaps, beta)` (`scipy.signal.kaiserord`).
pub fn kaiserord(ripple: f64, width: f64) -> (usize, f64) {
    let a = ripple.abs();
    assert!(
        a >= 8.0,
        "Requested maximum ripple attenuation is too small for the Kaiser formula (< 8 dB)"
    );
    let beta = kaiser_beta(a);
    let numtaps = (a - 7.95) / 2.285 / (PI * width) + 1.0;
    (numtaps.ceil() as usize, beta)
}

/// Piecewise linear interpolation matching `numpy.interp` for sorted `xp`.
fn linear_interp_sorted(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    if x <= xp[0] {
        return fp[0];
    }
    let last = xp.len() - 1;
    if x >= xp[last] {
        return fp[last];
    }
    let idx = xp.partition_point(|&v| v <= x);
    let i1 = idx.min(last);
    let i0 = i1 - 1;
    let dx = xp[i1] - xp[i0];
    if dx == 0.0 {
        return fp[i1];
    }
    let t = (x - xp[i0]) / dx;
    fp[i0] + t * (fp[i1] - fp[i0])
}

/// FIR filter design using the frequency-sampling window method (`scipy.signal.firwin2`).
/// `freq` is normalized to Nyquist (`freq[0] == 0.0`, `*freq.last() == 1.0`).
pub fn firwin2(
    numtaps: usize,
    freq: &[f64],
    gain: &[f64],
    nfreqs: Option<usize>,
    window: Option<WindowType>,
    antisymmetric: bool,
) -> Vec<f64> {
    let nyq = 1.0_f64;
    assert_eq!(
        freq.len(),
        gain.len(),
        "freq and gain must have same length"
    );
    assert!(freq.len() >= 2, "freq must have at least 2 points");
    assert!(
        freq[0] == 0.0 && *freq.last().unwrap() == nyq,
        "freq must start with 0 and end with 1 (Nyquist)"
    );
    for w in freq.windows(2) {
        assert!(w[1] >= w[0], "freq must be nondecreasing");
    }
    for w in freq.windows(3) {
        assert!(
            (w[1] - w[0]) + (w[2] - w[1]) != 0.0,
            "a value in freq must not occur more than twice"
        );
    }
    assert!(freq[1] != 0.0, "value 0 must not be repeated in freq");
    assert!(
        freq[freq.len() - 2] != nyq,
        "value Nyquist must not be repeated in freq"
    );

    let ftype = if antisymmetric {
        if numtaps.is_multiple_of(2) { 4 } else { 3 }
    } else if numtaps.is_multiple_of(2) {
        2
    } else {
        1
    };

    if ftype == 2 {
        assert!(
            *gain.last().unwrap() == 0.0,
            "Type II filter must have zero gain at Nyquist"
        );
    } else if ftype == 3 {
        assert!(
            gain[0] == 0.0 && *gain.last().unwrap() == 0.0,
            "Type III filter must have zero gain at DC and Nyquist"
        );
    } else if ftype == 4 {
        assert!(gain[0] == 0.0, "Type IV filter must have zero gain at DC");
    }

    let nf = match nfreqs {
        Some(v) => {
            assert!(numtaps < v, "numtaps must be < nfreqs");
            v
        }
        None => {
            let exp = (numtaps as f64).log2().ceil() as u32;
            1 + (1usize << exp)
        }
    };

    let mut freq_adj = freq.to_vec();
    let eps = f64::EPSILON * nyq;
    for k in 0..(freq_adj.len() - 1) {
        if freq_adj[k] == freq_adj[k + 1] {
            freq_adj[k] -= eps;
            freq_adj[k + 1] += eps;
        }
    }
    for w in freq_adj.windows(2) {
        assert!(
            w[1] > w[0],
            "freq contains numbers too close to a repeated value"
        );
    }

    let half_delay = ((numtaps - 1) as f64) * 0.5;
    let mut fx_re = Vec::with_capacity(nf);
    let mut fx_im = Vec::with_capacity(nf);
    for i in 0..nf {
        let xi = nyq * (i as f64) / ((nf - 1) as f64);
        let mag = linear_interp_sorted(xi, &freq_adj, gain);
        let phase = -half_delay * PI * xi / nyq;
        let mut shift = C64::exp_i(phase);
        if ftype > 2 {
            // Multiply by +i: (re, im) -> (-im, re)
            shift = C64::new(-shift.im, shift.re);
        }
        fx_re.push(mag * shift.re);
        fx_im.push(mag * shift.im);
    }

    let out_full = irfft_f64(&fx_re, &fx_im, None);
    let mut out = out_full[..numtaps].to_vec();
    if let Some(win_type) = window {
        let wind = get_window(win_type, numtaps, false);
        for (o, &w) in out.iter_mut().zip(wind.iter()) {
            *o *= w;
        }
    }
    if ftype == 3 {
        out[numtaps / 2] = 0.0;
    }
    out
}

/// 2D separable FIR filter design (`scipy.signal.firwin_2d(..., circular=False)`).
/// Returns a row-major vector of length `hsize.0 * hsize.1`.
pub fn firwin_2d_separable(
    hsize: (usize, usize),
    window: (WindowType, WindowType),
    fc: (f64, f64),
) -> Vec<f64> {
    let row_filter = firwin(hsize.0, &[fc.0], window.0, FilterType::Lowpass);
    let col_filter = firwin(hsize.1, &[fc.1], window.1, FilterType::Lowpass);
    let mut out = Vec::with_capacity(hsize.0 * hsize.1);
    for &r in &row_filter {
        for &c in &col_filter {
            out.push(r * c);
        }
    }
    out
}

/// 2D circularly symmetric FIR filter design (`scipy.signal.firwin_2d(..., circular=True)`).
/// Matches SciPy's meshgrid/radial interpolation layout (row-major `hsize.1 x hsize.0`).
pub fn firwin_2d_circular(
    hsize: (usize, usize),
    window: WindowType,
    cutoff: &[f64],
    btype: FilterType,
) -> Vec<f64> {
    let mut n_r = hsize.0.max(hsize.1) * 8;
    let pass_nyquist = matches!(btype, FilterType::Highpass | FilterType::Bandstop);
    if pass_nyquist && n_r.is_multiple_of(2) {
        n_r += 1;
    }
    let win_r = firwin(n_r, cutoff, window, btype);
    let r_grid: Vec<f64> = (0..n_r).map(|i| (i as f64) / ((n_r - 1) as f64)).collect();
    let f1_vals: Vec<f64> = if hsize.0 == 1 {
        vec![-1.0]
    } else {
        (0..hsize.0)
            .map(|i| -1.0 + 2.0 * (i as f64) / ((hsize.0 - 1) as f64))
            .collect()
    };
    let f2_vals: Vec<f64> = if hsize.1 == 1 {
        vec![-1.0]
    } else {
        (0..hsize.1)
            .map(|i| -1.0 + 2.0 * (i as f64) / ((hsize.1 - 1) as f64))
            .collect()
    };

    // NumPy `meshgrid(f1, f2)` (xy indexing) has shape `(hsize.1, hsize.0)`.
    let mut out = Vec::with_capacity(hsize.0 * hsize.1);
    for &y in &f2_vals {
        for &x in &f1_vals {
            let r = (x * x + y * y).sqrt();
            out.push(linear_interp_sorted(r, &r_grid, &win_r));
        }
    }
    out
}

/// Normalized sinc: `sin(pi * x) / (pi * x)` with `sinc(0) = 1`.
#[inline]
fn sinc_norm(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Attempt Cholesky solve `A x = b` for symmetric positive definite `n x n` matrix `A`.
/// Returns `None` if `A` is not well-conditioned SPD.
fn cholesky_solve_spd(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(a[i * n + i].abs());
    }
    let min_piv = max_diag * 1e-13;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= min_piv {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    // Forward substitution L y = b
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    // Back substitution L^T x = y
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * x[k];
        }
        x[i] = sum / l[i * n + i];
    }
    Some(x)
}

/// Minimum-norm least-squares solve for symmetric `n x n` matrix `A x = b` via Jacobi SVD/eigendecomposition.
fn sym_pseudoinverse_solve(a_in: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _ in 0..100 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-16 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut max_eig = 0.0_f64;
    for i in 0..n {
        max_eig = max_eig.max(a[i * n + i].abs());
    }
    let thresh = max_eig * 1e-12;
    let mut x = vec![0.0_f64; n];
    for j in 0..n {
        let lam = a[j * n + j];
        if lam.abs() > thresh {
            let mut dot = 0.0_f64;
            for i in 0..n {
                dot += v[i * n + j] * b[i];
            }
            let coeff = dot / lam;
            for i in 0..n {
                x[i] += coeff * v[i * n + j];
            }
        }
    }
    x
}

/// FIR filter design using least-squares error minimization (`scipy.signal.firls`).
pub fn firls(
    numtaps: usize,
    bands: &[f64],
    desired: &[f64],
    weight: Option<&[f64]>,
    fs: f64,
) -> Vec<f64> {
    assert!(
        numtaps >= 1 && numtaps % 2 == 1,
        "numtaps must be odd and >= 1"
    );
    assert!(fs > 0.0, "fs must be positive");
    assert!(
        !bands.is_empty() && bands.len().is_multiple_of(2),
        "bands must contain non-empty frequency pairs"
    );
    assert_eq!(
        bands.len(),
        desired.len(),
        "desired must have the same length as bands"
    );
    let nyq = 0.5 * fs;
    let nb = bands.len() / 2;
    let b_norm: Vec<f64> = bands.iter().map(|&f| f / nyq).collect();
    for &f in &b_norm {
        assert!((0.0..=1.0).contains(&f), "bands must be in [0, fs/2]");
    }
    for k in 0..nb {
        assert!(
            b_norm[2 * k + 1] > b_norm[2 * k],
            "each band must have positive width"
        );
        if k > 0 {
            assert!(
                b_norm[2 * k] >= b_norm[2 * k - 1],
                "bands must be non-overlapping and non-decreasing"
            );
        }
    }
    for &d in desired {
        assert!(d >= 0.0, "desired must be non-negative");
    }
    let w_vec: Vec<f64> = match weight {
        Some(w) => {
            assert_eq!(w.len(), nb, "weight length must equal number of band pairs");
            for &wi in w {
                assert!(wi >= 0.0, "weights must be non-negative");
            }
            w.to_vec()
        }
        None => vec![1.0_f64; nb],
    };

    let m_half = (numtaps - 1) / 2;
    let dim = m_half + 1;

    let mut q = vec![0.0_f64; numtaps];
    for (n, qn) in q.iter_mut().enumerate() {
        let nf = n as f64;
        let mut acc = 0.0_f64;
        for k in 0..nb {
            let f0 = b_norm[2 * k];
            let f1 = b_norm[2 * k + 1];
            let diff = sinc_norm(f1 * nf) * f1 - sinc_norm(f0 * nf) * f0;
            acc += diff * w_vec[k];
        }
        *qn = acc;
    }

    // Q = toeplitz(q[..=m_half]) + hankel(q[..=m_half], q[m_half..])
    let mut mat = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            let toep = q[i.abs_diff(j)];
            let hank = q[i + j];
            mat[i * dim + j] = toep + hank;
        }
    }

    // Build RHS vector b of length dim.
    let mut rhs = vec![0.0_f64; dim];
    for k in 0..nb {
        let f0 = b_norm[2 * k];
        let f1 = b_norm[2 * k + 1];
        let d0 = desired[2 * k];
        let d1 = desired[2 * k + 1];
        let slope = (d1 - d0) / (f1 - f0);
        let intercept = d0 - f0 * slope;
        let wk = w_vec[k];

        // n = 0 term
        let val0_0 = f0 * (slope * f0 + intercept) - slope * f0 * f0 * 0.5;
        let val0_1 = f1 * (slope * f1 + intercept) - slope * f1 * f1 * 0.5;
        rhs[0] += (val0_1 - val0_0) * wk;

        // n = 1..dim
        for (n, rhs_n) in rhs.iter_mut().enumerate().skip(1) {
            let nf = n as f64;
            let pi_n = PI * nf;
            let inv_pin2 = 1.0 / (pi_n * pi_n);
            let v0 = f0 * (slope * f0 + intercept) * sinc_norm(f0 * nf)
                + slope * (pi_n * f0).cos() * inv_pin2;
            let v1 = f1 * (slope * f1 + intercept) * sinc_norm(f1 * nf)
                + slope * (pi_n * f1).cos() * inv_pin2;
            *rhs_n += (v1 - v0) * wk;
        }
    }

    let a_sol = cholesky_solve_spd(&mat, &rhs, dim)
        .unwrap_or_else(|| sym_pseudoinverse_solve(&mat, &rhs, dim));

    let mut coeffs = Vec::with_capacity(numtaps);
    for &v in a_sol[1..].iter().rev() {
        coeffs.push(v);
    }
    coeffs.push(2.0 * a_sol[0]);
    coeffs.extend_from_slice(&a_sol[1..]);
    coeffs
}

// ============================================================================
// Parks-McClellan Optimal Equiripple FIR Design (`remez`)
// ============================================================================

fn remez_calc_parms(
    r: usize,
    ext: &[usize],
    grid: &[f64],
    d: &[f64],
    w: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0_f64; r + 1];
    for i in 0..=r {
        x[i] = (2.0 * PI * grid[ext[i]]).cos();
    }
    let ld = (r.saturating_sub(1)) / 15 + 1;
    let mut ad = vec![0.0_f64; r + 1];
    for i in 0..=r {
        let mut denom = 1.0_f64;
        let xi = x[i];
        for j in 0..ld {
            let mut k = j;
            while k <= r {
                if k != i {
                    denom *= 2.0 * (xi - x[k]);
                }
                k += ld;
            }
        }
        if denom.abs() < 1e-5 {
            denom = 1e-5;
        }
        ad[i] = 1.0 / denom;
    }

    let mut numer = 0.0_f64;
    let mut denom = 0.0_f64;
    let mut sign = 1.0_f64;
    for i in 0..=r {
        numer += ad[i] * d[ext[i]];
        denom += sign * ad[i] / w[ext[i]];
        sign = -sign;
    }
    let delta = -numer / denom;

    let mut y = vec![0.0_f64; r + 1];
    sign = 1.0;
    for i in 0..=r {
        y[i] = d[ext[i]] + sign * delta / w[ext[i]];
        sign = -sign;
    }
    (ad, x, y)
}

fn remez_compute_a(freq: f64, r: usize, ad: &[f64], x: &[f64], y: &[f64]) -> f64 {
    let xc = (2.0 * PI * freq).cos();
    let mut numer = 0.0_f64;
    let mut denom = 0.0_f64;
    for i in 0..=r {
        let c = xc - x[i];
        if c.abs() < 1e-7 {
            return y[i];
        }
        let term = ad[i] / c;
        denom += term;
        numer += term * y[i];
    }
    numer / denom
}

fn remez_search(r: usize, ext: &mut [usize], e: &[f64]) {
    let gridsize = e.len();
    let mut found_ext: Vec<usize> = Vec::with_capacity(2 * r + 4);

    // Check left endpoint.
    if (e[0] > 0.0 && e[0] > e[1]) || (e[0] < 0.0 && e[0] < e[1]) {
        found_ext.push(0);
    }

    // Check interior points.
    for i in 1..(gridsize - 1) {
        if (e[i] >= e[i - 1] && e[i] > e[i + 1] && e[i] > 0.0)
            || (e[i] <= e[i - 1] && e[i] < e[i + 1] && e[i] < 0.0)
        {
            found_ext.push(i);
        }
    }

    // Check right endpoint.
    let last = gridsize - 1;
    if (e[last] > 0.0 && e[last] > e[last - 1]) || (e[last] < 0.0 && e[last] < e[last - 1]) {
        found_ext.push(last);
    }

    // Remove extra extrema if more than r + 1 were found.
    while found_ext.len() > r + 1 {
        let mut up = e[found_ext[0]] > 0.0;
        let mut alt = true;
        let mut l = 0usize;
        for j in 1..found_ext.len() {
            if e[found_ext[j]].abs() < e[found_ext[l]].abs() {
                l = j;
            }
            if up && e[found_ext[j]] < 0.0 {
                up = false;
            } else if !up && e[found_ext[j]] > 0.0 {
                up = true;
            } else {
                alt = false;
                if e[found_ext[j]].abs() < e[found_ext[j - 1]].abs() {
                    l = j;
                } else {
                    l = j - 1;
                }
                break;
            }
        }
        if alt {
            if e[found_ext[0]].abs() < e[*found_ext.last().unwrap()].abs() {
                l = 0;
            } else {
                l = found_ext.len() - 1;
            }
        }
        found_ext.remove(l);
    }

    // Copy found extrema back (guarding against fewer than r+1 on degenerate grids).
    let copy_len = found_ext.len().min(r + 1);
    ext[..copy_len].copy_from_slice(&found_ext[..copy_len]);
}

/// Parks-McClellan optimal minimax FIR filter design (`scipy.signal.remez`).
#[allow(clippy::too_many_arguments)]
pub fn remez(
    numtaps: usize,
    bands: &[f64],
    desired: &[f64],
    weight: Option<&[f64]>,
    ftype: RemezType,
    fs: f64,
    maxiter: usize,
    grid_density: usize,
) -> Vec<f64> {
    assert!(numtaps >= 2, "numtaps must be >= 2");
    assert!(fs > 0.0, "fs must be positive");
    assert!(
        !bands.is_empty() && bands.len().is_multiple_of(2),
        "bands must contain non-empty frequency pairs"
    );
    let numband = bands.len() / 2;
    assert_eq!(desired.len(), numband, "desired length must equal numband");
    let w_in: Vec<f64> = match weight {
        Some(w) => {
            assert_eq!(w.len(), numband, "weight length must equal numband");
            w.to_vec()
        }
        None => vec![1.0_f64; numband],
    };
    let mut b_norm: Vec<f64> = bands.iter().map(|&f| f / fs).collect();
    for &f in &b_norm {
        assert!((0.0..=0.5).contains(&f), "bands must be in [0, fs/2]");
    }
    for pair in b_norm.windows(2) {
        assert!(pair[1] >= pair[0], "bands must be nondecreasing");
    }

    let positive_sym = ftype == RemezType::Bandpass;
    let mut r = numtaps / 2;
    if numtaps % 2 == 1 && positive_sym {
        r += 1;
    }

    let delf = 0.5 / ((grid_density * r) as f64);

    // Clamp endpoints where the weight function Q(f) vanishes.
    if !positive_sym && b_norm[0] < delf {
        b_norm[0] = delf;
    }
    if ((numtaps.is_multiple_of(2) && positive_sym) || (numtaps % 2 == 1 && !positive_sym))
        && *b_norm.last().unwrap() > 0.5 - delf
    {
        *b_norm.last_mut().unwrap() = 0.5 - delf;
    }

    // Build dense frequency grid.
    let mut grid = Vec::new();
    let mut d = Vec::new();
    let mut w = Vec::new();
    for band in 0..numband {
        let lowf = b_norm[2 * band];
        let highf = b_norm[2 * band + 1];
        let mut k = (((highf - lowf) / delf) + 0.5).floor() as usize;
        if band == numband - 1 {
            k += 1;
        }
        if k == 0 {
            k = 1;
        }
        let mut f = lowf;
        let start_idx = grid.len();
        for _ in 0..k {
            grid.push(f);
            d.push(desired[band]);
            w.push(w_in[band]);
            f += delf;
        }
        let end_idx = grid.len() - 1;
        if end_idx >= start_idx {
            grid[end_idx] = highf;
        }
    }

    // Apply differentiator scaling and FIR type-II/III/IV weighting.
    for i in 0..grid.len() {
        if ftype == RemezType::Differentiator {
            let des_val = d[i];
            d[i] = des_val * grid[i];
            if des_val >= 1e-4 {
                w[i] /= grid[i];
            }
        }
        if positive_sym {
            if numtaps.is_multiple_of(2) {
                let c = (PI * grid[i]).cos();
                d[i] /= c;
                w[i] *= c;
            }
        } else if numtaps % 2 == 1 {
            let c = (2.0 * PI * grid[i]).sin();
            d[i] /= c;
            w[i] *= c;
        } else {
            let c = (PI * grid[i]).sin();
            d[i] /= c;
            w[i] *= c;
        }
    }

    let gridsize = grid.len();
    assert!(
        gridsize > r + 1,
        "dense grid too small for requested numtaps"
    );

    // Initial uniform extremal guess.
    let mut ext: Vec<usize> = (0..=r).map(|i| i * (gridsize - 1) / r).collect();
    let mut err = vec![0.0_f64; gridsize];

    for _ in 0..maxiter {
        let (ad, x, y) = remez_calc_parms(r, &ext, &grid, &d, &w);
        for i in 0..gridsize {
            let a_val = remez_compute_a(grid[i], r, &ad, &x, &y);
            err[i] = w[i] * (d[i] - a_val);
        }
        remez_search(r, &mut ext, &err);

        let mut min_e = f64::INFINITY;
        let mut max_e = 0.0_f64;
        for &idx in &ext {
            let cur = err[idx].abs();
            if cur < min_e {
                min_e = cur;
            }
            if cur > max_e {
                max_e = cur;
            }
        }
        if max_e > 0.0 && (max_e - min_e) / max_e < 0.0001 {
            break;
        }
    }

    // Final parameters & frequency sampling to obtain impulse response h[0..numtaps].
    let (ad, x, y) = remez_calc_parms(r, &ext, &grid, &d, &w);
    let m_f = numtaps as f64;
    let half_m = 0.5 * ((numtaps - 1) as f64);
    let mut h = vec![0.0_f64; numtaps];

    if positive_sym {
        let mut a_samp = vec![0.0_f64; r];
        for (k, slot) in a_samp.iter_mut().enumerate() {
            let fk = (k as f64) / m_f;
            let mut val = remez_compute_a(fk, r, &ad, &x, &y);
            if numtaps.is_multiple_of(2) {
                val *= (PI * fk).cos();
            }
            *slot = val;
        }
        for (n, hn) in h.iter_mut().enumerate() {
            let xn = half_m - (n as f64);
            let mut acc = a_samp[0];
            for (k, &ak) in a_samp.iter().enumerate().skip(1) {
                acc += 2.0 * ak * (2.0 * PI * (k as f64) * xn / m_f).cos();
            }
            *hn = acc / m_f;
        }
    } else {
        // Antisymmetric (Type III: odd numtaps, Type IV: even numtaps)
        let k_max = (numtaps - 1) / 2;
        let mut a_samp = vec![0.0_f64; k_max + 1];
        for (k, slot) in a_samp.iter_mut().enumerate().skip(1) {
            let fk = (k as f64) / m_f;
            let mut val = remez_compute_a(fk, r, &ad, &x, &y);
            if numtaps % 2 == 1 {
                val *= (2.0 * PI * fk).sin();
            } else {
                val *= (PI * fk).sin();
            }
            *slot = val;
        }
        let a_nyq = if numtaps.is_multiple_of(2) {
            remez_compute_a(0.5, r, &ad, &x, &y)
        } else {
            0.0
        };
        for (n, hn) in h.iter_mut().enumerate() {
            let xn = half_m - (n as f64);
            let mut acc = 0.0_f64;
            for (k, &ak) in a_samp.iter().enumerate().skip(1) {
                acc += 2.0 * ak * (2.0 * PI * (k as f64) * xn / m_f).sin();
            }
            if numtaps.is_multiple_of(2) {
                acc += a_nyq * (PI * xn).sin();
            }
            *hn = acc / m_f;
        }
        if numtaps % 2 == 1 {
            h[numtaps / 2] = 0.0;
        }
    }
    h
}

/// Convert a linear-phase FIR filter to minimum phase (`scipy.signal.minimum_phase`).
pub fn minimum_phase(
    h: &[f64],
    method: MinPhaseMethod,
    n_fft: Option<usize>,
    half: bool,
) -> Vec<f64> {
    assert!(h.len() > 2, "h must be at least 3 samples long");
    assert!(
        !(method == MinPhaseMethod::Hilbert && !half),
        "half=false is only supported when method=Homomorphic"
    );
    let n_half = h.len() / 2;
    let nf = match n_fft {
        Some(v) => {
            assert!(v >= h.len(), "n_fft must be >= h.len()");
            v
        }
        None => {
            let exp = (2.0 * ((h.len() - 1) as f64) / 0.01).log2().ceil() as u32;
            1usize << exp
        }
    };

    let mut re_pad = vec![0.0_f64; nf];
    re_pad[..h.len()].copy_from_slice(h);
    let im_pad = vec![0.0_f64; nf];
    let (h_re, h_im) = fft_f64(&re_pad, &im_pad);

    let h_min = match method {
        MinPhaseMethod::Hilbert => {
            let step = 2.0 * PI * (n_half as f64) / (nf as f64);
            let mut h_real = Vec::with_capacity(nf);
            let mut max_h = f64::NEG_INFINITY;
            let mut min_h = f64::INFINITY;
            for k in 0..nf {
                let (s, c) = ((k as f64) * step).sin_cos();
                let val = h_re[k] * c - h_im[k] * s;
                if val > max_h {
                    max_h = val;
                }
                if val < min_h {
                    min_h = val;
                }
                h_real.push(val);
            }
            let dp = max_h - 1.0;
            let ds = -min_h;
            let s_den = (1.0 + dp + ds).sqrt() + (1.0 - dp + ds).sqrt();
            let s_scale = 4.0 / (s_den * s_den);
            let mut mag = Vec::with_capacity(nf);
            let mut log_mag = Vec::with_capacity(nf);
            for &v in &h_real {
                let m = ((v + ds) * s_scale).max(0.0).sqrt() + 1e-10;
                mag.push(m);
                log_mag.push(m.ln());
            }
            // _dhtm(mag)
            let zeros = vec![0.0_f64; nf];
            let (mut cep_re, mut cep_im) = ifft_f64(&log_mag, &zeros);
            let midpt = nf / 2;
            cep_re[0] = 0.0;
            cep_im[0] = 0.0;
            if midpt < nf {
                cep_re[midpt] = 0.0;
                cep_im[midpt] = 0.0;
            }
            for k in (midpt + 1)..nf {
                cep_re[k] = -cep_re[k];
                cep_im[k] = -cep_im[k];
            }
            let (ph_re, ph_im) = fft_f64(&cep_re, &cep_im);
            let mut spec_re = Vec::with_capacity(nf);
            let mut spec_im = Vec::with_capacity(nf);
            for k in 0..nf {
                let ea = ph_re[k].exp();
                let (sb, cb) = ph_im[k].sin_cos();
                spec_re.push(mag[k] * ea * cb);
                spec_im.push(mag[k] * ea * sb);
            }
            let (recon_re, _) = ifft_f64(&spec_re, &spec_im);
            recon_re
        }
        MinPhaseMethod::Homomorphic => {
            let mut mag = Vec::with_capacity(nf);
            let mut min_pos = f64::INFINITY;
            for k in 0..nf {
                let m = h_re[k].hypot(h_im[k]);
                if m > 0.0 && m < min_pos {
                    min_pos = m;
                }
                mag.push(m);
            }
            let floor_add = if min_pos.is_finite() {
                1e-7 * min_pos
            } else {
                0.0
            };
            let mut log_m = Vec::with_capacity(nf);
            for &m in &mag {
                let mut v = (m + floor_add).ln();
                if half {
                    v *= 0.5;
                }
                log_m.push(v);
            }
            let zeros = vec![0.0_f64; nf];
            let (mut cep_re, _) = ifft_f64(&log_m, &zeros);
            let stop = nf / 2;
            // win[0] = 1, win[1..stop] = 2, win[stop] = 1 + (nf % 2), win[stop+1..] = 0
            for v in &mut cep_re[1..stop] {
                *v *= 2.0;
            }
            if stop < nf {
                cep_re[stop] *= (1 + (nf % 2)) as f64;
            }
            for v in &mut cep_re[(stop + 1)..] {
                *v = 0.0;
            }
            let (f_re, f_im) = fft_f64(&cep_re, &zeros);
            let mut exp_re = Vec::with_capacity(nf);
            let mut exp_im = Vec::with_capacity(nf);
            for k in 0..nf {
                let ea = f_re[k].exp();
                let (sb, cb) = f_im[k].sin_cos();
                exp_re.push(ea * cb);
                exp_im.push(ea * sb);
            }
            let (recon_re, _) = ifft_f64(&exp_re, &exp_im);
            recon_re
        }
    };

    let n_out = if half {
        n_half + (h.len() % 2)
    } else {
        h.len()
    };
    h_min[..n_out].to_vec()
}

#[inline]
fn hz_to_erb(hz: f64) -> f64 {
    hz / 9.26449 + 24.7
}

/// Design a Gammatone FIR filter (`scipy.signal.gammatone(..., ftype='fir')`).
pub fn gammatone_fir(freq: f64, order: usize, numtaps: Option<usize>, fs: f64) -> Vec<f64> {
    assert!(fs > 0.0, "fs must be positive");
    assert!(
        freq > 0.0 && freq < fs * 0.5,
        "freq must satisfy 0 < freq < fs/2"
    );
    assert!(order > 0 && order <= 24, "order must be in 1..=24");
    let nt = numtaps.unwrap_or_else(|| ((fs * 0.015) as usize).max(15));
    let bw = 1.019 * hz_to_erb(freq);
    let mut fact = 1.0_f64;
    for k in 2..order {
        fact *= k as f64;
    }
    let scale_factor = 2.0 * (2.0 * PI * bw).powi(order as i32) / fact / fs;
    let mut b = Vec::with_capacity(nt);
    for i in 0..nt {
        let t = (i as f64) / fs;
        let val = t.powi((order - 1) as i32)
            * (-2.0 * PI * bw * t).exp()
            * (2.0 * PI * freq * t).cos()
            * scale_factor;
        b.push(val);
    }
    b
}

/// Design a 4th-order Gammatone IIR filter (`scipy.signal.gammatone(..., ftype='iir')`).
pub fn gammatone_iir(freq: f64, fs: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(fs > 0.0, "fs must be positive");
    assert!(
        freq > 0.0 && freq < fs * 0.5,
        "freq must satisfy 0 < freq < fs/2"
    );
    let t = 1.0 / fs;
    let bw = 2.0 * PI * 1.019 * hz_to_erb(freq);
    let fr = 2.0 * freq * PI * t;
    let bwt = bw * t;

    let g1 = C64::exp_i(2.0 * fr).scale(-2.0 * t);
    let g2 = C64::exp_i(fr).scale(2.0 * (-bwt).exp() * t);
    let two_sqrt2 = 2.0_f64.powf(1.5);
    let g3 = (3.0 + two_sqrt2).sqrt() * fr.sin();
    let g4 = (3.0 - two_sqrt2).sqrt() * fr.sin();
    let g5 = C64::exp_i(2.0 * fr);
    let cos_fr = fr.cos();

    let mut g_c = g1.add(g2.scale(cos_fr - g4));
    g_c = g_c.mul(g1.add(g2.scale(cos_fr + g4)));
    g_c = g_c.mul(g1.add(g2.scale(cos_fr - g3)));
    g_c = g_c.mul(g1.add(g2.scale(cos_fr + g3)));

    let den_base = C64::from_real(-2.0 / (2.0 * bwt).exp())
        .sub(g5.scale(2.0))
        .add(C64::from_real(1.0).add(g5).scale(2.0 / bwt.exp()));
    let den_pow4 = cpoly_pow_int(den_base, 4);
    let g = g_c.div(den_pow4).abs();

    let t4 = t * t * t * t;
    let e1 = bwt.exp();
    let e2 = (2.0 * bwt).exp();
    let e3 = (3.0 * bwt).exp();
    let e4 = (4.0 * bwt).exp();
    let e5 = (5.0 * bwt).exp();
    let e6 = (6.0 * bwt).exp();
    let e7 = (7.0 * bwt).exp();

    let b = vec![
        t4 / g,
        -4.0 * t4 * cos_fr / e1 / g,
        6.0 * t4 * (2.0 * fr).cos() / e2 / g,
        -4.0 * t4 * (3.0 * fr).cos() / e3 / g,
        t4 * (4.0 * fr).cos() / e4 / g,
    ];
    let a = vec![
        1.0,
        -8.0 * cos_fr / e1,
        4.0 * (4.0 + 3.0 * (2.0 * fr).cos()) / e2,
        -8.0 * (6.0 * cos_fr + (3.0 * fr).cos()) / e3,
        2.0 * (18.0 + 16.0 * (2.0 * fr).cos() + (4.0 * fr).cos()) / e4,
        -8.0 * (6.0 * cos_fr + (3.0 * fr).cos()) / e5,
        4.0 * (4.0 + 3.0 * (2.0 * fr).cos()) / e6,
        -8.0 * cos_fr / e7,
        (-8.0 * bwt).exp(),
    ];
    (b, a)
}
