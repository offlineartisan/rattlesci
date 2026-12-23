//! IIR/FIR/Savitzky-Golay filter design, frequency responses, and zero-phase `filtfilt`
//! matching `scipy.signal` (pure Rust, zero external crates, zero `unsafe`).

use std::f64::consts::PI;

use crate::dsp::{PadType, lfilter_zi};
use crate::ndimage::{NdMode, correlate1d_f64};
use crate::rattle_ffi::lfilter_f64;
use crate::windows::{WindowType, get_window};

/// Minimal self-contained complex `f64` value for ZPK filter design & frequency response.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn div(self, o: Self) -> Self {
        let d = o.norm_sq();
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    #[allow(clippy::should_implement_trait)]
    pub fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.abs();
        let re = ((r + self.re) * 0.5).max(0.0).sqrt();
        let im_mag = ((r - self.re) * 0.5).max(0.0).sqrt();
        let im = if self.im < 0.0 { -im_mag } else { im_mag };
        Self::new(re, im)
    }

    #[inline]
    pub fn exp_i(theta: f64) -> Self {
        let (s, c) = theta.sin_cos();
        Self::new(c, s)
    }
}

/// Filter band type matching `scipy.signal` (`btype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    Lowpass,
    Highpass,
    Bandpass,
    Bandstop,
}

/// Bessel filter frequency normalization (`scipy.signal.besselap` / `bessel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BesselNorm {
    Phase,
    Delay,
    Mag,
}

/// Zero-pole-gain representation `(z, p, k)`.
#[derive(Debug, Clone)]
pub struct Zpk {
    pub z: Vec<C64>,
    pub p: Vec<C64>,
    pub k: f64,
}

/// Expand monic polynomial `prod_{r in roots} (x - r)` from highest degree down to constant term.
fn poly_from_roots(roots: &[C64]) -> Vec<f64> {
    let mut coeffs = vec![C64::from_real(1.0)];
    for &r in roots {
        let mut next = vec![C64::default(); coeffs.len() + 1];
        for i in 0..coeffs.len() {
            next[i] = next[i].add(coeffs[i]);
            next[i + 1] = next[i + 1].sub(coeffs[i].mul(r));
        }
        coeffs = next;
    }
    coeffs.into_iter().map(|c| c.re).collect()
}

/// Product of `(a - r)` over all `r` in `roots`.
fn prod_minus_roots(a: C64, roots: &[C64]) -> C64 {
    let mut acc = C64::from_real(1.0);
    for &r in roots {
        acc = acc.mul(a.sub(r));
    }
    acc
}

// ============================================================================
// Analog prototypes (`buttap`, `cheb1ap`, `cheb2ap`, `besselap`)
// ============================================================================

/// Analog Nth-order Butterworth prototype (`scipy.signal.buttap`).
pub fn buttap(n: usize) -> Zpk {
    let mut p = Vec::with_capacity(n);
    for idx in 0..n {
        let m = -(n as isize) + 1 + 2 * (idx as isize);
        let angle = PI * (m as f64) / (2.0 * (n as f64));
        p.push(C64::exp_i(angle).neg());
    }
    Zpk {
        z: Vec::new(),
        p,
        k: 1.0,
    }
}

/// Analog Nth-order Chebyshev Type I prototype with `rp` dB passband ripple (`scipy.signal.cheb1ap`).
pub fn cheb1ap(n: usize, rp: f64) -> Zpk {
    assert!(rp > 0.0, "passband ripple rp must be positive");
    if n == 0 {
        return Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 10.0_f64.powf(-rp / 20.0),
        };
    }
    let eps = (10.0_f64.powf(0.1 * rp) - 1.0).sqrt();
    let mu = (1.0 / eps).asinh() / (n as f64);
    let sh = mu.sinh();
    let ch = mu.cosh();
    let mut p = Vec::with_capacity(n);
    for idx in 0..n {
        let m = -(n as isize) + 1 + 2 * (idx as isize);
        let theta = PI * (m as f64) / (2.0 * (n as f64));
        let (st, ct) = theta.sin_cos();
        // p = -sinh(mu + i*theta) = -sinh(mu)*cos(theta) - i*cosh(mu)*sin(theta)
        // SciPy uses: p = -np.sinh(mu) * np.cos(theta) + 1j * np.cosh(mu) * np.sin(theta) (conjugate set identical)
        p.push(C64::new(-sh * ct, ch * st));
    }
    let mut k = prod_minus_roots(C64::default(), &p).re;
    if n.is_multiple_of(2) {
        k /= (1.0 + eps * eps).sqrt();
    }
    Zpk {
        z: Vec::new(),
        p,
        k,
    }
}

/// Analog Nth-order Chebyshev Type II prototype with `rs` dB stopband attenuation (`scipy.signal.cheb2ap`).
pub fn cheb2ap(n: usize, rs: f64) -> Zpk {
    assert!(rs > 0.0, "stopband attenuation rs must be positive");
    if n == 0 {
        return Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 1.0,
        };
    }
    let de = 1.0 / (10.0_f64.powf(0.1 * rs) - 1.0).sqrt();
    let mu = (1.0 / de).asinh() / (n as f64);
    let sh = mu.sinh();
    let ch = mu.cosh();

    let mut z = Vec::new();
    let mut p = Vec::with_capacity(n);
    for idx in 0..n {
        let m = -(n as isize) + 1 + 2 * (idx as isize);
        let theta = PI * (m as f64) / (2.0 * (n as f64));
        let (st, ct) = theta.sin_cos();
        if m != 0 {
            // z = -1j / sin(theta) (conjugate pairs on imaginary axis)
            z.push(C64::new(0.0, -1.0 / st));
        }
        // p_raw = -exp(i*theta) => sinh_p = -sinh(mu)*cos(theta) - i*cosh(mu)*sin(theta)
        let denom = C64::new(-sh * ct, -ch * st);
        p.push(C64::from_real(1.0).div(denom));
    }
    let k = (prod_minus_roots(C64::default(), &p).div(prod_minus_roots(C64::default(), &z))).re;
    Zpk { z, p, k }
}

/// Evaluate reverse Bessel polynomial `theta_n(s) = sum_{k=0}^n c_k s^k` and its derivative.
fn eval_rev_bessel_poly(coeffs: &[f64], s: C64) -> (C64, C64) {
    let deg = coeffs.len() - 1;
    let mut val = C64::from_real(coeffs[deg]);
    let mut deriv = C64::default();
    for k in (0..deg).rev() {
        deriv = deriv.mul(s).add(val);
        val = val.mul(s).add(C64::from_real(coeffs[k]));
    }
    (val, deriv)
}

/// Analog Nth-order Bessel-Thomson prototype (`scipy.signal.besselap`).
pub fn besselap(n: usize, norm: BesselNorm) -> Zpk {
    if n == 0 {
        return Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 1.0,
        };
    }
    // Reverse Bessel polynomial coefficients:
    // c_k = (2n - k)! / (2^(n - k) * k! * (n - k)!)
    // Recurrence from k=n down to 0: c_n = 1; c_{k-1} = c_k * (2n - k + 1) * k / (2 * (n - k + 1))?
    // Check: c_{k} / c_{k+1} = (2n - k) * (k + 1) / (2 * (n - k))
    let mut coeffs = vec![0.0_f64; n + 1];
    coeffs[n] = 1.0;
    for k in (0..n).rev() {
        coeffs[k] =
            coeffs[k + 1] * ((2 * n - k) as f64) * ((k + 1) as f64) / (2.0 * ((n - k) as f64));
    }
    let k_delay = coeffs[0];

    // Aberth-Ehrlich root finding for delay-normalized poles (all strictly in left half-plane).
    let radius = (n as f64) + 0.5;
    let mut roots: Vec<C64> = (0..n)
        .map(|i| {
            let angle = PI * 0.5 + PI * ((i as f64) + 0.5) / (n as f64);
            let (s, c) = angle.sin_cos();
            C64::new(radius * c - 0.1 * ((i as f64) + 1.0), radius * s)
        })
        .collect();

    for _ in 0..80 {
        let mut max_step = 0.0_f64;
        for i in 0..n {
            let zi = roots[i];
            let (p_val, dp_val) = eval_rev_bessel_poly(&coeffs, zi);
            if p_val.abs() <= 1e-15 * k_delay.max(1.0) {
                continue;
            }
            let newton = p_val.div(dp_val);
            let mut sum = C64::default();
            for (j, &zj) in roots.iter().enumerate() {
                if i != j {
                    sum = sum.add(C64::from_real(1.0).div(zi.sub(zj)));
                }
            }
            let denom = C64::from_real(1.0).sub(newton.mul(sum));
            let delta = newton.div(denom);
            roots[i] = zi.sub(delta);
            max_step = max_step.max(delta.abs());
        }
        if max_step < 1e-15 {
            break;
        }
    }

    // Snap tiny imaginary noise on real root to exact 0.0 and enforce exact conjugate symmetry.
    for r in &mut roots {
        if r.im.abs() < 1e-12 {
            r.im = 0.0;
        }
    }

    let mut p = roots;
    let k = match norm {
        BesselNorm::Delay => k_delay,
        BesselNorm::Phase => {
            let scale = k_delay.powf(-1.0 / (n as f64));
            for r in &mut p {
                *r = r.scale(scale);
            }
            1.0
        }
        BesselNorm::Mag => {
            // Find w_3db where |k_delay / prod(j*w - p)| = 1/sqrt(2) via bracketed Newton/bisection.
            let target = std::f64::consts::FRAC_1_SQRT_2;
            let gain = |w: f64| -> f64 {
                let mut denom = 1.0_f64;
                for &r in &p {
                    denom *= C64::new(-r.re, w - r.im).abs();
                }
                k_delay / denom
            };
            let mut lo = 0.0_f64;
            let mut hi = 1.0_f64;
            while gain(hi) > target {
                hi *= 2.0;
            }
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                if gain(mid) > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let w_3db = 0.5 * (lo + hi);
            for r in &mut p {
                *r = r.scale(1.0 / w_3db);
            }
            k_delay / w_3db.powi(n as i32)
        }
    };

    Zpk {
        z: Vec::new(),
        p,
        k,
    }
}

// ============================================================================
// Analog frequency transformations & bilinear transform
// ============================================================================

/// Transform analog lowpass ZPK to lowpass with cutoff `wo` (`scipy.signal.lp2lp_zpk`).
pub fn lp2lp_zpk(zpk: &Zpk, wo: f64) -> Zpk {
    let degree = zpk.p.len() as i32 - zpk.z.len() as i32;
    let z = zpk.z.iter().map(|&v| v.scale(wo)).collect();
    let p = zpk.p.iter().map(|&v| v.scale(wo)).collect();
    let k = zpk.k * wo.powi(degree);
    Zpk { z, p, k }
}

/// Transform analog lowpass ZPK to highpass with cutoff `wo` (`scipy.signal.lp2hp_zpk`).
pub fn lp2hp_zpk(zpk: &Zpk, wo: f64) -> Zpk {
    let degree = zpk.p.len() - zpk.z.len();
    let mut z: Vec<C64> = zpk.z.iter().map(|&v| C64::from_real(wo).div(v)).collect();
    z.resize(z.len() + degree, C64::default());
    let p: Vec<C64> = zpk.p.iter().map(|&v| C64::from_real(wo).div(v)).collect();
    let num = prod_minus_roots(C64::default(), &zpk.z);
    let den = prod_minus_roots(C64::default(), &zpk.p);
    let k = zpk.k * num.div(den).re;
    Zpk { z, p, k }
}

/// Transform analog lowpass ZPK to bandpass with center `wo` and bandwidth `bw` (`scipy.signal.lp2bp_zpk`).
pub fn lp2bp_zpk(zpk: &Zpk, wo: f64, bw: f64) -> Zpk {
    let degree = zpk.p.len() - zpk.z.len();
    let wo2 = C64::from_real(wo * wo);
    let mut z = Vec::with_capacity(2 * zpk.z.len() + degree);
    for &v in &zpk.z {
        let half = v.scale(0.5 * bw);
        let disc = half.mul(half).sub(wo2).sqrt();
        z.push(half.add(disc));
        z.push(half.sub(disc));
    }
    z.resize(z.len() + degree, C64::default());

    let mut p = Vec::with_capacity(2 * zpk.p.len());
    for &v in &zpk.p {
        let half = v.scale(0.5 * bw);
        let disc = half.mul(half).sub(wo2).sqrt();
        p.push(half.add(disc));
        p.push(half.sub(disc));
    }
    let k = zpk.k * bw.powi(degree as i32);
    Zpk { z, p, k }
}

/// Transform analog lowpass ZPK to bandstop with center `wo` and bandwidth `bw` (`scipy.signal.lp2bs_zpk`).
pub fn lp2bs_zpk(zpk: &Zpk, wo: f64, bw: f64) -> Zpk {
    let degree = zpk.p.len() - zpk.z.len();
    let wo2 = C64::from_real(wo * wo);
    let mut z = Vec::with_capacity(2 * zpk.z.len() + 2 * degree);
    for &v in &zpk.z {
        let half = C64::from_real(0.5 * bw).div(v);
        let disc = half.mul(half).sub(wo2).sqrt();
        z.push(half.add(disc));
        z.push(half.sub(disc));
    }
    for _ in 0..degree {
        z.push(C64::new(0.0, wo));
        z.push(C64::new(0.0, -wo));
    }

    let mut p = Vec::with_capacity(2 * zpk.p.len());
    for &v in &zpk.p {
        let half = C64::from_real(0.5 * bw).div(v);
        let disc = half.mul(half).sub(wo2).sqrt();
        p.push(half.add(disc));
        p.push(half.sub(disc));
    }
    let num = prod_minus_roots(C64::default(), &zpk.z);
    let den = prod_minus_roots(C64::default(), &zpk.p);
    let k = zpk.k * num.div(den).re;
    Zpk { z, p, k }
}

/// Bilinear s->z transform (`scipy.signal.bilinear_zpk`).
pub fn bilinear_zpk(zpk: &Zpk, fs: f64) -> Zpk {
    let fs2 = C64::from_real(2.0 * fs);
    let degree = zpk.p.len() - zpk.z.len();
    let mut z: Vec<C64> = zpk.z.iter().map(|&v| fs2.add(v).div(fs2.sub(v))).collect();
    z.resize(z.len() + degree, C64::from_real(-1.0));
    let p: Vec<C64> = zpk.p.iter().map(|&v| fs2.add(v).div(fs2.sub(v))).collect();
    let num = prod_minus_roots(fs2, &zpk.z);
    let den = prod_minus_roots(fs2, &zpk.p);
    let k = zpk.k * num.div(den).re;
    Zpk { z, p, k }
}

/// Convert ZPK to transfer function `(b, a)` (`scipy.signal.zpk2tf`).
pub fn zpk2tf(zpk: &Zpk) -> (Vec<f64>, Vec<f64>) {
    let mut b = poly_from_roots(&zpk.z);
    for v in &mut b {
        *v *= zpk.k;
    }
    let a = poly_from_roots(&zpk.p);
    (b, a)
}

/// Convert second-order sections `sos` to transfer function `(b, a)` (`scipy.signal.sos2tf`).
pub fn sos2tf(sos: &[[f64; 6]]) -> (Vec<f64>, Vec<f64>) {
    if sos.is_empty() {
        return (vec![1.0], vec![1.0]);
    }
    let convolve_poly = |p: &[f64], q: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; p.len() + q.len() - 1];
        for (i, &pi) in p.iter().enumerate() {
            for (j, &qj) in q.iter().enumerate() {
                out[i + j] += pi * qj;
            }
        }
        out
    };
    let mut b = vec![1.0_f64];
    let mut a = vec![1.0_f64];
    for s in sos {
        b = convolve_poly(&b, &s[0..3]);
        a = convolve_poly(&a, &s[3..6]);
    }
    (b, a)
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
fn is_real_root(c: C64) -> bool {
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

fn nearest_idx(fro: &[C64], to: C64, which: u8) -> usize {
    // which: 0 = any, 1 = real, 2 = complex
    let mut best_i = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &v) in fro.iter().enumerate() {
        let ok = match which {
            1 => is_real_root(v),
            2 => !is_real_root(v),
            _ => true,
        };
        if ok {
            let d = v.sub(to).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
    }
    best_i
}

fn idx_worst_digital(p: &[C64]) -> usize {
    let mut best_i = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, &v) in p.iter().enumerate() {
        let d = (1.0 - v.abs()).abs();
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

/// Convert digital ZPK to cascaded second-order sections (`scipy.signal.zpk2sos`, `pairing='nearest'`).
pub fn zpk2sos(zpk: &Zpk) -> Vec<[f64; 6]> {
    if zpk.z.is_empty() && zpk.p.is_empty() {
        return vec![[zpk.k, 0.0, 0.0, 1.0, 0.0, 0.0]];
    }
    let mut p_full = zpk.p.clone();
    let mut z_full = zpk.z.clone();
    if z_full.len() > p_full.len() {
        p_full.resize(z_full.len(), C64::default());
    } else if p_full.len() > z_full.len() {
        z_full.resize(p_full.len(), C64::default());
    }
    let n_sections = p_full.len().div_ceil(2);
    if p_full.len() % 2 == 1 {
        p_full.push(C64::default());
        z_full.push(C64::default());
    }

    let mut z = cplxreal(&z_full);
    let mut p = cplxreal(&p_full);
    let mut sos = vec![[0.0_f64; 6]; n_sections];

    for si in (0..n_sections).rev() {
        let p1_idx = idx_worst_digital(&p);
        let p1 = p.remove(p1_idx);
        let p_reals = p.iter().filter(|&&v| is_real_root(v)).count();
        let z_reals = z.iter().filter(|&&v| is_real_root(v)).count();

        if is_real_root(p1) && p_reals == 0 {
            let z1_idx = nearest_idx(&z, p1, 1);
            let z1 = z.remove(z1_idx);
            sos[si] = single_zpksos(&[z1, C64::default()], &[p1, C64::default()], 1.0);
        } else if p.len() + 1 == z.len() && !is_real_root(p1) && p_reals == 1 && z_reals == 1 {
            let z1_idx = nearest_idx(&z, p1, 2);
            let z1 = z.remove(z1_idx);
            sos[si] = single_zpksos(&[z1, z1.conj()], &[p1, p1.conj()], 1.0);
        } else {
            let p2 = if is_real_root(p1) {
                let real_indices: Vec<usize> = p
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| is_real_root(v).then_some(i))
                    .collect();
                let real_vals: Vec<C64> = real_indices.iter().map(|&i| p[i]).collect();
                let rel = idx_worst_digital(&real_vals);
                p.remove(real_indices[rel])
            } else {
                p1.conj()
            };

            if !z.is_empty() {
                let z1_idx = nearest_idx(&z, p1, 0);
                let z1 = z.remove(z1_idx);
                let z2 = if !is_real_root(z1) {
                    z1.conj()
                } else if !z.is_empty() {
                    let z2_idx = nearest_idx(&z, p1, 1);
                    z.remove(z2_idx)
                } else {
                    C64::default()
                };
                sos[si] = single_zpksos(&[z1, z2], &[p1, p2], 1.0);
            } else {
                sos[si] = single_zpksos(&[], &[p1, p2], 1.0);
            }
        }
    }

    // Apply overall gain `k` to the first section's numerator.
    sos[0][0] *= zpk.k;
    sos[0][1] *= zpk.k;
    sos[0][2] *= zpk.k;
    sos
}

// ============================================================================
// High-level digital IIR filter design (`butter`, `cheby1`, `cheby2`, `bessel`)
// ============================================================================

fn design_digital_iir(proto: Zpk, wn: &[f64], btype: FilterType) -> Zpk {
    let fs = 2.0_f64;
    let warp = |w: f64| -> f64 {
        assert!(
            w > 0.0 && w < 1.0,
            "digital critical frequencies must satisfy 0 < Wn < 1"
        );
        2.0 * fs * (PI * w / fs).tan()
    };
    let warped = match btype {
        FilterType::Lowpass => {
            assert_eq!(wn.len(), 1);
            lp2lp_zpk(&proto, warp(wn[0]))
        }
        FilterType::Highpass => {
            assert_eq!(wn.len(), 1);
            lp2hp_zpk(&proto, warp(wn[0]))
        }
        FilterType::Bandpass => {
            assert_eq!(wn.len(), 2);
            let w0 = warp(wn[0]);
            let w1 = warp(wn[1]);
            assert!(w0 < w1, "bandpass requires wn[0] < wn[1]");
            lp2bp_zpk(&proto, (w0 * w1).sqrt(), w1 - w0)
        }
        FilterType::Bandstop => {
            assert_eq!(wn.len(), 2);
            let w0 = warp(wn[0]);
            let w1 = warp(wn[1]);
            assert!(w0 < w1, "bandstop requires wn[0] < wn[1]");
            lp2bs_zpk(&proto, (w0 * w1).sqrt(), w1 - w0)
        }
    };
    bilinear_zpk(&warped, fs)
}

/// Digital Butterworth filter design returning SOS (`scipy.signal.butter(..., output='sos')`).
pub fn butter_sos(order: usize, wn: &[f64], btype: FilterType) -> Vec<[f64; 6]> {
    let zpk = design_digital_iir(buttap(order), wn, btype);
    zpk2sos(&zpk)
}

/// Digital Butterworth filter design returning `(b, a)` (`scipy.signal.butter(..., output='ba')`).
pub fn butter_ba(order: usize, wn: &[f64], btype: FilterType) -> (Vec<f64>, Vec<f64>) {
    let zpk = design_digital_iir(buttap(order), wn, btype);
    zpk2tf(&zpk)
}

/// Digital Chebyshev Type I filter design returning SOS (`scipy.signal.cheby1(..., output='sos')`).
pub fn cheby1_sos(order: usize, rp: f64, wn: &[f64], btype: FilterType) -> Vec<[f64; 6]> {
    let zpk = design_digital_iir(cheb1ap(order, rp), wn, btype);
    zpk2sos(&zpk)
}

/// Digital Chebyshev Type II filter design returning SOS (`scipy.signal.cheby2(..., output='sos')`).
pub fn cheby2_sos(order: usize, rs: f64, wn: &[f64], btype: FilterType) -> Vec<[f64; 6]> {
    let zpk = design_digital_iir(cheb2ap(order, rs), wn, btype);
    zpk2sos(&zpk)
}

// ============================================================================
// Elliptic (Cauer) prototype & design (`ellipap`, `ellip_sos`) + order selection
// ============================================================================

/// Complete elliptic integral of the first kind `K(m)` via Arithmetic-Geometric Mean.
fn ellipk_agm(m: f64) -> f64 {
    if m <= 0.0 {
        return PI * 0.5;
    }
    let mut a = 1.0_f64;
    let mut b = (1.0 - m).sqrt();
    for _ in 0..20 {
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

/// Jacobi elliptic functions `(sn, cn, dn)` for real `u` and parameter `m` in `[0, 1]`
/// via descending AGM / Landen recurrence.
fn ellipj_real(u: f64, m: f64) -> (f64, f64, f64) {
    if m <= 0.0 {
        let (s, c) = u.sin_cos();
        return (s, c, 1.0);
    }
    if m >= 1.0 {
        let th = u.tanh();
        let sech = 1.0 / u.cosh();
        return (th, sech, sech);
    }
    let mut a = [0.0_f64; 16];
    let mut c = [0.0_f64; 16];
    a[0] = 1.0;
    let mut b = (1.0 - m).sqrt();
    c[0] = m.sqrt();
    let mut n = 0usize;
    while c[n].abs() > 1e-16 && n + 1 < 16 {
        let an = 0.5 * (a[n] + b);
        let bn = (a[n] * b).sqrt();
        c[n + 1] = 0.5 * (a[n] - b);
        a[n + 1] = an;
        b = bn;
        n += 1;
    }
    let mut phi = ((1u64 << n) as f64) * a[n] * u;
    for k in (1..=n).rev() {
        let ratio = (c[k] / a[k]) * phi.sin();
        phi = 0.5 * (phi + ratio.clamp(-1.0, 1.0).asin());
    }
    let sn = phi.sin();
    let cn = phi.cos();
    let dn = (1.0 - m * sn * sn).max(0.0).sqrt();
    (sn, cn, dn)
}

/// Solve elliptic degree equation for selectivity `m` (Orfanidis Eq. 49).
fn ellipdeg(n: usize, m1: f64) -> f64 {
    let k1 = ellipk_agm(m1);
    let k1p = ellipk_agm(1.0 - m1);
    let q1 = (-PI * k1p / k1).exp();
    let q = q1.powf(1.0 / (n as f64));
    let mut num = 0.0_f64;
    for m in 0..=8 {
        num += q.powi(m * (m + 1));
    }
    let mut den = 1.0_f64;
    for m in 1..=9 {
        den += 2.0 * q.powi(m * m);
    }
    16.0 * q * (num / den).powi(4)
}

/// Real inverse Jacobian `sc(z, 1 - m) = w` via Landen iteration on pure imaginary `i * w`.
fn arc_jac_sc1(w: f64, m: f64) -> f64 {
    let k = m.sqrt();
    let mut ks = vec![k];
    for _ in 0..12 {
        let k_cur = *ks.last().unwrap();
        if k_cur == 0.0 {
            break;
        }
        let kp = ((1.0 - k_cur) * (1.0 + k_cur)).sqrt();
        ks.push((1.0 - kp) / (1.0 + kp));
    }
    let mut cap_k = PI * 0.5;
    for &ki in &ks[1..] {
        cap_k *= 1.0 + ki;
    }
    // Track pure imaginary wn = i * y => kn * wn = i * (kn * y),
    // complement(i * kn * y) = sqrt(1 + (kn * y)^2) (strictly real and positive!).
    let mut y = w;
    for pair in ks.windows(2) {
        let kn = pair[0];
        let knext = pair[1];
        let comp = (1.0 + (kn * y) * (kn * y)).sqrt();
        y = (2.0 * y) / ((1.0 + knext) * (1.0 + comp));
    }
    // arcsin(i * y) = i * asinh(y)
    let u_imag = (2.0 / PI) * y.asinh();
    cap_k * u_imag
}

/// Analog Nth-order elliptic (Cauer) prototype (`scipy.signal.ellipap`).
pub fn ellipap(n: usize, rp: f64, rs: f64) -> Zpk {
    assert!(rp > 0.0 && rs > 0.0, "rp and rs must be positive");
    if n == 0 {
        return Zpk {
            z: Vec::new(),
            p: Vec::new(),
            k: 10.0_f64.powf(-rp / 20.0),
        };
    }
    let eps_sq = 10.0_f64.powf(0.1 * rp) - 1.0;
    if n == 1 {
        let p = -(1.0 / eps_sq).sqrt();
        return Zpk {
            z: Vec::new(),
            p: vec![C64::from_real(p)],
            k: -p,
        };
    }
    let eps = eps_sq.sqrt();
    let ck1_sq = eps_sq / (10.0_f64.powf(0.1 * rs) - 1.0);
    let k1 = ellipk_agm(ck1_sq);
    let m = ellipdeg(n, ck1_sq);
    let cap_k = ellipk_agm(m);
    let sqrt_m = m.sqrt();

    let r = arc_jac_sc1(1.0 / eps, ck1_sq);
    let v0 = cap_k * r / ((n as f64) * k1);
    let (sv, cv, dv) = ellipj_real(v0, 1.0 - m);

    let mut z = Vec::new();
    let mut p = Vec::new();
    let start = 1 - (n % 2);
    let mut j = start;
    while j < n {
        let u = (j as f64) * cap_k / (n as f64);
        let (s, c, d) = ellipj_real(u, m);
        if s.abs() > 1e-14 {
            let z_im = 1.0 / (sqrt_m * s);
            z.push(C64::new(0.0, z_im));
            z.push(C64::new(0.0, -z_im));
        }
        let denom = 1.0 - (d * sv) * (d * sv);
        let pr = -(c * d * sv * cv) / denom;
        let pi = -(s * dv) / denom;
        let pole = C64::new(pr, pi);
        p.push(pole);
        if pole.im.abs() > 1e-14 * pole.abs() {
            p.push(pole.conj());
        }
        j += 2;
    }

    let mut k = (prod_minus_roots(C64::default(), &p).div(prod_minus_roots(C64::default(), &z))).re;
    if n.is_multiple_of(2) {
        k /= (1.0 + eps_sq).sqrt();
    }
    Zpk { z, p, k }
}

/// Digital elliptic (Cauer) filter design returning SOS (`scipy.signal.ellip(..., output='sos')`).
pub fn ellip_sos(order: usize, rp: f64, rs: f64, wn: &[f64], btype: FilterType) -> Vec<[f64; 6]> {
    let zpk = design_digital_iir(ellipap(order, rp, rs), wn, btype);
    zpk2sos(&zpk)
}

/// Digital lowpass/highpass Butterworth filter order selection (`scipy.signal.buttord`).
pub fn buttord_lp_hp(wp: f64, ws: f64, gpass: f64, gstop: f64) -> (usize, f64) {
    let passb = (PI * wp * 0.5).tan();
    let stopb = (PI * ws * 0.5).tan();
    let nat = if wp < ws {
        stopb / passb
    } else {
        passb / stopb
    };
    let gstop_lin = 10.0_f64.powf(0.1 * gstop) - 1.0;
    let gpass_lin = 10.0_f64.powf(0.1 * gpass) - 1.0;
    let ord = ((gstop_lin / gpass_lin).log10() / (2.0 * nat.log10())).ceil() as usize;
    let ord = ord.max(1);
    let w0 = gpass_lin.powf(-1.0 / (2.0 * (ord as f64)));
    let wn_analog = if wp < ws { w0 * passb } else { passb / w0 };
    let wn = (2.0 / PI) * wn_analog.atan();
    (ord, wn)
}

/// Digital lowpass/highpass Chebyshev Type I filter order selection (`scipy.signal.cheb1ord`).
pub fn cheb1ord_lp_hp(wp: f64, ws: f64, gpass: f64, gstop: f64) -> (usize, f64) {
    let passb = (PI * wp * 0.5).tan();
    let stopb = (PI * ws * 0.5).tan();
    let nat = if wp < ws {
        stopb / passb
    } else {
        passb / stopb
    };
    let gstop_lin = 10.0_f64.powf(0.1 * gstop) - 1.0;
    let gpass_lin = 10.0_f64.powf(0.1 * gpass) - 1.0;
    let ord = ((gstop_lin / gpass_lin).sqrt().acosh() / nat.acosh()).ceil() as usize;
    (ord.max(1), wp)
}

/// Digital lowpass/highpass Chebyshev Type II filter order selection (`scipy.signal.cheb2ord`).
pub fn cheb2ord_lp_hp(wp: f64, ws: f64, gpass: f64, gstop: f64) -> (usize, f64) {
    let passb = (PI * wp * 0.5).tan();
    let stopb = (PI * ws * 0.5).tan();
    let nat = if wp < ws {
        stopb / passb
    } else {
        passb / stopb
    };
    let gstop_lin = 10.0_f64.powf(0.1 * gstop) - 1.0;
    let gpass_lin = 10.0_f64.powf(0.1 * gpass) - 1.0;
    let ord = ((gstop_lin / gpass_lin).sqrt().acosh() / nat.acosh()).ceil() as usize;
    let new_freq = (gstop_lin / gpass_lin).sqrt().acosh() / (ord as f64);
    let new_nat = 1.0 / new_freq.cosh();
    let wn_analog = if wp < ws {
        passb / new_nat
    } else {
        passb * new_nat
    };
    let wn = (2.0 / PI) * wn_analog.atan();
    (ord.max(1), wn)
}

/// Digital Bessel-Thomson filter design returning SOS (`scipy.signal.bessel(..., output='sos')`).
pub fn bessel_sos(order: usize, wn: &[f64], btype: FilterType, norm: BesselNorm) -> Vec<[f64; 6]> {
    let zpk = design_digital_iir(besselap(order, norm), wn, btype);
    zpk2sos(&zpk)
}

// ============================================================================
// Frequency response (`freqz`, `sosfreqz`)
// ============================================================================

/// Evaluate digital filter frequency response `H(e^{j w})` at `wor_n` evenly spaced
/// frequencies in `[0, pi)` (or `[0, 2*pi)` if `whole = true`), matching `scipy.signal.freqz`.
pub fn freqz(b: &[f64], a: &[f64], wor_n: usize, whole: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let end = if whole { 2.0 * PI } else { PI };
    let mut w = Vec::with_capacity(wor_n);
    let mut h_re = Vec::with_capacity(wor_n);
    let mut h_im = Vec::with_capacity(wor_n);
    for k in 0..wor_n {
        let wk = end * (k as f64) / (wor_n as f64);
        w.push(wk);
        let zm1 = C64::exp_i(-wk);
        // Horner evaluation in z^{-1}: sum_{m=0}^{M-1} c[m] * z^{-m}
        let mut num = C64::default();
        for &bm in b.iter().rev() {
            num = num.mul(zm1).add(C64::from_real(bm));
        }
        let mut den = C64::default();
        for &am in a.iter().rev() {
            den = den.mul(zm1).add(C64::from_real(am));
        }
        let h = num.div(den);
        h_re.push(h.re);
        h_im.push(h.im);
    }
    (w, h_re, h_im)
}

/// Evaluate SOS filter frequency response matching `scipy.signal.sosfreqz`.
pub fn sosfreqz(sos: &[[f64; 6]], wor_n: usize, whole: bool) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let end = if whole { 2.0 * PI } else { PI };
    let mut w = Vec::with_capacity(wor_n);
    let mut h_re = Vec::with_capacity(wor_n);
    let mut h_im = Vec::with_capacity(wor_n);
    for k in 0..wor_n {
        let wk = end * (k as f64) / (wor_n as f64);
        w.push(wk);
        let zm1 = C64::exp_i(-wk);
        let zm2 = zm1.mul(zm1);
        let mut h = C64::from_real(1.0);
        for s in sos {
            let num = C64::from_real(s[0])
                .add(zm1.scale(s[1]))
                .add(zm2.scale(s[2]));
            let den = C64::from_real(s[3])
                .add(zm1.scale(s[4]))
                .add(zm2.scale(s[5]));
            h = h.mul(num.div(den));
        }
        h_re.push(h.re);
        h_im.push(h.im);
    }
    (w, h_re, h_im)
}

// ============================================================================
// General FIR design (`firwin`)
// ============================================================================

/// Window-method FIR filter design matching `scipy.signal.firwin`.
/// `cutoff` frequencies are normalized to Nyquist (`0 < f < 1`).
pub fn firwin(numtaps: usize, cutoff: &[f64], window: WindowType, btype: FilterType) -> Vec<f64> {
    assert!(numtaps >= 1, "numtaps must be >= 1");
    let pass_zero = matches!(btype, FilterType::Lowpass | FilterType::Bandstop);
    let mut bands = Vec::with_capacity(cutoff.len() + 2);
    if pass_zero {
        bands.push(0.0);
    }
    bands.extend_from_slice(cutoff);
    if bands.len() % 2 == 1 {
        bands.push(1.0);
    }
    let pass_nyquist = (bands.len() / 2) > 0 && (*bands.last().unwrap() == 1.0);
    if pass_nyquist && numtaps.is_multiple_of(2) {
        panic!("A filter with an even number of coefficients must have zero response at Nyquist.");
    }

    let alpha = 0.5 * ((numtaps - 1) as f64);
    let win = get_window(window, numtaps, false);
    let mut h = vec![0.0_f64; numtaps];

    let sinc = |x: f64| -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let px = PI * x;
            px.sin() / px
        }
    };

    for pair in bands.as_chunks::<2>().0 {
        let left = pair[0];
        let right = pair[1];
        for (i, slot) in h.iter_mut().enumerate() {
            let m = (i as f64) - alpha;
            *slot += right * sinc(right * m) - left * sinc(left * m);
        }
    }
    for (hi, wi) in h.iter_mut().zip(win.iter()) {
        *hi *= *wi;
    }

    // Unity-gain scaling at center of the first passband (exact SciPy `scale=True` rule).
    let left = bands[0];
    let right = bands[1];
    let scale_freq = if left == 0.0 {
        0.0
    } else if right == 1.0 {
        1.0
    } else {
        0.5 * (left + right)
    };
    let mut s = 0.0_f64;
    for (i, &hi) in h.iter().enumerate() {
        let m = (i as f64) - alpha;
        s += hi * (PI * m * scale_freq).cos();
    }
    for hi in &mut h {
        *hi /= s;
    }
    h
}

// ============================================================================
// Savitzky-Golay coefficients & 1D filter (`savgol_coeffs`, `savgol_filter`)
// ============================================================================

/// Solve a small dense `m x m` linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_dense(mut a: Vec<f64>, mut b: Vec<f64>, m: usize) -> Vec<f64> {
    for col in 0..m {
        let mut piv = col;
        let mut best = a[col * m + col].abs();
        for row in (col + 1)..m {
            let v = a[row * m + col].abs();
            if v > best {
                best = v;
                piv = row;
            }
        }
        if piv != col {
            for k in col..m {
                a.swap(col * m + k, piv * m + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * m + col];
        for row in (col + 1)..m {
            let f = a[row * m + col] / diag;
            a[row * m + col] = 0.0;
            for k in (col + 1)..m {
                a[row * m + k] -= f * a[col * m + k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0_f64; m];
    for row in (0..m).rev() {
        let mut s = b[row];
        for k in (row + 1)..m {
            s -= a[row * m + k] * x[k];
        }
        x[row] = s / a[row * m + row];
    }
    x
}

/// Compute 1D Savitzky-Golay FIR coefficients (`scipy.signal.savgol_coeffs`, `use='conv'`).
pub fn savgol_coeffs(window_length: usize, polyorder: usize, deriv: usize, delta: f64) -> Vec<f64> {
    assert!(
        window_length >= 1 && window_length % 2 == 1,
        "window_length must be odd"
    );
    assert!(
        polyorder < window_length,
        "polyorder must be < window_length"
    );
    if deriv > polyorder {
        return vec![0.0; window_length];
    }
    let pos = (window_length / 2) as f64;
    let m = polyorder + 1;
    // x_j = pos - j (exact SciPy `use='conv'` sign convention!)
    let mut a = vec![0.0_f64; m * window_length];
    for j in 0..window_length {
        let xj = pos - (j as f64);
        let mut xp = 1.0_f64;
        for i in 0..m {
            a[i * window_length + j] = xp;
            xp *= xj;
        }
    }
    // Normal equations: (A A^T) u = y, then coeffs = A^T u
    let mut aat = vec![0.0_f64; m * m];
    for r in 0..m {
        for c in 0..m {
            let mut s = 0.0_f64;
            for j in 0..window_length {
                s += a[r * window_length + j] * a[c * window_length + j];
            }
            aat[r * m + c] = s;
        }
    }
    let mut y = vec![0.0_f64; m];
    let mut fact = 1.0_f64;
    for k in 2..=deriv {
        fact *= k as f64;
    }
    y[deriv] = fact / delta.powi(deriv as i32);
    let u = solve_dense(aat, y, m);

    let mut coeffs = vec![0.0_f64; window_length];
    for j in 0..window_length {
        let mut s = 0.0_f64;
        for i in 0..m {
            s += a[i * window_length + j] * u[i];
        }
        coeffs[j] = s;
    }
    coeffs
}

/// Boundary mode for `savgol_filter_f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SavgolMode {
    Interp,
    Mirror,
    Nearest,
    Constant,
    Wrap,
}

/// Fit degree-`polyorder` polynomial to `y` on `0..w` and evaluate its `deriv`-th derivative at `xs`.
fn polyfit_eval_deriv(
    y: &[f64],
    polyorder: usize,
    deriv: usize,
    delta: f64,
    xs: &[usize],
) -> Vec<f64> {
    let m = polyorder + 1;
    // Normal equations: (V^T V) c = V^T y where V[j, i] = (j as f64)^i
    let mut vtv = vec![0.0_f64; m * m];
    let mut vty = vec![0.0_f64; m];
    for (j, &yj) in y.iter().enumerate() {
        let xj = j as f64;
        let mut pows = vec![1.0_f64; m];
        for i in 1..m {
            pows[i] = pows[i - 1] * xj;
        }
        for r in 0..m {
            vty[r] += pows[r] * yj;
            for c in 0..m {
                vtv[r * m + c] += pows[r] * pows[c];
            }
        }
    }
    let c = solve_dense(vtv, vty, m);
    let scale = 1.0 / delta.powi(deriv as i32);
    xs.iter()
        .map(|&idx| {
            if deriv > polyorder {
                return 0.0;
            }
            let x = idx as f64;
            let mut sum = 0.0_f64;
            let mut xp = 1.0_f64;
            for (k, &ck) in c.iter().enumerate().skip(deriv) {
                let mut f = 1.0_f64;
                for t in 0..deriv {
                    f *= (k - t) as f64;
                }
                sum += ck * f * xp;
                xp *= x;
            }
            sum * scale
        })
        .collect()
}

/// 1D Savitzky-Golay filter (`scipy.signal.savgol_filter`).
/// Interior filtering uses our proved `correlate1d_f64` (symmetric AVX2 path when `deriv == 0`).
pub fn savgol_filter_f64(
    x: &[f64],
    window_length: usize,
    polyorder: usize,
    deriv: usize,
    delta: f64,
    mode: SavgolMode,
    cval: f64,
) -> Vec<f64> {
    let n = x.len();
    assert!(
        window_length <= n || mode != SavgolMode::Interp,
        "window_length must be <= x.len() for mode=Interp"
    );
    let coeffs = savgol_coeffs(window_length, polyorder, deriv, delta);
    // SciPy `savgol_filter` computes `convolve1d(x, coeffs)` = `correlate1d(x, coeffs.rev())`.
    let w_corr: Vec<f64> = coeffs.into_iter().rev().collect();
    let nd_mode = match mode {
        SavgolMode::Interp => NdMode::Constant(0.0),
        SavgolMode::Mirror => NdMode::Mirror,
        SavgolMode::Nearest => NdMode::Nearest,
        SavgolMode::Constant => NdMode::Constant(cval),
        SavgolMode::Wrap => NdMode::Wrap,
    };
    let mut y = correlate1d_f64(x, &w_corr, nd_mode, 0);

    if mode == SavgolMode::Interp {
        let half = window_length / 2;
        let left_xs: Vec<usize> = (0..half).collect();
        let left_vals = polyfit_eval_deriv(&x[..window_length], polyorder, deriv, delta, &left_xs);
        y[..half].copy_from_slice(&left_vals);

        let right_xs: Vec<usize> = (window_length - half..window_length).collect();
        let right_vals =
            polyfit_eval_deriv(&x[n - window_length..], polyorder, deriv, delta, &right_xs);
        y[n - half..].copy_from_slice(&right_vals);
    }
    y
}

// ============================================================================
// Direct `(b, a)` zero-phase filtering (`filtfilt`)
// ============================================================================

/// Zero-phase forward-backward IIR/FIR filtering (`scipy.signal.filtfilt`, `method='pad'`).
/// Backed by our proved `lfilter_f64` kernels.
pub fn filtfilt_f64(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    padtype: PadType,
    padlen: Option<usize>,
) -> Vec<f64> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let edge = match padtype {
        PadType::None => 0,
        _ => padlen.unwrap_or(3 * b.len().max(a.len())),
    };
    assert!(
        n > edge,
        "Input length ({n}) must be greater than padlen ({edge})"
    );

    let ext_len = n + 2 * edge;
    let mut ext = Vec::with_capacity(ext_len);
    for i in 0..edge {
        let idx = edge - i;
        let v = match padtype {
            PadType::Odd => 2.0 * x[0] - x[idx],
            PadType::Even => x[idx],
            PadType::Constant => x[0],
            PadType::None => 0.0,
        };
        ext.push(v);
    }
    ext.extend_from_slice(x);
    for i in 0..edge {
        let idx = n - 2 - i;
        let v = match padtype {
            PadType::Odd => 2.0 * x[n - 1] - x[idx],
            PadType::Even => x[idx],
            PadType::Constant => x[n - 1],
            PadType::None => 0.0,
        };
        ext.push(v);
    }

    let zi_base = lfilter_zi(b, a);
    let mut y = vec![0.0_f64; ext_len];
    let mut z: Vec<f64> = zi_base.iter().map(|&v| v * ext[0]).collect();
    lfilter_f64(b, a, &ext, &mut y, &mut z, 1, ext_len);

    y.reverse();
    let mut y2 = vec![0.0_f64; ext_len];
    let mut z2: Vec<f64> = zi_base.iter().map(|&v| v * y[0]).collect();
    lfilter_f64(b, a, &y, &mut y2, &mut z2, 1, ext_len);

    y2.reverse();
    y2[edge..edge + n].to_vec()
}
