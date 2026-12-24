//! Spectral analysis, time-frequency transforms, fast FFT convolution, peak finding,
//! and Lomb-Scargle periodogram matching `scipy.signal` (pure Rust + optional proved
//! Rattle AVX2 kernels, zero external crates, zero `unsafe`).

use crate::dsp::ConvMode;
use crate::fft::{fft_into_f64, ifft_inplace_f64, irfft_f64, next_fast_len, rfft_f64, rfftfreq};
use crate::rattle_ffi::{
    cmul_split_f64, csd_accum_f64, gradmag_sq_accum_f64, lombscargle_step_f64, psd_accum_f64,
    window_accum_f64, window_mul_f64, window_sub_mul_f64,
};
use crate::windows::{WindowType, get_window};

// ============================================================================
// Pure-Rust exact 0-ULP kernel implementations (paired with Rattle AVX2 opt)
// ============================================================================

/// Pure-Rust `out[k] = x[k] * w[k]` (0 ULP exact to `rs_window_mul_f64_opt`).
pub fn window_mul_f64_rust(x: &[f64], w: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    assert_eq!(w.len(), n);
    let mut i = 0;
    while i + 4 <= n {
        out[i] = x[i] * w[i];
        out[i + 1] = x[i + 1] * w[i + 1];
        out[i + 2] = x[i + 2] * w[i + 2];
        out[i + 3] = x[i + 3] * w[i + 3];
        i += 4;
    }
    while i < n {
        out[i] = x[i] * w[i];
        i += 1;
    }
}

/// Pure-Rust `out[k] = (x[k] - mean) * w[k]` (0 ULP exact to `rs_window_sub_mul_f64_opt`).
pub fn window_sub_mul_f64_rust(x: &[f64], mean: f64, w: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    assert_eq!(w.len(), n);
    let mut i = 0;
    while i + 4 <= n {
        out[i] = (x[i] - mean) * w[i];
        out[i + 1] = (x[i + 1] - mean) * w[i + 1];
        out[i + 2] = (x[i + 2] - mean) * w[i + 2];
        out[i + 3] = (x[i + 3] - mean) * w[i + 3];
        i += 4;
    }
    while i < n {
        out[i] = (x[i] - mean) * w[i];
        i += 1;
    }
}

/// Pure-Rust `acc[k] += re[k]*re[k] + im[k]*im[k]` (0 ULP exact to `rs_psd_accum_f64_opt`).
pub fn psd_accum_f64_rust(re: &[f64], im: &[f64], acc: &mut [f64]) {
    let n = acc.len();
    assert_eq!(re.len(), n);
    assert_eq!(im.len(), n);
    let mut i = 0;
    while i + 4 <= n {
        acc[i] += re[i] * re[i] + im[i] * im[i];
        acc[i + 1] += re[i + 1] * re[i + 1] + im[i + 1] * im[i + 1];
        acc[i + 2] += re[i + 2] * re[i + 2] + im[i + 2] * im[i + 2];
        acc[i + 3] += re[i + 3] * re[i + 3] + im[i + 3] * im[i + 3];
        i += 4;
    }
    while i < n {
        acc[i] += re[i] * re[i] + im[i] * im[i];
        i += 1;
    }
}

/// Pure-Rust cross-spectral accumulation `conj(X) * Y` (0 ULP exact to `rs_csd_accum_f64_opt`).
pub fn csd_accum_f64_rust(
    xr: &[f64],
    xi: &[f64],
    yr: &[f64],
    yi: &[f64],
    acc_r: &mut [f64],
    acc_i: &mut [f64],
) {
    let n = acc_r.len();
    assert_eq!(xr.len(), n);
    assert_eq!(xi.len(), n);
    assert_eq!(yr.len(), n);
    assert_eq!(yi.len(), n);
    assert_eq!(acc_i.len(), n);
    for k in 0..n {
        let cr = yr[k] * xr[k] + yi[k] * xi[k];
        let ci = yi[k] * xr[k] - yr[k] * xi[k];
        acc_r[k] += cr;
        acc_i[k] += ci;
    }
}

/// Pure-Rust 4-lane Lomb-Scargle fused step (0 ULP exact to `rs_lombscargle_step_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn lombscargle_step_f64_rust(
    y: &[[f64; 4]],
    c_in: &[[f64; 4]],
    s_in: &[[f64; 4]],
    dc: &[[f64; 4]],
    ds: &[[f64; 4]],
    c_out: &mut [[f64; 4]],
    s_out: &mut [[f64; 4]],
    acc: &mut [[f64; 4]; 4],
) {
    let n = y.len();
    assert_eq!(c_in.len(), n);
    assert_eq!(s_in.len(), n);
    assert_eq!(dc.len(), n);
    assert_eq!(ds.len(), n);
    assert_eq!(c_out.len(), n);
    assert_eq!(s_out.len(), n);
    let mut yc = acc[0];
    let mut ys = acc[1];
    let mut cc = acc[2];
    let mut cs = acc[3];
    for i in 0..n {
        let yi = y[i];
        let ci = c_in[i];
        let si = s_in[i];
        let dci = dc[i];
        let dsi = ds[i];
        let mut co = [0.0_f64; 4];
        let mut so = [0.0_f64; 4];
        for ch in 0..4 {
            yc[ch] += yi[ch] * ci[ch];
            ys[ch] += yi[ch] * si[ch];
            cc[ch] += ci[ch] * ci[ch];
            cs[ch] += ci[ch] * si[ch];
            co[ch] = ci[ch] * dci[ch] - si[ch] * dsi[ch];
            so[ch] = ci[ch] * dsi[ch] + si[ch] * dci[ch];
        }
        c_out[i] = co;
        s_out[i] = so;
    }
    acc[0] = yc;
    acc[1] = ys;
    acc[2] = cc;
    acc[3] = cs;
}

// ============================================================================
// Detrending (`detrend_f64`)
// ============================================================================

/// Detrending mode for `detrend_f64`, `welch_f64`, `csd_f64`, `stft_f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetrendType {
    None,
    Constant,
    Linear,
}

/// Remove constant or linear trend from a 1D signal (`scipy.signal.detrend`).
/// Uses O(N) closed-form centered least-squares (no matrix allocation).
pub fn detrend_f64(x: &[f64], dtype: DetrendType) -> Vec<f64> {
    let n = x.len();
    if n == 0 || dtype == DetrendType::None {
        return x.to_vec();
    }
    let nf = n as f64;
    let mut sum_y = 0.0_f64;
    for &v in x {
        sum_y += v;
    }
    let mean_y = sum_y / nf;
    match dtype {
        DetrendType::None => unreachable!(),
        DetrendType::Constant => x.iter().map(|&v| v - mean_y).collect(),
        DetrendType::Linear => {
            if n == 1 {
                return vec![0.0];
            }
            // Centered coordinate t_i = i - (n - 1) / 2 => sum(t_i) = 0,
            // sum(t_i^2) = n * (n^2 - 1) / 12.
            let t_mid = 0.5 * ((n - 1) as f64);
            let mut sum_ty = 0.0_f64;
            for (i, &v) in x.iter().enumerate() {
                sum_ty += ((i as f64) - t_mid) * (v - mean_y);
            }
            let sum_tt = nf * (nf * nf - 1.0) / 12.0;
            let slope = sum_ty / sum_tt;
            let intercept = mean_y - slope * t_mid;
            let mut out = vec![0.0_f64; n];
            let mut i = 0;
            while i + 4 <= n {
                let i0 = i as f64;
                out[i] = x[i] - (slope * i0 + intercept);
                out[i + 1] = x[i + 1] - (slope * (i0 + 1.0) + intercept);
                out[i + 2] = x[i + 2] - (slope * (i0 + 2.0) + intercept);
                out[i + 3] = x[i + 3] - (slope * (i0 + 3.0) + intercept);
                i += 4;
            }
            while i < n {
                out[i] = x[i] - (slope * (i as f64) + intercept);
                i += 1;
            }
            out
        }
    }
}

/// Fused segment detrend + windowing writing directly into `out[..seg.len()]` and zero-padding
/// `out[seg.len()..nfft]`.
fn detrend_and_window_into(seg: &[f64], win: &[f64], dtype: DetrendType, out: &mut [f64]) {
    let n = seg.len();
    debug_assert_eq!(win.len(), n);
    debug_assert!(out.len() >= n);
    match dtype {
        DetrendType::None => {
            window_mul_f64(seg, win, &mut out[..n]);
        }
        DetrendType::Constant => {
            let mut sum = 0.0_f64;
            for &v in seg {
                sum += v;
            }
            let mean = sum / (n as f64);
            window_sub_mul_f64(seg, mean, win, &mut out[..n]);
        }
        DetrendType::Linear => {
            let nf = n as f64;
            let mut sum_y = 0.0_f64;
            for &v in seg {
                sum_y += v;
            }
            let mean_y = sum_y / nf;
            if n <= 1 {
                out[0] = 0.0;
            } else {
                let t_mid = 0.5 * ((n - 1) as f64);
                let mut sum_ty = 0.0_f64;
                for (i, &v) in seg.iter().enumerate() {
                    sum_ty += ((i as f64) - t_mid) * (v - mean_y);
                }
                let slope = sum_ty / (nf * (nf * nf - 1.0) / 12.0);
                let intercept = mean_y - slope * t_mid;
                for i in 0..n {
                    out[i] = (seg[i] - (slope * (i as f64) + intercept)) * win[i];
                }
            }
        }
    }
    if out.len() > n {
        out[n..].fill(0.0);
    }
}

// ============================================================================
// Fast FFT convolution (`fftconvolve_1d_f64`, `fftconvolve_2d_f64`)
// ============================================================================

/// 1D FFT convolution (`scipy.signal.fftconvolve`), powered by Stockham RFFT + proved `cmul_split_f64`.
pub fn fftconvolve_1d_f64(a: &[f64], b: &[f64], mode: ConvMode) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let full_len = a.len() + b.len() - 1;
    let fshape = next_fast_len(full_len);
    let mut pa = vec![0.0_f64; fshape];
    let mut pb = vec![0.0_f64; fshape];
    pa[..a.len()].copy_from_slice(a);
    pb[..b.len()].copy_from_slice(b);

    let (ar, ai) = rfft_f64(&pa);
    let (br, bi) = rfft_f64(&pb);
    let m = ar.len();
    let mut cr = vec![0.0_f64; m];
    let mut ci = vec![0.0_f64; m];
    cmul_split_f64(&ar, &ai, &br, &bi, &mut cr, &mut ci);
    let full = irfft_f64(&cr, &ci, Some(fshape));

    match mode {
        ConvMode::Full => full[..full_len].to_vec(),
        ConvMode::Same => {
            let start = (full_len - a.len()) / 2;
            full[start..start + a.len()].to_vec()
        }
        ConvMode::Valid => {
            let out_len = a.len().max(b.len()) - a.len().min(b.len()) + 1;
            let start = a.len().min(b.len()) - 1;
            full[start..start + out_len].to_vec()
        }
    }
}

/// 2D FFT convolution (`scipy.signal.fftconvolve` on 2D row-major arrays),
/// using separable row RFFT + column FFT + proved `cmul_split_f64`.
pub fn fftconvolve_2d_f64(
    a: &[f64],
    ah: usize,
    aw: usize,
    b: &[f64],
    bh: usize,
    bw: usize,
    mode: ConvMode,
) -> (Vec<f64>, usize, usize) {
    assert_eq!(a.len(), ah * aw);
    assert_eq!(b.len(), bh * bw);
    if ah == 0 || aw == 0 || bh == 0 || bw == 0 {
        return (Vec::new(), 0, 0);
    }
    let full_h = ah + bh - 1;
    let full_w = aw + bw - 1;
    let fh = next_fast_len(full_h);
    let fw = next_fast_len(full_w);
    let h_cols = fw / 2 + 1;

    // Helper: 2D real-to-complex FFT (row RFFT -> transposed [h_cols, fh] -> contiguous column FFT).
    let rfft2_transposed = |src: &[f64], sh: usize, sw: usize| -> (Vec<f64>, Vec<f64>) {
        let mut tr = vec![0.0_f64; h_cols * fh];
        let mut ti = vec![0.0_f64; h_cols * fh];
        let mut row_buf = vec![0.0_f64; fw];
        for r in 0..sh {
            row_buf[..sw].copy_from_slice(&src[r * sw..(r + 1) * sw]);
            row_buf[sw..].fill(0.0);
            let (rr, ri) = rfft_f64(&row_buf);
            for c in 0..h_cols {
                tr[c * fh + r] = rr[c];
                ti[c * fh + r] = ri[c];
            }
        }
        let mut out_r = vec![0.0_f64; fh];
        let mut out_i = vec![0.0_f64; fh];
        for c in 0..h_cols {
            let base = c * fh;
            fft_into_f64(
                &tr[base..base + fh],
                &ti[base..base + fh],
                &mut out_r,
                &mut out_i,
            );
            tr[base..base + fh].copy_from_slice(&out_r);
            ti[base..base + fh].copy_from_slice(&out_i);
        }
        (tr, ti)
    };

    let (ar, ai) = rfft2_transposed(a, ah, aw);
    let (br, bi) = rfft2_transposed(b, bh, bw);
    let mut cr = vec![0.0_f64; h_cols * fh];
    let mut ci = vec![0.0_f64; h_cols * fh];
    cmul_split_f64(&ar, &ai, &br, &bi, &mut cr, &mut ci);

    // Contiguous column IFFT in transposed layout [h_cols, fh]
    for c in 0..h_cols {
        let base = c * fh;
        ifft_inplace_f64(&mut cr[base..base + fh], &mut ci[base..base + fh]);
    }

    let (r0, out_h, c0, out_w) = match mode {
        ConvMode::Full => (0, full_h, 0, full_w),
        ConvMode::Same => ((full_h - ah) / 2, ah, (full_w - aw) / 2, aw),
        ConvMode::Valid => {
            let oh = ah.max(bh) - ah.min(bh) + 1;
            let ow = aw.max(bw) - aw.min(bw) + 1;
            (ah.min(bh) - 1, oh, aw.min(bw) - 1, ow)
        }
    };

    let mut out = vec![0.0_f64; out_h * out_w];
    let mut row_r = vec![0.0_f64; h_cols];
    let mut row_i = vec![0.0_f64; h_cols];
    for r in 0..out_h {
        let src_r = r0 + r;
        for c in 0..h_cols {
            row_r[c] = cr[c * fh + src_r];
            row_i[c] = ci[c * fh + src_r];
        }
        let row = irfft_f64(&row_r, &row_i, Some(fw));
        out[r * out_w..(r + 1) * out_w].copy_from_slice(&row[c0..c0 + out_w]);
    }
    (out, out_h, out_w)
}

// ============================================================================
// Analytic signal (`hilbert_f64`) & Fourier resampling (`resample_f64`)
// ============================================================================

/// Compute the 1D analytic signal using the Hilbert transform (`scipy.signal.hilbert`).
/// Returns `(real, imag)` where `real == x` and `imag` is the Hilbert transform of `x`.
pub fn hilbert_f64(x: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    // Use real FFT for the forward transform (half the work of complex FFT),
    // since negative frequencies are zeroed out anyway!
    let (rr, ri) = rfft_f64(x);
    let mut fr = vec![0.0_f64; n];
    let mut fi = vec![0.0_f64; n];
    fr[0] = rr[0];
    fi[0] = ri[0];
    if n.is_multiple_of(2) {
        let half = n / 2;
        for k in 1..half {
            fr[k] = 2.0 * rr[k];
            fi[k] = 2.0 * ri[k];
        }
        fr[half] = rr[half];
        fi[half] = ri[half];
    } else {
        let half = n.div_ceil(2);
        for k in 1..half {
            fr[k] = 2.0 * rr[k];
            fi[k] = 2.0 * ri[k];
        }
    }
    ifft_inplace_f64(&mut fr, &mut fi);
    (fr, fi)
}

/// Resample a 1D real signal to `num` samples using the Fourier method (`scipy.signal.resample`).
pub fn resample_f64(x: &[f64], num: usize) -> Vec<f64> {
    let nx = x.len();
    if num == 0 {
        return Vec::new();
    }
    if nx == 0 {
        return vec![0.0; num];
    }
    if nx == num {
        return x.to_vec();
    }
    let (xr, xi) = rfft_f64(x);
    let new_bins = num / 2 + 1;
    let mut yr = vec![0.0_f64; new_bins];
    let mut yi = vec![0.0_f64; new_bins];

    let n_copy = nx.min(num);
    let nyq = n_copy / 2 + 1;
    yr[..nyq].copy_from_slice(&xr[..nyq]);
    yi[..nyq].copy_from_slice(&xi[..nyq]);

    // SciPy exact Nyquist bin halving/doubling rules when length is even:
    if n_copy.is_multiple_of(2) {
        let k = n_copy / 2;
        if num < nx {
            // Downsampling to even length: double Nyquist bin (or for real signal it's real).
            yr[k] *= 2.0;
            yi[k] = 0.0;
        } else if num > nx {
            // Upsampling from even length: halve Nyquist bin.
            yr[k] *= 0.5;
            yi[k] *= 0.5;
        }
    }

    let mut out = irfft_f64(&yr, &yi, Some(num));
    let scale = (num as f64) / (nx as f64);
    for v in &mut out {
        *v *= scale;
    }
    out
}

// ============================================================================
// Spectral density & STFT (`welch`, `periodogram`, `csd`, `coherence`, `stft`, `istft`)
// ============================================================================

/// Scaling mode for `welch_f64`, `periodogram_f64`, `csd_f64`, `spectrogram_f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpectralScaling {
    Density,
    Spectrum,
}

fn spectral_scale_factor(win: &[f64], fs: f64, scaling: SpectralScaling) -> f64 {
    match scaling {
        SpectralScaling::Density => {
            let s2: f64 = win.iter().map(|&v| v * v).sum();
            1.0 / (fs * s2)
        }
        SpectralScaling::Spectrum => {
            let s1: f64 = win.iter().sum();
            1.0 / (s1 * s1)
        }
    }
}

/// Estimate power spectral density using Welch's method (`scipy.signal.welch`, one-sided real).
/// Powered by proved `window_sub_mul_f64` / `window_mul_f64`, Stockham RFFT, and proved `psd_accum_f64`.
#[allow(clippy::too_many_arguments)]
pub fn welch_f64(
    x: &[f64],
    fs: f64,
    window: WindowType,
    nperseg: usize,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend: DetrendType,
    scaling: SpectralScaling,
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let nperseg = nperseg.min(n).max(1);
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    assert!(noverlap < nperseg, "noverlap must be < nperseg");
    let step = nperseg - noverlap;
    let nfft = nfft.unwrap_or(nperseg).max(nperseg);

    let win = get_window(window, nperseg, true);
    let scale = spectral_scale_factor(&win, fs, scaling);
    let n_bins = nfft / 2 + 1;
    let freqs = rfftfreq(nfft, 1.0 / fs);

    let mut acc = vec![0.0_f64; n_bins];
    let mut seg_buf = vec![0.0_f64; nfft];
    let mut n_segs = 0usize;
    let mut start = 0usize;
    while start + nperseg <= n {
        detrend_and_window_into(&x[start..start + nperseg], &win, detrend, &mut seg_buf);
        let (fr, fi) = rfft_f64(&seg_buf);
        psd_accum_f64(&fr, &fi, &mut acc);
        n_segs += 1;
        start += step;
    }

    let inv_segs = if n_segs > 0 {
        scale / (n_segs as f64)
    } else {
        0.0
    };
    let last_double = if nfft.is_multiple_of(2) {
        n_bins.saturating_sub(1)
    } else {
        n_bins
    };
    for (k, val) in acc.iter_mut().enumerate() {
        let factor = if k > 0 && k < last_double { 2.0 } else { 1.0 };
        *val *= factor * inv_segs;
    }
    (freqs, acc)
}

/// Estimate power spectral density using a periodogram (`scipy.signal.periodogram`, one-sided real).
pub fn periodogram_f64(
    x: &[f64],
    fs: f64,
    window: WindowType,
    nfft: Option<usize>,
    detrend: DetrendType,
    scaling: SpectralScaling,
) -> (Vec<f64>, Vec<f64>) {
    welch_f64(x, fs, window, x.len(), Some(0), nfft, detrend, scaling)
}

/// Estimate cross power spectral density `Pxy` using Welch's method (`scipy.signal.csd`, one-sided).
/// Returns `(freqs, pxy_re, pxy_im)`.
#[allow(clippy::too_many_arguments)]
pub fn csd_f64(
    x: &[f64],
    y: &[f64],
    fs: f64,
    window: WindowType,
    nperseg: usize,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend: DetrendType,
    scaling: SpectralScaling,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len().min(y.len());
    let nperseg = nperseg.min(n).max(1);
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    assert!(noverlap < nperseg, "noverlap must be < nperseg");
    let step = nperseg - noverlap;
    let nfft = nfft.unwrap_or(nperseg).max(nperseg);

    let win = get_window(window, nperseg, true);
    let scale = spectral_scale_factor(&win, fs, scaling);
    let n_bins = nfft / 2 + 1;
    let freqs = rfftfreq(nfft, 1.0 / fs);

    let mut acc_r = vec![0.0_f64; n_bins];
    let mut acc_i = vec![0.0_f64; n_bins];
    let mut seg_x = vec![0.0_f64; nfft];
    let mut seg_y = vec![0.0_f64; nfft];
    let mut n_segs = 0usize;
    let mut start = 0usize;
    while start + nperseg <= n {
        detrend_and_window_into(&x[start..start + nperseg], &win, detrend, &mut seg_x);
        detrend_and_window_into(&y[start..start + nperseg], &win, detrend, &mut seg_y);
        let (xr, xi) = rfft_f64(&seg_x);
        let (yr, yi) = rfft_f64(&seg_y);
        // SciPy `csd(x, y)` computes `conj(X) * Y` (exact match to `csd_accum_f64`).
        csd_accum_f64(&xr, &xi, &yr, &yi, &mut acc_r, &mut acc_i);
        n_segs += 1;
        start += step;
    }

    let inv_segs = if n_segs > 0 {
        scale / (n_segs as f64)
    } else {
        0.0
    };
    let last_double = if nfft.is_multiple_of(2) {
        n_bins.saturating_sub(1)
    } else {
        n_bins
    };
    for k in 0..n_bins {
        let factor = if k > 0 && k < last_double { 2.0 } else { 1.0 };
        let s = factor * inv_segs;
        acc_r[k] *= s;
        acc_i[k] *= s;
    }
    (freqs, acc_r, acc_i)
}

/// Estimate magnitude squared coherence `Cxy = |Pxy|^2 / (Pxx * Pyy)` (`scipy.signal.coherence`).
#[allow(clippy::too_many_arguments)]
pub fn coherence_f64(
    x: &[f64],
    y: &[f64],
    fs: f64,
    window: WindowType,
    nperseg: usize,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend: DetrendType,
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len().min(y.len());
    let nperseg = nperseg.min(n).max(1);
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    assert!(noverlap < nperseg, "noverlap must be < nperseg");
    let step = nperseg - noverlap;
    let nfft = nfft.unwrap_or(nperseg).max(nperseg);

    let win = get_window(window, nperseg, true);
    let n_bins = nfft / 2 + 1;
    let freqs = rfftfreq(nfft, 1.0 / fs);

    let mut pxx = vec![0.0_f64; n_bins];
    let mut pyy = vec![0.0_f64; n_bins];
    let mut pxy_r = vec![0.0_f64; n_bins];
    let mut pxy_i = vec![0.0_f64; n_bins];
    let mut seg_x = vec![0.0_f64; nfft];
    let mut seg_y = vec![0.0_f64; nfft];
    let mut start = 0usize;
    while start + nperseg <= n {
        detrend_and_window_into(&x[start..start + nperseg], &win, detrend, &mut seg_x);
        detrend_and_window_into(&y[start..start + nperseg], &win, detrend, &mut seg_y);
        let (xr, xi) = rfft_f64(&seg_x);
        let (yr, yi) = rfft_f64(&seg_y);
        psd_accum_f64(&xr, &xi, &mut pxx);
        psd_accum_f64(&yr, &yi, &mut pyy);
        csd_accum_f64(&xr, &xi, &yr, &yi, &mut pxy_r, &mut pxy_i);
        start += step;
    }

    let cxy: Vec<f64> = (0..n_bins)
        .map(|k| {
            let num = pxy_r[k] * pxy_r[k] + pxy_i[k] * pxy_i[k];
            let den = pxx[k] * pyy[k];
            if den == 0.0 { 0.0 } else { num / den }
        })
        .collect();
    (freqs, cxy)
}

/// Output of `stft_f64`: frequency bins `f`, frame center times `t`, and row-major
/// `[n_freq, n_frames]` complex spectrogram `(z_re, z_im)` matching `scipy.signal.stft`.
#[derive(Debug, Clone)]
pub struct StftOutput {
    pub freqs: Vec<f64>,
    pub times: Vec<f64>,
    pub n_freq: usize,
    pub n_frames: usize,
    pub z_re: Vec<f64>,
    pub z_im: Vec<f64>,
}

/// Short-Time Fourier Transform (`scipy.signal.stft`, one-sided real, `boundary='zeros'` when `boundary=true`).
#[allow(clippy::too_many_arguments)]
pub fn stft_f64(
    x: &[f64],
    fs: f64,
    window: WindowType,
    nperseg: usize,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend: DetrendType,
    boundary: bool,
    padded: bool,
) -> StftOutput {
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    assert!(noverlap < nperseg, "noverlap must be < nperseg");
    let step = nperseg - noverlap;
    let nfft = nfft.unwrap_or(nperseg).max(nperseg);

    let pad_side = if boundary { nperseg / 2 } else { 0 };
    let mut x_ext = Vec::with_capacity(x.len() + 2 * pad_side + nperseg);
    x_ext.resize(pad_side, 0.0);
    x_ext.extend_from_slice(x);
    x_ext.resize(x_ext.len() + pad_side, 0.0);

    if padded {
        let n_add = (-(x_ext.len() as isize - nperseg as isize)).rem_euclid(step as isize) as usize;
        x_ext.resize(x_ext.len() + n_add, 0.0);
    }

    let win = get_window(window, nperseg, true);
    let win_sum: f64 = win.iter().sum();
    let scale = 1.0 / win_sum;
    let n_freq = nfft / 2 + 1;
    let n_frames = if x_ext.len() >= nperseg {
        (x_ext.len() - nperseg) / step + 1
    } else {
        0
    };

    let freqs = rfftfreq(nfft, 1.0 / fs);
    let times: Vec<f64> = (0..n_frames)
        .map(|k| {
            let center = (k * step + nperseg / 2) as isize - (pad_side as isize);
            (center as f64) / fs
        })
        .collect();

    let mut z_re = vec![0.0_f64; n_freq * n_frames];
    let mut z_im = vec![0.0_f64; n_freq * n_frames];
    let mut seg_buf = vec![0.0_f64; nfft];

    for frame in 0..n_frames {
        let start = frame * step;
        detrend_and_window_into(&x_ext[start..start + nperseg], &win, detrend, &mut seg_buf);
        let (fr, fi) = rfft_f64(&seg_buf);
        for f in 0..n_freq {
            z_re[f * n_frames + frame] = fr[f] * scale;
            z_im[f * n_frames + frame] = fi[f] * scale;
        }
    }

    StftOutput {
        freqs,
        times,
        n_freq,
        n_frames,
        z_re,
        z_im,
    }
}

/// Buffers for repeated length-`nfft` inverse real FFTs of `n_freq` bins, bit-identical to
/// `irfft_f64(re, im, Some(nfft))` without its per-call allocations.
struct IrfftScratch {
    zr: Vec<f64>,
    zi: Vec<f64>,
    /// `cos/sin(-pi * k / m)` for `k = 0..m` when the packed half-length path applies.
    wr: Vec<f64>,
    wi: Vec<f64>,
    /// Interleaved time-domain output of the packed half-length path.
    out: Vec<f64>,
}

impl IrfftScratch {
    fn new(n_freq: usize, nfft: usize) -> Self {
        let packed = nfft > 0 && nfft.is_multiple_of(2) && n_freq == nfft / 2 + 1;
        let (len, m, out_len) = if packed {
            (nfft / 2, nfft / 2, nfft)
        } else {
            (if n_freq == 0 { 0 } else { nfft }, 0, 0)
        };
        let step = -std::f64::consts::PI / (m as f64);
        let (wi, wr) = (0..m).map(|k| (step * (k as f64)).sin_cos()).unzip();
        Self {
            zr: vec![0.0; len],
            zi: vec![0.0; len],
            wr,
            wi,
            out: vec![0.0; out_len],
        }
    }

    fn run(&mut self, re: &[f64], im: &[f64]) -> &[f64] {
        let (zr, zi) = (&mut self.zr, &mut self.zi);
        let n = zr.len();
        if !self.out.is_empty() {
            zr[0] = 0.5 * (re[0] + re[n]);
            zi[0] = 0.5 * (re[0] - re[n]);
            for k in 1..n {
                let (xr, xi) = (re[k], im[k]);
                let (xmr, xmi) = (re[n - k], im[n - k]);
                let er = 0.5 * (xr + xmr);
                let ei = 0.5 * (xi - xmi);
                let dr = 0.5 * (xr - xmr);
                let di = 0.5 * (xi + xmi);
                let c = self.wr[k];
                let s = -self.wi[k];
                zr[k] = er - (dr * s + di * c);
                zi[k] = ei + (dr * c - di * s);
            }
            ifft_inplace_f64(zr, zi);
            for ((pair, &r), &i) in self
                .out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&*zr)
                .zip(&*zi)
            {
                *pair = [r, i];
            }
            return &self.out;
        }
        // Odd or mismatched lengths: rebuild the full Hermitian spectrum.
        let limit = re.len().min(n);
        zr[..limit].copy_from_slice(&re[..limit]);
        zi[..limit].copy_from_slice(&im[..limit]);
        for k in limit..n {
            let src = n - k;
            (zr[k], zi[k]) = if src < re.len() {
                (re[src], -im[src])
            } else {
                (0.0, 0.0)
            };
        }
        ifft_inplace_f64(zr, zi);
        &self.zr
    }
}

/// Inverse Short-Time Fourier Transform (`scipy.signal.istft`, one-sided real).
/// Input `(z_re, z_im)` is row-major `[n_freq, n_frames]` matching `StftOutput`.
#[allow(clippy::too_many_arguments)]
pub fn istft_f64(
    z_re: &[f64],
    z_im: &[f64],
    n_freq: usize,
    n_frames: usize,
    fs: f64,
    window: WindowType,
    nperseg: Option<usize>,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    boundary: bool,
) -> (Vec<f64>, Vec<f64>) {
    let nperseg = nperseg.unwrap_or(2 * (n_freq - 1));
    let noverlap = noverlap.unwrap_or(nperseg / 2);
    let nfft = nfft.unwrap_or(nperseg).max(nperseg);
    let step = nperseg - noverlap;

    let win = get_window(window, nperseg, true);
    let win_sum: f64 = win.iter().sum();
    let out_len = nperseg + n_frames.saturating_sub(1) * step;
    let mut x = vec![0.0_f64; out_len];
    let mut norm = vec![0.0_f64; out_len];

    let mut col_r = vec![0.0_f64; n_freq];
    let mut col_i = vec![0.0_f64; n_freq];
    let mut irfft = IrfftScratch::new(n_freq, nfft);

    for frame in 0..n_frames {
        for f in 0..n_freq {
            col_r[f] = z_re[f * n_frames + frame] * win_sum;
            col_i[f] = z_im[f * n_frames + frame] * win_sum;
        }
        let td = irfft.run(&col_r, &col_i);
        let start = frame * step;
        window_accum_f64(&td[..nperseg], &win, &mut x[start..start + nperseg]);
        gradmag_sq_accum_f64(&win, &mut norm[start..start + nperseg]);
    }

    for i in 0..out_len {
        if norm[i] > 1e-10 {
            x[i] /= norm[i];
        }
    }

    let trimmed = if boundary && out_len >= nperseg {
        let pad = nperseg / 2;
        x[pad..out_len - pad].to_vec()
    } else {
        x
    };
    let times: Vec<f64> = (0..trimmed.len()).map(|i| (i as f64) / fs).collect();
    (times, trimmed)
}

// ============================================================================
// Peak finding & prominences (`find_peaks_f64`, `peak_prominences_f64`)
// ============================================================================

/// Configuration options for `find_peaks_f64` (matching `scipy.signal.find_peaks`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FindPeaksOptions {
    pub height_min: Option<f64>,
    pub height_max: Option<f64>,
    pub threshold_min: Option<f64>,
    pub threshold_max: Option<f64>,
    pub distance: Option<usize>,
    pub prominence_min: Option<f64>,
    pub prominence_max: Option<f64>,
    pub wlen: Option<usize>,
}

/// Output of `peak_prominences_f64`.
#[derive(Debug, Clone)]
pub struct PeakProminences {
    pub prominences: Vec<f64>,
    pub left_bases: Vec<usize>,
    pub right_bases: Vec<usize>,
}

/// Compute exact peak prominences and left/right bases (`scipy.signal.peak_prominences`).
pub fn peak_prominences_f64(x: &[f64], peaks: &[usize], wlen: Option<usize>) -> PeakProminences {
    let n = x.len();
    let mut prominences = Vec::with_capacity(peaks.len());
    let mut left_bases = Vec::with_capacity(peaks.len());
    let mut right_bases = Vec::with_capacity(peaks.len());
    let half_w = wlen.map(|w| w / 2);

    for &peak in peaks {
        let h = x[peak];
        let i_min = half_w.map_or(0, |hw| peak.saturating_sub(hw));
        let i_max = half_w.map_or(n - 1, |hw| (peak + hw).min(n - 1));

        // Walk left until finding a strictly higher sample or boundary
        let mut i = peak;
        let mut left_min = h;
        let mut left_base = peak;
        while i > i_min {
            i -= 1;
            let v = x[i];
            if v > h {
                break;
            }
            if v < left_min {
                left_min = v;
                left_base = i;
            }
        }

        // Walk right until finding a strictly higher sample or boundary
        let mut j = peak;
        let mut right_min = h;
        let mut right_base = peak;
        while j < i_max {
            j += 1;
            let v = x[j];
            if v > h {
                break;
            }
            if v < right_min {
                right_min = v;
                right_base = j;
            }
        }

        let ref_level = left_min.max(right_min);
        prominences.push(h - ref_level);
        left_bases.push(left_base);
        right_bases.push(right_base);
    }

    PeakProminences {
        prominences,
        left_bases,
        right_bases,
    }
}

/// Find local maxima in a 1D signal with exact SciPy plateau, height, threshold,
/// priority-ordered distance, and prominence filtering (`scipy.signal.find_peaks`).
pub fn find_peaks_f64(x: &[f64], opts: FindPeaksOptions) -> Vec<usize> {
    let n = x.len();
    if n < 3 {
        return Vec::new();
    }

    // Step 1: exact SciPy `_local_maxima_1d` (handles flat plateaus via midpoint `(left + right) / 2`)
    let mut peaks = Vec::new();
    let mut i = 1usize;
    let i_max = n - 1;
    while i < i_max {
        if x[i - 1] < x[i] {
            let mut i_ahead = i + 1;
            while i_ahead < i_max && x[i_ahead] == x[i] {
                i_ahead += 1;
            }
            if x[i_ahead] < x[i] {
                let left = i;
                let right = i_ahead - 1;
                peaks.push((left + right) / 2);
                i = i_ahead;
                continue;
            }
        }
        i += 1;
    }

    // Step 2: height filter
    if opts.height_min.is_some() || opts.height_max.is_some() {
        let hmin = opts.height_min.unwrap_or(f64::NEG_INFINITY);
        let hmax = opts.height_max.unwrap_or(f64::INFINITY);
        peaks.retain(|&p| {
            let v = x[p];
            v >= hmin && v <= hmax
        });
    }

    // Step 3: threshold filter (vertical distance to immediate neighbors)
    if opts.threshold_min.is_some() || opts.threshold_max.is_some() {
        let tmin = opts.threshold_min.unwrap_or(f64::NEG_INFINITY);
        let tmax = opts.threshold_max.unwrap_or(f64::INFINITY);
        peaks.retain(|&p| {
            let dl = x[p] - x[p - 1];
            let dr = x[p] - x[p + 1];
            let lo = dl.min(dr);
            let hi = dl.max(dr);
            lo >= tmin && hi <= tmax
        });
    }

    // Step 4: distance filter (exact SciPy `_select_by_peak_distance`: highest priority first)
    if let Some(dist) = opts.distance
        && dist > 1
        && peaks.len() > 1
    {
        let m = peaks.len();
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| x[peaks[b]].total_cmp(&x[peaks[a]]).then_with(|| b.cmp(&a)));
        let mut keep = vec![true; m];
        for &idx in &order {
            if !keep[idx] {
                continue;
            }
            let p_pos = peaks[idx];
            // Suppress neighbors within `< dist` on the left
            let mut k = idx;
            while k > 0 {
                k -= 1;
                if p_pos - peaks[k] < dist {
                    keep[k] = false;
                } else {
                    break;
                }
            }
            // Suppress neighbors within `< dist` on the right
            let mut k = idx + 1;
            while k < m {
                if peaks[k] - p_pos < dist {
                    keep[k] = false;
                } else {
                    break;
                }
                k += 1;
            }
        }
        let mut filtered = Vec::with_capacity(m);
        for (idx, &p) in peaks.iter().enumerate() {
            if keep[idx] {
                filtered.push(p);
            }
        }
        peaks = filtered;
    }

    // Step 5: prominence filter
    if opts.prominence_min.is_some() || opts.prominence_max.is_some() {
        let pmin = opts.prominence_min.unwrap_or(f64::NEG_INFINITY);
        let pmax = opts.prominence_max.unwrap_or(f64::INFINITY);
        let pr = peak_prominences_f64(x, &peaks, opts.wlen);
        let mut filtered = Vec::with_capacity(peaks.len());
        for (idx, &p) in peaks.iter().enumerate() {
            let v = pr.prominences[idx];
            if v >= pmin && v <= pmax {
                filtered.push(p);
            }
        }
        peaks = filtered;
    }

    peaks
}

// ============================================================================
// Lomb-Scargle periodogram (`lombscargle_f64`)
// ============================================================================

/// Check whether `freqs` is uniformly spaced (`freqs[j] ≈ freqs[0] + j * df`).
fn uniform_freq_step(freqs: &[f64]) -> Option<f64> {
    if freqs.len() < 4 {
        return None;
    }
    let df = freqs[1] - freqs[0];
    let tol = 1e-11 * df.abs().max(freqs[0].abs()).max(1.0);
    for (j, &f) in freqs.iter().enumerate().skip(2) {
        let expected = freqs[0] + (j as f64) * df;
        if (f - expected).abs() > tol {
            return None;
        }
    }
    Some(df)
}

#[inline]
fn lombscargle_from_sums(yc: f64, ys: f64, cc: f64, cs: f64, nf: f64, norm: f64) -> f64 {
    // cos(2*w*t) = 2*c^2 - 1, sin(2*w*t) = 2*c*s
    let c2 = 2.0 * cc - nf;
    let s2 = 2.0 * cs;
    let tau = 0.5 * s2.atan2(c2);
    let (st, ct) = tau.sin_cos();
    let yc_t = yc * ct + ys * st;
    let ys_t = ys * ct - yc * st;
    let ss = nf - cc;
    let cc_t = cc * ct * ct + 2.0 * cs * ct * st + ss * st * st;
    let ss_t = ss * ct * ct - 2.0 * cs * ct * st + cc * st * st;
    let p = 0.5 * ((yc_t * yc_t) / cc_t + (ys_t * ys_t) / ss_t);
    p * norm
}

/// Compute the Lomb-Scargle periodogram (`scipy.signal.lombscargle`).
///
/// On uniform frequency grids, uses our proved AVX2 `lombscargle_step_f64` fused trig recurrence
/// and 4-way dot accumulator with periodic trig refresh every 64 steps (`< 1e-13` error).
pub fn lombscargle_f64(
    t: &[f64],
    y: &[f64],
    freqs: &[f64],
    precenter: bool,
    normalize: bool,
) -> Vec<f64> {
    let n = t.len();
    assert_eq!(y.len(), n);
    let m = freqs.len();
    if n == 0 || m == 0 {
        return vec![0.0; m];
    }

    let nf = n as f64;
    let y_mean = if precenter {
        y.iter().sum::<f64>() / nf
    } else {
        0.0
    };
    let y_work: Vec<f64> = if precenter {
        y.iter().map(|&v| v - y_mean).collect()
    } else {
        y.to_vec()
    };
    let norm = if normalize {
        let yy: f64 = y_work.iter().map(|&v| v * v).sum();
        if yy == 0.0 { 0.0 } else { 2.0 / yy }
    } else {
        1.0
    };

    if let Some(df) = uniform_freq_step(freqs) {
        let nb = n.div_ceil(4);
        let mut y_blk = vec![[0.0_f64; 4]; nb];
        let mut dc_blk = vec![[1.0_f64; 4]; nb];
        let mut ds_blk = vec![[0.0_f64; 4]; nb];
        for i in 0..n {
            y_blk[i / 4][i % 4] = y_work[i];
            let (s, c) = (df * t[i]).sin_cos();
            dc_blk[i / 4][i % 4] = c;
            ds_blk[i / 4][i % 4] = s;
        }
        let mut c_cur = vec![[0.0_f64; 4]; nb];
        let mut s_cur = vec![[0.0_f64; 4]; nb];
        let mut c_nxt = vec![[0.0_f64; 4]; nb];
        let mut s_nxt = vec![[0.0_f64; 4]; nb];
        let mut out = Vec::with_capacity(m);

        for (j, &w) in freqs.iter().enumerate() {
            if j % 64 == 0 {
                for b in 0..nb {
                    c_cur[b] = [0.0; 4];
                    s_cur[b] = [0.0; 4];
                }
                for i in 0..n {
                    let (s, c) = (w * t[i]).sin_cos();
                    c_cur[i / 4][i % 4] = c;
                    s_cur[i / 4][i % 4] = s;
                }
            }
            let mut acc = [[0.0_f64; 4]; 4];
            lombscargle_step_f64(
                &y_blk, &c_cur, &s_cur, &dc_blk, &ds_blk, &mut c_nxt, &mut s_nxt, &mut acc,
            );
            let yc = acc[0][0] + acc[0][1] + acc[0][2] + acc[0][3];
            let ys = acc[1][0] + acc[1][1] + acc[1][2] + acc[1][3];
            let cc = acc[2][0] + acc[2][1] + acc[2][2] + acc[2][3];
            let cs = acc[3][0] + acc[3][1] + acc[3][2] + acc[3][3];
            out.push(lombscargle_from_sums(yc, ys, cc, cs, nf, norm));
            std::mem::swap(&mut c_cur, &mut c_nxt);
            std::mem::swap(&mut s_cur, &mut s_nxt);
        }
        return out;
    }

    // General non-uniform frequency grid fallback
    let mut out = Vec::with_capacity(m);
    for &w in freqs {
        let (mut yc, mut ys, mut cc, mut cs) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let (s, c) = (w * t[i]).sin_cos();
            let yi = y_work[i];
            yc += yi * c;
            ys += yi * s;
            cc += c * c;
            cs += c * s;
        }
        out.push(lombscargle_from_sums(yc, ys, cc, cs, nf, norm));
    }
    out
}

/// Compute a spectrogram with consecutive Fourier transforms (`scipy.signal.spectrogram`, one-sided).
/// Returns `(freqs, times, n_freq, n_frames, sxx_row_major)`.
#[allow(clippy::too_many_arguments)]
pub fn spectrogram_f64(
    x: &[f64],
    fs: f64,
    window: WindowType,
    nperseg: usize,
    noverlap: Option<usize>,
    nfft: Option<usize>,
    detrend: DetrendType,
    scaling: SpectralScaling,
) -> (Vec<f64>, Vec<f64>, usize, usize, Vec<f64>) {
    let n = x.len();
    let nperseg = nperseg.min(n).max(1);
    let noverlap = noverlap.unwrap_or(nperseg / 8);
    assert!(noverlap < nperseg, "noverlap must be < nperseg");
    let step = nperseg - noverlap;
    let nfft = nfft.unwrap_or(nperseg).max(nperseg);

    let win = get_window(window, nperseg, true);
    let scale = spectral_scale_factor(&win, fs, scaling);
    let n_freq = nfft / 2 + 1;
    let n_frames = if n >= nperseg {
        (n - nperseg) / step + 1
    } else {
        0
    };

    let freqs = rfftfreq(nfft, 1.0 / fs);
    let times: Vec<f64> = (0..n_frames)
        .map(|k| ((k * step) as f64 + 0.5 * (nperseg as f64)) / fs)
        .collect();
    let mut sxx = vec![0.0_f64; n_freq * n_frames];
    let mut seg_buf = vec![0.0_f64; nfft];
    let mut col_psd = vec![0.0_f64; n_freq];
    let last_double = if nfft.is_multiple_of(2) {
        n_freq.saturating_sub(1)
    } else {
        n_freq
    };

    for frame in 0..n_frames {
        let start = frame * step;
        detrend_and_window_into(&x[start..start + nperseg], &win, detrend, &mut seg_buf);
        let (fr, fi) = rfft_f64(&seg_buf);
        col_psd.fill(0.0);
        psd_accum_f64(&fr, &fi, &mut col_psd);
        for f in 0..n_freq {
            let factor = if f > 0 && f < last_double { 2.0 } else { 1.0 };
            sxx[f * n_frames + frame] = col_psd[f] * factor * scale;
        }
    }
    (freqs, times, n_freq, n_frames, sxx)
}
