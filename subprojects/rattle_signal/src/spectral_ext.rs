//! `scipy.signal.ShortTimeFFT`, dual windows, COLA/NOLA checks, vector strength, peak widths,
//! relative extrema and CWT peak finding, matching SciPy 1.18.1 (pure Rust, zero external crates).

use std::f64::consts::PI;

use crate::dsp::ConvMode;
use crate::fft::{
    fft_into_f64, fftfreq, fftshift, ifft_inplace_f64, irfft_f64, rfft_f64, rfftfreq,
};
use crate::rattle_ffi::{psd_accum_f64, window_accum_f64, window_mul_f64};
use crate::spectral::{PeakProminences, StftOutput, fftconvolve_1d_f64, peak_prominences_f64};

/// `numpy.finfo(float64).resolution`, the threshold SciPy uses for numerical singularity.
const RESOLUTION: f64 = 1e-15;

// ============================================================================
// ShortTimeFFT
// ============================================================================

/// Frequency layout of a [`ShortTimeFFT`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StftFftMode {
    /// Non-negative frequencies only (`mfft / 2 + 1` bins).
    Onesided,
    /// All `mfft` bins in FFT order: non-negative frequencies, then negative ones.
    Twosided,
    /// All `mfft` bins with zero frequency in the center.
    Centered,
}

/// Window scaling of a [`ShortTimeFFT`] (SciPy's `scale_to`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StftScaling {
    /// Use the window as given.
    None,
    /// Each STFT value is an amplitude: the window is scaled to unit sum.
    Magnitude,
    /// Each squared STFT value is a power spectral density.
    Psd,
}

/// Parametrized discrete short-time Fourier transform and its inverse, mirroring
/// `scipy.signal.ShortTimeFFT` for real windows and signals with zero padding and
/// `phase_shift=0`.
///
/// Slice `p` is centered on sample `p * hop`. The first slices are centered before the signal
/// starts, so every sample is covered by as many slices as the window overlap allows.
#[derive(Debug, Clone)]
pub struct ShortTimeFFT {
    win: Vec<f64>,
    dual: Option<Vec<f64>>,
    hop: usize,
    fs: f64,
    fft_mode: StftFftMode,
    mfft: usize,
    /// Index of the first slice (zero or negative).
    p_min: isize,
}

impl ShortTimeFFT {
    /// Create a transform for window `win` advanced by `hop` samples at sampling rate `fs`.
    ///
    /// `mfft` is the FFT length and defaults to the window length; longer values zero-pad.
    /// `dual_win` is the synthesis window for [`istft`](Self::istft) and defaults to the canonical
    /// dual. `scaling` is applied to `win`, and its inverse to `dual_win`.
    ///
    /// # Panics
    /// If `win` is empty, a window has a non-finite entry, `hop` is zero, `fs` is not positive,
    /// `mfft` is shorter than the window, or `dual_win` has a different length than `win`.
    pub fn new(
        mut win: Vec<f64>,
        hop: usize,
        fs: f64,
        fft_mode: StftFftMode,
        mfft: Option<usize>,
        mut dual_win: Option<Vec<f64>>,
        scaling: StftScaling,
    ) -> Self {
        assert!(!win.is_empty(), "win must not be empty");
        assert!(win.iter().all(|v| v.is_finite()), "win must be finite");
        assert!(hop >= 1, "hop must be at least 1");
        assert!(fs > 0.0, "fs must be positive");
        let mfft = mfft.unwrap_or(win.len());
        assert!(mfft >= win.len(), "mfft must be at least the window length");
        if let Some(dual) = &dual_win {
            assert_eq!(dual.len(), win.len(), "dual_win must be as long as win");
            assert!(
                dual.iter().all(|v| v.is_finite()),
                "dual_win must be finite"
            );
        }

        let factor = match scaling {
            StftScaling::None => None,
            StftScaling::Magnitude => Some(1.0 / win.iter().sum::<f64>().abs()),
            StftScaling::Psd => {
                let energy: f64 = win.iter().map(|w| w * w).sum();
                Some(1.0 / (energy / (1.0 / fs)).sqrt())
            }
        };
        if let Some(factor) = factor {
            win.iter_mut().for_each(|w| *w *= factor);
            if let Some(dual) = &mut dual_win {
                dual.iter_mut().for_each(|w| *w /= factor);
            }
        }

        let p_min = first_slice(&win, hop);
        Self {
            dual: dual_win.or_else(|| canonical_dual(&win, hop)),
            win,
            hop,
            fs,
            fft_mode,
            mfft,
            p_min,
        }
    }

    /// Frequency of each STFT row.
    pub fn f(&self) -> Vec<f64> {
        let period = 1.0 / self.fs;
        match self.fft_mode {
            StftFftMode::Onesided => rfftfreq(self.mfft, period),
            StftFftMode::Twosided => fftfreq(self.mfft, period),
            StftFftMode::Centered => fftshift(&fftfreq(self.mfft, period)),
        }
    }

    /// Center time of each STFT column for a signal of `n` samples.
    ///
    /// # Panics
    /// If `n` is less than half the window length (rounded up).
    pub fn t(&self, n: usize) -> Vec<f64> {
        let delta = 1.0 / self.fs * self.hop as f64;
        (self.p_min..self.p_max(n))
            .map(|p| p as f64 * delta)
            .collect()
    }

    /// The synthesis window: the one passed to [`new`](Self::new), or else the canonical dual.
    ///
    /// # Panics
    /// If the transform is not [`invertible`](Self::invertible).
    pub fn dual_win(&self) -> &[f64] {
        self.dual
            .as_deref()
            .expect("short-time Fourier transform is not invertible")
    }

    /// Whether a synthesis window exists, so that [`istft`](Self::istft) can be used.
    pub fn invertible(&self) -> bool {
        self.dual.is_some()
    }

    /// Short-time Fourier transform of `x`, as row-major `[n_freq, n_frames]` split-complex data.
    ///
    /// # Panics
    /// If `x` is shorter than half the window length (rounded up).
    pub fn stft(&self, x: &[f64]) -> StftOutput {
        let times = self.t(x.len());
        let n_freq = self.f_pts();
        let n_frames = times.len();
        let mut z_re = vec![0.0_f64; n_freq * n_frames];
        let mut z_im = vec![0.0_f64; n_freq * n_frames];
        self.for_each_slice(x, n_frames, |p, re, im| {
            for row in 0..n_freq {
                let bin = self.fft_bin(row);
                z_re[row * n_frames + p] = re[bin];
                z_im[row * n_frames + p] = im[bin];
            }
        });
        StftOutput {
            freqs: self.f(),
            times,
            n_freq,
            n_frames,
            z_re,
            z_im,
        }
    }

    /// Squared magnitude of the STFT of `x`, as row-major `[n_freq, n_frames]` data.
    ///
    /// # Panics
    /// If `x` is shorter than half the window length (rounded up).
    pub fn spectrogram(&self, x: &[f64]) -> Vec<f64> {
        let n_freq = self.f_pts();
        let n_frames = (self.p_max(x.len()) - self.p_min) as usize;
        let mut out = vec![0.0_f64; n_freq * n_frames];
        let mut power = vec![0.0_f64; n_freq];
        self.for_each_slice(x, n_frames, |p, re, im| {
            power.fill(0.0);
            psd_accum_f64(re, im, &mut power);
            for row in 0..n_freq {
                out[row * n_frames + p] = power[self.fft_bin(row)];
            }
        });
        out
    }

    /// Inverse STFT over the sample range `k0..k1` of row-major `[n_freq, n_frames]` data.
    ///
    /// `k1 = None` runs to the end of the last slice, which is usually past the end of the
    /// original signal; pass `Some(n)` to recover `n` samples. For the two-sided modes, where
    /// SciPy returns a complex array, this returns its real part.
    ///
    /// # Panics
    /// If the transform is not invertible, the dimensions do not match this transform, there are
    /// too few slices, or `k0..k1` is out of range or shorter than half the window.
    pub fn istft(
        &self,
        s_re: &[f64],
        s_im: &[f64],
        n_freq: usize,
        n_frames: usize,
        k0: usize,
        k1: Option<usize>,
    ) -> Vec<f64> {
        let dual = self.dual_win();
        let m = self.win.len();
        let half = m - m / 2;
        assert_eq!(n_freq, self.f_pts(), "n_freq must match the transform");
        assert_eq!(s_re.len(), n_freq * n_frames);
        assert_eq!(s_im.len(), n_freq * n_frames);
        assert!(
            n_frames as isize >= self.p_max(half) - self.p_min,
            "too few slices for this window"
        );
        let q_max = n_frames as isize + self.p_min;
        let k_max = ((q_max - 1) * self.hop as isize + half as isize) as usize;
        let k1 = k1.unwrap_or(k_max);
        assert!(k0 < k1 && k1 <= k_max, "need k0 < k1 <= {k_max}");
        assert!(
            k1 - k0 >= half,
            "k1 - k0 must be at least half the window length"
        );

        let first = (k0 / self.hop) as isize + self.p_min;
        let last = self.p_max(k1).min(q_max);
        let mut x = vec![0.0_f64; k1 - k0];

        let shift = self.roll();
        let mut re = vec![0.0_f64; n_freq];
        let mut im = vec![0.0_f64; n_freq];
        let mut seg = vec![0.0_f64; m];
        for q in first..last {
            let col = (q - self.p_min) as usize;
            for row in 0..n_freq {
                let bin = self.fft_bin(row);
                re[bin] = s_re[row * n_frames + col];
                im[bin] = s_im[row * n_frames + col];
            }
            let time;
            let frame: &[f64] = if self.fft_mode == StftFftMode::Onesided {
                time = irfft_f64(&re, &im, Some(self.mfft));
                &time
            } else {
                ifft_inplace_f64(&mut re, &mut im);
                &re
            };
            seg[..shift].copy_from_slice(&frame[self.mfft - shift..]);
            seg[shift..].copy_from_slice(&frame[..m - shift]);

            // Overlap-add the part of the slice that falls inside `k0..k1`.
            let offset = q * self.hop as isize - (m / 2) as isize - k0 as isize;
            let begin = offset.max(0) as usize;
            let end = (offset + m as isize).clamp(0, x.len() as isize) as usize;
            if begin < end {
                let skip = (begin as isize - offset) as usize;
                let len = end - begin;
                window_accum_f64(
                    &seg[skip..skip + len],
                    &dual[skip..skip + len],
                    &mut x[begin..end],
                );
            }
        }
        x
    }

    fn f_pts(&self) -> usize {
        match self.fft_mode {
            StftFftMode::Onesided => self.mfft / 2 + 1,
            StftFftMode::Twosided | StftFftMode::Centered => self.mfft,
        }
    }

    /// FFT bin stored in STFT row `row`.
    fn fft_bin(&self, row: usize) -> usize {
        match self.fft_mode {
            StftFftMode::Onesided | StftFftMode::Twosided => row,
            StftFftMode::Centered => (row + self.mfft.div_ceil(2)) % self.mfft,
        }
    }

    /// Circular shift that puts the window center at FFT index zero, so that phases refer to the
    /// slice center.
    fn roll(&self) -> usize {
        self.win.len() / 2
    }

    /// One past the last slice that overlaps a signal of `n` samples (SciPy's `p_max`).
    fn p_max(&self, n: usize) -> isize {
        let m = self.win.len();
        assert!(
            n >= m - m / 2,
            "signal must be at least half the window length"
        );
        let mut q = n / self.hop;
        loop {
            // Slice `q + 1` starts at sample `next`. Stop if it misses the signal, or touches it
            // only where the window is zero.
            let next = ((q + 1) * self.hop) as isize - (m / 2) as isize;
            let overlap = n as isize - next;
            if overlap <= 0
                || self.win[..m.min(overlap as usize)]
                    .iter()
                    .all(|&w| w * w == 0.0)
            {
                return q as isize + 1;
            }
            q += 1;
        }
    }

    /// Transform every slice of `x`, passing the slice number and its spectrum in FFT order.
    fn for_each_slice(
        &self,
        x: &[f64],
        n_frames: usize,
        mut sink: impl FnMut(usize, &[f64], &[f64]),
    ) {
        let m = self.win.len();
        let shift = self.roll();
        let mut padded = vec![0.0_f64; m];
        let mut weighted = vec![0.0_f64; m];
        let mut frame = vec![0.0_f64; self.mfft];
        let onesided = self.fft_mode == StftFftMode::Onesided;
        let spectrum_len = if onesided { 0 } else { self.mfft };
        let zeros = vec![0.0_f64; spectrum_len];
        let mut re = vec![0.0_f64; spectrum_len];
        let mut im = vec![0.0_f64; spectrum_len];
        for p in 0..n_frames {
            let start = (p as isize + self.p_min) * self.hop as isize - (m / 2) as isize;
            let end = start + m as isize;
            let seg = if start >= 0 && end <= x.len() as isize {
                &x[start as usize..end as usize]
            } else {
                let lo = start.max(0);
                let hi = end.min(x.len() as isize);
                padded.fill(0.0);
                if lo < hi {
                    padded[(lo - start) as usize..(hi - start) as usize]
                        .copy_from_slice(&x[lo as usize..hi as usize]);
                }
                &padded
            };
            window_mul_f64(seg, &self.win, &mut weighted);
            // The samples in between stay zero when `mfft` exceeds the window length.
            frame[..m - shift].copy_from_slice(&weighted[shift..]);
            frame[self.mfft - shift..].copy_from_slice(&weighted[..shift]);
            if onesided {
                let (re, im) = rfft_f64(&frame);
                sink(p, &re, &im);
            } else {
                fft_into_f64(&frame, &zeros, &mut re, &mut im);
                sink(p, &re, &im);
            }
        }
    }
}

/// Index of the first slice that overlaps the signal (SciPy's `p_min`).
fn first_slice(win: &[f64], hop: usize) -> isize {
    let m = win.len();
    let mut p = 0;
    loop {
        // Slice `-(p + 1)` starts `lead` samples before the signal. SciPy tests the last `lead`
        // window samples here, and its slice numbering depends on that choice.
        let lead = m / 2 + (p + 1) * hop;
        if lead >= m || win[m - lead..].iter().all(|&w| w * w == 0.0) {
            return -(p as isize);
        }
        p += 1;
    }
}

/// Fold `values` into `hop` bins: the sum over all shifts by multiples of `hop`.
fn overlap_sums(values: impl Iterator<Item = f64>, hop: usize) -> Vec<f64> {
    let mut sums = vec![0.0_f64; hop];
    for (i, v) in values.enumerate() {
        sums[i % hop] += v;
    }
    sums
}

/// Canonical dual window, or `None` if the STFT with this window and hop is not invertible.
fn canonical_dual(win: &[f64], hop: usize) -> Option<Vec<f64>> {
    if hop > win.len() {
        return None;
    }
    let energy = overlap_sums(win.iter().map(|w| w * w), hop);
    let peak = energy.iter().copied().fold(0.0, f64::max);
    if peak == 0.0 || energy.iter().any(|&e| e < RESOLUTION * peak) {
        return None;
    }
    Some(
        win.iter()
            .enumerate()
            .map(|(i, w)| w / energy[i % hop])
            .collect(),
    )
}

/// Dual window closest to a scaled `desired_dual` in the least-squares sense
/// (`scipy.signal.closest_STFT_dual_window` with `scaled=True`).
///
/// Returns the dual window and the scaling factor `alpha`, which minimize
/// `|dual - alpha * desired_dual|`. `desired_dual` defaults to a rectangular window.
///
/// # Panics
/// If the windows differ in length or have non-finite entries, `hop` is not in `1..=win.len()`,
/// the STFT is not invertible, or the scaling factor is numerically undefined.
pub fn closest_stft_dual_window(
    win: &[f64],
    hop: usize,
    desired_dual: Option<&[f64]>,
) -> (Vec<f64>, f64) {
    let ones;
    let desired = match desired_dual {
        Some(desired) => desired,
        None => {
            ones = vec![1.0; win.len()];
            &ones
        }
    };
    assert_eq!(
        win.len(),
        desired.len(),
        "win and desired_dual must have equal length"
    );
    assert!(
        win.iter().chain(desired).all(|v| v.is_finite()),
        "windows must be finite"
    );
    assert!(
        1 <= hop && hop <= win.len(),
        "hop must be between 1 and the window length"
    );
    let canonical =
        canonical_dual(win, hop).expect("short-time Fourier transform is not invertible");
    let overlap = overlap_sums(win.iter().zip(desired).map(|(w, d)| w * d), hop);
    let projected: Vec<f64> = canonical
        .iter()
        .enumerate()
        .map(|(i, w)| w * overlap[i % hop])
        .collect();
    let numerator: f64 = projected.iter().zip(&canonical).map(|(q, w)| q * w).sum();
    let denominator: f64 = projected.iter().map(|q| q * q).sum();
    assert!(
        numerator.abs() > 0.0 && denominator > RESOLUTION,
        "scaling factor of the closest dual window is numerically unstable"
    );
    let alpha = numerator / denominator;
    let dual = canonical
        .iter()
        .zip(desired)
        .zip(&projected)
        .map(|((w, d), q)| w + alpha * (d - q))
        .collect();
    (dual, alpha)
}

// ============================================================================
// COLA / NOLA checks and vector strength
// ============================================================================

/// Validate the arguments of the overlap-add checks and return the step between segments.
fn overlap_step(window: &[f64], nperseg: usize, noverlap: usize) -> usize {
    assert!(nperseg >= 1, "nperseg must be a positive integer");
    assert!(noverlap < nperseg, "noverlap must be less than nperseg");
    assert_eq!(window.len(), nperseg, "window must have length nperseg");
    nperseg - noverlap
}

/// Whether the window satisfies the constant overlap-add constraint (`scipy.signal.check_COLA`).
///
/// # Panics
/// If `window.len() != nperseg` or `noverlap >= nperseg`.
pub fn check_cola(window: &[f64], nperseg: usize, noverlap: usize, tol: f64) -> bool {
    let step = overlap_step(window, nperseg, noverlap);
    let sums = overlap_sums(window.iter().copied(), step);
    let mut sorted = sums.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if step.is_multiple_of(2) {
        (sorted[step / 2 - 1] + sorted[step / 2]) / 2.0
    } else {
        sorted[step / 2]
    };
    sums.iter().all(|s| (s - median).abs() < tol)
}

/// Whether the window satisfies the nonzero overlap-add constraint (`scipy.signal.check_NOLA`),
/// which is what STFT invertibility needs.
///
/// # Panics
/// If `window.len() != nperseg` or `noverlap >= nperseg`.
pub fn check_nola(window: &[f64], nperseg: usize, noverlap: usize, tol: f64) -> bool {
    let step = overlap_step(window, nperseg, noverlap);
    overlap_sums(window.iter().map(|w| w * w), step)
        .iter()
        .all(|&s| s > tol)
}

/// Strength (`0..=1`) and phase in radians of the synchronization of `events` to `period`
/// (`scipy.signal.vectorstrength`).
///
/// # Panics
/// If `period` is not positive.
pub fn vectorstrength(events: &[f64], period: f64) -> (f64, f64) {
    assert!(period > 0.0, "period must be positive");
    let omega = 2.0 * (PI / period);
    let (mut re, mut im) = (0.0_f64, 0.0_f64);
    for &event in events {
        let (s, c) = (omega * event).sin_cos();
        re += c;
        im += s;
    }
    let n = events.len() as f64;
    let (re, im) = (re / n, im / n);
    (re.hypot(im), im.atan2(re))
}

// ============================================================================
// Peak widths and relative extrema
// ============================================================================

/// Output of [`peak_widths_f64`]. Positions are fractional sample indices.
#[derive(Debug, Clone, PartialEq)]
pub struct PeakWidths {
    pub widths: Vec<f64>,
    /// Height at which each width was measured.
    pub width_heights: Vec<f64>,
    /// Left intersection of the peak with that height.
    pub left_ips: Vec<f64>,
    /// Right intersection of the peak with that height.
    pub right_ips: Vec<f64>,
}

/// Width of each peak at a height of `rel_height` times its prominence below its summit
/// (`scipy.signal.peak_widths`). Prominences are computed over the whole signal if not given.
///
/// # Panics
/// If `rel_height` is negative, or if a peak or the prominence data are inconsistent with `x`.
pub fn peak_widths_f64(
    x: &[f64],
    peaks: &[usize],
    rel_height: f64,
    prominence_data: Option<&PeakProminences>,
) -> PeakWidths {
    assert!(rel_height >= 0.0, "rel_height must be non-negative");
    let computed;
    let data = match prominence_data {
        Some(data) => data,
        None => {
            computed = peak_prominences_f64(x, peaks, None);
            &computed
        }
    };
    assert!(
        data.prominences.len() == peaks.len()
            && data.left_bases.len() == peaks.len()
            && data.right_bases.len() == peaks.len(),
        "prominence data must have one entry per peak"
    );

    let mut out = PeakWidths {
        widths: Vec::with_capacity(peaks.len()),
        width_heights: Vec::with_capacity(peaks.len()),
        left_ips: Vec::with_capacity(peaks.len()),
        right_ips: Vec::with_capacity(peaks.len()),
    };
    for (p, &peak) in peaks.iter().enumerate() {
        let (lo, hi) = (data.left_bases[p], data.right_bases[p]);
        assert!(
            lo <= peak && peak <= hi && hi < x.len(),
            "prominence data is invalid for peak {peak}"
        );
        let height = x[peak] - data.prominences[p] * rel_height;

        let mut i = peak;
        while lo < i && height < x[i] {
            i -= 1;
        }
        let mut left = i as f64;
        if x[i] < height {
            left += (height - x[i]) / (x[i + 1] - x[i]);
        }

        let mut i = peak;
        while i < hi && height < x[i] {
            i += 1;
        }
        let mut right = i as f64;
        if x[i] < height {
            right -= (height - x[i]) / (x[i - 1] - x[i]);
        }

        out.widths.push(right - left);
        out.width_heights.push(height);
        out.left_ips.push(left);
        out.right_ips.push(right);
    }
    out
}

/// How relative-extrema searches treat neighbors beyond the ends of the data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtremaMode {
    /// Repeat the edge sample, so an edge sample is never a strict extremum.
    Clip,
    /// Treat the data as periodic.
    Wrap,
}

/// Indices of relative minima (`scipy.signal.argrelmin`): samples strictly below their `order`
/// neighbors on each side.
///
/// # Panics
/// If `order` is zero.
pub fn argrelmin_f64(data: &[f64], order: usize, mode: ExtremaMode) -> Vec<usize> {
    argrelextrema_f64(data, |a, b| a < b, order, mode)
}

/// Indices of relative maxima (`scipy.signal.argrelmax`): samples strictly above their `order`
/// neighbors on each side.
///
/// # Panics
/// If `order` is zero.
pub fn argrelmax_f64(data: &[f64], order: usize, mode: ExtremaMode) -> Vec<usize> {
    argrelextrema_f64(data, |a, b| a > b, order, mode)
}

/// Indices of the samples for which `comparator(sample, neighbor)` holds for all `order`
/// neighbors on each side (`scipy.signal.argrelextrema`).
///
/// # Panics
/// If `order` is zero.
pub fn argrelextrema_f64<F: Fn(f64, f64) -> bool>(
    data: &[f64],
    comparator: F,
    order: usize,
    mode: ExtremaMode,
) -> Vec<usize> {
    assert!(order >= 1, "order must be at least 1");
    let n = data.len();
    (0..n)
        .filter(|&i| {
            (1..=order).all(|shift| {
                let (next, prev) = match mode {
                    ExtremaMode::Clip => ((i + shift).min(n - 1), i.saturating_sub(shift)),
                    ExtremaMode::Wrap => ((i + shift) % n, (i + n - shift % n) % n),
                };
                comparator(data[i], data[next]) && comparator(data[i], data[prev])
            })
        })
        .collect()
}

// ============================================================================
// CWT peak finding
// ============================================================================

/// Ricker ("Mexican hat") wavelet of width `a`, centered in `points` samples. A fractional
/// `points` is rounded up for the length but not for the center, as in SciPy.
fn ricker(points: f64, a: f64) -> Vec<f64> {
    let amplitude = 2.0 / ((3.0 * a).sqrt() * PI.powf(0.25));
    let wsq = a * a;
    (0..points.ceil() as usize)
        .map(|i| {
            let v = i as f64 - (points - 1.0) / 2.0;
            let xsq = v * v;
            amplitude * (1.0 - xsq / wsq) * (-xsq / (2.0 * wsq)).exp()
        })
        .collect()
}

/// `scipy.signal.convolve(x, kernel, mode='same')` for a kernel no longer than `x`, using SciPy's
/// operation-count estimate to choose between direct and FFT convolution.
fn convolve_same(x: &[f64], kernel: &[f64]) -> Vec<f64> {
    let (n, k) = (x.len(), kernel.len());
    let full = (n + k - 1) as f64;
    let fft_cost = 3.2646654e-9 * (3.0 * full * full.ln());
    let direct_cost = 2.8478277e-10 * (n * k - k / 2 * k.div_ceil(2)) as f64 - 1e-3;
    if fft_cost < direct_cost {
        return fftconvolve_1d_f64(x, kernel, ConvMode::Same);
    }
    let start = (k - 1) / 2;
    (start..start + n)
        .map(|i| {
            let lo = i.saturating_sub(n - 1);
            let hi = i.min(k - 1);
            (lo..=hi).map(|j| kernel[j] * x[i - j]).sum()
        })
        .collect()
}

/// A chain of CWT maxima linked across scales, from wide to narrow.
struct RidgeLine {
    /// `(row, column)` of each maximum, with rows in descending order.
    points: Vec<(usize, usize)>,
    /// Number of rows since the last maximum was added.
    gap: usize,
}

/// Link the relative maxima of each CWT row into ridge lines (SciPy's `_identify_ridge_lines`).
fn identify_ridge_lines(
    cwt: &[Vec<f64>],
    max_distances: &[f64],
    gap_thresh: f64,
) -> Vec<RidgeLine> {
    let maxima: Vec<Vec<usize>> = cwt
        .iter()
        .map(|row| argrelmax_f64(row, 1, ExtremaMode::Clip))
        .collect();
    let Some(start_row) = maxima.iter().rposition(|m| !m.is_empty()) else {
        return Vec::new();
    };
    let start_line = |row, col| RidgeLine {
        points: vec![(row, col)],
        gap: 0,
    };
    let mut active: Vec<RidgeLine> = maxima[start_row]
        .iter()
        .map(|&col| start_line(start_row, col))
        .collect();
    let mut finished = Vec::new();
    for row in (0..start_row).rev() {
        for line in &mut active {
            line.gap += 1;
        }
        // New maxima are matched against the lines as they were before this row.
        let previous: Vec<usize> = active
            .iter()
            .map(|line| line.points[line.points.len() - 1].1)
            .collect();
        for &col in &maxima[row] {
            let closest = previous
                .iter()
                .enumerate()
                .map(|(i, prev)| (col.abs_diff(*prev), i))
                .min();
            match closest {
                Some((distance, i)) if distance as f64 <= max_distances[row] => {
                    active[i].points.push((row, col));
                    active[i].gap = 0;
                }
                _ => active.push(start_line(row, col)),
            }
        }
        let (kept, ended): (Vec<_>, Vec<_>) = active
            .into_iter()
            .partition(|line| line.gap as f64 <= gap_thresh);
        active = kept;
        finished.extend(ended);
    }
    finished.extend(active);
    finished
}

/// `scipy.stats.scoreatpercentile` with linear interpolation. `sorted` must be non-empty.
fn score_at_percentile(sorted: &[f64], percent: f64) -> f64 {
    let idx = percent / 100.0 * (sorted.len() - 1) as f64;
    let i = idx as usize;
    if i as f64 == idx {
        return sorted[i];
    }
    let (w0, w1) = ((i + 1) as f64 - idx, idx - i as f64);
    (sorted[i] * w0 + sorted[i + 1] * w1) / (w0 + w1)
}

/// Peak positions found by linking maxima of a Ricker-wavelet CWT across `widths`
/// (`scipy.signal.find_peaks_cwt` with its default wavelet, distances, gap and window size).
///
/// `widths` should be ascending. A ridge line is kept if it spans at least a quarter of the
/// widths and its CWT value at the narrowest scale is at least `min_snr` times the noise floor,
/// the `noise_perc` percentile of the surrounding narrowest-scale CWT row.
///
/// # Panics
/// If `widths` is empty or `noise_perc` is not in `0..=100`.
pub fn find_peaks_cwt_f64(
    vector: &[f64],
    widths: &[f64],
    min_snr: f64,
    noise_perc: f64,
) -> Vec<usize> {
    assert!(!widths.is_empty(), "widths must not be empty");
    assert!(
        (0.0..=100.0).contains(&noise_perc),
        "noise_perc must be in 0..=100"
    );
    let n = vector.len();
    if n == 0 {
        return Vec::new();
    }
    let cwt: Vec<Vec<f64>> = widths
        .iter()
        .map(|&width| {
            let mut wavelet = ricker((10.0 * width).min(n as f64), width);
            wavelet.reverse();
            convolve_same(vector, &wavelet)
        })
        .collect();
    let max_distances: Vec<f64> = widths.iter().map(|w| w / 4.0).collect();
    let lines = identify_ridge_lines(&cwt, &max_distances, widths[0].ceil());

    let min_length = widths.len().div_ceil(4);
    let window = n.div_ceil(20);
    let mut sorted = Vec::with_capacity(window + 1);
    let mut peaks: Vec<usize> = lines
        .iter()
        .filter(|line| line.points.len() >= min_length)
        .filter_map(|line| {
            // SciPy sorts each line by row with an unstable sort. When two maxima of the final row
            // joined the same line, this takes the one that joined first.
            let row = line.points[line.points.len() - 1].0;
            let &(_, col) = line.points.iter().find(|point| point.0 == row)?;
            sorted.clear();
            sorted.extend_from_slice(
                &cwt[0][col.saturating_sub(window / 2)..(col + window / 2 + window % 2).min(n)],
            );
            sorted.sort_by(f64::total_cmp);
            let noise = score_at_percentile(&sorted, noise_perc);
            let snr = (cwt[row][col] / noise).abs();
            // Written so that a NaN ratio (zero signal over zero noise) is kept, as in SciPy.
            let too_weak = snr < min_snr;
            (!too_weak).then_some(col)
        })
        .collect();
    peaks.sort_unstable();
    peaks
}
