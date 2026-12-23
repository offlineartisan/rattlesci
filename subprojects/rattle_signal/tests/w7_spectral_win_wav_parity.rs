//! Frozen SciPy 1.18.1 oracle parity tests for `spectral_ext`, `windows_ext`, `waveforms` and
//! `wavfile`.
//!
//! Each `oracle/w7_spec_*.f64` file concatenates the outputs of one function over a list of
//! cases. [`Oracle`] reads them back in the same order and checks that nothing is left over.

use std::path::PathBuf;

use rattle_signal::spectral_ext::*;
use rattle_signal::waveforms::*;
use rattle_signal::wavfile::*;
use rattle_signal::{PeakProminences, bartlett, blackman, boxcar, gaussian_window, hamming, hann};
use rattle_signal::{peak_prominences_f64, windows_ext as win};

fn oracle_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("oracle")
        .join(name)
}

/// Sequential reader over one concatenated oracle file.
struct Oracle {
    name: String,
    data: Vec<f64>,
    pos: usize,
    worst: f64,
}

impl Oracle {
    fn open(name: &str) -> Self {
        let bytes = std::fs::read(oracle_path(&format!("w7_spec_{name}.f64"))).expect(name);
        assert_eq!(bytes.len() % 8, 0);
        let data = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect();
        Self {
            name: name.to_string(),
            data,
            pos: 0,
            worst: 0.0,
        }
    }

    fn take(&mut self, n: usize) -> &[f64] {
        let start = self.pos;
        self.pos += n;
        &self.data[start..self.pos]
    }

    fn next(&mut self) -> f64 {
        self.take(1)[0]
    }

    /// Read a length-prefixed index list.
    fn indices(&mut self) -> Vec<usize> {
        let n = self.next() as usize;
        self.take(n).iter().map(|&v| v as usize).collect()
    }

    /// Compare with absolute tolerance `tol`. NaN matches only NaN.
    fn close(&mut self, actual: &[f64], tol: f64, case: &str) {
        let name = self.name.clone();
        let expected = self.take(actual.len());
        let mut worst = 0.0_f64;
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if a.is_nan() && e.is_nan() {
                continue;
            }
            let err = (a - e).abs();
            assert!(
                err <= tol,
                "{name} {case} [{i}]: {a:?} vs SciPy {e:?}, error {err:e} > {tol:e}"
            );
            worst = worst.max(err);
        }
        self.worst = self.worst.max(worst);
    }

    fn finish(self) {
        assert_eq!(
            self.pos,
            self.data.len(),
            "{}: unread oracle data",
            self.name
        );
        println!("{:<28} max abs error {:.2e}", self.name, self.worst);
    }
}

fn read_all(name: &str) -> Vec<f64> {
    Oracle::open(name).data
}

fn read_indices(name: &str) -> Vec<usize> {
    read_all(name).iter().map(|&v| v as usize).collect()
}

// ============================================================================
// windows_ext
// ============================================================================

const LENGTHS: [usize; 10] = [0, 1, 2, 3, 4, 15, 16, 64, 101, 256];

type WindowFn<'a> = &'a dyn Fn(usize, bool) -> Vec<f64>;

fn check_window(name: &str, tol: f64, variants: &[WindowFn]) {
    let mut oracle = Oracle::open(&format!("win_{name}"));
    for (v, f) in variants.iter().enumerate() {
        for m in LENGTHS {
            for sym in [true, false] {
                let w = f(m, sym);
                assert_eq!(w.len(), m, "{name}: length");
                oracle.close(&w, tol, &format!("variant {v} m={m} sym={sym}"));
            }
        }
    }
    oracle.finish();
}

#[test]
fn windows_cosine_sums() {
    let a = [1.0, 1.942604, 1.340318, 0.440811, 0.043097];
    check_window(
        "general_cosine",
        1e-14,
        &[&|m, s| win::general_cosine(m, &a, s)],
    );
    check_window(
        "general_hamming",
        1e-15,
        &[&|m, s| win::general_hamming(m, 0.75, s)],
    );
    check_window("nuttall", 1e-15, &[&win::nuttall]);
}

#[test]
fn windows_elementary() {
    check_window(
        "general_gaussian",
        1e-15,
        &[&|m, s| win::general_gaussian(m, 1.5, 7.0, s), &|m, s| {
            win::general_gaussian(m, 0.5, 20.0, s)
        }],
    );
    check_window("triang", 0.0, &[&win::triang]);
    check_window("parzen", 1e-15, &[&win::parzen]);
    check_window("bohman", 1e-15, &[&win::bohman]);
    check_window("barthann", 1e-15, &[&win::barthann]);
    check_window("cosine", 1e-15, &[&win::cosine_window]);
    check_window("lanczos", 1e-15, &[&win::lanczos]);
    check_window(
        "exponential",
        1e-15,
        &[&|m, s| win::exponential_window(m, None, 3.0, s), &|m, s| {
            win::exponential_window(m, (!s).then_some(0.0), 17.3, s)
        }],
    );
}

#[test]
fn windows_taylor_and_chebwin() {
    check_window(
        "taylor",
        1e-13,
        &[
            &|m, s| win::taylor(m, 4, 30.0, true, s),
            &|m, s| win::taylor(m, 20, 100.0, false, s),
            &|m, s| win::taylor(m, 1, 30.0, true, s),
        ],
    );
    // The edge samples cancel terms far larger than themselves, so SciPy's own error against
    // the exact window reaches 1e-13 here (m = 256, 60 dB, first sample).
    check_window(
        "chebwin",
        1e-12,
        &[
            &|m, s| win::chebwin(m, 100.0, s),
            &|m, s| win::chebwin(m, 60.0, s),
            &|m, s| win::chebwin(m, 45.0, s),
        ],
    );
}

#[test]
fn window_kaiser_bessel_derived() {
    let mut oracle = Oracle::open("win_kbd");
    for beta in [0.5, 4.0 * std::f64::consts::PI, 60.0] {
        for m in [0, 2, 4, 16, 64, 256] {
            let w = win::kaiser_bessel_derived(m, beta, true);
            assert_eq!(w.len(), m);
            oracle.close(&w, 1e-14, &format!("m={m} beta={beta}"));
            // Princen-Bradley condition for perfect MDCT reconstruction.
            for i in 0..m / 2 {
                assert!((w[i] * w[i] + w[i + m / 2] * w[i + m / 2] - 1.0).abs() < 1e-14);
            }
        }
    }
    oracle.finish();
}

fn check_dpss(suffix: &str, cases: &[(usize, f64, usize)], tol: f64) {
    let mut windows = Oracle::open(&format!("dpss_{suffix}"));
    let mut ratios = Oracle::open(&format!("dpss_ratios_{suffix}"));
    for &(m, nw, kmax) in cases {
        for sym in [true, false] {
            let case = format!("m={m} nw={nw} kmax={kmax} sym={sym}");
            let (w, r) = win::dpss(m, nw, kmax, sym);
            assert_eq!((w.len(), r.len()), (kmax, kmax));
            for v in &w {
                assert_eq!(v.len(), m);
                windows.close(v, tol, &case);
            }
            ratios.close(&r, 1e-13, &case);
            if sym {
                for i in 0..kmax {
                    for j in 0..=i {
                        let dot: f64 = w[i].iter().zip(&w[j]).map(|(a, b)| a * b).sum();
                        let expected = f64::from(u8::from(i == j));
                        assert!((dot - expected).abs() < 1e-12, "{case}: orthonormality");
                    }
                }
            }
        }
    }
    windows.finish();
    ratios.finish();
}

#[test]
fn window_dpss() {
    let small = [
        (2, 0.5, 1),
        (3, 1.2, 3),
        (16, 2.5, 4),
        (33, 3.0, 5),
        (64, 4.0, 7),
    ];
    check_dpss("small", &small, 1e-13);
    let large = [(255, 2.5, 4), (256, 4.0, 8), (512, 3.0, 6)];
    check_dpss("large", &large, 1e-11);
    assert_eq!(win::dpss(1, 0.25, 1, true), (vec![vec![1.0]], vec![1.0]));
}

// ============================================================================
// waveforms
// ============================================================================

#[test]
fn waveform_chirp() {
    let t = read_all("wave_t");
    let mut real = Oracle::open("wave_chirp");
    let mut complex = Oracle::open("wave_chirp_complex");
    for (method, vertex_zero) in [
        (ChirpMethod::Linear, true),
        (ChirpMethod::Quadratic, true),
        (ChirpMethod::Quadratic, false),
        (ChirpMethod::Logarithmic, true),
        (ChirpMethod::Hyperbolic, true),
    ] {
        for (f0, t1, f1, phi) in [
            (1.0, 2.0, 9.0, 0.0),
            (12.5, 1.5, 2.0, 30.0),
            (4.0, 1.0, 4.0, -45.0),
        ] {
            let case = format!("{method:?} f0={f0} f1={f1}");
            let y = chirp_f64(&t, f0, t1, f1, method, phi, vertex_zero);
            real.close(&y, 1e-12, &case);
            let (re, im) = chirp_complex_f64(&t, f0, t1, f1, method, phi, vertex_zero);
            complex.close(&re, 1e-12, &case);
            complex.close(&im, 1e-12, &case);
        }
    }
    real.finish();
    complex.finish();
}

#[test]
fn waveform_gausspulse() {
    let t = read_all("wave_gauss_t");
    let mut oracle = Oracle::open("wave_gausspulse");
    for (fc, bw, bwr) in [(1000.0, 0.5, -6.0), (250.0, 1.2, -3.0)] {
        let (i, q, env) = gausspulse_f64(&t, fc, bw, bwr);
        for part in [i, q, env] {
            oracle.close(&part, 1e-13, &format!("fc={fc}"));
        }
    }
    oracle.finish();
}

#[test]
fn waveform_sawtooth_square_sweep_impulse() {
    let t = read_all("wave_saw_t");
    let mut saw = Oracle::open("wave_sawtooth");
    for width in [1.0, 0.0, 0.5, 0.3] {
        saw.close(&sawtooth_f64(&t, width), 1e-14, &format!("width={width}"));
    }
    saw.finish();
    let mut sq = Oracle::open("wave_square");
    for duty in [0.5, 0.0, 1.0, 0.3] {
        sq.close(&square_f64(&t, duty), 0.0, &format!("duty={duty}"));
    }
    sq.finish();
    assert!(square_f64(&t, 1.5).iter().all(|v| v.is_nan()));
    assert!(sawtooth_f64(&t, -0.1).iter().all(|v| v.is_nan()));

    let t = read_all("wave_t");
    let mut sweep = Oracle::open("wave_sweep_poly");
    let cases: [(&[f64], f64); 3] = [
        (&[0.025, -0.36, 1.25, 2.0], 0.0),
        (&[3.0], 90.0),
        (&[1.5, -2.0], -20.0),
    ];
    for (poly, phi) in cases {
        sweep.close(&sweep_poly_f64(&t, poly, phi), 1e-13, &format!("{poly:?}"));
    }
    sweep.finish();

    let mut impulse = Oracle::open("wave_unit_impulse");
    impulse.close(&unit_impulse_f64(8, None), 0.0, "default");
    impulse.close(&unit_impulse_f64(9, Some(9 / 2)), 0.0, "mid");
    impulse.close(&unit_impulse_f64(7, Some(6)), 0.0, "last");
    impulse.finish();
}

#[test]
fn waveform_max_len_seq_bit_exact() {
    let mut oracle = Oracle::open("mls");
    let mut check = |(seq, state): (Vec<u8>, Vec<u8>), len: usize, nbits: usize| {
        assert_eq!((seq.len(), state.len()), (len, nbits));
        let as_f64 = |v: &[u8]| v.iter().map(|&b| f64::from(b)).collect::<Vec<_>>();
        oracle.close(&as_f64(&seq), 0.0, &format!("sequence nbits={nbits}"));
        oracle.close(&as_f64(&state), 0.0, &format!("state nbits={nbits}"));
    };
    for nbits in 2..=32 {
        let len = ((1usize << nbits) - 1).min(600);
        check(max_len_seq(nbits, None, Some(len), None), len, nbits);
    }
    check(max_len_seq(13, None, None, None), (1 << 13) - 1, 13);
    let custom = max_len_seq(5, Some(&[0, 1, 0, 0, 1]), Some(77), Some(&[2, 5, 2]));
    check(custom, 77, 5);
    let empty = max_len_seq(7, Some(&[0, 0, 0, 0, 0, 0, 3]), Some(0), None);
    check(empty, 0, 7);
    check(max_len_seq(6, None, Some(100), Some(&[0, 3])), 100, 6);
    oracle.finish();

    // The returned state continues the sequence.
    let (whole, _) = max_len_seq(10, None, Some(700), None);
    let (head, state) = max_len_seq(10, None, Some(333), None);
    let (tail, _) = max_len_seq(10, Some(&state), Some(367), None);
    assert_eq!(whole, [head, tail].concat());
}

// ============================================================================
// spectral_ext: ShortTimeFFT
// ============================================================================

struct StftCase {
    len: usize,
    hop: usize,
    fs: f64,
    mode: StftFftMode,
    mfft: Option<usize>,
    scaling: StftScaling,
}

fn stft_cases() -> Vec<StftCase> {
    use StftFftMode::*;
    use StftScaling::*;
    [
        (64, 16, 100.0, Onesided, Option::None, None),
        (64, 32, 100.0, Onesided, Some(128), Magnitude),
        (51, 13, 48000.0, Onesided, Some(75), Psd),
        (50, 11, 2.5, Onesided, Option::None, None),
        (40, 10, 1.0, Twosided, Some(45), Psd),
        (33, 8, 7.0, Centered, Option::None, Magnitude),
        (33, 8, 7.0, Centered, Some(40), None),
        (31, 31, 7.0, Twosided, Some(31), None),
        (16, 20, 1.0, Onesided, Option::None, None),
        (35, 7, 3.0, Onesided, Some(38), None),
        (1, 1, 1.0, Onesided, Option::None, None),
        (21, 4, 1.0, Onesided, Some(22), Psd),
    ]
    .into_iter()
    .map(|(len, hop, fs, mode, mfft, scaling)| StftCase {
        len,
        hop,
        fs,
        mode,
        mfft,
        scaling,
    })
    .collect()
}

#[test]
fn short_time_fft() {
    let x = read_all("sig");
    let mut windows = Oracle::open("stft_wins");
    let mut meta = Oracle::open("stft_meta");
    let mut freqs = Oracle::open("stft_f");
    let mut times = Oracle::open("stft_t");
    let mut values = Oracle::open("stft_z");
    let mut power = Oracle::open("stft_spec");
    let mut duals = Oracle::open("stft_dual");
    let mut inverse = Oracle::open("istft");
    let cases = stft_cases();
    let last = cases.len() - 1;
    for (i, c) in cases.iter().enumerate() {
        let case = format!("case {i}");
        let w = windows.take(c.len).to_vec();
        let dual = (i == last).then(|| read_all("stft_dual_in"));
        let sft = ShortTimeFFT::new(w, c.hop, c.fs, c.mode, c.mfft, dual, c.scaling);
        let z = sft.stft(&x);
        assert_eq!(z.n_freq as f64, meta.next(), "{case}: n_freq");
        assert_eq!(z.n_frames as f64, meta.next(), "{case}: n_frames");
        assert_eq!(sft.invertible(), meta.next() == 1.0, "{case}: invertible");
        assert_eq!(z.freqs, sft.f());
        assert_eq!(z.times, sft.t(x.len()));
        // Frequencies reach 24 kHz and times 403 s, so allow a few units in the last place.
        freqs.close(&z.freqs, 1e-11, &case);
        times.close(&z.times, 1e-12, &case);
        values.close(&z.z_re, 1e-13, &case);
        values.close(&z.z_im, 1e-13, &case);
        let spec = sft.spectrogram(&x);
        assert_eq!(spec.len(), z.z_re.len());
        power.close(&spec, 1e-11, &case);
        if !sft.invertible() {
            continue;
        }
        duals.close(sft.dual_win(), 1e-11, &case);

        // The oracle also inverts a modified STFT, with rows weighted from 0.5 to 1.5.
        let gain = |row: usize| 0.5 + row as f64 / (z.n_freq - 1).max(1) as f64;
        let weighted = |v: &[f64]| -> Vec<f64> {
            v.iter()
                .enumerate()
                .map(|(j, &v)| v * gain(j / z.n_frames))
                .collect()
        };
        let (mr, mi) = (weighted(&z.z_re), weighted(&z.z_im));
        let full = sft.istft(&mr, &mi, z.n_freq, z.n_frames, 0, None);
        inverse.close(&full, 1e-12, &case);
        let back = sft.istft(&z.z_re, &z.z_im, z.n_freq, z.n_frames, 0, Some(x.len()));
        inverse.close(&back, 1e-12, &case);
        for (a, b) in back.iter().zip(&x) {
            assert!((a - b).abs() < 1e-12, "{case}: round trip");
        }
        let part = sft.istft(&mr, &mi, z.n_freq, z.n_frames, 77, Some(300));
        inverse.close(&part, 1e-12, &case);
    }
    for oracle in [windows, meta, freqs, times, values, power, duals, inverse] {
        oracle.finish();
    }
}

#[test]
fn closest_dual_window() {
    let mut oracle = Oracle::open("closest_dual");
    let cases = [
        (hann(64, false), 16, None),
        (hamming(51, true), 13, Some(hann(51, true))),
        (gaussian_window(50, 8.0, true), 11, Some(boxcar(50))),
        (hamming(31, true), 31, None),
    ];
    for (i, (w, hop, desired)) in cases.iter().enumerate() {
        let (dual, alpha) = closest_stft_dual_window(w, *hop, desired.as_deref());
        oracle.close(&dual, 1e-12, &format!("case {i}"));
        oracle.close(&[alpha], 1e-13, &format!("case {i} alpha"));
    }
    oracle.finish();
}

#[test]
fn cola_and_nola_exact() {
    let mut windows = Oracle::open("cola_wins");
    let mut cola = Oracle::open("cola");
    let mut nola = Oracle::open("nola");
    for len in [12, 12, 9, 10, 10, 24] {
        let w = windows.take(len).to_vec();
        for noverlap in 0..len {
            for tol in [1e-10, 1e-2] {
                let case = format!("len={len} noverlap={noverlap} tol={tol}");
                assert_eq!(
                    check_cola(&w, len, noverlap, tol),
                    cola.next() == 1.0,
                    "COLA {case}"
                );
                assert_eq!(
                    check_nola(&w, len, noverlap, tol),
                    nola.next() == 1.0,
                    "NOLA {case}"
                );
            }
        }
    }
    windows.finish();
    cola.finish();
    nola.finish();
    // The windows this crate generates behave the same as SciPy's.
    assert!(check_cola(&hann(120, false), 120, 60, 1e-10));
    assert!(!check_cola(&hann(120, true), 120, 60, 1e-10));
    assert!(check_cola(&blackman(120, false), 120, 80, 1e-10));
    assert!(!check_nola(&bartlett(64, false), 64, 0, 1e-10));
}

#[test]
fn vector_strength() {
    let events = read_all("vs_events");
    let mut oracle = Oracle::open("vs");
    for period in [1.7, 0.33, 5.0] {
        let (strength, phase) = vectorstrength(&events, period);
        oracle.close(&[strength, phase], 1e-13, &format!("period={period}"));
    }
    oracle.finish();
}

// ============================================================================
// spectral_ext: peaks
// ============================================================================

#[test]
fn peak_widths() {
    let signals = [
        (read_all("sig"), read_indices("pw_peaks")),
        (read_all("pw_sig_plateau"), read_indices("pw_peaks_plateau")),
    ];
    let mut oracle = Oracle::open("pw");
    let mut check = |w: PeakWidths, case: &str| {
        for part in [w.widths, w.width_heights, w.left_ips, w.right_ips] {
            oracle.close(&part, 1e-12, case);
        }
    };
    for (x, peaks) in &signals {
        for rel_height in [0.5, 1.0, 0.0, 0.75] {
            let widths = peak_widths_f64(x, peaks, rel_height, None);
            check(widths, &format!("rel_height={rel_height}"));
        }
    }

    // Explicit prominence data, here from a limited evaluation window.
    let (x, peaks) = &signals[0];
    let prom = read_all("pw_prom21");
    let n = peaks.len();
    let index = |v: &[f64]| v.iter().map(|&b| b as usize).collect();
    let data = PeakProminences {
        prominences: prom[..n].to_vec(),
        left_bases: index(&prom[n..2 * n]),
        right_bases: index(&prom[2 * n..]),
    };
    assert_eq!(
        peak_prominences_f64(x, peaks, Some(21)).left_bases,
        data.left_bases
    );
    check(peak_widths_f64(x, peaks, 0.5, Some(&data)), "wlen=21");
    oracle.finish();
}

#[test]
fn relative_extrema_exact() {
    let mut oracle = Oracle::open("argrel");
    for data in [read_all("sig"), read_all("pw_sig_plateau")] {
        for order in [1, 2, 5, 500] {
            for mode in [ExtremaMode::Clip, ExtremaMode::Wrap] {
                let case = format!("order={order} {mode:?}");
                assert_eq!(
                    argrelmin_f64(&data, order, mode),
                    oracle.indices(),
                    "{case}"
                );
                assert_eq!(
                    argrelmax_f64(&data, order, mode),
                    oracle.indices(),
                    "{case}"
                );
                assert_eq!(
                    argrelextrema_f64(&data, |a, b| a >= b, order, mode),
                    oracle.indices(),
                    "{case}"
                );
            }
        }
    }
    oracle.finish();
    assert!(argrelmax_f64(&[], 1, ExtremaMode::Wrap).is_empty());
}

#[test]
fn find_peaks_cwt_exact() {
    let x = read_all("sig");
    let s1 = read_all("cwt_s1");
    let s2 = read_all("cwt_s2");
    let mut impulse = vec![0.0; 50];
    impulse[20] = 1.0;
    let ramp: Vec<f64> = (0..30).map(f64::from).collect();
    let cases: [(&[f64], f64, f64); 8] = [
        (&s1, 1.0, 10.0),
        (&s2, 1.0, 10.0),
        (&s2, 3.0, 25.0),
        (&s2, 0.5, 50.0),
        (&x, 1.0, 10.0),
        (&x[..15], 1.0, 10.0),
        (&impulse, 1.0, 10.0),
        (&ramp, 1.0, 10.0),
    ];
    // The widths come from the oracle too: rounding in `10 * width` decides the wavelet length.
    let mut width_lists = Oracle::open("cwt_widths");
    let mut oracle = Oracle::open("cwt");
    for (i, (signal, min_snr, noise_perc)) in cases.iter().enumerate() {
        let n = width_lists.next() as usize;
        let widths = width_lists.take(n);
        let peaks = find_peaks_cwt_f64(signal, widths, *min_snr, *noise_perc);
        assert_eq!(peaks, oracle.indices(), "case {i}");
    }
    width_lists.finish();
    oracle.finish();
    assert!(find_peaks_cwt_f64(&[], &[1.0], 1.0, 10.0).is_empty());
}

// ============================================================================
// wavfile
// ============================================================================

/// Files that `scipy.io.wavfile.write` produced.
const WRITTEN: [&str; 6] = [
    "u8_mono",
    "i16_stereo",
    "i32_3ch",
    "f32_stereo",
    "f64_mono",
    "i16_empty",
];

/// Hand-assembled files whose expected contents come from `scipy.io.wavfile.read`.
const ASSEMBLED: [&str; 12] = [
    "i24_stereo",
    "i24_mono_odd",
    "i24_extensible",
    "f32_extensible",
    "i20_in_24",
    "i24_in_32",
    "unknown_chunks",
    "rifx_i16",
    "rifx_i24",
    "rifx_f64",
    "truncated",
    "rf64_i16",
];

fn wav_path(name: &str) -> PathBuf {
    oracle_path(&format!("w7_wav_{name}.wav"))
}

#[test]
fn wav_read_exact() {
    let mut oracle = Oracle::open("wav_expected");
    for name in WRITTEN.iter().chain(&ASSEMBLED) {
        let wav = read_wav(&wav_path(name)).expect(name);
        let (kind, samples): (f64, Vec<f64>) = match &wav.samples {
            WavSamples::U8(v) => (0.0, v.iter().map(|&s| s.into()).collect()),
            WavSamples::I16(v) => (1.0, v.iter().map(|&s| s.into()).collect()),
            WavSamples::I32(v) => (2.0, v.iter().map(|&s| s.into()).collect()),
            WavSamples::F32(v) => (3.0, v.iter().map(|&s| s.into()).collect()),
            WavSamples::F64(v) => (4.0, v.clone()),
        };
        assert_eq!(kind, oracle.next(), "{name}: sample type");
        assert_eq!(f64::from(wav.sample_rate), oracle.next(), "{name}: rate");
        assert_eq!(f64::from(wav.channels), oracle.next(), "{name}: channels");
        assert_eq!(wav.samples.len() as f64, oracle.next(), "{name}: count");
        let expected = oracle.take(samples.len());
        assert!(
            samples
                .iter()
                .zip(expected)
                .all(|(a, e)| a.to_bits() == e.to_bits()),
            "{name}: samples"
        );
    }
    oracle.finish();
}

#[test]
fn wav_write_byte_exact() {
    for name in WRITTEN {
        let expected = std::fs::read(wav_path(name)).expect(name);
        let wav = read_wav_bytes(&expected).expect(name);
        assert_eq!(write_wav_bytes(&wav).unwrap(), expected, "{name}");
    }
    let wav = read_wav(&wav_path("f32_stereo")).unwrap();
    let path = std::env::temp_dir().join(format!("w7_wav_{}.wav", std::process::id()));
    write_wav(&path, &wav).unwrap();
    let written = std::fs::read(&path);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(
        written.unwrap(),
        std::fs::read(wav_path("f32_stereo")).unwrap()
    );
}

#[test]
fn wav_rejects_malformed_input() {
    let good = std::fs::read(wav_path("i16_stereo")).unwrap();
    let patched = |at: usize, bytes: &[u8]| {
        let mut data = good.clone();
        data[at..at + bytes.len()].copy_from_slice(bytes);
        read_wav_bytes(&data)
    };
    assert!(read_wav_bytes(&[]).is_err());
    assert!(patched(0, b"OggS").is_err());
    assert!(patched(8, b"AVI ").is_err());
    assert!(patched(12, b"fmtX").is_err(), "data before fmt");
    assert!(patched(20, &[6, 0]).is_err(), "A-law");
    assert!(patched(22, &[0, 0]).is_err(), "zero channels");
    assert!(patched(28, &[0]).is_err(), "inconsistent byte rate");
    assert!(patched(36, b"data").is_ok());
    assert!(patched(36, b"dat_").is_err(), "no data chunk");
    // Every truncation returns rather than panicking, and headers alone are an error.
    for len in 0..good.len() {
        let result = read_wav_bytes(&good[..len]);
        assert!(len >= 44 || result.is_err(), "length {len}");
    }

    let bad = |channels, sample_rate| {
        write_wav_bytes(&WavFile {
            sample_rate,
            channels,
            samples: WavSamples::I16(vec![0; 3]),
        })
    };
    assert!(bad(0, 8000).is_err());
    assert!(bad(2, 8000).is_err(), "partial frame");
    assert!(bad(1, u32::MAX).is_err(), "byte rate overflow");
    assert!(bad(3, 8000).is_ok());
}
