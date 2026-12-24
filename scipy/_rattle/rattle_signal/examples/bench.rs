//! Standalone microbenchmark for `rattle-signal` (pure Rust vs optional `--features rattle`).
//!
//! Run:
//!   taskset -c 0 cargo run --release --example bench
//!   RATTLE_SIGNAL_RATTLE=opt taskset -c 0 cargo run --release --features rattle --example bench

use std::path::PathBuf;
use std::time::Instant;

use rattle_signal::{
    Akima1DInterpolator, AkimaMethod, ConvMode, CubicBcType, CubicSpline, DctNorm, DctNormExt,
    DctType, DecimateType, DetrendType, FilterType, FindPeaksOptions, NdMode, RattleSelector,
    RegularGridInterpolator, RemezType, RgiMethod, SavgolMode, ShortTimeFFT, SpectralScaling,
    StftFftMode, StftScaling, WindowType, butter_ba, butter_sos, convolve2d_same_f32,
    convolve2d_same_f64, csd_f64, czt_f64, dct_f64, dct_type_f64, decimate_f64, detrend_f64,
    distance_transform_edt_2d, dpss, fft_f64, fftconvolve_1d_f64, fftconvolve_2d_f64, fftn_f64,
    fht_f64, find_peaks_f64, firls, firwin, fourier_gaussian_2d_f64, fourier_shift_2d_f64,
    gaussian_filter2d_f64, gaussian_filter3d_f64, gaussian_gradient_magnitude_2d_f64,
    gaussian_laplace_2d_f64, grey_opening_2d_f64, group_delay_n, hann, hilbert_f64, label_2d,
    lfilter_f32, lfilter_f64, lombscargle_f64, medfilt_1d_f64, median_filter2d_f64,
    minimum_filter2d_f64, oaconvolve_1d_f64, remez, rfft_f64, rfftn_f64, rotate_2d_f64,
    savgol_filter_f64, sosfilt_f32, sosfilt_f64, sosfreqz, spline_filter2d_f64,
    spline_filter3d_f64, stft_f64, uniform_filter2d_f64, uniform_filter3d_f64, upfirdn_f64,
    welch_f64, whittaker_henderson, zoom_fft_f64,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("oracle")
}

fn read_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(format!("{name}.f64"))).expect(name);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn read_f32(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(oracle_dir().join(format!("{name}.f32"))).expect(name);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn gen_f64(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        out.push((s as f64) / (u64::MAX as f64) * 2.0 - 1.0);
    }
    out
}

fn gen_f32(len: usize, seed: u64) -> Vec<f32> {
    gen_f64(len, seed).into_iter().map(|v| v as f32).collect()
}

fn median_ms(mut f: impl FnMut(), warmup: usize, rounds: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[rounds / 2]
}

fn main() {
    let warmup = 2;
    let rounds = 9;
    let backend = RattleSelector::from_env().label();
    println!("rattle-signal benchmark (backend={backend}, rounds={rounds})");
    println!("{:<44} {:>10}", "Workload", "Median ms");
    println!("{:-<56}", "");

    let sos8_64: Vec<[f64; 6]> = read_f64("sos8_coeffs").as_chunks::<6>().0.to_vec();
    let sos8_32: Vec<[f32; 6]> = read_f32("sos8_coeffs").as_chunks::<6>().0.to_vec();
    let sos4_64: Vec<[f64; 6]> = read_f64("sos4_coeffs").as_chunks::<6>().0.to_vec();
    let b64 = read_f64("lfilt_b");
    let a64 = read_f64("lfilt_a");
    let b32 = read_f32("lfilt_b");
    let a32 = read_f32("lfilt_a");
    let h65 = read_f64("uf_h65");
    let ker64 = read_f64("c2d_ker");
    let ker32 = read_f32("c2d_ker");

    {
        let x = gen_f64(64 * 65536, 0x5051_6401);
        let mut out = vec![0.0_f64; x.len()];
        let mut zi = vec![0.0_f64; 64 * sos8_64.len() * 2];
        let ms = median_ms(
            || {
                zi.fill(0.0);
                sosfilt_f64(&sos8_64, &x, &mut out, &mut zi, 64, 65536);
                std::hint::black_box(out[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.3}", "sosfilt 64ch x 65536 (8-sec, f64)", ms);
    }
    {
        let x = gen_f32(64 * 65536, 0x5051_3201);
        let mut out = vec![0.0_f32; x.len()];
        let mut zi = vec![0.0_f32; 64 * sos8_32.len() * 2];
        let ms = median_ms(
            || {
                zi.fill(0.0);
                sosfilt_f32(&sos8_32, &x, &mut out, &mut zi, 64, 65536);
                std::hint::black_box(out[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.3}", "sosfilt 64ch x 65536 (8-sec, f32)", ms);
    }
    {
        let x = gen_f64(262144, 0x5051_0001);
        let mut out = vec![0.0_f64; x.len()];
        let mut zi = vec![0.0_f64; sos4_64.len() * 2];
        let ms = median_ms(
            || {
                zi.fill(0.0);
                sosfilt_f64(&sos4_64, &x, &mut out, &mut zi, 1, 262144);
                std::hint::black_box(out[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.3}", "sosfilt 1ch x 262144 (4-sec, f64)", ms);
    }
    {
        let x = gen_f64(64 * 65536, 0x1f17_6401);
        let mut out = vec![0.0_f64; x.len()];
        let mut z = vec![0.0_f64; 64 * 2];
        let ms = median_ms(
            || {
                z.fill(0.0);
                lfilter_f64(&b64, &a64, &x, &mut out, &mut z, 64, 65536);
                std::hint::black_box(out[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.3}", "lfilter biquad 64ch x 65536 (f64)", ms);
    }
    {
        let x = gen_f32(64 * 65536, 0x1f17_3201);
        let mut out = vec![0.0_f32; x.len()];
        let mut z = vec![0.0_f32; 64 * 2];
        let ms = median_ms(
            || {
                z.fill(0.0);
                lfilter_f32(&b32, &a32, &x, &mut out, &mut z, 64, 65536);
                std::hint::black_box(out[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.3}", "lfilter biquad 64ch x 65536 (f32)", ms);
    }
    {
        let x = gen_f64(16 * 32768, 0x0f12_1101);
        let ms = median_ms(
            || {
                let y = upfirdn_f64(&h65, &x, 16, 32768, 1, 1);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "upfirdn 16ch x 32768 (65 taps, 1/1, f64)", ms
        );
    }
    {
        let img = gen_f64(512 * 512, 0xc2d0_6401);
        let ms = median_ms(
            || {
                let y = convolve2d_same_f64(&img, 512, 512, &ker64, 11, 11);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "convolve2d 512x512 * 11x11 (same, f64)", ms
        );
    }
    {
        let img = gen_f32(512 * 512, 0xc2d0_3201);
        let ms = median_ms(
            || {
                let y = convolve2d_same_f32(&img, 512, 512, &ker32, 11, 11);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "convolve2d 512x512 * 11x11 (same, f32)", ms
        );
    }

    // Section 2 workloads: ndimage, fft, interpolate
    {
        let img = gen_f64(512 * 512, 0x9a05_5121);
        let ms = median_ms(
            || {
                let y = gaussian_filter2d_f64(&img, 512, 512, 2.5, 2.5, NdMode::Reflect, 4.0);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "ndimage.gaussian_filter 512x512 s=2.5 (f64)", ms
        );
    }
    {
        let img = gen_f64(512 * 512, 0x0001_5122);
        let ms = median_ms(
            || {
                let y = uniform_filter2d_f64(&img, 512, 512, 9, 9, NdMode::Reflect);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "ndimage.uniform_filter 512x512 sz=9 (f64)", ms
        );
    }
    {
        let re = gen_f64(512 * 512, 0xf510_5123);
        let im = gen_f64(512 * 512, 0xf510_5124);
        let mut out_re = vec![0.0_f64; 512 * 512];
        let mut out_im = vec![0.0_f64; 512 * 512];
        let ms = median_ms(
            || {
                fourier_shift_2d_f64(&re, &im, 512, 512, 3.75, -5.25, &mut out_re, &mut out_im);
                std::hint::black_box(out_re[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "ndimage.fourier_shift 512x512 (c128)", ms
        );
    }
    {
        let img = gen_f64(512 * 512, 0x5b11_5125);
        let ms = median_ms(
            || {
                let y = spline_filter2d_f64(&img, 512, 512, 3, NdMode::Mirror);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "ndimage.spline_filter 512x512 ord=3 (f64)", ms
        );
    }
    for &n in &[1024usize, 16384, 65536, 262144] {
        let re0 = gen_f64(n, 0xff70_6553 ^ (n as u64));
        let im0 = gen_f64(n, 0xff70_6554 ^ (n as u64));
        let ms = median_ms(
            || {
                let (yr, yi) = fft_f64(&re0, &im0);
                std::hint::black_box(yr[0] + yi[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", format!("fft.fft {n} (c128)"), ms);

        let x = gen_f64(n, 0xdc70_6555 ^ (n as u64));
        let ms_r = median_ms(
            || {
                let (rr, ri) = rfft_f64(&x);
                std::hint::black_box(rr[0] + ri[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", format!("fft.rfft {n} (f64)"), ms_r);

        let ms_d = median_ms(
            || {
                let y = dct_f64(&x, DctNorm::Ortho);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", format!("fft.dct {n} (f64)"), ms_d);
    }
    {
        let x: Vec<f64> = (0..1024).map(|i| (i as f64) * 0.01).collect();
        let y: Vec<f64> = x.iter().map(|&v| v.sin() + 0.3 * (2.7 * v).cos()).collect();
        let cs = CubicSpline::new(&x, &y, CubicBcType::NotAKnot);
        let nq = 200_000usize;
        let xq: Vec<f64> = (0..nq)
            .map(|i| x[0] + (x[1023] - x[0]) * (i as f64) / ((nq - 1) as f64))
            .collect();
        let mut out = vec![0.0_f64; nq];
        let ms = median_ms(
            || {
                cs.eval_into(&xq, &mut out);
                std::hint::black_box(out[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.3}",
            "interpolate.CubicSpline eval 200k (f64)", ms
        );
    }

    // Section 3 workloads: welch, csd, stft, hilbert, fftconvolve, detrend, savgol, find_peaks, lombscargle, butter+sosfreqz
    {
        let x262 = gen_f64(262144, 0x5301_0001);
        let y262 = gen_f64(262144, 0x5301_0002);
        let h257 = gen_f64(257, 0x5301_0003);
        let x65 = gen_f64(65536, 0x5301_0004);
        let img256 = gen_f64(256 * 256, 0x5301_0005);
        let ker31 = gen_f64(31 * 31, 0x5301_0006);
        let mut ls_t: Vec<f64> = gen_f64(1024, 0x5301_0007)
            .into_iter()
            .map(|v| (v + 1.0) * 50.0)
            .collect();
        ls_t.sort_by(|a, b| a.total_cmp(b));
        let ls_y = gen_f64(1024, 0x5301_0008);
        let ls_w: Vec<f64> = (0..1024)
            .map(|i| 0.1 + 19.9 * (i as f64) / 1023.0)
            .collect();

        let ms = median_ms(
            || {
                let (_, p) = welch_f64(
                    &x262,
                    1000.0,
                    WindowType::Hann,
                    1024,
                    None,
                    None,
                    DetrendType::Constant,
                    SpectralScaling::Density,
                );
                std::hint::black_box(p[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.welch 262144 (nperseg=1024, f64)", ms
        );

        let ms = median_ms(
            || {
                let (_, pr, pi) = csd_f64(
                    &x262,
                    &y262,
                    1000.0,
                    WindowType::Hann,
                    1024,
                    None,
                    None,
                    DetrendType::Constant,
                    SpectralScaling::Density,
                );
                std::hint::black_box(pr[0] + pi[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.csd 262144 (nperseg=1024, f64)", ms
        );

        let ms = median_ms(
            || {
                let st = stft_f64(
                    &x262,
                    1000.0,
                    WindowType::Hann,
                    1024,
                    None,
                    None,
                    DetrendType::None,
                    true,
                    true,
                );
                std::hint::black_box(st.z_re[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.stft 262144 (nperseg=1024, f64)", ms
        );

        let ms = median_ms(
            || {
                let (hr, hi) = hilbert_f64(&x65);
                std::hint::black_box(hr[0] + hi[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.hilbert 65536 (f64)", ms);

        let ms = median_ms(
            || {
                let y = fftconvolve_1d_f64(&x65, &h257, ConvMode::Same);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.fftconvolve 1D 65536 * 257 (same)", ms
        );

        let ms = median_ms(
            || {
                let (y, _, _) =
                    fftconvolve_2d_f64(&img256, 256, 256, &ker31, 31, 31, ConvMode::Same);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.fftconvolve 2D 256x256 * 31x31", ms
        );

        let ms = median_ms(
            || {
                let y = detrend_f64(&x262, DetrendType::Linear);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.detrend linear 262144 (f64)", ms);

        let ms = median_ms(
            || {
                let y = savgol_filter_f64(&x262, 21, 3, 0, 1.0, SavgolMode::Mirror, 0.0);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.savgol_filter 262144 (w=21,p=3)", ms
        );

        let ms = median_ms(
            || {
                let pks = find_peaks_f64(
                    &x262,
                    FindPeaksOptions {
                        height_min: Some(0.5),
                        distance: Some(8),
                        prominence_min: Some(0.8),
                        ..Default::default()
                    },
                );
                std::hint::black_box(pks.len());
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.find_peaks 262144 (prom+dist)", ms
        );

        let ms = median_ms(
            || {
                let p = lombscargle_f64(&ls_t, &ls_y, &ls_w, true, true);
                std::hint::black_box(p[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.lombscargle 1024 x 1024 (f64)", ms
        );

        let ms = median_ms(
            || {
                let sos = butter_sos(8, &[0.1, 0.4], FilterType::Bandpass);
                let (_, hr, hi) = sosfreqz(&sos, 4096, false);
                std::hint::black_box(hr[0] + hi[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.butter(8, bp) + sosfreqz(4096)", ms
        );
    }

    // Section 4 workloads: 5-smooth mixed-radix FFT, 3D ndimage, van Herk min, median, EDT, label
    {
        let x48k = gen_f64(48000, 0x5401_0001);
        let ms = median_ms(
            || {
                let (rr, ri) = rfft_f64(&x48k);
                std::hint::black_box(rr[0] + ri[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "fft.rfft 48000 (5-smooth, f64)", ms);

        let v64 = gen_f64(64 * 64 * 64, 0x5401_0002);
        let ms = median_ms(
            || {
                let y =
                    gaussian_filter3d_f64(&v64, 64, 64, 64, [1.5, 1.5, 1.5], NdMode::Reflect, 4.0);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "ndimage.gaussian_filter 3D 64^3 s=1.5", ms
        );

        let ms = median_ms(
            || {
                let y = uniform_filter3d_f64(&v64, 64, 64, 64, [5, 5, 5], NdMode::Reflect);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.uniform_filter 3D 64^3 sz=5", ms);

        let ms = median_ms(
            || {
                let y = spline_filter3d_f64(&v64, 64, 64, 64, 3, NdMode::Mirror);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.spline_filter 3D 64^3 ord=3", ms);

        let i512 = gen_f64(512 * 512, 0x5401_0003);
        let ms = median_ms(
            || {
                let y = minimum_filter2d_f64(&i512, 512, 512, 9, 9, NdMode::Reflect);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.minimum_filter 512x512 sz=9", ms);

        let i256 = gen_f64(256 * 256, 0x5401_0004);
        let ms = median_ms(
            || {
                let y = median_filter2d_f64(&i256, 256, 256, 5, 5, NdMode::Reflect);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.median_filter 256x256 sz=5", ms);

        let m512: Vec<bool> = gen_f64(512 * 512, 0x5401_0005)
            .into_iter()
            .map(|v| v > -0.7)
            .collect();
        let ms = median_ms(
            || {
                let y = distance_transform_edt_2d(&m512, 512, 512);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "ndimage.distance_transform_edt 512x512", ms
        );

        let ms = median_ms(
            || {
                let (lbl, n) = label_2d(&m512, 512, 512, true);
                std::hint::black_box((lbl[0], n));
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.label 512x512 (8-conn)", ms);
    }

    // Section 5 / Wave 7 workloads: full SciPy DSP roadmap coverage
    {
        let x100k = gen_f64(100_000, 0x5501_0001);
        let h512 = firwin(512, &[0.25], WindowType::Hamming, FilterType::Lowpass);
        let ms = median_ms(
            || {
                let y = oaconvolve_1d_f64(&x100k, &h512, ConvMode::Same);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.oaconvolve 100k * 512 (same)", ms);

        let x4096 = gen_f64(4096, 0x5501_0002);
        let z4096 = vec![0.0_f64; 4096];
        let ms = median_ms(
            || {
                let (yr, yi) = czt_f64(&x4096, &z4096, Some(1024), None, None);
                std::hint::black_box(yr[0] + yi[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.czt 4096 -> 1024", ms);

        let ms = median_ms(
            || {
                let (yr, yi) = zoom_fft_f64(&x4096, &z4096, (0.1, 0.3), Some(1024), 2.0, false);
                std::hint::black_box(yr[0] + yi[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.zoom_fft 4096 -> 1024", ms);

        let ms = median_ms(
            || {
                let y = decimate_f64(&x100k[..65536], 4, None, DecimateType::Iir, true);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.decimate 65536 q=4 (iir)", ms);

        let ms = median_ms(
            || {
                let y = medfilt_1d_f64(&x100k[..65536], 7);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.medfilt 65536 k=7", ms);

        let (b_gd, a_gd) = butter_ba(8, &[0.25], FilterType::Lowpass);
        let ms = median_ms(
            || {
                let (_, gd) = group_delay_n(&b_gd, &a_gd, 4096, false, 2.0 * std::f64::consts::PI);
                std::hint::black_box(gd[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.group_delay ord=8 w=4096", ms);

        let ms = median_ms(
            || {
                let h = remez(
                    101,
                    &[0.0, 0.1, 0.15, 0.3, 0.35, 0.5],
                    &[0.0, 1.0, 0.0],
                    None,
                    RemezType::Bandpass,
                    1.0,
                    25,
                    16,
                );
                std::hint::black_box(h[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.remez 101 taps BP", ms);

        let ms = median_ms(
            || {
                let h = firls(
                    101,
                    &[0.0, 0.1, 0.15, 0.3, 0.35, 0.5],
                    &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                    None,
                    1.0,
                );
                std::hint::black_box(h[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.firls 101 taps BP", ms);

        let sft = ShortTimeFFT::new(
            hann(1024, false),
            256,
            16000.0,
            StftFftMode::Onesided,
            None,
            None,
            StftScaling::None,
        );
        let x262k = gen_f64(262_144, 0x5501_0003);
        let ms = median_ms(
            || {
                let out = sft.stft(&x262k);
                std::hint::black_box(out.z_re[0] + out.z_im[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.ShortTimeFFT.stft 262k (1024/256)", ms
        );

        let ms = median_ms(
            || {
                let (w, _) = dpss(2048, 4.0, 6, true);
                std::hint::black_box(w[0][0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "signal.windows.dpss M=2048 NW=4 K=6", ms);

        let v64 = gen_f64(64 * 64 * 64, 0x5501_0004);
        let v64z = vec![0.0_f64; 64 * 64 * 64];
        let ms = median_ms(
            || {
                let (rr, ri) = fftn_f64(&v64, &v64z, &[64, 64, 64]);
                std::hint::black_box(rr[0] + ri[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "fft.fftn 64^3 (c128)", ms);

        let ms = median_ms(
            || {
                let (rr, ri, _) = rfftn_f64(&v64, &[64, 64, 64]);
                std::hint::black_box(rr[0] + ri[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "fft.rfftn 64^3 (f64)", ms);

        let ms = median_ms(
            || {
                let y = dct_type_f64(&x100k[..65536], DctType::Type4, DctNormExt::Ortho);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "fft.dct Type-IV 65536 (ortho)", ms);

        let ms = median_ms(
            || {
                let y = fht_f64(&x100k[..16384], 0.01, 0.5, 0.0, 0.0);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "fft.fht 16384", ms);

        let img512 = gen_f64(512 * 512, 0x5501_0005);
        let img512i = gen_f64(512 * 512, 0x5501_0006);
        let ms = median_ms(
            || {
                let y = gaussian_laplace_2d_f64(&img512, 512, 512, 2.0, 2.0, NdMode::Reflect, 4.0);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "ndimage.gaussian_laplace 512x512 s=2.0", ms
        );

        let ms = median_ms(
            || {
                let y = gaussian_gradient_magnitude_2d_f64(
                    &img512,
                    512,
                    512,
                    2.0,
                    2.0,
                    NdMode::Reflect,
                    4.0,
                );
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "ndimage.gaussian_gradient_mag 512x512 s=2.0", ms
        );

        let ms = median_ms(
            || {
                let (rr, ri) = fourier_gaussian_2d_f64(&img512, &img512i, 512, 512, 2.5, 2.5, None);
                std::hint::black_box(rr[0] + ri[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "ndimage.fourier_gaussian 512x512 (c128)", ms
        );

        let ms = median_ms(
            || {
                let y = grey_opening_2d_f64(&img512, 512, 512, (7, 7), None, None, NdMode::Reflect);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.grey_opening 512x512 sz=7", ms);

        let ms = median_ms(
            || {
                let (y, _, _) = rotate_2d_f64(
                    &img512,
                    512,
                    512,
                    30.0,
                    false,
                    3,
                    NdMode::Constant(0.0),
                    true,
                );
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "ndimage.rotate 512x512 30deg ord=3", ms);

        let y10k = gen_f64(10_000, 0x5501_0007);
        let ms = median_ms(
            || {
                let y = whittaker_henderson(&y10k, 100.0, 2, None);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!(
            "{:<44} {:>10.4}",
            "signal.whittaker_henderson 10k ord=2", ms
        );

        let gx: Vec<f64> = (0..32).map(|i| (i as f64) / 31.0).collect();
        let rgi = RegularGridInterpolator::new(
            vec![gx.clone(), gx.clone(), gx],
            v64[..32 * 32 * 32].to_vec(),
            RgiMethod::Linear,
            false,
            Some(f64::NAN),
        );
        let pts_raw = gen_f64(300_000, 0x5501_0008);
        let pts_owned: Vec<[f64; 3]> = (0..100_000)
            .map(|i| {
                [
                    (pts_raw[3 * i] + 1.0) * 0.5,
                    (pts_raw[3 * i + 1] + 1.0) * 0.5,
                    (pts_raw[3 * i + 2] + 1.0) * 0.5,
                ]
            })
            .collect();
        let pts_refs: Vec<&[f64]> = pts_owned.iter().map(|p| p.as_slice()).collect();
        let ms = median_ms(
            || {
                let y = rgi.eval(&pts_refs);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "interpolate.RGI 3D 32^3 eval 100k", ms);

        let x_ak: Vec<f64> = (0..1000).map(|i| (i as f64) * 10.0 / 999.0).collect();
        let y_ak: Vec<f64> = x_ak.iter().map(|&v| v.sin()).collect();
        let xq_ak: Vec<f64> = (0..100_000).map(|i| (i as f64) * 10.0 / 99_999.0).collect();
        let ak = Akima1DInterpolator::new(&x_ak, &y_ak, AkimaMethod::Akima);
        let ms = median_ms(
            || {
                let y = ak.eval(&xq_ak);
                std::hint::black_box(y[0]);
            },
            warmup,
            rounds,
        );
        println!("{:<44} {:>10.4}", "interpolate.Akima1D eval 100k", ms);
    }
}
