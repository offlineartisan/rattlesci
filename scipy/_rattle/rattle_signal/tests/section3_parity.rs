//! Frozen SciPy 1.18.1 oracle parity tests for Section 3 (`windows`, `design`, `spectral`)
//! and exact 0-ULP bit-parity checks between pure Rust and `--features rattle` Wave 5 kernels.

use std::path::PathBuf;

use rattle_signal::{
    BesselNorm, ConvMode, DetrendType, FilterType, FindPeaksOptions, PadType, SavgolMode,
    SpectralScaling, WindowType, bartlett, bessel_sos, blackman, blackmanharris, butter_ba,
    butter_sos, cheby1_sos, cheby2_sos, coherence_f64, csd_accum_f64, csd_f64, detrend_f64,
    fftconvolve_1d_f64, fftconvolve_2d_f64, filtfilt_f64, find_peaks_f64, firwin, flattop, freqz,
    gaussian_window, hamming, hann, hilbert_f64, istft_f64, kaiser, lombscargle_f64,
    lombscargle_step_f64, peak_prominences_f64, periodogram_f64, psd_accum_f64, resample_f64,
    savgol_coeffs, savgol_filter_f64, sosfreqz, spectral, stft_f64, tukey, welch_f64,
    window_mul_f64, window_sub_mul_f64,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("oracle")
}

fn read_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(format!("{name}.f64"))).expect(name);
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn max_abs_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

fn assert_bit_exact_f64(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch at index {i}: actual={a:?} ({:#018x}) vs expected={e:?} ({:#018x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

// ============================================================================
// 1. Direct 0-ULP kernel parity: pure Rust vs dispatched (Rattle AVX2 Wave 5)
// ============================================================================

#[test]
fn kernel_bit_exact_all_section3_wave5_primitives() {
    let n = 131; // exercises 16-wide + 4-wide + scalar tail (131 = 8*16 + 0*4 + 3)
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
    let w: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).cos()).collect();
    let xr: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
    let xi: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).cos()).collect();
    let yr: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos()).collect();
    let yi: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();

    // window_mul_f64
    let (mut o_ref, mut o_dis) = (vec![0.0; n], vec![0.0; n]);
    spectral::window_mul_f64_rust(&x, &w, &mut o_ref);
    window_mul_f64(&x, &w, &mut o_dis);
    assert_bit_exact_f64(&o_dis, &o_ref, "window_mul_f64");

    // window_sub_mul_f64
    let (mut s_ref, mut s_dis) = (vec![0.0; n], vec![0.0; n]);
    spectral::window_sub_mul_f64_rust(&x, 0.3125, &w, &mut s_ref);
    window_sub_mul_f64(&x, 0.3125, &w, &mut s_dis);
    assert_bit_exact_f64(&s_dis, &s_ref, "window_sub_mul_f64");

    // psd_accum_f64
    let mut p_ref: Vec<f64> = (0..n).map(|i| (i as f64) * 0.05).collect();
    let mut p_dis = p_ref.clone();
    spectral::psd_accum_f64_rust(&xr, &xi, &mut p_ref);
    psd_accum_f64(&xr, &xi, &mut p_dis);
    assert_bit_exact_f64(&p_dis, &p_ref, "psd_accum_f64");

    // csd_accum_f64
    let mut cr_ref: Vec<f64> = (0..n).map(|i| (i as f64) * 0.03).collect();
    let mut ci_ref: Vec<f64> = (0..n).map(|i| -(i as f64) * 0.02).collect();
    let (mut cr_dis, mut ci_dis) = (cr_ref.clone(), ci_ref.clone());
    spectral::csd_accum_f64_rust(&xr, &xi, &yr, &yi, &mut cr_ref, &mut ci_ref);
    csd_accum_f64(&xr, &xi, &yr, &yi, &mut cr_dis, &mut ci_dis);
    assert_bit_exact_f64(&cr_dis, &cr_ref, "csd_accum_f64 re");
    assert_bit_exact_f64(&ci_dis, &ci_ref, "csd_accum_f64 im");

    // lombscargle_step_f64
    let nb = 37;
    let y_blk: Vec<[f64; 4]> = (0..nb)
        .map(|b| std::array::from_fn(|l| ((b * 4 + l) as f64 * 0.23).sin()))
        .collect();
    let c_in: Vec<[f64; 4]> = (0..nb)
        .map(|b| std::array::from_fn(|l| ((b * 4 + l) as f64 * 0.17).cos()))
        .collect();
    let s_in: Vec<[f64; 4]> = (0..nb)
        .map(|b| std::array::from_fn(|l| ((b * 4 + l) as f64 * 0.17).sin()))
        .collect();
    let dc: Vec<[f64; 4]> = (0..nb)
        .map(|b| std::array::from_fn(|l| ((b * 4 + l) as f64 * 0.05).cos()))
        .collect();
    let ds: Vec<[f64; 4]> = (0..nb)
        .map(|b| std::array::from_fn(|l| ((b * 4 + l) as f64 * 0.05).sin()))
        .collect();
    let (mut co_ref, mut so_ref) = (vec![[0.0; 4]; nb], vec![[0.0; 4]; nb]);
    let (mut co_dis, mut so_dis) = (vec![[0.0; 4]; nb], vec![[0.0; 4]; nb]);
    let mut acc_ref = [[0.1, -0.2, 0.3, -0.4]; 4];
    let mut acc_dis = acc_ref;
    spectral::lombscargle_step_f64_rust(
        &y_blk,
        &c_in,
        &s_in,
        &dc,
        &ds,
        &mut co_ref,
        &mut so_ref,
        &mut acc_ref,
    );
    lombscargle_step_f64(
        &y_blk,
        &c_in,
        &s_in,
        &dc,
        &ds,
        &mut co_dis,
        &mut so_dis,
        &mut acc_dis,
    );
    for row in 0..4 {
        assert_bit_exact_f64(&acc_dis[row], &acc_ref[row], &format!("ls acc[{row}]"));
    }
    for b in 0..nb {
        assert_bit_exact_f64(&co_dis[b], &co_ref[b], &format!("ls c_out[{b}]"));
        assert_bit_exact_f64(&so_dis[b], &so_ref[b], &format!("ls s_out[{b}]"));
    }
}

// ============================================================================
// 2. Windows oracle parity vs SciPy 1.18.1
// ============================================================================

#[test]
fn windows_parity_vs_scipy() {
    let cases: [(&str, Vec<f64>, f64); 10] = [
        ("s3_win_hann_64_per", hann(64, false), 1e-14),
        ("s3_win_hann_65_sym", hann(65, true), 1e-14),
        ("s3_win_hamming_64_per", hamming(64, false), 1e-14),
        ("s3_win_blackman_65_sym", blackman(65, true), 1e-14),
        (
            "s3_win_blackmanharris_65_sym",
            blackmanharris(65, true),
            1e-14,
        ),
        ("s3_win_bartlett_65_sym", bartlett(65, true), 1e-14),
        ("s3_win_flattop_65_sym", flattop(65, true), 1e-14),
        ("s3_win_kaiser_65_sym", kaiser(65, 8.6, true), 1e-14),
        ("s3_win_tukey_64_per", tukey(64, 0.25, false), 1e-14),
        (
            "s3_win_gaussian_65_sym",
            gaussian_window(65, 7.5, true),
            1e-14,
        ),
    ];
    for (name, got, tol) in cases {
        let exp = read_f64(name);
        let err = max_abs_err(&got, &exp);
        assert!(err < tol, "{name}: max_err={err:e} >= {tol:e}");
    }
}

// ============================================================================
// 3. Filter design (`butter`, `cheby1`, `cheby2`, `bessel`, `freqz`, `firwin`, `savgol`, `filtfilt`)
// ============================================================================

fn flatten_sos(sos: &[[f64; 6]]) -> Vec<f64> {
    sos.iter().flat_map(|s| s.iter().copied()).collect()
}

#[test]
fn iir_design_and_freqz_parity_vs_scipy() {
    let sos_cases: [(&str, Vec<[f64; 6]>, f64); 8] = [
        (
            "s3_butter_lp4_sos",
            butter_sos(4, &[0.25], FilterType::Lowpass),
            1e-12,
        ),
        (
            "s3_butter_hp5_sos",
            butter_sos(5, &[0.35], FilterType::Highpass),
            1e-12,
        ),
        (
            "s3_butter_bp4_sos",
            butter_sos(4, &[0.1, 0.4], FilterType::Bandpass),
            1e-12,
        ),
        (
            "s3_butter_bs3_sos",
            butter_sos(3, &[0.15, 0.45], FilterType::Bandstop),
            1e-12,
        ),
        (
            "s3_cheby1_bp4_sos",
            cheby1_sos(4, 1.5, &[0.12, 0.38], FilterType::Bandpass),
            1e-12,
        ),
        (
            "s3_cheby2_lp5_sos",
            cheby2_sos(5, 40.0, &[0.3], FilterType::Lowpass),
            1e-12,
        ),
        (
            "s3_bessel_lp4_phase_sos",
            bessel_sos(4, &[0.25], FilterType::Lowpass, BesselNorm::Phase),
            1e-11,
        ),
        (
            "s3_bessel_hp3_mag_sos",
            bessel_sos(3, &[0.3], FilterType::Highpass, BesselNorm::Mag),
            1e-10,
        ),
    ];
    for (name, got_sos, tol) in sos_cases {
        let exp_flat = read_f64(name);
        let exp_sos: Vec<[f64; 6]> = exp_flat.as_chunks::<6>().0.to_vec();
        // Verify both direct SOS coefficients AND exact frequency response agreement!
        let err_coef = max_abs_err(&flatten_sos(&got_sos), &exp_flat);
        let (_, gr, gi) = sosfreqz(&got_sos, 128, false);
        let (_, er, ei) = sosfreqz(&exp_sos, 128, false);
        let err_h = max_abs_err(&gr, &er).max(max_abs_err(&gi, &ei));
        assert!(
            err_coef < tol && err_h < tol,
            "{name}: coef_err={err_coef:e}, freqz_err={err_h:e} >= {tol:e}"
        );
    }

    let (b, a) = butter_ba(4, &[0.25], FilterType::Lowpass);
    assert!(max_abs_err(&b, &read_f64("s3_butter_lp4_b")) < 1e-12);
    assert!(max_abs_err(&a, &read_f64("s3_butter_lp4_a")) < 1e-12);

    let (w, hr, hi) = freqz(&b, &a, 256, false);
    assert!(max_abs_err(&w, &read_f64("s3_freqz_w")) < 1e-14);
    assert!(max_abs_err(&hr, &read_f64("s3_freqz_re")) < 1e-12);
    assert!(max_abs_err(&hi, &read_f64("s3_freqz_im")) < 1e-12);

    let bp4 = butter_sos(4, &[0.1, 0.4], FilterType::Bandpass);
    let (sw, shr, shi) = sosfreqz(&bp4, 256, false);
    assert!(max_abs_err(&sw, &read_f64("s3_sosfreqz_w")) < 1e-14);
    assert!(max_abs_err(&shr, &read_f64("s3_sosfreqz_re")) < 1e-12);
    assert!(max_abs_err(&shi, &read_f64("s3_sosfreqz_im")) < 1e-12);
}

#[test]
fn firwin_savgol_and_filtfilt_parity_vs_scipy() {
    assert!(
        max_abs_err(
            &firwin(65, &[0.25], WindowType::Hamming, FilterType::Lowpass),
            &read_f64("s3_firwin_lp65")
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin(65, &[0.3], WindowType::Hann, FilterType::Highpass),
            &read_f64("s3_firwin_hp65")
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin(65, &[0.15, 0.4], WindowType::Blackman, FilterType::Bandpass),
            &read_f64("s3_firwin_bp65")
        ) < 1e-14
    );

    assert!(
        max_abs_err(
            &savgol_coeffs(11, 3, 0, 1.0),
            &read_f64("s3_savgol_c_11_3_d0")
        ) < 1e-13
    );
    assert!(
        max_abs_err(
            &savgol_coeffs(11, 3, 1, 0.5),
            &read_f64("s3_savgol_c_11_3_d1")
        ) < 1e-13
    );

    let sg_in = read_f64("s3_savgol_in");
    let sg_interp = savgol_filter_f64(&sg_in, 11, 3, 0, 1.0, SavgolMode::Interp, 0.0);
    let sg_mirror = savgol_filter_f64(&sg_in, 11, 3, 0, 1.0, SavgolMode::Mirror, 0.0);
    assert!(max_abs_err(&sg_interp, &read_f64("s3_savgol_out_interp")) < 1e-12);
    assert!(max_abs_err(&sg_mirror, &read_f64("s3_savgol_out_mirror")) < 1e-12);

    let (b, a) = butter_ba(4, &[0.25], FilterType::Lowpass);
    let ff_in = read_f64("s3_filtfilt_in");
    let ff_out = filtfilt_f64(&b, &a, &ff_in, PadType::Odd, None);
    assert!(max_abs_err(&ff_out, &read_f64("s3_filtfilt_out")) < 1e-11);
}

// ============================================================================
// 4. Spectral, STFT, FFTConvolve, Hilbert, Resample, Peaks, Lomb-Scargle
// ============================================================================

#[test]
fn detrend_fftconvolve_hilbert_resample_parity_vs_scipy() {
    let dt_in = read_f64("s3_detrend_in");
    assert!(
        max_abs_err(
            &detrend_f64(&dt_in, DetrendType::Constant),
            &read_f64("s3_detrend_const")
        ) < 1e-13
    );
    assert!(
        max_abs_err(
            &detrend_f64(&dt_in, DetrendType::Linear),
            &read_f64("s3_detrend_lin")
        ) < 1e-12
    );

    let a1 = read_f64("s3_fftconv1d_a");
    let b1 = read_f64("s3_fftconv1d_b");
    assert!(
        max_abs_err(
            &fftconvolve_1d_f64(&a1, &b1, ConvMode::Full),
            &read_f64("s3_fftconv1d_full")
        ) < 1e-11
    );
    assert!(
        max_abs_err(
            &fftconvolve_1d_f64(&a1, &b1, ConvMode::Same),
            &read_f64("s3_fftconv1d_same")
        ) < 1e-11
    );
    assert!(
        max_abs_err(
            &fftconvolve_1d_f64(&a1, &b1, ConvMode::Valid),
            &read_f64("s3_fftconv1d_valid")
        ) < 1e-11
    );

    let a2 = read_f64("s3_fftconv2d_a");
    let b2 = read_f64("s3_fftconv2d_b");
    let (c2, oh, ow) = fftconvolve_2d_f64(&a2, 64, 80, &b2, 11, 13, ConvMode::Same);
    assert_eq!((oh, ow), (64, 80));
    assert!(max_abs_err(&c2, &read_f64("s3_fftconv2d_same")) < 1e-11);

    let (he_r, he_i) = hilbert_f64(&read_f64("s3_hilbert_even_in"));
    assert!(max_abs_err(&he_r, &read_f64("s3_hilbert_even_re")) < 1e-12);
    assert!(max_abs_err(&he_i, &read_f64("s3_hilbert_even_im")) < 1e-12);

    let (ho_r, ho_i) = hilbert_f64(&read_f64("s3_hilbert_odd_in"));
    assert!(max_abs_err(&ho_r, &read_f64("s3_hilbert_odd_re")) < 1e-12);
    assert!(max_abs_err(&ho_i, &read_f64("s3_hilbert_odd_im")) < 1e-12);

    let rs_in = read_f64("s3_resample_in");
    assert!(max_abs_err(&resample_f64(&rs_in, 768), &read_f64("s3_resample_up768")) < 1e-12);
    assert!(max_abs_err(&resample_f64(&rs_in, 300), &read_f64("s3_resample_dn300")) < 1e-12);
}

#[test]
fn welch_csd_coherence_stft_istft_parity_vs_scipy() {
    let x = read_f64("s3_spec_x");
    let y = read_f64("s3_spec_y");

    let (fw, pw_dens) = welch_f64(
        &x,
        1000.0,
        WindowType::Hann,
        256,
        Some(128),
        None,
        DetrendType::Constant,
        SpectralScaling::Density,
    );
    assert!(max_abs_err(&fw, &read_f64("s3_welch_f")) < 1e-14);
    assert!(max_abs_err(&pw_dens, &read_f64("s3_welch_dens")) < 1e-12);

    let (_, pw_spec) = welch_f64(
        &x,
        1000.0,
        WindowType::Hann,
        256,
        Some(128),
        None,
        DetrendType::Linear,
        SpectralScaling::Spectrum,
    );
    assert!(max_abs_err(&pw_spec, &read_f64("s3_welch_spec_lin")) < 1e-11);

    let (fp, pp) = periodogram_f64(
        &x[..1024],
        1000.0,
        WindowType::Hann,
        None,
        DetrendType::Constant,
        SpectralScaling::Density,
    );
    assert!(max_abs_err(&fp, &read_f64("s3_perio_f")) < 1e-14);
    assert!(max_abs_err(&pp, &read_f64("s3_perio_p")) < 1e-12);

    let (_, pxy_r, pxy_i) = csd_f64(
        &x,
        &y,
        1000.0,
        WindowType::Hann,
        256,
        Some(128),
        None,
        DetrendType::Constant,
        SpectralScaling::Density,
    );
    assert!(max_abs_err(&pxy_r, &read_f64("s3_csd_re")) < 1e-12);
    assert!(max_abs_err(&pxy_i, &read_f64("s3_csd_im")) < 1e-12);

    let (_, coh) = coherence_f64(
        &x,
        &y,
        1000.0,
        WindowType::Hann,
        256,
        Some(128),
        None,
        DetrendType::Constant,
    );
    assert!(max_abs_err(&coh, &read_f64("s3_coherence")) < 1e-12);

    let st = stft_f64(
        &x,
        1000.0,
        WindowType::Hann,
        256,
        Some(128),
        None,
        DetrendType::None,
        true,
        true,
    );
    assert!(max_abs_err(&st.freqs, &read_f64("s3_stft_f")) < 1e-14);
    assert!(max_abs_err(&st.times, &read_f64("s3_stft_t")) < 1e-14);
    assert!(max_abs_err(&st.z_re, &read_f64("s3_stft_re")) < 1e-12);
    assert!(max_abs_err(&st.z_im, &read_f64("s3_stft_im")) < 1e-12);

    let (_, x_rec) = istft_f64(
        &st.z_re,
        &st.z_im,
        st.n_freq,
        st.n_frames,
        1000.0,
        WindowType::Hann,
        Some(256),
        Some(128),
        None,
        true,
    );
    assert!(max_abs_err(&x_rec, &read_f64("s3_istft_rec")) < 1e-12);
}

#[test]
fn peaks_and_lombscargle_parity_vs_scipy() {
    let pk_sig = read_f64("s3_peaks_in");
    let all_got = find_peaks_f64(&pk_sig, FindPeaksOptions::default());
    let all_exp: Vec<usize> = read_f64("s3_peaks_all_idx")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(all_got, all_exp, "find_peaks all indices mismatch");

    let pr = peak_prominences_f64(&pk_sig, &all_got, None);
    assert!(max_abs_err(&pr.prominences, &read_f64("s3_peaks_all_prom")) < 1e-14);
    let lb_exp: Vec<usize> = read_f64("s3_peaks_all_lb")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let rb_exp: Vec<usize> = read_f64("s3_peaks_all_rb")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(pr.left_bases, lb_exp);
    assert_eq!(pr.right_bases, rb_exp);

    let filt_got = find_peaks_f64(
        &pk_sig,
        FindPeaksOptions {
            height_min: Some(0.5),
            distance: Some(12),
            prominence_min: Some(0.8),
            ..Default::default()
        },
    );
    let filt_exp: Vec<usize> = read_f64("s3_peaks_filt_idx")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(filt_got, filt_exp, "find_peaks filtered indices mismatch");

    let ls_t = read_f64("s3_ls_t");
    let ls_y = read_f64("s3_ls_y");
    let ls_w = read_f64("s3_ls_w");
    let ls_raw = lombscargle_f64(&ls_t, &ls_y, &ls_w, false, false);
    let ls_norm = lombscargle_f64(&ls_t, &ls_y, &ls_w, true, true);
    assert!(max_abs_err(&ls_raw, &read_f64("s3_ls_raw")) < 1e-10);
    assert!(max_abs_err(&ls_norm, &read_f64("s3_ls_norm")) < 1e-11);
}
