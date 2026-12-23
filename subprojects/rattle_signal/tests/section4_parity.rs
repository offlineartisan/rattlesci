//! Frozen SciPy 1.18.1 oracle parity tests for Section 4:
//! - Wave 6 mixed-radix 3 & 5 Stockham AVX2 FFT kernels (0-ULP bit-exact parity)
//! - 5-smooth `fft`/`ifft`/`rfft`/`irfft`/`rfft2`/`irfft2`/`dst`/`idst`/`fftshift`/`next_fast_len`
//! - 3D `ndimage` (`gaussian_filter3d`, `uniform_filter3d`, `spline_filter3d`, `map_coordinates_3d`)
//! - 2D `zoom` / `shift`, O(N) van Herk `minimum_filter` / `maximum_filter`, `median_filter` /
//!   `percentile_filter`, binary morphology (`binary_erosion`, `binary_dilation`), `label_2d`,
//!   O(H·W) `distance_transform_edt_2d`
//! - Elliptic (Cauer) IIR filter design (`ellipap`, `ellip_sos`) and order selection
//!   (`buttord_lp_hp`, `cheb1ord_lp_hp`, `cheb2ord_lp_hp`)

use std::path::PathBuf;

use rattle_signal::{
    DctNorm, FilterType, NdMode, binary_dilation_2d, binary_erosion_2d, buttord_lp_hp,
    cheb1ord_lp_hp, cheb2ord_lp_hp, distance_transform_edt_2d, dst_f64, ellip_sos, fft, fft_f64,
    fft_stockham_radix3_group_f64, fft_stockham_radix5_group_f64, fftshift, gaussian_filter3d_f64,
    idst_f64, ifft_f64, ifftshift, irfft_f64, irfft2_f64, is_5smooth, label_2d,
    map_coordinates_3d_f64, maximum_filter1d_f64, maximum_filter2d_f64, median_filter1d_f64,
    median_filter2d_f64, minimum_filter1d_f64, minimum_filter2d_f64, next_fast_len,
    percentile_filter1d_f64, rfft_f64, rfft2_f64, shift_2d_f64, sosfreqz, spline_filter3d_f64,
    uniform_filter3d_f64, zoom_2d_f64,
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
// 1. Wave 6 0-ULP bit-exact kernel parity: pure Rust vs proved Rattle AVX2
// ============================================================================

#[test]
fn kernel_bit_exact_wave6_radix3_radix5() {
    let c3 = -0.5_f64;
    let s3_mag = 0.5_f64 * 3.0_f64.sqrt();
    for &(m, qm, s3, ns3, tag) in &[
        (12usize, 60usize, -s3_mag, s3_mag, "r3 fwd m=12"),
        (12usize, 60usize, s3_mag, -s3_mag, "r3 inv m=12"),
        (5usize, 25usize, -s3_mag, s3_mag, "r3 fwd m=5"),
    ] {
        let in_len = 3 * qm;
        let out_len = 3 * m;
        let in_r: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.27).sin()).collect();
        let in_i: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.19).cos()).collect();
        let wr: Vec<f64> = (0..2 * m).map(|i| ((i as f64) * 0.17).cos()).collect();
        let wi: Vec<f64> = (0..2 * m).map(|i| ((i as f64) * 0.17).sin()).collect();
        let (mut ref_r, mut ref_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        let (mut dis_r, mut dis_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        fft::fft_stockham_radix3_group_f64_rust(
            &in_r, &in_i, &mut ref_r, &mut ref_i, &wr, &wi, m, qm, c3, s3, ns3,
        );
        fft_stockham_radix3_group_f64(
            &in_r, &in_i, &mut dis_r, &mut dis_i, &wr, &wi, m, qm, c3, s3, ns3,
        );
        assert_bit_exact_f64(&dis_r, &ref_r, &format!("{tag} re"));
        assert_bit_exact_f64(&dis_i, &ref_i, &format!("{tag} im"));
    }

    let c51 = (2.0 * std::f64::consts::PI / 5.0).cos();
    let c52 = (4.0 * std::f64::consts::PI / 5.0).cos();
    let s51_mag = (2.0 * std::f64::consts::PI / 5.0).sin();
    let s52_mag = (4.0 * std::f64::consts::PI / 5.0).sin();
    for &(m, qm, sign, tag) in &[
        (12usize, 60usize, -1.0_f64, "r5 fwd m=12"),
        (12usize, 60usize, 1.0_f64, "r5 inv m=12"),
        (5usize, 25usize, -1.0_f64, "r5 fwd m=5"),
    ] {
        let s51 = sign * s51_mag;
        let ns51 = -s51;
        let s52 = sign * s52_mag;
        let ns52 = -s52;
        let in_len = 5 * qm;
        let out_len = 5 * m;
        let in_r: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.23).sin()).collect();
        let in_i: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.31).cos()).collect();
        let wr: Vec<f64> = (0..4 * m).map(|i| ((i as f64) * 0.13).cos()).collect();
        let wi: Vec<f64> = (0..4 * m).map(|i| ((i as f64) * 0.13).sin()).collect();
        let (mut ref_r, mut ref_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        let (mut dis_r, mut dis_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        fft::fft_stockham_radix5_group_f64_rust(
            &in_r, &in_i, &mut ref_r, &mut ref_i, &wr, &wi, m, qm, c51, c52, s51, ns51, s52, ns52,
        );
        fft_stockham_radix5_group_f64(
            &in_r, &in_i, &mut dis_r, &mut dis_i, &wr, &wi, m, qm, c51, c52, s51, ns51, s52, ns52,
        );
        assert_bit_exact_f64(&dis_r, &ref_r, &format!("{tag} re"));
        assert_bit_exact_f64(&dis_i, &ref_i, &format!("{tag} im"));
    }
}

// ============================================================================
// 2. Mixed-radix 5-smooth FFT, rfft2/irfft2, dst/idst, fftshift, next_fast_len
// ============================================================================

#[test]
fn mixed_radix_fft_rfft2_dst_fftshift_parity_vs_scipy() {
    for n in [288usize, 300, 480] {
        assert!(is_5smooth(n));
        let xr = read_f64(&format!("s4_fft_{n}_in_re"));
        let xi = read_f64(&format!("s4_fft_{n}_in_im"));
        let exp_re = read_f64(&format!("s4_fft_{n}_out_re"));
        let exp_im = read_f64(&format!("s4_fft_{n}_out_im"));
        let (yr, yi) = fft_f64(&xr, &xi);
        let er = max_abs_err(&yr, &exp_re);
        let ei = max_abs_err(&yi, &exp_im);
        assert!(er <= 1e-11 && ei <= 1e-11, "fft {n} err=({er:e}, {ei:e})");

        let (br, bi) = ifft_f64(&yr, &yi);
        assert!(max_abs_err(&br, &xr) <= 1e-12, "ifft {n} re roundtrip");
        assert!(max_abs_err(&bi, &xi) <= 1e-12, "ifft {n} im roundtrip");

        let exp_rre = read_f64(&format!("s4_rfft_{n}_out_re"));
        let exp_rim = read_f64(&format!("s4_rfft_{n}_out_im"));
        let (rr, ri) = rfft_f64(&xr);
        let rer = max_abs_err(&rr, &exp_rre);
        let rei = max_abs_err(&ri, &exp_rim);
        assert!(
            rer <= 1e-11 && rei <= 1e-11,
            "rfft {n} err=({rer:e}, {rei:e})"
        );
        let rback = irfft_f64(&rr, &ri, Some(n));
        assert!(max_abs_err(&rback, &xr) <= 1e-12, "irfft {n} roundtrip");
    }

    // Odd 5-smooth length (e.g., 45 = 3^2 * 5, 75 = 3 * 5^2)
    for n in [15usize, 45, 75] {
        assert!(is_5smooth(n));
        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let (rr, ri) = rfft_f64(&x);
        let back = irfft_f64(&rr, &ri, Some(n));
        assert!(max_abs_err(&back, &x) <= 1e-12, "odd rfft {n} roundtrip");
    }

    // rfft2 / irfft2 (64 x 60 — mixed power-of-2 & 5-smooth)
    let img = read_f64("s4_rfft2_in");
    let exp_r2_re = read_f64("s4_rfft2_out_re");
    let exp_r2_im = read_f64("s4_rfft2_out_im");
    let (r2_re, r2_im, rows, h_cols) = rfft2_f64(&img, 64, 60);
    assert_eq!((rows, h_cols), (64, 31));
    let e_r2_re = max_abs_err(&r2_re, &exp_r2_re);
    let e_r2_im = max_abs_err(&r2_im, &exp_r2_im);
    assert!(
        e_r2_re <= 1e-10 && e_r2_im <= 1e-10,
        "rfft2 64x60 err=({e_r2_re:e}, {e_r2_im:e})"
    );
    let r2_back = irfft2_f64(&r2_re, &r2_im, rows, h_cols, Some(60));
    assert!(max_abs_err(&r2_back, &img) <= 1e-12, "irfft2 roundtrip");

    // DST-II / IDST-II
    let dst_in = read_f64("s4_dst_in");
    let exp_dst_none = read_f64("s4_dst_none");
    let exp_dst_ortho = read_f64("s4_dst_ortho");
    let exp_idst_ortho = read_f64("s4_idst_ortho");

    let d_none = dst_f64(&dst_in, DctNorm::Backward);
    let e_dn = max_abs_err(&d_none, &exp_dst_none);
    assert!(e_dn <= 1e-11, "dst backward err={e_dn:e}");
    let d_none_rt = idst_f64(&d_none, DctNorm::Backward);
    assert!(max_abs_err(&d_none_rt, &dst_in) <= 1e-12);

    let d_ortho = dst_f64(&dst_in, DctNorm::Ortho);
    let e_do = max_abs_err(&d_ortho, &exp_dst_ortho);
    assert!(e_do <= 1e-12, "dst ortho err={e_do:e}");

    let id_ortho = idst_f64(&dst_in, DctNorm::Ortho);
    let e_ido = max_abs_err(&id_ortho, &exp_idst_ortho);
    assert!(e_ido <= 1e-12, "idst ortho err={e_ido:e}");

    // fftshift / ifftshift (even & odd)
    assert_eq!(fftshift(&[0, 1, 2, 3]), vec![2, 3, 0, 1]);
    assert_eq!(ifftshift(&[2, 3, 0, 1]), vec![0, 1, 2, 3]);
    assert_eq!(fftshift(&[0, 1, 2, 3, 4]), vec![3, 4, 0, 1, 2]);
    assert_eq!(ifftshift(&[3, 4, 0, 1, 2]), vec![0, 1, 2, 3, 4]);

    // 5-smooth next_fast_len
    assert_eq!(next_fast_len(286), 288);
    assert_eq!(next_fast_len(65792), 67500);
    assert_eq!(next_fast_len(48000), 48000);
}

// ============================================================================
// 3. 3D ndimage + 2D zoom & shift parity vs frozen SciPy 1.18.1
// ============================================================================

#[test]
fn ndimage_3d_zoom_shift_parity_vs_scipy() {
    let vol32 = read_f64("s4_vol32");
    let exp_g3 = read_f64("s4_gauss3d_out");
    let out_g3 = gaussian_filter3d_f64(&vol32, 32, 32, 32, [1.5, 2.0, 1.2], NdMode::Reflect, 4.0);
    let eg3 = max_abs_err(&out_g3, &exp_g3);
    assert!(eg3 <= 1e-12, "gaussian_filter3d err={eg3:e}");

    let exp_u3 = read_f64("s4_unif3d_out");
    let out_u3 = uniform_filter3d_f64(&vol32, 32, 32, 32, [3, 5, 3], NdMode::Reflect);
    let eu3 = max_abs_err(&out_u3, &exp_u3);
    assert!(eu3 <= 1e-12, "uniform_filter3d err={eu3:e}");

    let vol24 = read_f64("s4_vol24");
    let exp_sp3 = read_f64("s4_spline3d_out");
    let out_sp3 = spline_filter3d_f64(&vol24, 24, 24, 24, 3, NdMode::Mirror);
    let esp3 = max_abs_err(&out_sp3, &exp_sp3);
    assert!(esp3 <= 1e-11, "spline_filter3d err={esp3:e}");

    let cz = read_f64("s4_map3d_cz");
    let cy = read_f64("s4_map3d_cy");
    let cx = read_f64("s4_map3d_cx");
    let exp_m3 = read_f64("s4_map3d_out");
    let out_m3 =
        map_coordinates_3d_f64(&vol24, 24, 24, 24, &cz, &cy, &cx, 3, NdMode::Reflect, true);
    let em3 = max_abs_err(&out_m3, &exp_m3);
    assert!(em3 <= 1e-11, "map_coordinates_3d err={em3:e}");

    let img32 = read_f64("s4_img32x40");
    let exp_zoom = read_f64("s4_zoom2d_out");
    let (out_zoom, zr, zc) = zoom_2d_f64(&img32, 32, 40, 1.5, 0.75, 3, NdMode::Reflect);
    assert_eq!((zr, zc), (48, 30));
    let ez = max_abs_err(&out_zoom, &exp_zoom);
    assert!(ez <= 1e-11, "zoom_2d err={ez:e}");

    let exp_shift = read_f64("s4_shift2d_out");
    let out_shift = shift_2d_f64(&img32, 32, 40, 2.3, -1.7, 3, NdMode::Reflect);
    let es = max_abs_err(&out_shift, &exp_shift);
    assert!(es <= 1e-11, "shift_2d err={es:e}");
}

// ============================================================================
// 4. Rank, median, percentile, binary morphology, label & EDT parity vs SciPy
// ============================================================================

#[test]
fn ndimage_rank_median_morphology_edt_parity_vs_scipy() {
    let sig1 = read_f64("s4_rank_in1d");
    assert_bit_exact_f64(
        &minimum_filter1d_f64(&sig1, 9, NdMode::Reflect),
        &read_f64("s4_min1d_out"),
        "minimum_filter1d",
    );
    assert_bit_exact_f64(
        &maximum_filter1d_f64(&sig1, 9, NdMode::Reflect),
        &read_f64("s4_max1d_out"),
        "maximum_filter1d",
    );
    assert_bit_exact_f64(
        &median_filter1d_f64(&sig1, 7, NdMode::Reflect),
        &read_f64("s4_med1d_out"),
        "median_filter1d",
    );
    assert_bit_exact_f64(
        &percentile_filter1d_f64(&sig1, 25.0, 9, NdMode::Reflect),
        &read_f64("s4_pct1d_out"),
        "percentile_filter1d",
    );

    let img64 = read_f64("s4_img64");
    assert_bit_exact_f64(
        &minimum_filter2d_f64(&img64, 64, 64, 7, 7, NdMode::Reflect),
        &read_f64("s4_min2d_out"),
        "minimum_filter2d",
    );
    assert_bit_exact_f64(
        &maximum_filter2d_f64(&img64, 64, 64, 7, 7, NdMode::Reflect),
        &read_f64("s4_max2d_out"),
        "maximum_filter2d",
    );

    // 48x48 slice of img64 (rows 0..48, cols 0..48)
    let mut img48 = Vec::with_capacity(48 * 48);
    for r in 0..48 {
        img48.extend_from_slice(&img64[r * 64..r * 64 + 48]);
    }
    assert_bit_exact_f64(
        &median_filter2d_f64(&img48, 48, 48, 5, 5, NdMode::Reflect),
        &read_f64("s4_med2d_out"),
        "median_filter2d 5x5",
    );

    // Binary morphology + connected-component labeling (48x48)
    let mask48: Vec<bool> = read_f64("s4_mask48").into_iter().map(|v| v > 0.5).collect();
    let exp_ec: Vec<bool> = read_f64("s4_bin_erode_cross")
        .into_iter()
        .map(|v| v > 0.5)
        .collect();
    let exp_dc: Vec<bool> = read_f64("s4_bin_dilate_cross")
        .into_iter()
        .map(|v| v > 0.5)
        .collect();
    let exp_ef: Vec<bool> = read_f64("s4_bin_erode_full")
        .into_iter()
        .map(|v| v > 0.5)
        .collect();
    assert_eq!(binary_erosion_2d(&mask48, 48, 48, false), exp_ec);
    assert_eq!(binary_dilation_2d(&mask48, 48, 48, false), exp_dc);
    assert_eq!(binary_erosion_2d(&mask48, 48, 48, true), exp_ef);

    let (lbl4, n4) = label_2d(&mask48, 48, 48, false);
    let exp_lbl4: Vec<u32> = read_f64("s4_label4")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    assert_eq!(n4, 74);
    assert_eq!(lbl4, exp_lbl4);

    let (lbl8, n8) = label_2d(&mask48, 48, 48, true);
    let exp_lbl8: Vec<u32> = read_f64("s4_label8")
        .into_iter()
        .map(|v| v as u32)
        .collect();
    assert_eq!(n8, 7);
    assert_eq!(lbl8, exp_lbl8);

    // Exact Euclidean Distance Transform (64x64)
    let mask64: Vec<bool> = read_f64("s4_mask64").into_iter().map(|v| v > 0.5).collect();
    let exp_edt = read_f64("s4_edt64");
    let out_edt = distance_transform_edt_2d(&mask64, 64, 64);
    let e_edt = max_abs_err(&out_edt, &exp_edt);
    assert!(e_edt <= 1e-12, "distance_transform_edt_2d err={e_edt:e}");
}

// ============================================================================
// 5. Elliptic (Cauer) IIR design & order selection parity vs frozen SciPy 1.18.1
// ============================================================================

#[test]
fn ellip_and_ord_parity_vs_scipy() {
    let cases: [(&str, Vec<[f64; 6]>); 4] = [
        (
            "s4_ellip_lp4_sos",
            ellip_sos(4, 1.0, 40.0, &[0.25], FilterType::Lowpass),
        ),
        (
            "s4_ellip_hp5_sos",
            ellip_sos(5, 0.5, 50.0, &[0.35], FilterType::Highpass),
        ),
        (
            "s4_ellip_bp4_sos",
            ellip_sos(4, 1.0, 45.0, &[0.15, 0.4], FilterType::Bandpass),
        ),
        (
            "s4_ellip_bs3_sos",
            ellip_sos(3, 1.0, 40.0, &[0.15, 0.45], FilterType::Bandstop),
        ),
    ];

    for (name, got) in cases {
        let exp_flat = read_f64(name);
        let exp: Vec<[f64; 6]> = exp_flat.as_chunks::<6>().0.to_vec();
        assert_eq!(got.len(), exp.len(), "{name}: section count mismatch");

        let got_flat: Vec<f64> = got.iter().flat_map(|s| s.iter().copied()).collect();
        let coeff_err = max_abs_err(&got_flat, &exp_flat);

        // Compare full complex frequency response at 512 points (robust to equivalent pole-zero pairing)
        let (_, gr, gi) = sosfreqz(&got, 512, false);
        let (_, er, ei) = sosfreqz(&exp, 512, false);
        let h_err = max_abs_err(&gr, &er).max(max_abs_err(&gi, &ei));
        assert!(
            h_err <= 1e-10,
            "{name}: freqz err={h_err:e}, coeff_err={coeff_err:e}"
        );
        assert!(
            coeff_err <= 1e-9,
            "{name}: SOS coeff err={coeff_err:e} (freqz err={h_err:e})"
        );
    }

    let exp_ord = read_f64("s4_ord_results");
    let (bo_n, bo_wn) = buttord_lp_hp(0.2, 0.3, 3.0, 40.0);
    let (c1_n, c1_wn) = cheb1ord_lp_hp(0.2, 0.3, 3.0, 40.0);
    let (c2_n, c2_wn) = cheb2ord_lp_hp(0.2, 0.3, 3.0, 40.0);
    assert_eq!(bo_n, exp_ord[0] as usize);
    assert!((bo_wn - exp_ord[1]).abs() <= 1e-12, "buttord wn");
    assert_eq!(c1_n, exp_ord[2] as usize);
    assert!((c1_wn - exp_ord[3]).abs() <= 1e-12, "cheb1ord wn");
    assert_eq!(c2_n, exp_ord[4] as usize);
    assert!((c2_wn - exp_ord[5]).abs() <= 1e-12, "cheb2ord wn");
}
