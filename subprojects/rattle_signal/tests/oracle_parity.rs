//! Frozen SciPy 1.18.1 oracle parity tests and API coverage tests for `rattle-signal`.

use std::path::PathBuf;

use rattle_signal::{
    ConvBoundary, ConvMode, PadType, convolve2d_f32, convolve2d_f64, convolve2d_same_f32,
    convolve2d_same_f64, correlate2d_f32, correlate2d_f64, dsp, lfilter_f32, lfilter_f64,
    lfilter_zi, lfilter_zi_biquad, resample_poly_f64, sosfilt_f32, sosfilt_f64, sosfilt_zi,
    sosfiltfilt_f64, sosfiltfilt_f64_ext, upfirdn_f32, upfirdn_f64,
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

fn read_f32(name: &str) -> Vec<f32> {
    let bytes = std::fs::read(oracle_dir().join(format!("{name}.f32"))).expect(name);
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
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

fn assert_bit_exact_f32(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch at index {i}: actual={a:?} ({:#010x}) vs expected={e:?} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn parity_sosfilt_64ch_f64_bit_exact() {
    let sos_flat = read_f64("sos8_coeffs");
    let sos: Vec<[f64; 6]> = sos_flat.as_chunks::<6>().0.to_vec();
    let x = read_f64("sos64_in");
    let expected = read_f64("sos64_out");
    let mut out = vec![0.0_f64; x.len()];
    let mut zi = vec![0.0_f64; 64 * sos.len() * 2];
    sosfilt_f64(&sos, &x, &mut out, &mut zi, 64, 2048);
    assert_bit_exact_f64(&out, &expected, "sosfilt_64ch_f64");
}

#[test]
fn parity_sosfilt_64ch_f32_bit_exact() {
    let sos_flat = read_f32("sos8_coeffs");
    let sos: Vec<[f32; 6]> = sos_flat.as_chunks::<6>().0.to_vec();
    let x = read_f32("sos64_in");
    let expected = read_f32("sos64_out");
    let mut out = vec![0.0_f32; x.len()];
    let mut zi = vec![0.0_f32; 64 * sos.len() * 2];
    sosfilt_f32(&sos, &x, &mut out, &mut zi, 64, 2048);
    assert_bit_exact_f32(&out, &expected, "sosfilt_64ch_f32");
}

#[test]
fn parity_sosfilt_1ch_long_horizon_f64_bit_exact() {
    let sos_flat = read_f64("sos4_coeffs");
    let sos: Vec<[f64; 6]> = sos_flat.as_chunks::<6>().0.to_vec();
    let x = read_f64("sos1_in");
    let expected = read_f64("sos1_out");
    let mut out = vec![0.0_f64; x.len()];
    let mut zi = vec![0.0_f64; sos.len() * 2];
    sosfilt_f64(&sos, &x, &mut out, &mut zi, 1, 65536);
    assert_bit_exact_f64(&out, &expected, "sosfilt_1ch_65536_f64");
}

#[test]
fn parity_sosfiltfilt_8ch_f64() {
    let sos_flat = read_f64("sos4_coeffs");
    let sos: Vec<[f64; 6]> = sos_flat.as_chunks::<6>().0.to_vec();
    let x = read_f64("sosff_in");
    let expected = read_f64("sosff_out");
    let out = sosfiltfilt_f64(&sos, &x, 8, 1024, None);
    assert_eq!(out.len(), expected.len());
    let max_err = out
        .iter()
        .zip(expected.iter())
        .fold(0.0_f64, |acc, (&a, &e)| acc.max((a - e).abs()));
    assert!(
        max_err <= 1e-12,
        "sosfiltfilt max_err {max_err} exceeded 1e-12"
    );
}

#[test]
fn parity_lfilter_biquad_64ch_f64_bit_exact() {
    let b = read_f64("lfilt_b");
    let a = read_f64("lfilt_a");
    let x = read_f64("sos64_in");
    let expected = read_f64("lfilt64_out");
    let mut out = vec![0.0_f64; x.len()];
    let mut z = vec![0.0_f64; 64 * 2];
    lfilter_f64(&b, &a, &x, &mut out, &mut z, 64, 2048);
    assert_bit_exact_f64(&out, &expected, "lfilter_64ch_f64");
}

#[test]
fn parity_lfilter_biquad_64ch_f32_bit_exact() {
    let b = read_f32("lfilt_b");
    let a = read_f32("lfilt_a");
    let x = read_f32("sos64_in");
    let expected = read_f32("lfilt64_out");
    let mut out = vec![0.0_f32; x.len()];
    let mut z = vec![0.0_f32; 64 * 2];
    lfilter_f32(&b, &a, &x, &mut out, &mut z, 64, 2048);
    assert_bit_exact_f32(&out, &expected, "lfilter_64ch_f32");
}

#[test]
fn parity_upfirdn_1_1_and_3_2_f64_bit_exact() {
    let h65 = read_f64("uf_h65");
    let h61 = read_f64("uf_h61");
    let x = read_f64("uf_in");
    let exp11 = read_f64("uf11_out");
    let exp32 = read_f64("uf32_out");

    let out11 = upfirdn_f64(&h65, &x, 8, 2048, 1, 1);
    assert_bit_exact_f64(&out11, &exp11, "upfirdn_1_1_f64");

    let out32 = upfirdn_f64(&h61, &x, 8, 2048, 3, 2);
    assert_bit_exact_f64(&out32, &exp32, "upfirdn_3_2_f64");
}

#[test]
fn parity_convolve2d_128x128_f64_and_f32() {
    let img64 = read_f64("c2d_img");
    let ker64 = read_f64("c2d_ker");
    let exp64 = read_f64("c2d_out");
    let rust64 = dsp::convolve2d_same_f64_rust(&img64, 128, 128, &ker64, 11, 11);
    let out64 = convolve2d_same_f64(&img64, 128, 128, &ker64, 11, 11);
    assert_bit_exact_f64(&out64, &rust64, "convolve2d_128_f64_rattle_vs_rust");
    let max_err64 = out64
        .iter()
        .zip(exp64.iter())
        .fold(0.0_f64, |acc, (&a, &e)| acc.max((a - e).abs()));
    assert!(
        max_err64 <= 1e-12,
        "convolve2d_f64 max_err {max_err64} > 1e-12"
    );

    let img32 = read_f32("c2d_img");
    let ker32 = read_f32("c2d_ker");
    let exp32 = read_f32("c2d_out");
    let rust32 = dsp::convolve2d_same_f32_rust(&img32, 128, 128, &ker32, 11, 11);
    let out32 = convolve2d_same_f32(&img32, 128, 128, &ker32, 11, 11);
    assert_bit_exact_f32(&out32, &rust32, "convolve2d_128_f32_rattle_vs_rust");
    for (i, (&a, &e)) in out32.iter().zip(exp32.iter()).enumerate() {
        let diff = (a - e).abs();
        let tol = 1e-5_f32 + 1e-5_f32 * e.abs();
        assert!(diff <= tol, "convolve2d_f32[{i}]: diff {diff} > tol {tol}");
    }
}

#[test]
fn lfilter_zi_step_response_steady_state() {
    // 4th-order IIR: filtering a constant 1.0 with zi must output constant dc_gain
    let b = [0.04, 0.16, 0.24, 0.16, 0.04];
    let a = [1.0, -0.8, 0.5, -0.15, 0.03];
    let mut z = lfilter_zi(&b, &a);
    assert_eq!(z.len(), 4);
    let dc_gain: f64 = b.iter().sum::<f64>() / a.iter().sum::<f64>();
    let x = vec![1.0_f64; 64];
    let mut y = vec![0.0_f64; 64];
    lfilter_f64(&b, &a, &x, &mut y, &mut z, 1, 64);
    for (i, &v) in y.iter().enumerate() {
        assert!(
            (v - dc_gain).abs() < 1e-13,
            "step steady-state mismatch at {i}: got {v}, expected {dc_gain}"
        );
    }

    // Biquad consistency between general lfilter_zi and lfilter_zi_biquad
    let bb = [0.06745527, 0.13491055, 0.06745527];
    let aa = [1.0, -1.1429805, 0.4128016];
    let z_gen = lfilter_zi(&bb, &aa);
    let z_biq = lfilter_zi_biquad(bb, aa);
    assert!((z_gen[0] - z_biq[0]).abs() < 1e-15);
    assert!((z_gen[1] - z_biq[1]).abs() < 1e-15);
}

#[test]
fn sosfilt_zi_and_padtypes_preserve_constant() {
    let sos_flat = read_f64("sos4_coeffs");
    let sos: Vec<[f64; 6]> = sos_flat.as_chunks::<6>().0.to_vec();
    let dc_gain: f64 = sos
        .iter()
        .map(|s| (s[0] + s[1] + s[2]) / (s[3] + s[4] + s[5]))
        .product();
    let zi_unit = sosfilt_zi(&sos);
    let mut zi: Vec<f64> = zi_unit
        .iter()
        .flat_map(|p| [p[0] * 3.5, p[1] * 3.5])
        .collect();
    let x = vec![3.5_f64; 256];
    let mut y = vec![0.0_f64; 256];
    sosfilt_f64(&sos, &x, &mut y, &mut zi, 1, 256);
    for &v in &y {
        assert!((v - 3.5 * dc_gain).abs() < 1e-11);
    }

    for pad in [
        PadType::Odd,
        PadType::Even,
        PadType::Constant,
        PadType::None,
    ] {
        let z = sosfiltfilt_f64_ext(&sos, &x, 1, 256, pad, Some(16));
        assert_eq!(z.len(), 256);
        assert!(z.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn convolve2d_and_correlate2d_modes_and_boundaries() {
    let img: Vec<f64> = (1..=25).map(|v| v as f64).collect();
    let ker = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let ker_flip: Vec<f64> = ker.iter().rev().copied().collect();

    for mode in [ConvMode::Full, ConvMode::Same, ConvMode::Valid] {
        for boundary in [ConvBoundary::Fill, ConvBoundary::Symm, ConvBoundary::Wrap] {
            let (conv, ch, cw) = convolve2d_f64(&img, 5, 5, &ker, 3, 3, mode, boundary, 0.0);
            let (corr, rh, rw) = correlate2d_f64(&img, 5, 5, &ker_flip, 3, 3, mode, boundary, 0.0);
            assert_eq!((ch, cw), (rh, rw));
            assert_bit_exact_f64(&conv, &corr, "conv_equals_corr_flipped_odd_kernel");

            let img32: Vec<f32> = img.iter().map(|&v| v as f32).collect();
            let ker32: Vec<f32> = ker.iter().map(|&v| v as f32).collect();
            let kflip32: Vec<f32> = ker_flip.iter().map(|&v| v as f32).collect();
            let (c32, ch32, cw32) = convolve2d_f32(&img32, 5, 5, &ker32, 3, 3, mode, boundary, 0.0);
            let (r32, rh32, rw32) =
                correlate2d_f32(&img32, 5, 5, &kflip32, 3, 3, mode, boundary, 0.0);
            assert_eq!((ch32, cw32), (rh32, rw32));
            assert_bit_exact_f32(&c32, &r32, "conv32_equals_corr32_flipped_odd_kernel");
        }
    }

    // Constant image with normalized kernel under Symm/Wrap must remain exact constant
    let ones = vec![2.5_f64; 16 * 16];
    let box3 = [1.0 / 9.0; 9];
    for boundary in [ConvBoundary::Symm, ConvBoundary::Wrap] {
        let (out, oh, ow) =
            convolve2d_f64(&ones, 16, 16, &box3, 3, 3, ConvMode::Same, boundary, 0.0);
        assert_eq!((oh, ow), (16, 16));
        for &v in &out {
            assert!((v - 2.5).abs() < 1e-14);
        }
    }
}

#[test]
fn resample_poly_and_upfirdn_f32_tails() {
    // Verify Kaiser FIR design matches SciPy 1.18.1 oracle (`uf_h61 = firwin(61, 1/3, ('kaiser', 5.0)) * 3`)
    let h61_oracle = read_f64("uf_h61");
    let h61_rust: Vec<f64> = rattle_signal::firwin_kaiser(61, 1.0 / 3.0, 5.0)
        .into_iter()
        .map(|v| v * 3.0)
        .collect();
    assert_eq!(h61_rust.len(), h61_oracle.len());
    let max_h_err = h61_rust
        .iter()
        .zip(h61_oracle.iter())
        .fold(0.0_f64, |acc, (&a, &e)| acc.max((a - e).abs()));
    assert!(
        max_h_err < 1e-14,
        "firwin_kaiser max_err {max_h_err} >= 1e-14"
    );

    let x = vec![1.0_f64; 3 * 128];
    let (y, out_len) = resample_poly_f64(&x, 3, 128, 3, 2);
    assert_eq!(out_len, 192);
    assert_eq!(y.len(), 3 * 192);
    // Interior of constant signal stays within SciPy's Kaiser(beta=5.0) polyphase ripple (~6.1e-4)
    for ch in 0..3 {
        for k in 40..150 {
            let err = (y[ch * out_len + k] - 1.0).abs();
            assert!(err < 1e-3, "resample_poly interior error {err} >= 1e-3");
        }
    }

    let h32 = [0.25_f32, 0.5, 0.25];
    let x32: Vec<f32> = (0..5 * 37).map(|i| (i as f32 * 0.1).sin()).collect();
    let y_r = dsp::upfirdn_f32_rust(&h32, &x32, 5, 37, 1, 1);
    let y_d = upfirdn_f32(&h32, &x32, 5, 37, 1, 1);
    assert_bit_exact_f32(&y_d, &y_r, "upfirdn_f32_rattle_vs_rust");
}
