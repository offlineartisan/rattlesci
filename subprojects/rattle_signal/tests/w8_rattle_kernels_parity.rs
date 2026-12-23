//! Bit-exact (`0 ULP`) parity tests for the seven Wave 8 proved AVX2 Rattle kernels
//! (`fft_stockham_radix7_group_f64`, `window_accum_f64`, `poly_root_mul_step_f64`,
//! `min_slice_f64`, `max_slice_f64`, `trilinear_interp_f64`, `sqdist_accum_f64`)
//! and the direct `fir_row_accum_f64` dispatcher.

use rattle_signal::fft_ext::fft_stockham_radix7_group_f64_rust;
use rattle_signal::rattle_ffi::{
    fft_stockham_radix7_group_f64, fir_row_accum_f64, fir_row_accum_f64_rust, max_slice_f64,
    max_slice_f64_rust, min_slice_f64, min_slice_f64_rust, poly_root_mul_step_f64,
    poly_root_mul_step_f64_rust, sqdist_accum_f64, sqdist_accum_f64_rust, trilinear_interp_f64,
    trilinear_interp_f64_rust, window_accum_f64, window_accum_f64_rust,
};

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = (*seed >> 11) as f64 / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn fill_vec(seed: &mut u64, n: usize) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|_| lcg(seed)).collect();
    if n >= 4 {
        v[0] = -0.0;
        v[1] = 0.0;
        v[2] = 1e-310;
        v[3] = -1e-310;
    }
    v
}

fn assert_bits_eq(name: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g.is_nan() && w.is_nan() {
            continue;
        }
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{name}[{i}]: got {g:?} ({:#018x}) != want {w:?} ({:#018x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

#[test]
fn w8_fft_stockham_radix7_group_zero_ulp() {
    let mut seed = 0x5738_0001;
    let c71 = (2.0 * std::f64::consts::PI / 7.0).cos();
    let c72 = (4.0 * std::f64::consts::PI / 7.0).cos();
    let c73 = (6.0 * std::f64::consts::PI / 7.0).cos();
    let s71 = -(2.0 * std::f64::consts::PI / 7.0).sin();
    let s72 = -(4.0 * std::f64::consts::PI / 7.0).sin();
    let s73 = -(6.0 * std::f64::consts::PI / 7.0).sin();
    for &(m, q) in &[(4usize, 1usize), (8, 3), (12, 2), (16, 4), (32, 2)] {
        let qm = q * m;
        let in_r = fill_vec(&mut seed, 7 * qm);
        let in_i = fill_vec(&mut seed, 7 * qm);
        let wr = fill_vec(&mut seed, 6 * m);
        let wi = fill_vec(&mut seed, 6 * m);
        let mut got_r = vec![0.0; 7 * m];
        let mut got_i = vec![0.0; 7 * m];
        let mut ref_r = vec![0.0; 7 * m];
        let mut ref_i = vec![0.0; 7 * m];
        fft_stockham_radix7_group_f64(
            &in_r, &in_i, &mut got_r, &mut got_i, &wr, &wi, m, qm, c71, c72, c73, s71, -s71, s72,
            -s72, s73, -s73,
        );
        fft_stockham_radix7_group_f64_rust(
            &in_r, &in_i, &mut ref_r, &mut ref_i, &wr, &wi, m, qm, c71, c72, c73, s71, -s71, s72,
            -s72, s73, -s73,
        );
        assert_bits_eq("radix7_r", &got_r, &ref_r);
        assert_bits_eq("radix7_i", &got_i, &ref_i);
    }
}

#[test]
fn w8_window_accum_zero_ulp() {
    let mut seed = 0x5738_0002;
    for &n in &[0usize, 1, 3, 4, 7, 15, 16, 17, 31, 32, 65, 131] {
        let x = fill_vec(&mut seed, n);
        let w = fill_vec(&mut seed, n);
        let init = fill_vec(&mut seed, n);
        let mut got = init.clone();
        let mut want = init;
        window_accum_f64(&x, &w, &mut got);
        window_accum_f64_rust(&x, &w, &mut want);
        assert_bits_eq("window_accum", &got, &want);
    }
}

#[test]
fn w8_poly_root_mul_step_zero_ulp() {
    let mut seed = 0x5738_0003;
    for &n in &[0usize, 1, 3, 4, 7, 8, 9, 15, 16, 33, 129] {
        let ar0 = fill_vec(&mut seed, n);
        let ai0 = fill_vec(&mut seed, n);
        let zr = fill_vec(&mut seed, n);
        let zi = fill_vec(&mut seed, n);
        let rr = lcg(&mut seed);
        let ri = lcg(&mut seed);
        let (mut got_r, mut got_i) = (ar0.clone(), ai0.clone());
        let (mut ref_r, mut ref_i) = (ar0, ai0);
        poly_root_mul_step_f64(&mut got_r, &mut got_i, &zr, &zi, rr, ri);
        poly_root_mul_step_f64_rust(&mut ref_r, &mut ref_i, &zr, &zi, rr, ri);
        assert_bits_eq("poly_root_mul_r", &got_r, &ref_r);
        assert_bits_eq("poly_root_mul_i", &got_i, &ref_i);
    }
}

#[test]
fn w8_min_max_slice_zero_ulp() {
    let mut seed = 0x5738_0004;
    for &n in &[0usize, 1, 3, 4, 7, 15, 16, 17, 31, 32, 67, 133] {
        let mut a = fill_vec(&mut seed, n);
        let mut b = fill_vec(&mut seed, n);
        if n >= 6 {
            a[4] = f64::NAN;
            b[5] = f64::NAN;
        }
        let mut got_min = vec![0.0; n];
        let mut ref_min = vec![0.0; n];
        let mut got_max = vec![0.0; n];
        let mut ref_max = vec![0.0; n];
        min_slice_f64(&a, &b, &mut got_min);
        min_slice_f64_rust(&a, &b, &mut ref_min);
        max_slice_f64(&a, &b, &mut got_max);
        max_slice_f64_rust(&a, &b, &mut ref_max);
        assert_bits_eq("min_slice", &got_min, &ref_min);
        assert_bits_eq("max_slice", &got_max, &ref_max);
    }
}

#[test]
fn w8_trilinear_interp_zero_ulp() {
    let mut seed = 0x5738_0005;
    for &n in &[0usize, 1, 3, 4, 5, 8, 15, 16, 37, 129] {
        let v000 = fill_vec(&mut seed, n);
        let v001 = fill_vec(&mut seed, n);
        let v010 = fill_vec(&mut seed, n);
        let v011 = fill_vec(&mut seed, n);
        let v100 = fill_vec(&mut seed, n);
        let v101 = fill_vec(&mut seed, n);
        let v110 = fill_vec(&mut seed, n);
        let v111 = fill_vec(&mut seed, n);
        let tx = fill_vec(&mut seed, n);
        let ty = fill_vec(&mut seed, n);
        let tz = fill_vec(&mut seed, n);
        let mut got = vec![0.0; n];
        let mut want = vec![0.0; n];
        trilinear_interp_f64(
            &v000, &v001, &v010, &v011, &v100, &v101, &v110, &v111, &tx, &ty, &tz, &mut got,
        );
        trilinear_interp_f64_rust(
            &v000, &v001, &v010, &v011, &v100, &v101, &v110, &v111, &tx, &ty, &tz, &mut want,
        );
        assert_bits_eq("trilinear_interp", &got, &want);
    }
}

#[test]
fn w8_sqdist_accum_zero_ulp() {
    let mut seed = 0x5738_0006;
    for &n in &[0usize, 1, 3, 4, 7, 15, 16, 17, 31, 32, 65, 131] {
        let x = fill_vec(&mut seed, n);
        let c = lcg(&mut seed);
        let init = fill_vec(&mut seed, n);
        let mut got = init.clone();
        let mut want = init;
        sqdist_accum_f64(&x, c, &mut got);
        sqdist_accum_f64_rust(&x, c, &mut want);
        assert_bits_eq("sqdist_accum", &got, &want);
    }
}

#[test]
fn w8_fir_row_accum_zero_ulp() {
    let mut seed = 0x5738_0007;
    for &(n_out, n_h) in &[
        (0usize, 3usize),
        (1, 5),
        (7, 4),
        (16, 7),
        (37, 9),
        (131, 11),
    ] {
        let x = fill_vec(&mut seed, n_out + n_h);
        let h = fill_vec(&mut seed, n_h);
        let init = fill_vec(&mut seed, n_out);
        let mut got = init.clone();
        let mut want = init;
        fir_row_accum_f64(&x, &h, &mut got);
        fir_row_accum_f64_rust(&x, &h, &mut want);
        assert_bits_eq("fir_row_accum", &got, &want);
    }
}
