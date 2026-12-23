//! Frozen SciPy 1.18.1 oracle parity tests for Section 2 (`ndimage`, `fft`, `interpolate`)
//! and exact 0-ULP bit-parity checks between pure Rust and `--features rattle` kernels.

use std::path::PathBuf;

use rattle_signal::{
    BSpline, CubicBcType, CubicSpline, DctNorm, NdMode, PchipInterpolator, cmul_split_f64,
    convolve1d_f64, correlate1d_f64, correlate1d_sym_f64, dct_f64, fft, fft_f64, fft_into_f64,
    fft_radix2_bfly_f64, fft_stockham_radix4_group_f64, fft_stockham_radix8_group_f64,
    fft_stockham_radix8_m1_f64, fft2_f64, fftfreq, fourier_shift_2d_f64, fourier_shift_row_f64,
    gaussian_filter2d_f64, horner_cubic_const_f64, horner_cubic_f64, idct_f64, ifft_f64, ifft2_f64,
    interp1d_linear, interpolate, irfft_f64, laplace_2d_f64, map_coordinates_2d_f64, ndimage,
    next_fast_len, prewitt_2d_f64, rfft_f64, rfftfreq, sobel_2d_f64, spline_anticausal_bank4_f64,
    spline_anticausal_bank4x4_f64, spline_causal_bank4_f64, spline_causal_bank4x4_f64,
    spline_filter2d_f64, sym_pair_mac_f64, uniform_col_step_f64, uniform_filter2d_f64,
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
// 1. Direct 0-ULP kernel parity: pure Rust vs dispatched (Rattle AVX2 / Base)
// ============================================================================

#[test]
fn kernel_bit_exact_all_section2_primitives() {
    let n = 131;
    let ar: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
    let ai: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21).cos()).collect();
    let br: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).cos()).collect();
    let bi: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();

    // cmul_split_f64
    let (mut r_ref, mut i_ref) = (vec![0.0; n], vec![0.0; n]);
    let (mut r_dis, mut i_dis) = (vec![0.0; n], vec![0.0; n]);
    ndimage::cmul_split_f64_rust(&ar, &ai, &br, &bi, &mut r_ref, &mut i_ref);
    cmul_split_f64(&ar, &ai, &br, &bi, &mut r_dis, &mut i_dis);
    assert_bit_exact_f64(&r_dis, &r_ref, "cmul_split_f64 re");
    assert_bit_exact_f64(&i_dis, &i_ref, "cmul_split_f64 im");

    // fft_radix2_bfly_f64
    let (mut ur1, mut ui1, mut vr1, mut vi1) = (ar.clone(), ai.clone(), br.clone(), bi.clone());
    let (mut ur2, mut ui2, mut vr2, mut vi2) = (ar.clone(), ai.clone(), br.clone(), bi.clone());
    fft::fft_radix2_bfly_f64_rust(&mut ur1, &mut ui1, &mut vr1, &mut vi1, &br, &bi);
    fft_radix2_bfly_f64(&mut ur2, &mut ui2, &mut vr2, &mut vi2, &br, &bi);
    assert_bit_exact_f64(&ur2, &ur1, "fft_radix2_bfly ur");
    assert_bit_exact_f64(&ui2, &ui1, "fft_radix2_bfly ui");
    assert_bit_exact_f64(&vr2, &vr1, "fft_radix2_bfly vr");
    assert_bit_exact_f64(&vi2, &vi1, "fft_radix2_bfly vi");

    // correlate1d_sym_f64
    let w_half = [0.05, 0.15, 0.25];
    let w_center = 0.4;
    let out_len = n - 2 * w_half.len();
    let mut c_ref = vec![0.0; out_len];
    let mut c_dis = vec![0.0; out_len];
    ndimage::correlate1d_sym_f64_rust(&ar, w_center, &w_half, &mut c_ref);
    correlate1d_sym_f64(&ar, w_center, &w_half, &mut c_dis);
    assert_bit_exact_f64(&c_dis, &c_ref, "correlate1d_sym_f64");

    // spline_causal_bank4_f64 & spline_anticausal_bank4_f64
    let pole = -0.2679491924311227_f64;
    let mut b_ref: Vec<[f64; 4]> = (0..67).map(|i| [ar[i], ai[i], br[i], bi[i]]).collect();
    let mut b_dis = b_ref.clone();
    ndimage::spline_causal_bank4_f64_rust(pole, &mut b_ref);
    spline_causal_bank4_f64(pole, &mut b_dis);
    for (idx, (a, e)) in b_dis.iter().zip(b_ref.iter()).enumerate() {
        assert_bit_exact_f64(a, e, &format!("spline_causal_bank4[{idx}]"));
    }
    ndimage::spline_anticausal_bank4_f64_rust(pole, &mut b_ref);
    spline_anticausal_bank4_f64(pole, &mut b_dis);
    for (idx, (a, e)) in b_dis.iter().zip(b_ref.iter()).enumerate() {
        assert_bit_exact_f64(a, e, &format!("spline_anticausal_bank4[{idx}]"));
    }

    // horner_cubic_f64
    let t: Vec<f64> = (0..n).map(|i| (i as f64) * 0.017 - 0.5).collect();
    let mut h_ref = vec![0.0; n];
    let mut h_dis = vec![0.0; n];
    interpolate::horner_cubic_f64_rust(&ar, &ai, &br, &bi, &t, &mut h_ref);
    horner_cubic_f64(&ar, &ai, &br, &bi, &t, &mut h_dis);
    assert_bit_exact_f64(&h_dis, &h_ref, "horner_cubic_f64");

    // fft_stockham_radix4_group_f64 (both AVX2 m%4==0 and scalar tail m%4!=0, fwd & inv)
    for &(m, qm, s, ns, tag) in &[
        (12usize, 36usize, -1.0_f64, 1.0_f64, "r4 fwd m=12"),
        (12usize, 36usize, 1.0_f64, -1.0_f64, "r4 inv m=12"),
        (5usize, 15usize, -1.0_f64, 1.0_f64, "r4 fwd m=5"),
    ] {
        let in_len = 4 * qm;
        let out_len = 4 * m;
        let in_r: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.29).sin()).collect();
        let in_i: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.17).cos()).collect();
        let wr: Vec<f64> = (0..3 * m).map(|i| ((i as f64) * 0.19).cos()).collect();
        let wi: Vec<f64> = (0..3 * m).map(|i| ((i as f64) * 0.19).sin()).collect();
        let (mut ref_r, mut ref_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        let (mut dis_r, mut dis_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        fft::fft_stockham_radix4_group_f64_rust(
            &in_r, &in_i, &mut ref_r, &mut ref_i, &wr, &wi, m, qm, s, ns,
        );
        fft_stockham_radix4_group_f64(&in_r, &in_i, &mut dis_r, &mut dis_i, &wr, &wi, m, qm, s, ns);
        assert_bit_exact_f64(&dis_r, &ref_r, &format!("{tag} re"));
        assert_bit_exact_f64(&dis_i, &ref_i, &format!("{tag} im"));
    }

    // fft_stockham_radix8_group_f64 (both AVX2 m%4==0 and scalar tail m%4!=0, fwd & inv)
    let c8 = std::f64::consts::FRAC_1_SQRT_2;
    for &(m, qm, s, ns, tag) in &[
        (12usize, 36usize, -1.0_f64, 1.0_f64, "r8 fwd m=12"),
        (12usize, 36usize, 1.0_f64, -1.0_f64, "r8 inv m=12"),
        (5usize, 15usize, -1.0_f64, 1.0_f64, "r8 fwd m=5"),
    ] {
        let in_len = 8 * qm;
        let out_len = 8 * m;
        let in_r: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.23).sin()).collect();
        let in_i: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.31).cos()).collect();
        let wr: Vec<f64> = (0..7 * m).map(|i| ((i as f64) * 0.13).cos()).collect();
        let wi: Vec<f64> = (0..7 * m).map(|i| ((i as f64) * 0.13).sin()).collect();
        let (mut ref_r, mut ref_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        let (mut dis_r, mut dis_i) = (vec![0.0; out_len], vec![0.0; out_len]);
        fft::fft_stockham_radix8_group_f64_rust(
            &in_r, &in_i, &mut ref_r, &mut ref_i, &wr, &wi, m, qm, s, ns, c8,
        );
        fft_stockham_radix8_group_f64(
            &in_r, &in_i, &mut dis_r, &mut dis_i, &wr, &wi, m, qm, s, ns, c8,
        );
        assert_bit_exact_f64(&dis_r, &ref_r, &format!("{tag} re"));
        assert_bit_exact_f64(&dis_i, &ref_i, &format!("{tag} im"));
    }

    // Wave 1: fft_stockham_radix8_m1_f64 & zero-alloc fft_into_f64
    for &(q, s, ns, tag) in &[
        (8usize, -1.0_f64, 1.0_f64, "r8 m1 fwd q=8"),
        (8usize, 1.0_f64, -1.0_f64, "r8 m1 inv q=8"),
    ] {
        let len = 8 * q;
        let in_r: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.27).sin()).collect();
        let in_i: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.19).cos()).collect();
        let (mut ref_r, mut ref_i) = (vec![0.0; len], vec![0.0; len]);
        let ones = vec![1.0_f64; 7];
        let zeros = vec![0.0_f64; 7];
        for k in 0..q {
            fft::fft_stockham_radix8_group_f64_rust(
                &in_r[k..],
                &in_i[k..],
                &mut ref_r[8 * k..8 * (k + 1)],
                &mut ref_i[8 * k..8 * (k + 1)],
                &ones,
                &zeros,
                1,
                q,
                s,
                ns,
                c8,
            );
        }
        let (mut dis_r, mut dis_i) = (vec![0.0; len], vec![0.0; len]);
        if fft_stockham_radix8_m1_f64(&in_r, &in_i, &mut dis_r, &mut dis_i, q, s, ns, c8) {
            assert_bit_exact_f64(&dis_r, &ref_r, &format!("{tag} re"));
            assert_bit_exact_f64(&dis_i, &ref_i, &format!("{tag} im"));
        }
    }
    {
        let n_fft = 1024;
        let re: Vec<f64> = (0..n_fft).map(|i| ((i as f64) * 0.13).sin()).collect();
        let im: Vec<f64> = (0..n_fft).map(|i| ((i as f64) * 0.29).cos()).collect();
        let (exp_r, exp_i) = fft_f64(&re, &im);
        let (mut out_r, mut out_i) = (vec![0.0; n_fft], vec![0.0; n_fft]);
        fft_into_f64(&re, &im, &mut out_r, &mut out_i);
        assert_bit_exact_f64(&out_r, &exp_r, "fft_into_f64 re");
        assert_bit_exact_f64(&out_i, &exp_i, "fft_into_f64 im");
    }

    // Wave 2: spline_causal_bank4x4_f64 & spline_anticausal_bank4x4_f64
    {
        let make_bank = |off: usize| -> Vec<[f64; 4]> {
            (0..67)
                .map(|i| {
                    [
                        ((i + off) as f64 * 0.11).sin(),
                        ((i + off) as f64 * 0.23).cos(),
                        ((i + off) as f64 * 0.37).sin(),
                        ((i + off) as f64 * 0.43).cos(),
                    ]
                })
                .collect()
        };
        let (mut r0, mut r1, mut r2, mut r3) =
            (make_bank(0), make_bank(7), make_bank(19), make_bank(31));
        let (mut d0, mut d1, mut d2, mut d3) = (r0.clone(), r1.clone(), r2.clone(), r3.clone());
        ndimage::spline_causal_bank4x4_f64_rust(pole, &mut r0, &mut r1, &mut r2, &mut r3);
        spline_causal_bank4x4_f64(pole, &mut d0, &mut d1, &mut d2, &mut d3);
        for idx in 0..67 {
            assert_bit_exact_f64(&d0[idx], &r0[idx], &format!("spline_causal_4x4 d0[{idx}]"));
            assert_bit_exact_f64(&d1[idx], &r1[idx], &format!("spline_causal_4x4 d1[{idx}]"));
            assert_bit_exact_f64(&d2[idx], &r2[idx], &format!("spline_causal_4x4 d2[{idx}]"));
            assert_bit_exact_f64(&d3[idx], &r3[idx], &format!("spline_causal_4x4 d3[{idx}]"));
        }
        ndimage::spline_anticausal_bank4x4_f64_rust(pole, &mut r0, &mut r1, &mut r2, &mut r3);
        spline_anticausal_bank4x4_f64(pole, &mut d0, &mut d1, &mut d2, &mut d3);
        for idx in 0..67 {
            assert_bit_exact_f64(&d0[idx], &r0[idx], &format!("spline_anti_4x4 d0[{idx}]"));
            assert_bit_exact_f64(&d1[idx], &r1[idx], &format!("spline_anti_4x4 d1[{idx}]"));
            assert_bit_exact_f64(&d2[idx], &r2[idx], &format!("spline_anti_4x4 d2[{idx}]"));
            assert_bit_exact_f64(&d3[idx], &r3[idx], &format!("spline_anti_4x4 d3[{idx}]"));
        }
    }

    // Wave 3: sym_pair_mac_f64 & uniform_col_step_f64 (16-wide + 4-wide + scalar tail)
    {
        let mut s_ref: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).cos()).collect();
        let mut s_dis = s_ref.clone();
        ndimage::sym_pair_mac_f64_rust(&ar, &br, 0.3125, &mut s_ref);
        sym_pair_mac_f64(&ar, &br, 0.3125, &mut s_dis);
        assert_bit_exact_f64(&s_dis, &s_ref, "sym_pair_mac_f64");

        let mut u_acc_ref: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.09).sin()).collect();
        let mut u_acc_dis = u_acc_ref.clone();
        let mut u_out_ref = vec![0.0; n];
        let mut u_out_dis = vec![0.0; n];
        ndimage::uniform_col_step_f64_rust(&mut u_acc_ref, &ar, &br, 1.0 / 9.0, &mut u_out_ref);
        uniform_col_step_f64(&mut u_acc_dis, &ar, &br, 1.0 / 9.0, &mut u_out_dis);
        assert_bit_exact_f64(&u_acc_dis, &u_acc_ref, "uniform_col_step_f64 acc");
        assert_bit_exact_f64(&u_out_dis, &u_out_ref, "uniform_col_step_f64 out");
    }

    // Wave 4: fourier_shift_row_f64 & horner_cubic_const_f64 (16-wide + 4-wide + scalar tail)
    {
        let (mut fr_ref, mut fi_ref) = (vec![0.0; n], vec![0.0; n]);
        let (mut fr_dis, mut fi_dis) = (vec![0.0; n], vec![0.0; n]);
        ndimage::fourier_shift_row_f64_rust(
            &ar,
            &ai,
            &br,
            &bi,
            0.6,
            -0.8,
            &mut fr_ref,
            &mut fi_ref,
        );
        fourier_shift_row_f64(&ar, &ai, &br, &bi, 0.6, -0.8, &mut fr_dis, &mut fi_dis);
        assert_bit_exact_f64(&fr_dis, &fr_ref, "fourier_shift_row_f64 re");
        assert_bit_exact_f64(&fi_dis, &fi_ref, "fourier_shift_row_f64 im");

        let xq: Vec<f64> = (0..n).map(|i| 1.25 + (i as f64) * 0.007).collect();
        let mut hc_ref = vec![0.0; n];
        let mut hc_dis = vec![0.0; n];
        interpolate::horner_cubic_const_f64_rust(0.25, -1.5, 0.75, 2.125, 1.25, &xq, &mut hc_ref);
        horner_cubic_const_f64(0.25, -1.5, 0.75, 2.125, 1.25, &xq, &mut hc_dis);
        assert_bit_exact_f64(&hc_dis, &hc_ref, "horner_cubic_const_f64");
    }
}

#[test]
fn stockham_pow2_all_schedules_match_naive_and_roundtrip() {
    use std::f64::consts::TAU;

    // Small-to-medium sizes covering every Stockham schedule branch:
    // k=1..10 => [2], [4], [8], [4,4], [8,4], [8,8], [8,4,4], [8,8,4], [8,8,8], [8,8,4,4]
    for &n in &[2usize, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        let re: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37 + 0.1).sin()).collect();
        let im: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.21 - 0.3).cos()).collect();
        let (fr, fi) = fft_f64(&re, &im);

        if n <= 256 {
            let mut ref_r = vec![0.0_f64; n];
            let mut ref_i = vec![0.0_f64; n];
            for k in 0..n {
                let (mut sr, mut si) = (0.0_f64, 0.0_f64);
                for j in 0..n {
                    let ang = -TAU * ((k * j) as f64) / (n as f64);
                    let (sa, ca) = ang.sin_cos();
                    sr += re[j] * ca - im[j] * sa;
                    si += re[j] * sa + im[j] * ca;
                }
                ref_r[k] = sr;
                ref_i[k] = si;
            }
            let er = max_abs_err(&fr, &ref_r);
            let ei = max_abs_err(&fi, &ref_i);
            assert!(
                er <= 1e-11 && ei <= 1e-11,
                "n={n} naive DFT err=({er:e}, {ei:e})"
            );
        }

        // Parseval energy conservation: sum |X[k]|^2 == N * sum |x[j]|^2
        let e_in: f64 = re.iter().zip(&im).map(|(&r, &i)| r * r + i * i).sum();
        let e_out: f64 = fr.iter().zip(&fi).map(|(&r, &i)| r * r + i * i).sum();
        assert!(
            ((e_out / (n as f64)) - e_in).abs() <= 1e-10 * e_in.max(1.0),
            "n={n} Parseval mismatch"
        );

        let (br, bi) = ifft_f64(&fr, &fi);
        assert!(max_abs_err(&br, &re) <= 1e-12, "n={n} ifft re roundtrip");
        assert!(max_abs_err(&bi, &im) <= 1e-12, "n={n} ifft im roundtrip");

        let (rr, ri) = rfft_f64(&re);
        let back_r = irfft_f64(&rr, &ri, Some(n));
        assert!(max_abs_err(&back_r, &re) <= 1e-12, "n={n} irfft roundtrip");

        let d = dct_f64(&re, DctNorm::Ortho);
        let back_d = idct_f64(&d, DctNorm::Ortho);
        assert!(max_abs_err(&back_d, &re) <= 1e-11, "n={n} idct roundtrip");
    }

    // Larger power-of-two schedules (odd & even stage counts): 4096=[8,8,8,8], 8192=[8,8,8,4,4],
    // 16384=[8,8,8,8,4], 32768=[8,8,8,8,8], 65536=[8,8,8,8,4,4]
    for &n in &[4096usize, 8192, 16384, 32768, 65536] {
        let re: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let im: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos()).collect();
        let (fr, fi) = fft_f64(&re, &im);
        let (br, bi) = ifft_f64(&fr, &fi);
        assert!(max_abs_err(&br, &re) <= 1e-12, "n={n} ifft re roundtrip");
        assert!(max_abs_err(&bi, &im) <= 1e-12, "n={n} ifft im roundtrip");
    }
}

// ============================================================================
// 2. scipy.ndimage parity vs frozen SciPy 1.18.1 oracle
// ============================================================================

#[test]
fn parity_ndimage_gaussian_filter2d() {
    let img = read_f64("nd_img_128");
    let expected = read_f64("nd_gauss_out");
    let out = gaussian_filter2d_f64(&img, 128, 128, 2.5, 2.5, NdMode::Reflect, 4.0);
    let err = max_abs_err(&out, &expected);
    assert!(err <= 1e-13, "gaussian_filter2d max_err={err:e}");
}

#[test]
fn parity_ndimage_uniform_filter2d() {
    let img = read_f64("nd_img_128");
    let expected = read_f64("nd_uniform_out");
    let out = uniform_filter2d_f64(&img, 128, 128, 9, 9, NdMode::Reflect);
    let err = max_abs_err(&out, &expected);
    assert!(err <= 1e-13, "uniform_filter2d max_err={err:e}");
}

#[test]
fn parity_ndimage_sobel_prewitt_laplace() {
    let img = read_f64("nd_img_128");

    let sobel_exp = read_f64("nd_sobel_out");
    let sobel_out = sobel_2d_f64(&img, 128, 128, 1, NdMode::Reflect);
    let err_s = max_abs_err(&sobel_out, &sobel_exp);
    assert!(err_s <= 1e-13, "sobel max_err={err_s:e}");

    let prewitt_exp = read_f64("nd_prewitt_out");
    let prewitt_out = prewitt_2d_f64(&img, 128, 128, 0, NdMode::Reflect);
    let err_p = max_abs_err(&prewitt_out, &prewitt_exp);
    assert!(err_p <= 1e-13, "prewitt max_err={err_p:e}");

    let lap_exp = read_f64("nd_laplace_out");
    let lap_out = laplace_2d_f64(&img, 128, 128, NdMode::Reflect);
    let err_l = max_abs_err(&lap_out, &lap_exp);
    assert!(err_l <= 1e-13, "laplace max_err={err_l:e}");
}

#[test]
fn parity_ndimage_spline_filter2d_and_map_coordinates() {
    let img = read_f64("nd_img_128");
    let spline_exp = read_f64("nd_spline_out");
    let spline_out = spline_filter2d_f64(&img, 128, 128, 3, NdMode::Mirror);
    let err_sp = max_abs_err(&spline_out, &spline_exp);
    assert!(err_sp <= 1e-12, "spline_filter2d max_err={err_sp:e}");

    let cr = read_f64("nd_map_coords_r");
    let cc = read_f64("nd_map_coords_c");
    let map_exp = read_f64("nd_map_out");
    let map_out = map_coordinates_2d_f64(&img, 128, 128, &cr, &cc, 3, NdMode::Mirror, true);
    let err_mc = max_abs_err(&map_out, &map_exp);
    assert!(err_mc <= 1e-12, "map_coordinates max_err={err_mc:e}");
}

#[test]
fn parity_ndimage_fourier_shift2d() {
    let re = read_f64("nd_fshift_re");
    let im = read_f64("nd_fshift_im");
    let exp_re = read_f64("nd_fshift_out_re");
    let exp_im = read_f64("nd_fshift_out_im");
    let mut out_re = vec![0.0_f64; re.len()];
    let mut out_im = vec![0.0_f64; im.len()];
    fourier_shift_2d_f64(&re, &im, 128, 128, 3.75, -5.25, &mut out_re, &mut out_im);
    let err_re = max_abs_err(&out_re, &exp_re);
    let err_im = max_abs_err(&out_im, &exp_im);
    assert!(
        err_re <= 1e-13 && err_im <= 1e-13,
        "fourier_shift_2d err=({err_re:e}, {err_im:e})"
    );
}

#[test]
fn ndimage_correlate1d_convolve1d_modes() {
    let x = [1.0, 2.0, 3.0, 4.0, 5.0];
    let w = [1.0, 2.0, 3.0];
    let c1 = correlate1d_f64(&x, &w, NdMode::Constant(0.0), 0);
    let c2 = convolve1d_f64(&x, &[3.0, 2.0, 1.0], NdMode::Constant(0.0), 0);
    assert_bit_exact_f64(&c1, &c2, "correlate1d vs reversed convolve1d");
}

// ============================================================================
// 3. scipy.fft parity vs frozen SciPy 1.18.1 oracle
// ============================================================================

#[test]
fn parity_fft_pow2_1024_and_roundtrip() {
    let re = read_f64("fft_in_re");
    let im = read_f64("fft_in_im");
    let exp_re = read_f64("fft_out_re");
    let exp_im = read_f64("fft_out_im");
    let (out_re, out_im) = fft_f64(&re, &im);
    let err_re = max_abs_err(&out_re, &exp_re);
    let err_im = max_abs_err(&out_im, &exp_im);
    assert!(
        err_re <= 1e-11 && err_im <= 1e-11,
        "fft 1024 err=({err_re:e}, {err_im:e})"
    );
    let (rt_re, rt_im) = ifft_f64(&out_re, &out_im);
    assert!(max_abs_err(&rt_re, &re) <= 1e-13);
    assert!(max_abs_err(&rt_im, &im) <= 1e-13);
}

#[test]
fn parity_fft_prime_127_bluestein_and_roundtrip() {
    let re = read_f64("fft_prime_in_re");
    let im = read_f64("fft_prime_in_im");
    let exp_re = read_f64("fft_prime_out_re");
    let exp_im = read_f64("fft_prime_out_im");
    let (out_re, out_im) = fft_f64(&re, &im);
    let err_re = max_abs_err(&out_re, &exp_re);
    let err_im = max_abs_err(&out_im, &exp_im);
    assert!(
        err_re <= 1e-11 && err_im <= 1e-11,
        "fft prime 127 err=({err_re:e}, {err_im:e})"
    );
    let (rt_re, rt_im) = ifft_f64(&out_re, &out_im);
    assert!(max_abs_err(&rt_re, &re) <= 1e-12);
    assert!(max_abs_err(&rt_im, &im) <= 1e-12);
}

#[test]
fn parity_rfft_irfft_1024() {
    let x = read_f64("rfft_in");
    let exp_re = read_f64("rfft_out_re");
    let exp_im = read_f64("rfft_out_im");
    let (out_re, out_im) = rfft_f64(&x);
    let err_re = max_abs_err(&out_re, &exp_re);
    let err_im = max_abs_err(&out_im, &exp_im);
    assert!(
        err_re <= 1e-11 && err_im <= 1e-11,
        "rfft 1024 err=({err_re:e}, {err_im:e})"
    );
    let back = irfft_f64(&out_re, &out_im, Some(x.len()));
    assert!(max_abs_err(&back, &x) <= 1e-13);
}

#[test]
fn parity_dct_idct_1024() {
    let x = read_f64("dct_in");
    let exp_none = read_f64("dct_out_none");
    let exp_ortho = read_f64("dct_out_ortho");

    let y_none = dct_f64(&x, DctNorm::Backward);
    let err_none = max_abs_err(&y_none, &exp_none);
    assert!(err_none <= 1e-11, "dct backward err={err_none:e}");
    let back_none = idct_f64(&y_none, DctNorm::Backward);
    assert!(
        max_abs_err(&back_none, &x) <= 1e-12,
        "idct backward roundtrip err={:e}",
        max_abs_err(&back_none, &x)
    );

    let y_ortho = dct_f64(&x, DctNorm::Ortho);
    let err_ortho = max_abs_err(&y_ortho, &exp_ortho);
    assert!(err_ortho <= 1e-12, "dct ortho err={err_ortho:e}");
    let back_ortho = idct_f64(&y_ortho, DctNorm::Ortho);
    assert!(
        max_abs_err(&back_ortho, &x) <= 1e-12,
        "idct ortho roundtrip err={:e}",
        max_abs_err(&back_ortho, &x)
    );
}

#[test]
fn fft2_roundtrip_and_helpers() {
    let rows = 16;
    let cols = 24;
    let re: Vec<f64> = (0..rows * cols)
        .map(|i| ((i as f64) * 0.19).sin())
        .collect();
    let im: Vec<f64> = (0..rows * cols)
        .map(|i| ((i as f64) * 0.31).cos())
        .collect();
    let (fr, fi) = fft2_f64(&re, &im, rows, cols);
    let (br, bi) = ifft2_f64(&fr, &fi, rows, cols);
    assert!(max_abs_err(&br, &re) <= 1e-12);
    assert!(max_abs_err(&bi, &im) <= 1e-12);

    assert_eq!(fftfreq(4, 1.0), vec![0.0, 0.25, -0.5, -0.25]);
    assert_eq!(rfftfreq(4, 1.0), vec![0.0, 0.25, 0.5]);
    assert_eq!(next_fast_len(100), 100);
    assert_eq!(next_fast_len(101), 108);
}

// ============================================================================
// 4. scipy.interpolate parity vs frozen SciPy 1.18.1 oracle
// ============================================================================

#[test]
fn parity_interpolate_cubic_spline_and_derivative() {
    let x = read_f64("interp_x");
    let y = read_f64("interp_y");
    let xq = read_f64("interp_xq");
    let exp_nak = read_f64("interp_cs_nak");
    let exp_nat = read_f64("interp_cs_nat");
    let exp_d1 = read_f64("interp_cs_d1");

    let cs_nak = CubicSpline::new(&x, &y, CubicBcType::NotAKnot);
    let out_nak = cs_nak.eval(&xq);
    let err_nak = max_abs_err(&out_nak, &exp_nak);
    assert!(err_nak <= 1e-12, "CubicSpline not-a-knot err={err_nak:e}");

    let out_d1 = cs_nak.eval_deriv(&xq, 1);
    let err_d1 = max_abs_err(&out_d1, &exp_d1);
    assert!(err_d1 <= 1e-11, "CubicSpline d1 err={err_d1:e}");

    let cs_nat = CubicSpline::new(&x, &y, CubicBcType::Natural);
    let out_nat = cs_nat.eval(&xq);
    let err_nat = max_abs_err(&out_nat, &exp_nat);
    assert!(err_nat <= 1e-12, "CubicSpline natural err={err_nat:e}");

    // Integral of derivative equals endpoint difference (Fundamental Theorem of Calculus)
    let integral = cs_nak.derivative(1).integrate(x[0], x[x.len() - 1]);
    assert!((integral - (y[y.len() - 1] - y[0])).abs() <= 1e-12);
}

#[test]
fn parity_interpolate_pchip() {
    let x = read_f64("interp_x");
    let y = read_f64("interp_y");
    let xq = read_f64("interp_xq");
    let exp = read_f64("interp_pchip");

    let pchip = PchipInterpolator::new(&x, &y);
    let out = pchip.eval(&xq);
    let err = max_abs_err(&out, &exp);
    assert!(err <= 1e-12, "PchipInterpolator err={err:e}");
}

#[test]
fn parity_interpolate_bspline_and_linear() {
    let t = read_f64("interp_bspline_t");
    let c = read_f64("interp_bspline_c");
    let xq = read_f64("interp_xq");
    let exp = read_f64("interp_bspline_out");

    let bs = BSpline::new(t, c, 3, true);
    let out = bs.eval(&xq);
    let err = max_abs_err(&out, &exp);
    assert!(err <= 1e-12, "BSpline err={err:e}");

    let lin = interp1d_linear(
        &[0.0, 2.0, 5.0],
        &[1.0, 5.0, -1.0],
        &[0.0, 1.0, 3.5, 5.0],
        false,
    );
    assert!((lin[0] - 1.0).abs() < 1e-15);
    assert!((lin[1] - 3.0).abs() < 1e-15);
    assert!((lin[2] - 2.0).abs() < 1e-15);
    assert!((lin[3] - (-1.0)).abs() < 1e-15);
}
