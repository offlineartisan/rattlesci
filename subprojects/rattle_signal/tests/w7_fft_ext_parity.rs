//! Frozen SciPy 1.18.1 oracle parity tests for Workstream 4 (`src/fft_ext.rs`):
//! - Fast-length helpers (`is_7smooth`, `next_fast_len_scipy`, `prev_fast_len`) exact over `0..=10000`
//! - Radix-7 Stockham group kernel (`fft_stockham_radix7_group_f64_rust`) & 7-smooth FFT/IFFT
//! - Arbitrary-rank N-D complex & real FFTs (`fftn_f64`, `ifftn_f64`, `rfftn_f64`, `irfftn_f64`)
//! - 1D / 2D / N-D Hermitian FFTs (`hfft_f64`, `ihfft_f64`, `hfft2_f64`, `ihfft2_f64`,
//!   `hfftn_f64`, `ihfftn_f64`)
//! - Complete DCT & DST Types I–IV × Backward / Ortho / Forward in 1D (even & odd) and 3D
//! - Fast Hankel Transform / FFTLog (`fhtoffset`, `fht_f64`, `ifht_f64`)

use std::f64::consts::PI;
use std::path::PathBuf;

use rattle_signal::fft_ext::{
    DctNormExt, DctType, dct_type_f64, dctn_f64, dst_type_f64, dstn_f64, fft_7smooth_f64,
    fft_stockham_radix7_group_f64_rust, fftn_f64, fht_f64, fhtoffset, hfft_f64, hfft2_f64,
    hfftn_f64, idct_type_f64, idctn_f64, idst_type_f64, idstn_f64, ifft_7smooth_f64, ifftn_f64,
    ifht_f64, ihfft_f64, ihfft2_f64, ihfftn_f64, irfftn_f64, is_7smooth, next_fast_len_scipy,
    prev_fast_len, rfftn_f64,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("oracle")
}

fn read_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(format!("{name}.f64"))).expect(name);
    assert_eq!(bytes.len() % 8, 0, "{name}: byte length not multiple of 8");
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn max_abs_err(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    a.iter()
        .zip(b.iter())
        .fold(0.0_f64, |acc, (&x, &y)| acc.max((x - y).abs()))
}

// ============================================================================
// 1. Fast-length helpers (exact parity against SciPy 1.18.1 over 0..=10000)
// ============================================================================

#[test]
fn fast_len_helpers_exact_parity_vs_scipy() {
    // is_7smooth sanity checks
    assert!(!is_7smooth(0));
    for &good in &[1usize, 2, 3, 5, 7, 14, 21, 35, 49, 56, 105, 336, 840, 2401] {
        assert!(is_7smooth(good), "expected is_7smooth({good}) == true");
    }
    for &bad in &[11usize, 13, 17, 19, 22, 26, 77, 121, 143] {
        assert!(!is_7smooth(bad), "expected is_7smooth({bad}) == false");
    }

    let exp_next_real = read_f64("w7_fft_next_fast_real");
    let exp_next_cplx = read_f64("w7_fft_next_fast_cplx");
    let exp_prev_real = read_f64("w7_fft_prev_fast_real");
    let exp_prev_cplx = read_f64("w7_fft_prev_fast_cplx");
    assert_eq!(exp_next_real.len(), 10_001);
    assert_eq!(exp_next_cplx.len(), 10_001);
    assert_eq!(exp_prev_real.len(), 10_001);
    assert_eq!(exp_prev_cplx.len(), 10_001);

    for n in 0..=10_000usize {
        assert_eq!(
            next_fast_len_scipy(n, true),
            exp_next_real[n] as usize,
            "next_fast_len_scipy({n}, real=true)"
        );
        assert_eq!(
            next_fast_len_scipy(n, false),
            exp_next_cplx[n] as usize,
            "next_fast_len_scipy({n}, real=false)"
        );
        assert_eq!(
            prev_fast_len(n, true),
            exp_prev_real[n] as usize,
            "prev_fast_len({n}, real=true)"
        );
        assert_eq!(
            prev_fast_len(n, false),
            exp_prev_cplx[n] as usize,
            "prev_fast_len({n}, real=false)"
        );
    }

    // Large targets beyond 10_000
    assert_eq!(next_fast_len_scipy(1_000_003, true), 1_012_500);
    assert_eq!(prev_fast_len(1_000_003, true), 1_000_000);
    assert_eq!(next_fast_len_scipy(1_000_003, false), 1_000_188);
    assert_eq!(prev_fast_len(1_000_003, false), 1_000_000);
}

// ============================================================================
// 2. Radix-7 Stockham group kernel & 7-smooth FFT/IFFT parity
// ============================================================================

#[test]
fn stockham_radix7_group_direct_dft_verification() {
    let c71 = (2.0 * PI / 7.0).cos();
    let c72 = (4.0 * PI / 7.0).cos();
    let c73 = (6.0 * PI / 7.0).cos();
    let s71_mag = (2.0 * PI / 7.0).sin();
    let s72_mag = (4.0 * PI / 7.0).sin();
    let s73_mag = (6.0 * PI / 7.0).sin();

    for &(m, qm, sign) in &[(8usize, 24usize, -1.0_f64), (8, 24, 1.0), (5, 15, -1.0)] {
        let s71 = sign * s71_mag;
        let ns71 = -s71;
        let s72 = sign * s72_mag;
        let ns72 = -s72;
        let s73 = sign * s73_mag;
        let ns73 = -s73;

        let in_len = 7 * qm;
        let in_r: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.21).sin()).collect();
        let in_i: Vec<f64> = (0..in_len).map(|i| ((i as f64) * 0.37).cos()).collect();
        let mut wr = Vec::with_capacity(6 * m);
        let mut wi = Vec::with_capacity(6 * m);
        let step = sign * 2.0 * PI / ((7 * m) as f64);
        for p in 1..7 {
            for j in 0..m {
                let (sv, cv) = (step * (p as f64) * (j as f64)).sin_cos();
                wr.push(cv);
                wi.push(sv);
            }
        }

        let mut out_r = vec![0.0_f64; 7 * m];
        let mut out_i = vec![0.0_f64; 7 * m];
        fft_stockham_radix7_group_f64_rust(
            &in_r, &in_i, &mut out_r, &mut out_i, &wr, &wi, m, qm, c71, c72, c73, s71, ns71, s72,
            ns72, s73, ns73,
        );

        // Direct DFT-7 reference on each twiddled lane j in 0..m
        let mut ref_r = vec![0.0_f64; 7 * m];
        let mut ref_i = vec![0.0_f64; 7 * m];
        for j in 0..m {
            let mut tr = [0.0_f64; 7];
            let mut ti = [0.0_f64; 7];
            tr[0] = in_r[j];
            ti[0] = in_i[j];
            for p in 1..7 {
                let xr = in_r[p * qm + j];
                let xi = in_i[p * qm + j];
                let w_r = wr[(p - 1) * m + j];
                let w_i = wi[(p - 1) * m + j];
                tr[p] = xr * w_r - xi * w_i;
                ti[p] = xr * w_i + xi * w_r;
            }
            for k in 0..7 {
                let mut sum_r = 0.0;
                let mut sum_i = 0.0;
                for p in 0..7 {
                    let (sv, cv) = (sign * 2.0 * PI * ((k * p) as f64) / 7.0).sin_cos();
                    sum_r += tr[p] * cv - ti[p] * sv;
                    sum_i += tr[p] * sv + ti[p] * cv;
                }
                ref_r[k * m + j] = sum_r;
                ref_i[k * m + j] = sum_i;
            }
        }
        let er = max_abs_err(&out_r, &ref_r);
        let ei = max_abs_err(&out_i, &ref_i);
        assert!(
            er <= 1e-13 && ei <= 1e-13,
            "radix7 group m={m} sign={sign} err=({er:e}, {ei:e})"
        );
    }
}

#[test]
fn fft_7smooth_parity_vs_scipy() {
    for n in [7usize, 49, 105, 336, 840] {
        assert!(is_7smooth(n));
        let xr = read_f64(&format!("w7_fft_7s_{n}_in_re"));
        let xi = read_f64(&format!("w7_fft_7s_{n}_in_im"));
        let exp_fr = read_f64(&format!("w7_fft_7s_{n}_fft_re"));
        let exp_fi = read_f64(&format!("w7_fft_7s_{n}_fft_im"));
        let exp_ir = read_f64(&format!("w7_fft_7s_{n}_ifft_re"));
        let exp_ii = read_f64(&format!("w7_fft_7s_{n}_ifft_im"));

        let (fr, fi) = fft_7smooth_f64(&xr, &xi);
        let efr = max_abs_err(&fr, &exp_fr);
        let efi = max_abs_err(&fi, &exp_fi);
        assert!(
            efr <= 1e-11 && efi <= 1e-11,
            "fft_7smooth {n} err=({efr:e}, {efi:e})"
        );

        let (ir, ii) = ifft_7smooth_f64(&xr, &xi);
        let eir = max_abs_err(&ir, &exp_ir);
        let eii = max_abs_err(&ii, &exp_ii);
        assert!(
            eir <= 1e-13 && eii <= 1e-13,
            "ifft_7smooth {n} err=({eir:e}, {eii:e})"
        );

        let (rt_r, rt_i) = ifft_7smooth_f64(&fr, &fi);
        assert!(max_abs_err(&rt_r, &xr) <= 1e-12, "7smooth {n} rt re");
        assert!(max_abs_err(&rt_i, &xi) <= 1e-12, "7smooth {n} rt im");
    }

    // Non-7-smooth fallback roundtrip (prime 13 & 29)
    for n in [13usize, 29] {
        let xr: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();
        let xi: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).cos()).collect();
        let (fr, fi) = fft_7smooth_f64(&xr, &xi);
        let (br, bi) = ifft_7smooth_f64(&fr, &fi);
        assert!(max_abs_err(&br, &xr) <= 1e-12);
        assert!(max_abs_err(&bi, &xi) <= 1e-12);
    }
}

// ============================================================================
// 3. N-D Complex & Real FFTs (3D & 4D, even & odd)
// ============================================================================

#[test]
fn fftn_ifftn_3d_4d_parity_vs_scipy() {
    for (tag, shape) in [("3d", &[6usize, 7, 10][..]), ("4d", &[3usize, 4, 5, 7][..])] {
        let xr = read_f64(&format!("w7_fft_fftn_{tag}_in_re"));
        let xi = read_f64(&format!("w7_fft_fftn_{tag}_in_im"));
        let exp_fr = read_f64(&format!("w7_fft_fftn_{tag}_out_re"));
        let exp_fi = read_f64(&format!("w7_fft_fftn_{tag}_out_im"));
        let exp_ir = read_f64(&format!("w7_fft_ifftn_{tag}_out_re"));
        let exp_ii = read_f64(&format!("w7_fft_ifftn_{tag}_out_im"));

        let (fr, fi) = fftn_f64(&xr, &xi, shape);
        let efr = max_abs_err(&fr, &exp_fr);
        let efi = max_abs_err(&fi, &exp_fi);
        assert!(
            efr <= 1e-11 && efi <= 1e-11,
            "fftn {tag} err=({efr:e}, {efi:e})"
        );

        let (ir, ii) = ifftn_f64(&xr, &xi, shape);
        let eir = max_abs_err(&ir, &exp_ir);
        let eii = max_abs_err(&ii, &exp_ii);
        assert!(
            eir <= 1e-13 && eii <= 1e-13,
            "ifftn {tag} err=({eir:e}, {eii:e})"
        );

        let (rt_r, rt_i) = ifftn_f64(&fr, &fi, shape);
        assert!(max_abs_err(&rt_r, &xr) <= 1e-12, "fftn {tag} rt re");
        assert!(max_abs_err(&rt_i, &xi) <= 1e-12, "fftn {tag} rt im");
    }
}

#[test]
fn rfftn_irfftn_3d_4d_parity_vs_scipy() {
    let cases: [(&str, &[usize], &[usize]); 3] = [
        ("3d_even", &[5, 7, 12], &[5, 7, 7]),
        ("3d_odd", &[4, 6, 9], &[4, 6, 5]),
        ("4d_odd", &[3, 5, 4, 7], &[3, 5, 4, 4]),
    ];

    for (tag, shape, exp_shape) in cases {
        let x = read_f64(&format!("w7_fft_rfftn_{tag}_in"));
        let exp_re = read_f64(&format!("w7_fft_rfftn_{tag}_out_re"));
        let exp_im = read_f64(&format!("w7_fft_rfftn_{tag}_out_im"));

        let (rr, ri, out_shape) = rfftn_f64(&x, shape);
        assert_eq!(out_shape, exp_shape, "rfftn {tag} out_shape");
        let er = max_abs_err(&rr, &exp_re);
        let ei = max_abs_err(&ri, &exp_im);
        assert!(
            er <= 1e-11 && ei <= 1e-11,
            "rfftn {tag} err=({er:e}, {ei:e})"
        );

        let last_len = *shape.last().unwrap();
        let rt = irfftn_f64(&rr, &ri, &out_shape, Some(last_len));
        assert!(
            max_abs_err(&rt, &x) <= 1e-12,
            "rfftn/irfftn {tag} roundtrip"
        );

        if last_len.is_multiple_of(2) {
            let rt_default = irfftn_f64(&rr, &ri, &out_shape, None);
            assert!(
                max_abs_err(&rt_default, &x) <= 1e-12,
                "irfftn {tag} default last_len roundtrip"
            );
        }

        // Non-roundtrip arbitrary complex input for irfftn
        let cr = read_f64(&format!("w7_fft_irfftn_{tag}_c_re"));
        let ci = read_f64(&format!("w7_fft_irfftn_{tag}_c_im"));
        let exp_ir = read_f64(&format!("w7_fft_irfftn_{tag}_out"));
        let got_ir = irfftn_f64(&cr, &ci, exp_shape, Some(last_len));
        let eir = max_abs_err(&got_ir, &exp_ir);
        assert!(eir <= 1e-12, "irfftn {tag} err={eir:e}");
    }
}

// ============================================================================
// 4. Hermitian FFTs (1D, 2D, 3D)
// ============================================================================

#[test]
fn hfft_ihfft_1d_2d_3d_parity_vs_scipy() {
    // 1D even & odd ihfft
    let x_ev = read_f64("w7_fft_hfft1d_even_in");
    let (ih_er, ih_ei) = ihfft_f64(&x_ev, None);
    assert!(max_abs_err(&ih_er, &read_f64("w7_fft_ihfft1d_even_re")) <= 1e-13);
    assert!(max_abs_err(&ih_ei, &read_f64("w7_fft_ihfft1d_even_im")) <= 1e-13);
    assert!(max_abs_err(&hfft_f64(&ih_er, &ih_ei, Some(28)), &x_ev) <= 1e-12);
    assert!(max_abs_err(&hfft_f64(&ih_er, &ih_ei, None), &x_ev) <= 1e-12);

    // 1D ihfft with explicit n (truncate & zero-pad)
    let (tr_r, tr_i) = ihfft_f64(&x_ev, Some(15));
    assert!(max_abs_err(&tr_r, &read_f64("w7_fft_ihfft1d_trunc_re")) <= 1e-13);
    assert!(max_abs_err(&tr_i, &read_f64("w7_fft_ihfft1d_trunc_im")) <= 1e-13);
    let (pd_r, pd_i) = ihfft_f64(&x_ev, Some(40));
    assert!(max_abs_err(&pd_r, &read_f64("w7_fft_ihfft1d_pad_re")) <= 1e-13);
    assert!(max_abs_err(&pd_i, &read_f64("w7_fft_ihfft1d_pad_im")) <= 1e-13);

    let x_od = read_f64("w7_fft_hfft1d_odd_in");
    let (ih_or, ih_oi) = ihfft_f64(&x_od, None);
    assert!(max_abs_err(&ih_or, &read_f64("w7_fft_ihfft1d_odd_re")) <= 1e-13);
    assert!(max_abs_err(&ih_oi, &read_f64("w7_fft_ihfft1d_odd_im")) <= 1e-13);
    assert!(max_abs_err(&hfft_f64(&ih_or, &ih_oi, Some(21)), &x_od) <= 1e-12);

    // 1D hfft from arbitrary complex input (default even, odd, truncated)
    let c1_r = read_f64("w7_fft_hfft1d_c_re");
    let c1_i = read_f64("w7_fft_hfft1d_c_im");
    assert!(
        max_abs_err(
            &hfft_f64(&c1_r, &c1_i, None),
            &read_f64("w7_fft_hfft1d_out_default")
        ) <= 1e-12
    );
    assert!(
        max_abs_err(
            &hfft_f64(&c1_r, &c1_i, Some(27)),
            &read_f64("w7_fft_hfft1d_out_odd27")
        ) <= 1e-12
    );
    assert!(
        max_abs_err(
            &hfft_f64(&c1_r, &c1_i, Some(18)),
            &read_f64("w7_fft_hfft1d_out_trunc18")
        ) <= 1e-12
    );

    // 2D ihfft2 & hfft2
    let x2 = read_f64("w7_fft_ihfft2_in");
    let (ih2_r, ih2_i, r2, hc2) = ihfft2_f64(&x2, 8, 10);
    assert_eq!((r2, hc2), (8, 6));
    assert!(max_abs_err(&ih2_r, &read_f64("w7_fft_ihfft2_out_re")) <= 1e-13);
    assert!(max_abs_err(&ih2_i, &read_f64("w7_fft_ihfft2_out_im")) <= 1e-13);
    assert!(max_abs_err(&hfft2_f64(&ih2_r, &ih2_i, r2, hc2, Some(10)), &x2) <= 1e-12);

    let c2_r = read_f64("w7_fft_hfft2_c_re");
    let c2_i = read_f64("w7_fft_hfft2_c_im");
    assert!(
        max_abs_err(
            &hfft2_f64(&c2_r, &c2_i, 7, 6, None),
            &read_f64("w7_fft_hfft2_out_even")
        ) <= 1e-11
    );
    assert!(
        max_abs_err(
            &hfft2_f64(&c2_r, &c2_i, 7, 6, Some(9)),
            &read_f64("w7_fft_hfft2_out_odd")
        ) <= 1e-11
    );

    // 3D ihfftn & hfftn
    let x3 = read_f64("w7_fft_ihfftn_3d_in");
    let (ih3_r, ih3_i, ih3_shape) = ihfftn_f64(&x3, &[4, 5, 7]);
    assert_eq!(ih3_shape, vec![4, 5, 4]);
    assert!(max_abs_err(&ih3_r, &read_f64("w7_fft_ihfftn_3d_out_re")) <= 1e-13);
    assert!(max_abs_err(&ih3_i, &read_f64("w7_fft_ihfftn_3d_out_im")) <= 1e-13);
    assert!(max_abs_err(&hfftn_f64(&ih3_r, &ih3_i, &ih3_shape, Some(7)), &x3) <= 1e-12);

    let c3_r = read_f64("w7_fft_hfftn_3d_c_re");
    let c3_i = read_f64("w7_fft_hfftn_3d_c_im");
    assert!(
        max_abs_err(
            &hfftn_f64(&c3_r, &c3_i, &[3, 5, 6], None),
            &read_f64("w7_fft_hfftn_3d_out_even")
        ) <= 1e-11
    );
    assert!(
        max_abs_err(
            &hfftn_f64(&c3_r, &c3_i, &[3, 5, 6], Some(9)),
            &read_f64("w7_fft_hfftn_3d_out_odd")
        ) <= 1e-11
    );
}

// ============================================================================
// 5. Complete DCT & DST (Types I–IV × Backward/Ortho/Forward, 1D & 3D)
// ============================================================================

#[test]
fn dct_dst_all_types_norms_1d_parity_vs_scipy() {
    let kinds = [
        DctType::Type1,
        DctType::Type2,
        DctType::Type3,
        DctType::Type4,
    ];
    let norms = [DctNormExt::Backward, DctNormExt::Ortho, DctNormExt::Forward];

    for (par, n) in [("even", 24usize), ("odd", 19usize)] {
        let x = read_f64(&format!("w7_fft_dct1d_{par}_in"));
        let exp_dct = read_f64(&format!("w7_fft_dct1d_{par}_all"));
        let exp_idct = read_f64(&format!("w7_fft_idct1d_{par}_all"));
        let exp_dst = read_f64(&format!("w7_fft_dst1d_{par}_all"));
        let exp_idst = read_f64(&format!("w7_fft_idst1d_{par}_all"));

        let mut idx = 0usize;
        for &kind in &kinds {
            for &norm in &norms {
                let slice = idx * n..(idx + 1) * n;

                let y_dct = dct_type_f64(&x, kind, norm);
                let e = max_abs_err(&y_dct, &exp_dct[slice.clone()]);
                assert!(e <= 1e-11, "dct {par} {kind:?} {norm:?} err={e:e}");

                let y_idct = idct_type_f64(&x, kind, norm);
                let e = max_abs_err(&y_idct, &exp_idct[slice.clone()]);
                assert!(e <= 1e-11, "idct {par} {kind:?} {norm:?} err={e:e}");

                let rt_dct = idct_type_f64(&y_dct, kind, norm);
                assert!(
                    max_abs_err(&rt_dct, &x) <= 1e-12,
                    "dct rt {par} {kind:?} {norm:?}"
                );

                let y_dst = dst_type_f64(&x, kind, norm);
                let e = max_abs_err(&y_dst, &exp_dst[slice.clone()]);
                assert!(e <= 1e-11, "dst {par} {kind:?} {norm:?} err={e:e}");

                let y_idst = idst_type_f64(&x, kind, norm);
                let e = max_abs_err(&y_idst, &exp_idst[slice.clone()]);
                assert!(e <= 1e-11, "idst {par} {kind:?} {norm:?} err={e:e}");

                let rt_dst = idst_type_f64(&y_dst, kind, norm);
                assert!(
                    max_abs_err(&rt_dst, &x) <= 1e-12,
                    "dst rt {par} {kind:?} {norm:?}"
                );

                idx += 1;
            }
        }
    }

    // Length-1 edge cases matching SciPy 1.18.1
    let x1 = [3.5_f64];
    for &kind in &[DctType::Type2, DctType::Type3, DctType::Type4] {
        for &norm in &norms {
            let y = dct_type_f64(&x1, kind, norm);
            let rt = idct_type_f64(&y, kind, norm);
            assert!(max_abs_err(&rt, &x1) <= 1e-13, "dct n=1 {kind:?} {norm:?}");
        }
    }
    for &kind in &kinds {
        for &norm in &norms {
            let y = dst_type_f64(&x1, kind, norm);
            let rt = idst_type_f64(&y, kind, norm);
            assert!(max_abs_err(&rt, &x1) <= 1e-13, "dst n=1 {kind:?} {norm:?}");
        }
    }
}

#[test]
fn dctn_dstn_3d_all_types_norms_parity_vs_scipy() {
    let shape = [4usize, 5, 6];
    let n: usize = shape.iter().product();
    let x = read_f64("w7_fft_dctn3d_in");
    let exp_dctn = read_f64("w7_fft_dctn3d_all");
    let exp_idctn = read_f64("w7_fft_idctn3d_all");
    let exp_dstn = read_f64("w7_fft_dstn3d_all");
    let exp_idstn = read_f64("w7_fft_idstn3d_all");

    let kinds = [
        DctType::Type1,
        DctType::Type2,
        DctType::Type3,
        DctType::Type4,
    ];
    let norms = [DctNormExt::Backward, DctNormExt::Ortho, DctNormExt::Forward];

    let mut idx = 0usize;
    for &kind in &kinds {
        for &norm in &norms {
            let slice = idx * n..(idx + 1) * n;

            let y = dctn_f64(&x, &shape, kind, norm);
            let e = max_abs_err(&y, &exp_dctn[slice.clone()]);
            assert!(e <= 1e-11, "dctn 3d {kind:?} {norm:?} err={e:e}");

            let iy = idctn_f64(&x, &shape, kind, norm);
            let e = max_abs_err(&iy, &exp_idctn[slice.clone()]);
            assert!(e <= 1e-11, "idctn 3d {kind:?} {norm:?} err={e:e}");

            let rt = idctn_f64(&y, &shape, kind, norm);
            assert!(
                max_abs_err(&rt, &x) <= 1e-12,
                "dctn 3d rt {kind:?} {norm:?}"
            );

            let ys = dstn_f64(&x, &shape, kind, norm);
            let e = max_abs_err(&ys, &exp_dstn[slice.clone()]);
            assert!(e <= 1e-11, "dstn 3d {kind:?} {norm:?} err={e:e}");

            let iys = idstn_f64(&x, &shape, kind, norm);
            let e = max_abs_err(&iys, &exp_idstn[slice.clone()]);
            assert!(e <= 1e-11, "idstn 3d {kind:?} {norm:?} err={e:e}");

            let rts = idstn_f64(&ys, &shape, kind, norm);
            assert!(
                max_abs_err(&rts, &x) <= 1e-12,
                "dstn 3d rt {kind:?} {norm:?}"
            );

            idx += 1;
        }
    }
}

// ============================================================================
// 6. Fast Hankel Transform (FFTLog): fhtoffset, fht_f64, ifht_f64
// ============================================================================

#[test]
fn fhtoffset_and_fht_ifht_parity_vs_scipy() {
    // fhtoffset across 12 diverse parameter combinations
    let cases = read_f64("w7_fft_fhtoffset_cases");
    assert_eq!(cases.len() % 5, 0);
    for (i, chunk) in cases.as_chunks::<5>().0.iter().enumerate() {
        let [dln, mu, initial, bias, exp] = *chunk;
        let got = fhtoffset(dln, mu, initial, bias);
        let err = (got - exp).abs();
        assert!(
            err <= 1e-12,
            "fhtoffset case {i} (dln={dln}, mu={mu}, init={initial}, bias={bias}): got={got} exp={exp} err={err:e}"
        );
    }

    // 5 FHT/IFHT cases (even, odd, positive/negative mu, nonzero bias, pole special cases)
    let params = read_f64("w7_fft_fht_params");
    assert_eq!(params.len(), 5 * 4);
    for (idx, chunk) in params.as_chunks::<4>().0.iter().enumerate() {
        let case_num = idx + 1;
        let [dln, mu, offset, bias] = *chunk;
        let a = read_f64(&format!("w7_fft_fht_c{case_num}_in"));
        let exp_f = read_f64(&format!("w7_fft_fht_c{case_num}_out"));
        let exp_i = read_f64(&format!("w7_fft_ifht_c{case_num}_out"));

        let got_f = fht_f64(&a, dln, mu, offset, bias);
        let ef = max_abs_err(&got_f, &exp_f);
        assert!(ef <= 1e-11, "fht case {case_num} err={ef:e}");

        let got_i = ifht_f64(&a, dln, mu, offset, bias);
        let ei = max_abs_err(&got_i, &exp_i);
        assert!(ei <= 1e-11, "ifht case {case_num} err={ei:e}");

        // Non-singular cases (1, 2, 3, 5) must roundtrip tightly
        if case_num != 4 {
            let rt = ifht_f64(&got_f, dln, mu, offset, bias);
            let ert = max_abs_err(&rt, &a);
            assert!(
                ert <= 1e-11,
                "fht/ifht case {case_num} roundtrip err={ert:e}"
            );
        }
    }
}
