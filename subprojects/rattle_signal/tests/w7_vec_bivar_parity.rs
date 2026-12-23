//! Frozen SciPy 1.18.1 oracle parity tests for `ndimage_vec` (`vectorized_filter`) and
//! `interp_bivar` (`pchip_interpolate`, `LegacyRbf`, `bisplev`, `SmoothBivariateSpline`,
//! `LsqBivariateSpline`, `generate_knots`).

use std::path::PathBuf;

use rattle_signal::interp_bivar::{
    BivarTck, LegacyRbf, LegacyRbfFunc, LsqBivariateSpline, SmoothBivariateSpline, bisplev,
    generate_knots, pchip_interpolate,
};
use rattle_signal::ndimage::NdMode;
use rattle_signal::ndimage_vec::{
    VecFilterMode, vectorized_filter_1d_f64, vectorized_filter_2d_f64,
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

#[test]
fn vectorized_filter_1d_matches_scipy() {
    let x = read_f64("w7_vec_1d_in");
    let exp_ref = read_f64("w7_vec_1d_reflect_mean");
    let got_ref = vectorized_filter_1d_f64(&x, 5, VecFilterMode::Nd(NdMode::Reflect), 0, |w| {
        w.iter().sum::<f64>() / (w.len() as f64)
    });
    assert!(
        max_abs_err(&got_ref, &exp_ref) <= 1e-14,
        "1d reflect mean err={}",
        max_abs_err(&got_ref, &exp_ref)
    );

    let exp_val = read_f64("w7_vec_1d_valid_range");
    let got_val = vectorized_filter_1d_f64(&x, 5, VecFilterMode::Valid, 0, |w| {
        let mn = w.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        mx - mn
    });
    assert!(
        max_abs_err(&got_val, &exp_val) <= 1e-14,
        "1d valid range err={}",
        max_abs_err(&got_val, &exp_val)
    );

    let exp_const = read_f64("w7_vec_1d_const_sum");
    let got_const =
        vectorized_filter_1d_f64(&x, 4, VecFilterMode::Nd(NdMode::Constant(2.5)), -1, |w| {
            w.iter().sum::<f64>()
        });
    assert!(
        max_abs_err(&got_const, &exp_const) <= 1e-14,
        "1d const sum err={}",
        max_abs_err(&got_const, &exp_const)
    );
}

#[test]
fn vectorized_filter_2d_matches_scipy() {
    let img = read_f64("w7_vec_2d_in");
    let fp = [false, true, false, true, true, true, false, true, false];
    let exp_fp = read_f64("w7_vec_2d_fp_median");
    let (got_fp, r1, c1) = vectorized_filter_2d_f64(
        &img,
        16,
        20,
        (3, 3),
        Some(&fp),
        VecFilterMode::Nd(NdMode::Mirror),
        (0, 0),
        |w| {
            let mut v = w.to_vec();
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        },
    );
    assert_eq!((r1, c1), (16, 20));
    assert!(max_abs_err(&got_fp, &exp_fp) <= 1e-15);

    let exp_val = read_f64("w7_vec_2d_valid_mean");
    let (got_val, r2, c2) = vectorized_filter_2d_f64(
        &img,
        16,
        20,
        (3, 5),
        None,
        VecFilterMode::Valid,
        (0, 0),
        |w| w.iter().sum::<f64>() / (w.len() as f64),
    );
    assert_eq!((r2, c2), (14, 16));
    assert!(max_abs_err(&got_val, &exp_val) <= 1e-14);
}

#[test]
fn pchip_interpolate_and_generate_knots_match_scipy() {
    let xs = read_f64("w7_biv_pchip_x");
    let ys = read_f64("w7_biv_pchip_y");
    let xq = read_f64("w7_biv_pchip_xq");
    let exp_v = read_f64("w7_biv_pchip_val");
    let exp_d1 = read_f64("w7_biv_pchip_d1");

    let got_v = pchip_interpolate(&xs, &ys, &xq, 0);
    let got_d1 = pchip_interpolate(&xs, &ys, &xq, 1);
    assert!(max_abs_err(&got_v, &exp_v) <= 1e-13);
    assert!(max_abs_err(&got_d1, &exp_d1) <= 1e-12);

    let exp_knots = read_f64("w7_biv_gen_knots");
    let gk = generate_knots(&xs, 3);
    assert_eq!(gk.len(), 1);
    assert!(max_abs_err(&gk[0], &exp_knots) <= 1e-14);
}

#[test]
fn legacy_rbf_matches_scipy() {
    let px = read_f64("w7_biv_pts_x");
    let py = read_f64("w7_biv_pts_y");
    let vals = read_f64("w7_biv_vals");
    let qx = read_f64("w7_biv_qx");
    let qy = read_f64("w7_biv_qy");

    for &(name, func) in &[
        ("multiquadric", LegacyRbfFunc::Multiquadric),
        ("gaussian", LegacyRbfFunc::Gaussian),
        ("thin_plate", LegacyRbfFunc::ThinPlate),
        ("cubic", LegacyRbfFunc::Cubic),
    ] {
        let exp = read_f64(&format!("w7_biv_rbf_{name}"));
        let rbf = LegacyRbf::new(&[&px, &py], &vals, func, Some(0.5), 0.01);
        let got = rbf.eval(&[&qx, &qy]);
        let err = max_abs_err(&got, &exp);
        assert!(err <= 1e-10, "LegacyRbf {name}: err={err}");
    }
}

#[test]
fn bisplev_and_bivariate_splines_match_scipy() {
    let qx = read_f64("w7_biv_qx");
    let qy = read_f64("w7_biv_qy");
    let tx = read_f64("w7_biv_tck_tx");
    let ty = read_f64("w7_biv_tck_ty");
    let c = read_f64("w7_biv_tck_c");
    let tck = BivarTck {
        tx,
        ty,
        c,
        kx: 3,
        ky: 3,
    };

    let exp_grid = read_f64("w7_biv_bisplev_grid");
    let exp_dx1 = read_f64("w7_biv_bisplev_dx1");
    let exp_dy1 = read_f64("w7_biv_bisplev_dy1");
    assert!(max_abs_err(&bisplev(&qx, &qy, &tck, 0, 0), &exp_grid) <= 1e-13);
    assert!(max_abs_err(&bisplev(&qx, &qy, &tck, 1, 0), &exp_dx1) <= 1e-12);
    assert!(max_abs_err(&bisplev(&qx, &qy, &tck, 0, 1), &exp_dy1) <= 1e-12);

    let sx = read_f64("w7_biv_grid_sx");
    let sy = read_f64("w7_biv_grid_sy");
    let sz = read_f64("w7_biv_grid_sz");
    let exp_lsq = read_f64("w7_biv_lsq_ev");
    let lsq = LsqBivariateSpline::new(&sx, &sy, &sz, &[-0.3, 0.3], &[-0.3, 0.3], None, 3, 3);
    let got_lsq = lsq.ev(&qx, &qy, 0, 0);
    assert!(
        max_abs_err(&got_lsq, &exp_lsq) <= 1e-10,
        "LsqBivariateSpline err={}",
        max_abs_err(&got_lsq, &exp_lsq)
    );

    let sbs = SmoothBivariateSpline::new(&sx, &sy, &sz, None, 3, 3, 0.01);
    let got_sbs = sbs.ev(&qx, &qy, 0, 0);
    // Smooth surface ground truth: sin(x)*cos(y) + 0.3*x^2 - 0.2*y
    let truth: Vec<f64> = qx
        .iter()
        .zip(qy.iter())
        .map(|(&x, &y)| x.sin() * y.cos() + 0.3 * x * x - 0.2 * y)
        .collect();
    assert!(
        max_abs_err(&got_sbs, &truth) <= 1e-3,
        "SmoothBivariateSpline err={}",
        max_abs_err(&got_sbs, &truth)
    );
}
