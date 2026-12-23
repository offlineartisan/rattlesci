//! Frozen SciPy 1.18.1 oracle parity tests for Workstream 6:
//! - `rattle_signal::lti`: Signal B-splines (`gauss_spline`, `cspline1d`, `qspline1d`,
//!   `cspline1d_eval`, `qspline1d_eval`, `cspline2d`, `qspline2d`), `whittaker_henderson`,
//!   and LTI/Control systems (`StateSpace`, `abcd_normalize`, `tf2ss`, `zpk2ss`, `ss2tf`,
//!   `cont2discrete_ss`, `dlsim`, `dimpulse`, `dstep`, `dfreqresp`, `dbode`,
//!   `lsim`, `impulse`, `step`, `freqresp`, `bode`).
//! - `rattle_signal::interpolate_ext`: 1D piecewise, B-spline, rational, N-D grid, bivariate,
//!   and RBF interpolation (`CubicHermiteSpline`, `Akima1DInterpolator`, `BPoly`,
//!   `bspline_derivative`, `bspline_antiderivative`, `bspline_integrate`, `bspline_basis_element`,
//!   `make_interp_spline`, `make_lsq_spline`, `make_smoothing_spline`, `BarycentricInterpolator`,
//!   `FloaterHormannInterpolator`, `KroghInterpolator`, `lagrange_poly`, `pade_approx`,
//!   `AaaInterpolator`, `approximate_taylor_polynomial`, `RegularGridInterpolator`, `interpn`,
//!   `NdPPoly`, `NdBSpline`, `RectBivariateSpline`, `RbfInterpolator`, `NearestNdInterpolator`).

use std::f64::consts::PI;
use std::path::PathBuf;

use rattle_signal::design::{C64, Zpk};
use rattle_signal::interpolate_ext::{
    AaaInterpolator, Akima1DInterpolator, AkimaMethod, BPoly, BarycentricInterpolator,
    CubicHermiteSpline, FloaterHormannInterpolator, KroghInterpolator, NdBSpline, NdPPoly,
    NearestNdInterpolator, RbfInterpolator, RbfKernel, RectBivariateSpline,
    RegularGridInterpolator, RgiMethod, approximate_taylor_polynomial, bspline_antiderivative,
    bspline_basis_element, bspline_derivative, bspline_integrate, interpn, lagrange_poly,
    make_interp_spline, make_lsq_spline, make_smoothing_spline, pade_approx,
};
use rattle_signal::lti::{
    DiscretizeMethod, StateSpace, abcd_normalize, bode, cont2discrete_ss, cspline1d,
    cspline1d_eval, cspline2d, dbode, dfreqresp, dimpulse, dlsim, dstep, freqresp, gauss_spline,
    impulse, lsim, qspline1d, qspline1d_eval, qspline2d, ss2tf, step, tf2ss, whittaker_henderson,
    zpk2ss,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("oracle")
}

fn read_f64(name: &str) -> Vec<f64> {
    let path = oracle_dir().join(format!("w7_il_{name}.f64"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("failed reading {path:?}: {e}"));
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn max_abs_err(actual: &[f64], expected: &[f64]) -> f64 {
    assert_eq!(actual.len(), expected.len(), "length mismatch");
    actual
        .iter()
        .zip(expected.iter())
        .fold(0.0_f64, |acc, (&a, &e)| acc.max((a - e).abs()))
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    let err = max_abs_err(actual, expected);
    assert!(
        err <= tol,
        "{label}: max abs error {err:.3e} exceeds tol {tol:.3e}"
    );
}

fn linspace(start: f64, end: f64, num: usize) -> Vec<f64> {
    if num == 1 {
        return vec![start];
    }
    let step = (end - start) / ((num - 1) as f64);
    (0..num).map(|i| start + (i as f64) * step).collect()
}

fn geomspace(start: f64, end: f64, num: usize) -> Vec<f64> {
    let lo = start.ln();
    let hi = end.ln();
    linspace(lo, hi, num).into_iter().map(f64::exp).collect()
}

// ============================================================================
// 1. Signal B-Splines & Whittaker-Henderson Smoothing
// ============================================================================

#[test]
fn parity_gauss_spline() {
    let gx = linspace(-3.0, 3.0, 41);
    assert_close(
        &gauss_spline(&gx, 3),
        &read_f64("gauss_spline_n3"),
        1e-14,
        "gauss_spline n=3",
    );
    assert_close(
        &gauss_spline(&gx, 5),
        &read_f64("gauss_spline_n5"),
        1e-14,
        "gauss_spline n=5",
    );
}

#[test]
fn parity_cspline1d_and_qspline1d() {
    let sig1d = read_f64("sig1d");
    let newx = linspace(-2.5, 33.0, 95);

    let c0 = cspline1d(&sig1d, 0.0);
    assert_close(&c0, &read_f64("cspline1d_0"), 1e-13, "cspline1d lamb=0");

    let c_sm = cspline1d(&sig1d, 2.5);
    assert_close(
        &c_sm,
        &read_f64("cspline1d_sm"),
        1e-13,
        "cspline1d lamb=2.5",
    );

    let ce = cspline1d_eval(&c0, &newx, 0.5, -1.0);
    assert_close(&ce, &read_f64("cspline1d_eval"), 1e-13, "cspline1d_eval");

    let q0 = qspline1d(&sig1d, 0.0);
    assert_close(&q0, &read_f64("qspline1d_0"), 1e-13, "qspline1d lamb=0");

    let qe = qspline1d_eval(&q0, &newx, 0.5, -1.0);
    assert_close(&qe, &read_f64("qspline1d_eval"), 1e-13, "qspline1d_eval");

    // Verify qspline1d smoothing path (lamb > 0) produces smooth, finite regularized output
    let q_sm = qspline1d(&sig1d, 2.0);
    assert_eq!(q_sm.len(), sig1d.len());
    assert!(q_sm.iter().all(|v| v.is_finite()));
    let rough_0: f64 = q0
        .windows(3)
        .map(|w| (w[0] - 2.0 * w[1] + w[2]).powi(2))
        .sum();
    let rough_sm: f64 = q_sm
        .windows(3)
        .map(|w| (w[0] - 2.0 * w[1] + w[2]).powi(2))
        .sum();
    assert!(
        rough_sm < rough_0,
        "qspline1d(lamb>0) should reduce roughness"
    );
}

#[test]
fn parity_cspline2d_and_qspline2d() {
    let img = read_f64("img2d");
    let c2_0 = cspline2d(&img, 24, 32, 0.0, 1e-6);
    assert_close(&c2_0, &read_f64("cspline2d_0"), 1e-13, "cspline2d lamb=0");

    let c2_sm = cspline2d(&img, 24, 32, 1.5, 1e-6);
    assert_close(
        &c2_sm,
        &read_f64("cspline2d_sm"),
        1e-13,
        "cspline2d lamb=1.5",
    );

    let q2_0 = qspline2d(&img, 24, 32, 0.0, 1e-6);
    assert_close(&q2_0, &read_f64("qspline2d_0"), 1e-13, "qspline2d lamb=0");
}

#[test]
fn parity_whittaker_henderson() {
    let sig1d = read_f64("sig1d");
    let wh_w = read_f64("wh_w");

    let z2 = whittaker_henderson(&sig1d, 10.0, 2, None);
    assert_close(
        &z2,
        &read_f64("wh_ord2"),
        1e-12,
        "whittaker_henderson order=2",
    );

    let z3 = whittaker_henderson(&sig1d, 25.0, 3, Some(&wh_w));
    assert_close(
        &z3,
        &read_f64("wh_ord3_w"),
        1e-11,
        "whittaker_henderson order=3 weighted",
    );
}

// ============================================================================
// 2. LTI & Control Systems
// ============================================================================

fn mimo_ss() -> StateSpace {
    StateSpace {
        a: vec![-1.2, 0.5, -0.3, 0.4, -2.1, 0.8, -0.2, 0.7, -0.9],
        b: vec![1.0, -0.5, 0.2, 1.3, -0.4, 0.6],
        c: vec![1.5, -0.8, 0.4, 0.3, 1.1, -0.7],
        d: vec![0.25, -0.1, 0.0, 0.5],
        n: 3,
        m: 2,
        p: 2,
    }
}

#[test]
fn parity_abcd_tf2ss_zpk2ss_ss2tf() {
    // abcd_normalize zero-fills missing matrices
    let partial = StateSpace {
        a: vec![-1.0, 0.0, 0.0, -2.0],
        b: vec![],
        c: vec![1.0, 0.5],
        d: vec![],
        n: 2,
        m: 1,
        p: 1,
    };
    let norm = abcd_normalize(&partial);
    assert_eq!(norm.b, vec![0.0, 0.0]);
    assert_eq!(norm.d, vec![0.0]);

    // tf2ss
    let tf_b = [2.5, -1.2, 0.8];
    let tf_a = [1.0, 3.2, 4.5, 1.8];
    let ss_tf = tf2ss(&tf_b, &tf_a);
    assert_eq!((ss_tf.n, ss_tf.m, ss_tf.p), (3, 1, 1));
    assert_close(&ss_tf.a, &read_f64("tf2ss_a"), 1e-14, "tf2ss A");
    assert_close(&ss_tf.b, &read_f64("tf2ss_b"), 1e-14, "tf2ss B");
    assert_close(&ss_tf.c, &read_f64("tf2ss_c"), 1e-14, "tf2ss C");
    assert_close(&ss_tf.d, &read_f64("tf2ss_d"), 1e-14, "tf2ss D");

    // zpk2ss
    let zpk = Zpk {
        z: vec![C64::new(-0.5, 1.2), C64::new(-0.5, -1.2)],
        p: vec![
            C64::new(-1.0, 2.0),
            C64::new(-1.0, -2.0),
            C64::new(-2.5, 0.0),
            C64::new(-0.4, 0.0),
        ],
        k: 3.5,
    };
    let ss_zpk = zpk2ss(&zpk);
    assert_eq!((ss_zpk.n, ss_zpk.m, ss_zpk.p), (4, 1, 1));
    assert_close(&ss_zpk.a, &read_f64("zpk2ss_a"), 1e-13, "zpk2ss A");
    assert_close(&ss_zpk.b, &read_f64("zpk2ss_b"), 1e-13, "zpk2ss B");
    assert_close(&ss_zpk.c, &read_f64("zpk2ss_c"), 1e-13, "zpk2ss C");
    assert_close(&ss_zpk.d, &read_f64("zpk2ss_d"), 1e-13, "zpk2ss D");

    // ss2tf on MIMO system for both input 0 and input 1
    let ss_m = mimo_ss();
    let (num0, den0) = ss2tf(&ss_m, 0);
    let (num1, den1) = ss2tf(&ss_m, 1);
    assert_close(&num0, &read_f64("ss2tf_num0"), 1e-13, "ss2tf num0");
    assert_close(&den0, &read_f64("ss2tf_den0"), 1e-13, "ss2tf den0");
    assert_close(&num1, &read_f64("ss2tf_num1"), 1e-13, "ss2tf num1");
    assert_close(&den1, &read_f64("ss2tf_den1"), 1e-13, "ss2tf den1");
}

#[test]
fn parity_cont2discrete_ss() {
    let ss_m = mimo_ss();
    let dt = 0.05;
    for (tag, method) in [
        ("zoh", DiscretizeMethod::Zoh),
        ("bilin", DiscretizeMethod::Bilinear),
        ("euler", DiscretizeMethod::Euler),
        ("bdiff", DiscretizeMethod::BackwardDiff),
    ] {
        let ssd = cont2discrete_ss(&ss_m, dt, method);
        assert_close(
            &ssd.a,
            &read_f64(&format!("c2d_{tag}_a")),
            1e-13,
            &format!("c2d {tag} A"),
        );
        assert_close(
            &ssd.b,
            &read_f64(&format!("c2d_{tag}_b")),
            1e-13,
            &format!("c2d {tag} B"),
        );
        assert_close(
            &ssd.c,
            &read_f64(&format!("c2d_{tag}_c")),
            1e-13,
            &format!("c2d {tag} C"),
        );
        assert_close(
            &ssd.d,
            &read_f64(&format!("c2d_{tag}_d")),
            1e-13,
            &format!("c2d {tag} D"),
        );
    }
}

#[test]
fn parity_discrete_lti_sim_and_freq() {
    let tf_b = [2.5, -1.2, 0.8];
    let tf_a = [1.0, 3.2, 4.5, 1.8];
    let ss_c = tf2ss(&tf_b, &tf_a);
    let dt = 0.05;
    let ss_d = cont2discrete_ss(&ss_c, dt, DiscretizeMethod::Zoh);

    let u_d = read_f64("dlsim_u");
    let x0 = [0.4, -0.2, 0.7];
    let (y_d, x_d) = dlsim(&ss_d, &u_d, Some(&x0));
    assert_close(&y_d, &read_f64("dlsim_y"), 1e-13, "dlsim y");
    assert_close(&x_d, &read_f64("dlsim_x"), 1e-13, "dlsim x");

    assert_close(
        &dimpulse(&ss_d, 40),
        &read_f64("dimpulse"),
        1e-13,
        "dimpulse",
    );
    assert_close(&dstep(&ss_d, 40), &read_f64("dstep"), 1e-13, "dstep");

    let (bd_tf, ad_tf) = ss2tf(&ss_d, 0);
    let w_d = linspace(0.05, PI - 0.05, 64);
    let (re, im) = dfreqresp(&bd_tf, &ad_tf, &w_d);
    assert_close(&re, &read_f64("dfreqresp_re"), 1e-12, "dfreqresp re");
    assert_close(&im, &read_f64("dfreqresp_im"), 1e-12, "dfreqresp im");

    let (wb, mag, phase) = dbode(&bd_tf, &ad_tf, dt, &w_d);
    assert_close(&wb, &read_f64("dbode_w"), 1e-12, "dbode w");
    assert_close(&mag, &read_f64("dbode_mag"), 1e-10, "dbode mag");
    assert_close(&phase, &read_f64("dbode_phase"), 1e-10, "dbode phase");
}

#[test]
fn parity_continuous_lti_sim_and_freq() {
    let tf_b = [2.5, -1.2, 0.8];
    let tf_a = [1.0, 3.2, 4.5, 1.8];
    let ss_c = tf2ss(&tf_b, &tf_a);

    let t_c = linspace(0.0, 5.0, 101);
    let u_c: Vec<f64> = t_c
        .iter()
        .map(|&t| (1.7 * t).sin() + 0.5 * (0.6 * t).cos())
        .collect();
    let x0_c = [0.3, -0.5, 0.2];
    let (y_c, x_c) = lsim(&ss_c, &u_c, &t_c, Some(&x0_c));
    assert_close(&y_c, &read_f64("lsim_y"), 1e-12, "lsim y");
    assert_close(&x_c, &read_f64("lsim_x"), 1e-12, "lsim x");

    assert_close(
        &impulse(&ss_c, &t_c),
        &read_f64("impulse"),
        1e-13,
        "impulse",
    );
    assert_close(&step(&ss_c, &t_c), &read_f64("step"), 1e-13, "step");

    let w_c = geomspace(0.05, 50.0, 64);
    let (re, im) = freqresp(&tf_b, &tf_a, &w_c);
    assert_close(&re, &read_f64("freqresp_re"), 1e-13, "freqresp re");
    assert_close(&im, &read_f64("freqresp_im"), 1e-13, "freqresp im");

    let (wb, mag, phase) = bode(&tf_b, &tf_a, &w_c);
    assert_close(&wb, &read_f64("bode_w"), 1e-13, "bode w");
    assert_close(&mag, &read_f64("bode_mag"), 1e-12, "bode mag");
    assert_close(&phase, &read_f64("bode_phase"), 1e-11, "bode phase");
}

// ============================================================================
// 3. Extended 1D Piecewise, Spline & Rational Interpolation
// ============================================================================

#[test]
fn parity_hermite_and_akima() {
    let x1: [f64; 10] = [0.0, 0.4, 1.1, 1.5, 2.3, 3.0, 3.8, 4.7, 5.5, 6.0];
    let y1: Vec<f64> = x1
        .iter()
        .map(|&x| x.sin() + 0.25 * (2.0 * x).cos())
        .collect();
    let dy1: Vec<f64> = x1
        .iter()
        .map(|&x| x.cos() - 0.5 * (2.0 * x).sin())
        .collect();
    let xq1 = linspace(-0.2, 6.2, 85);
    let xq1_in = linspace(0.0, 6.0, 81);

    let chs = CubicHermiteSpline::new(&x1, &y1, &dy1);
    assert_close(
        &chs.eval(&xq1),
        &read_f64("hermite_out"),
        1e-13,
        "CubicHermiteSpline eval",
    );
    assert_close(
        &chs.eval_deriv(&xq1, 1),
        &read_f64("hermite_d1"),
        1e-13,
        "CubicHermiteSpline d1",
    );

    let ak = Akima1DInterpolator::new(&x1, &y1, AkimaMethod::Akima);
    let mak = Akima1DInterpolator::new(&x1, &y1, AkimaMethod::Makima);
    assert_close(&ak.eval(&xq1_in), &read_f64("akima_out"), 1e-13, "Akima1D");
    assert_close(
        &mak.eval(&xq1_in),
        &read_f64("makima_out"),
        1e-13,
        "Makima1D",
    );
    assert!(
        ak.eval(&[-0.1])[0].is_nan(),
        "Akima extrapolate=false should return NaN OOB"
    );
}

#[test]
fn parity_bpoly() {
    let c = vec![
        vec![1.0, 0.5, -0.2, 0.3],
        vec![0.2, 1.3, 0.8, -0.5],
        vec![-0.4, 0.7, 1.1, 0.9],
        vec![0.8, -0.1, 0.4, 1.2],
    ];
    let x = vec![0.0, 1.2, 2.5, 4.1, 5.0];
    let bp = BPoly::new(c, x, true);
    let xq = linspace(-0.3, 5.3, 73);

    assert_close(&bp.eval(&xq), &read_f64("bpoly_eval"), 1e-13, "BPoly eval");
    assert_close(
        &bp.derivative(1).eval(&xq),
        &read_f64("bpoly_d1"),
        1e-13,
        "BPoly d1",
    );
    assert_close(
        &bp.derivative(2).eval(&xq),
        &read_f64("bpoly_d2"),
        1e-13,
        "BPoly d2",
    );
    let ints = [
        bp.integrate(0.3, 4.4),
        bp.integrate(4.4, 0.3),
        bp.integrate(-0.2, 5.2),
    ];
    assert_close(&ints, &read_f64("bpoly_int"), 1e-13, "BPoly integrate");

    let fd_x = [0.0, 1.0, 2.5, 4.0];
    let fd_y = vec![
        vec![1.0, 0.5],
        vec![2.0, -0.3, 0.4],
        vec![0.5, 1.2],
        vec![-1.0, 0.0, -0.8],
    ];
    let bp_fd = BPoly::from_derivatives(&fd_x, &fd_y, true);
    let xq_fd = linspace(0.0, 4.0, 65);
    assert_close(
        &bp_fd.eval(&xq_fd),
        &read_f64("bpoly_from_deriv"),
        1e-13,
        "BPoly::from_derivatives",
    );
}

#[test]
fn parity_bspline_extensions() {
    let x1: [f64; 10] = [0.0, 0.4, 1.1, 1.5, 2.3, 3.0, 3.8, 4.7, 5.5, 6.0];
    let y1: Vec<f64> = x1
        .iter()
        .map(|&x| x.sin() + 0.25 * (2.0 * x).cos())
        .collect();
    let xq1_in = linspace(0.0, 6.0, 81);

    for k in [1usize, 2, 3, 5] {
        let sp = make_interp_spline(&x1, &y1, k);
        assert_close(
            &sp.eval(&xq1_in),
            &read_f64(&format!("mis_k{k}")),
            1e-12,
            &format!("make_interp_spline k={k}"),
        );
    }

    let sp3 = make_interp_spline(&x1, &y1, 3);
    assert_close(
        &bspline_derivative(&sp3, 1).eval(&xq1_in),
        &read_f64("bsp_d1"),
        1e-12,
        "bspline_derivative nu=1",
    );
    assert_close(
        &bspline_derivative(&sp3, 2).eval(&xq1_in),
        &read_f64("bsp_d2"),
        1e-12,
        "bspline_derivative nu=2",
    );
    assert_close(
        &bspline_antiderivative(&sp3, 1).eval(&xq1_in),
        &read_f64("bsp_anti1"),
        1e-12,
        "bspline_antiderivative nu=1",
    );
    let ints = [
        bspline_integrate(&sp3, 0.5, 5.2),
        bspline_integrate(&sp3, 5.2, 0.5),
    ];
    assert_close(&ints, &read_f64("bsp_int"), 1e-12, "bspline_integrate");

    let xq_be = linspace(-2.5, 2.5, 51);
    let be_t = bspline_basis_element(&[-2.0, -1.0, 0.0, 1.0, 2.0], true);
    assert_close(
        &be_t.eval(&xq_be),
        &read_f64("bsp_basis_t"),
        1e-14,
        "bspline_basis_element extrapolate=true",
    );
    let be_f = bspline_basis_element(&[-2.0, -1.0, 0.0, 1.0, 2.0], false);
    let bf_vals: Vec<f64> = be_f
        .eval(&xq_be)
        .into_iter()
        .map(|v| if v.is_nan() { -9999.0 } else { v })
        .collect();
    assert_close(
        &bf_vals,
        &read_f64("bsp_basis_f"),
        1e-14,
        "bspline_basis_element extrapolate=false",
    );
}

#[test]
fn parity_lsq_and_smoothing_spline() {
    let x_lsq = linspace(0.0, 6.0, 40);
    let y_lsq = read_f64("lsq_y");
    let w_lsq: Vec<f64> = linspace(0.0, 1.5, 40)
        .into_iter()
        .map(|v| 0.5 + v)
        .collect();
    let t_lsq = [
        0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.0, 6.0, 6.0,
    ];
    let xq1_in = linspace(0.0, 6.0, 81);

    let sp_unw = make_lsq_spline(&x_lsq, &y_lsq, &t_lsq, 3, None);
    assert_close(
        &sp_unw.eval(&xq1_in),
        &read_f64("lsq_unw"),
        1e-12,
        "make_lsq_spline unweighted",
    );

    let sp_w = make_lsq_spline(&x_lsq, &y_lsq, &t_lsq, 3, Some(&w_lsq));
    assert_close(
        &sp_w.eval(&xq1_in),
        &read_f64("lsq_w"),
        1e-12,
        "make_lsq_spline weighted",
    );

    let x_sm = linspace(0.0, 5.0, 30);
    let y_sm = read_f64("sm_y");
    let w_sm: Vec<f64> = x_sm.iter().map(|&x| 1.0 + 0.5 * x.cos()).collect();
    let xq_sm = linspace(0.0, 5.0, 61);

    let sm_fixed = make_smoothing_spline(&x_sm, &y_sm, None, Some(0.05));
    assert_close(
        &sm_fixed.eval(&xq_sm),
        &read_f64("smooth_fixed"),
        1e-12,
        "make_smoothing_spline fixed lam",
    );

    let sm_w = make_smoothing_spline(&x_sm, &y_sm, Some(&w_sm), Some(0.08));
    assert_close(
        &sm_w.eval(&xq_sm),
        &read_f64("smooth_w"),
        1e-12,
        "make_smoothing_spline weighted fixed lam",
    );

    let sm_gcv = make_smoothing_spline(&x_sm, &y_sm, None, None);
    assert_close(
        &sm_gcv.eval(&xq_sm),
        &read_f64("smooth_gcv"),
        1e-10,
        "make_smoothing_spline GCV lam=None",
    );
}

#[test]
fn parity_global_poly_and_rational() {
    let x_poly: Vec<f64> = linspace(0.0, PI, 9).into_iter().map(f64::cos).collect();
    let y_poly: Vec<f64> = x_poly.iter().map(|&x| 1.0 / (1.0 + 4.0 * x * x)).collect();
    let xq_poly = linspace(-0.95, 0.95, 51);

    let bary = BarycentricInterpolator::new(&x_poly, &y_poly);
    assert_close(
        &bary.eval(&xq_poly),
        &read_f64("bary_out"),
        1e-13,
        "BarycentricInterpolator",
    );

    let x_fh = linspace(-3.0, 3.0, 15);
    let y_fh: Vec<f64> = x_fh.iter().map(|&x| 1.0 / (1.0 + x * x)).collect();
    let xq_fh = linspace(-3.0, 3.0, 71);
    assert_close(
        &FloaterHormannInterpolator::new(&x_fh, &y_fh, 3).eval(&xq_fh),
        &read_f64("fh_d3"),
        1e-13,
        "FloaterHormann d=3",
    );
    assert_close(
        &FloaterHormannInterpolator::new(&x_fh, &y_fh, 5).eval(&xq_fh),
        &read_f64("fh_d5"),
        1e-13,
        "FloaterHormann d=5",
    );

    let krogh = KroghInterpolator::new(&x_poly, &y_poly);
    assert_close(
        &krogh.eval(&xq_poly),
        &read_f64("krogh_out"),
        1e-13,
        "KroghInterpolator",
    );

    let xh = [0.0, 0.0, 1.0, 1.0, 1.0, 2.0];
    let yh = [1.0, 0.5, 2.0, -0.2, 0.6, 0.3];
    let xqh = linspace(-0.2, 2.2, 41);
    assert_close(
        &KroghInterpolator::new(&xh, &yh).eval(&xqh),
        &read_f64("krogh_hermite"),
        1e-13,
        "KroghInterpolator Hermite",
    );

    let x_lag = [-1.5, -0.3, 0.4, 1.2, 2.0];
    let y_lag = [2.1, -0.5, 1.3, 0.7, -1.8];
    assert_close(
        &lagrange_poly(&x_lag, &y_lag),
        &read_f64("lagrange_coeffs"),
        1e-13,
        "lagrange_poly",
    );

    let an_exp: Vec<f64> = (0..8)
        .map(|k| {
            let mut f = 1.0_f64;
            for i in 2..=k {
                f *= i as f64;
            }
            1.0 / f
        })
        .collect();
    let (pp, qq) = pade_approx(&an_exp, 3, Some(4));
    assert_close(&pp, &read_f64("pade_p"), 1e-13, "pade_approx p");
    assert_close(&qq, &read_f64("pade_q"), 1e-13, "pade_approx q");

    let z_aaa = linspace(-1.0, 1.0, 120);
    let f_aaa: Vec<f64> = z_aaa
        .iter()
        .map(|&z| 1.0 / (1.0 + 25.0 * z * z) + (0.5 * z).exp())
        .collect();
    let xq_aaa = linspace(-1.0, 1.0, 97);
    let aaa = AaaInterpolator::new(&z_aaa, &f_aaa, 1e-12, 40);
    assert_close(
        &aaa.eval(&xq_aaa),
        &read_f64("aaa_out"),
        1e-11,
        "AaaInterpolator",
    );

    let tp = approximate_taylor_polynomial(|t| t.sin() + (0.3 * t).exp(), 0.7, 5, 0.4);
    assert_close(
        &tp,
        &read_f64("taylor_coeffs"),
        1e-11,
        "approximate_taylor_polynomial",
    );
}

// ============================================================================
// 4. N-D Grid, Bivariate & Scattered/RBF Interpolation
// ============================================================================

#[test]
fn parity_regular_grid_and_interpn() {
    let pts = vec![
        vec![0.0, 0.5, 1.2, 2.0],
        vec![-1.0, 0.0, 1.5],
        vec![10.0, 11.0, 13.0, 16.0, 20.0],
    ];
    let v3 = read_f64("rgi_v3");
    let q_owned: Vec<[f64; 3]> = vec![
        [0.25, -0.5, 10.5],
        [1.0, 0.75, 14.5],
        [1.8, 1.2, 19.0],
        [0.0, -1.0, 10.0],
        [2.0, 1.5, 20.0],
        [-0.2, 0.1, 12.0],
    ];
    let q_refs: Vec<&[f64]> = q_owned.iter().map(|p| p.as_slice()).collect();

    let rgi_lin = RegularGridInterpolator::new(
        pts.clone(),
        v3.clone(),
        RgiMethod::Linear,
        false,
        Some(-99.0),
    );
    assert_close(
        &rgi_lin.eval(&q_refs),
        &read_f64("rgi_lin"),
        1e-13,
        "RGI linear",
    );

    let rgi_near = RegularGridInterpolator::new(
        pts.clone(),
        v3.clone(),
        RgiMethod::Nearest,
        false,
        Some(-99.0),
    );
    assert_close(
        &rgi_near.eval(&q_refs),
        &read_f64("rgi_near"),
        1e-14,
        "RGI nearest",
    );

    let out_ipn = interpn(&pts, &v3, &q_refs[..5], RgiMethod::Linear, false, None);
    assert_close(&out_ipn, &read_f64("interpn_lin"), 1e-13, "interpn linear");
}

#[test]
fn parity_ndppoly_ndbspline_rectbivariate() {
    let q2_owned: Vec<[f64; 2]> = vec![
        [0.3, -0.4],
        [1.7, 0.5],
        [2.2, 1.8],
        [0.0, -1.0],
        [2.5, 2.0],
        [-0.2, 2.3],
    ];
    let q2_refs: Vec<&[f64]> = q2_owned.iter().map(|p| p.as_slice()).collect();

    let c_ndp = read_f64("ndppoly_c");
    let ndpp = NdPPoly::new(
        c_ndp,
        vec![4, 3],
        vec![vec![0.0, 1.0, 2.5], vec![-1.0, 0.0, 1.0, 2.0]],
        true,
    );
    assert_close(
        &ndpp.eval(&q2_refs),
        &read_f64("ndppoly_out"),
        1e-13,
        "NdPPoly eval",
    );

    let c_ndb = read_f64("ndbspline_c");
    let ndb = NdBSpline::new(
        vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.8, 1.7, 2.5, 2.5, 2.5, 2.5],
            vec![-1.0, -1.0, -1.0, 0.2, 1.1, 2.0, 2.0, 2.0],
        ],
        c_ndb,
        vec![3, 2],
        true,
    );
    assert_close(
        &ndb.eval(&q2_refs),
        &read_f64("ndbspline_out"),
        1e-13,
        "NdBSpline eval",
    );

    let rx = linspace(0.0, 2.5, 7);
    let ry = linspace(-1.0, 2.0, 6);
    let rz = read_f64("rbs_z");
    let rbs = RectBivariateSpline::new(&rx, &ry, &rz, 3, 3);
    let ev_x: Vec<f64> = q2_owned[..5].iter().map(|p| p[0]).collect();
    let ev_y: Vec<f64> = q2_owned[..5].iter().map(|p| p[1]).collect();
    assert_close(
        &rbs.eval(&ev_x, &ev_y),
        &read_f64("rbs_ev"),
        1e-13,
        "RectBivariateSpline eval",
    );

    let rqx = linspace(0.1, 2.4, 9);
    let rqy = linspace(-0.9, 1.9, 8);
    assert_close(
        &rbs.eval_grid(&rqx, &rqy),
        &read_f64("rbs_grid"),
        1e-13,
        "RectBivariateSpline eval_grid",
    );
}

#[test]
fn parity_rbf_and_nearest_nd() {
    let y_flat = read_f64("rbf_y");
    let d_rbf = read_f64("rbf_d");
    let x_flat = read_f64("rbf_x");
    let y_pts: Vec<Vec<f64>> = y_flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| c.to_vec())
        .collect();
    let x_pts: Vec<Vec<f64>> = x_flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| c.to_vec())
        .collect();

    for (tag, kernel, eps) in [
        ("tps", RbfKernel::ThinPlateSpline, 1.0),
        ("mq", RbfKernel::Multiquadric, 1.2),
        ("imq", RbfKernel::InverseMultiquadric, 1.2),
        ("gauss", RbfKernel::Gaussian, 0.9),
        ("lin", RbfKernel::Linear, 1.0),
        ("cubic", RbfKernel::Cubic, 1.0),
        ("quintic", RbfKernel::Quintic, 1.0),
    ] {
        let rbf = RbfInterpolator::new(&y_pts, &d_rbf, kernel, eps, 0.0, None);
        assert_close(
            &rbf.eval(&x_pts),
            &read_f64(&format!("rbf_{tag}")),
            1e-11,
            &format!("RbfInterpolator {tag}"),
        );
    }

    let rbf_sm = RbfInterpolator::new(
        &y_pts,
        &d_rbf,
        RbfKernel::ThinPlateSpline,
        1.0,
        0.05,
        Some(2),
    );
    assert_close(
        &rbf_sm.eval(&x_pts),
        &read_f64("rbf_smooth"),
        1e-12,
        "RbfInterpolator smoothing + degree=2",
    );

    let pts_3d: Vec<Vec<f64>> = read_f64("nnd_pts")
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| c.to_vec())
        .collect();
    let vals_3d = read_f64("nnd_vals");
    let q_3d: Vec<Vec<f64>> = read_f64("nnd_q")
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| c.to_vec())
        .collect();
    let nnd = NearestNdInterpolator::new(&pts_3d, &vals_3d);
    assert_close(
        &nnd.eval(&q_3d),
        &read_f64("nearest_nd"),
        1e-15,
        "NearestNdInterpolator",
    );
}
