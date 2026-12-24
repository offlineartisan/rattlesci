//! Frozen SciPy 1.18.1 oracle parity & structural tests for `src/interp_delaunay.rs`
//! (1D FITPACK/Tck spline API, `UnivariateSpline` family, 2D Delaunay scattered interpolation,
//! and `RectSphereBivariateSpline`).

use std::f64::consts::{PI, TAU};
use std::path::PathBuf;

use rattle_signal::interp_delaunay::{
    CloughTocher2dInterpolator, Delaunay2d, GriddataMethod, InterpolatedUnivariateSpline,
    LinearNdInterpolator2d, LsqUnivariateSpline, RectSphereBivariateSpline, Tck, UnivariateSpline,
    griddata_2d, insert_knot, make_splprep, make_splrep, spalde, splantider, splder, splev, splint,
    splrep, sproot,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("oracle")
}

fn read_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(format!("w7_del_{name}.f64"))).expect(name);
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn read_pts2(name: &str) -> Vec<[f64; 2]> {
    let raw = read_f64(name);
    assert_eq!(raw.len() % 2, 0);
    raw.as_chunks::<2>().0.to_vec()
}

fn max_abs_diff(actual: &[f64], expected: &[f64], label: &str) -> f64 {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_err = 0.0_f64;
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            a.is_finite() == e.is_finite(),
            "{label}: finiteness mismatch at {i}: actual={a:?}, expected={e:?}"
        );
        if a.is_finite() {
            let err = (a - e).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    let err = max_abs_diff(actual, expected, label);
    assert!(
        err <= tol,
        "{label}: max_err = {err:.3e} exceeded tolerance {tol:.3e}"
    );
}

// ============================================================================
// 1. 1D FITPACK / Tck API Parity
// ============================================================================

#[test]
fn parity_splrep_splev_interpolating_k3_and_ext_modes() {
    let x = read_f64("spl1d_x");
    let y = read_f64("spl1d_y");
    let xq = read_f64("spl1d_xq");

    let tck = splrep(&x, &y, None, 3, Some(0.0), None);
    assert_close(&tck.t, &read_f64("splrep_k3_s0_t"), 1e-14, "splrep k3 t");
    assert_close(&tck.c, &read_f64("splrep_k3_s0_c"), 1e-12, "splrep k3 c");
    assert_eq!(tck.k, 3);

    assert_close(
        &splev(&xq, &tck, 0, 0),
        &read_f64("splev_k3_d0_e0"),
        1e-12,
        "splev k3 der=0 ext=0",
    );
    assert_close(
        &splev(&xq, &tck, 1, 0),
        &read_f64("splev_k3_d1_e0"),
        1e-12,
        "splev k3 der=1 ext=0",
    );
    assert_close(
        &splev(&xq, &tck, 2, 0),
        &read_f64("splev_k3_d2_e0"),
        1e-11,
        "splev k3 der=2 ext=0",
    );
    assert_close(
        &splev(&xq, &tck, 0, 1),
        &read_f64("splev_k3_d0_e1"),
        1e-12,
        "splev k3 der=0 ext=1",
    );
    assert_close(
        &splev(&xq, &tck, 0, 3),
        &read_f64("splev_k3_d0_e3"),
        1e-12,
        "splev k3 der=0 ext=3",
    );

    // ext=2 returns NaN outside [x[0], x[-1]] and exact values inside
    let out_e2 = splev(&xq, &tck, 0, 2);
    let ref_e0 = read_f64("splev_k3_d0_e0");
    for ((&xv, &val), &r) in xq.iter().zip(&out_e2).zip(&ref_e0) {
        if xv < x[0] || xv > x[x.len() - 1] {
            assert!(val.is_nan(), "ext=2 expected NaN at x={xv}, got {val}");
        } else {
            assert!((val - r).abs() <= 1e-12);
        }
    }
}

#[test]
fn parity_splrep_splev_degrees_k1_k2_k5() {
    let x = read_f64("spl1d_x");
    let y = read_f64("spl1d_y");
    let xq = read_f64("spl1d_xq");

    for (deg, tol) in [(1usize, 1e-13), (2, 1e-12), (5, 1e-11)] {
        let tck = splrep(&x, &y, None, deg, Some(0.0), None);
        let actual = splev(&xq, &tck, 0, 0);
        let expected = read_f64(&format!("splev_k{deg}_d0"));
        assert_close(&actual, &expected, tol, &format!("splev k={deg}"));
    }
}

#[test]
fn parity_splint() {
    let x = read_f64("spl1d_x");
    let y = read_f64("spl1d_y");
    let tck = splrep(&x, &y, None, 3, Some(0.0), None);
    let pairs = [
        (0.0, 10.0),
        (1.2, 7.8),
        (7.8, 1.2),
        (-2.0, 12.0),
        (-5.0, -1.0),
        (4.5, 4.5),
    ];
    let actual: Vec<f64> = pairs.iter().map(|&(a, b)| splint(a, b, &tck)).collect();
    assert_close(&actual, &read_f64("splint_vals"), 1e-12, "splint");
}

#[test]
fn parity_splder_and_splantider() {
    let x = read_f64("spl1d_x");
    let y = read_f64("spl1d_y");
    let xq = read_f64("spl1d_xq");
    let tck = splrep(&x, &y, None, 3, Some(0.0), None);

    let d1 = splder(&tck, 1);
    assert_eq!(d1.k, 2);
    assert_close(&d1.t, &read_f64("splder1_t"), 1e-14, "splder(1) t");
    assert_close(&d1.c, &read_f64("splder1_c"), 1e-12, "splder(1) c");

    let d2 = splder(&tck, 2);
    assert_eq!(d2.k, 1);
    assert_close(
        &splev(&xq, &d2, 0, 0),
        &read_f64("splder2_out"),
        1e-11,
        "splder(2) eval",
    );

    let a1 = splantider(&tck, 1);
    assert_eq!(a1.k, 4);
    assert_close(&a1.t, &read_f64("splantider1_t"), 1e-14, "splantider(1) t");
    assert_close(&a1.c, &read_f64("splantider1_c"), 1e-12, "splantider(1) c");

    let a2 = splantider(&tck, 2);
    assert_eq!(a2.k, 5);
    assert_close(
        &splev(&xq, &a2, 0, 0),
        &read_f64("splantider2_out"),
        1e-11,
        "splantider(2) eval",
    );

    // Roundtrip splder(splantider(tck, 1), 1) recovers tck
    let rt = splder(&a1, 1);
    assert_close(
        &splev(&xq, &rt, 0, 0),
        &splev(&xq, &tck, 0, 0),
        1e-12,
        "splder(splantider) roundtrip",
    );
}

#[test]
fn parity_spalde() {
    let x = read_f64("spl1d_x");
    let y = read_f64("spl1d_y");
    let tck = splrep(&x, &y, None, 3, Some(0.0), None);
    let pts = read_f64("spalde_pts");
    let expected = read_f64("spalde_out");
    let mut actual = Vec::with_capacity(expected.len());
    for &p in &pts {
        actual.extend(spalde(p, &tck));
    }
    assert_close(&actual, &expected, 1e-11, "spalde");
}

#[test]
fn parity_insert_knot_boehm() {
    let x = read_f64("spl1d_x");
    let y = read_f64("spl1d_y");
    let xq = read_f64("spl1d_xq");
    let tck = splrep(&x, &y, None, 3, Some(0.0), None);

    let ins1 = insert_knot(2.7, &tck, 1);
    let ins2 = insert_knot(6.1, &ins1, 2);

    assert_close(&ins2.t, &read_f64("insert_t"), 1e-14, "insert_knot t");
    assert_close(&ins2.c, &read_f64("insert_c"), 1e-12, "insert_knot c");
    assert_close(
        &splev(&xq, &ins2, 0, 0),
        &read_f64("insert_eval"),
        1e-12,
        "insert_knot eval invariance",
    );
}

#[test]
fn parity_sproot() {
    let xr = read_f64("sproot_x");
    let yr = read_f64("sproot_y");
    let expected = read_f64("sproot_roots");
    let tck = splrep(&xr, &yr, None, 3, Some(0.0), None);
    let roots = sproot(&tck);
    assert_close(&roots, &expected, 1e-11, "sproot");

    // Verify spline vanishes at every discovered root
    let vals = splev(&roots, &tck, 0, 0);
    for (r, v) in roots.iter().zip(vals.iter()) {
        assert!(v.abs() <= 1e-12, "sproot root {r} has residual {v}");
    }
}

#[test]
fn parity_splrep_lsq_task_knots() {
    let x = read_f64("lsq_x");
    let y = read_f64("lsq_y");
    let w = read_f64("lsq_w");
    let knots = read_f64("lsq_knots");
    let xq = read_f64("lsq_xq");

    let tck = splrep(&x, &y, Some(&w), 3, None, Some(&knots));
    assert_close(&tck.c, &read_f64("lsq_c"), 1e-12, "splrep lsq c");
    assert_close(
        &splev(&xq, &tck, 0, 0),
        &read_f64("lsq_out"),
        1e-12,
        "splrep lsq eval",
    );

    let lsq = LsqUnivariateSpline::new(&x, &y, &knots, Some(&w), 3, 0);
    assert_close(
        &lsq.eval(&xq),
        &read_f64("lsq_out"),
        1e-12,
        "LsqUnivariateSpline",
    );
}

#[test]
fn parity_splrep_smoothing_and_make_splrep() {
    let x = read_f64("smth_x");
    let y = read_f64("smth_y");
    let w = read_f64("smth_w");
    let xq = read_f64("smth_xq");

    // Unweighted smoothing splrep(s=0.5)
    let tck_sm = splrep(&x, &y, None, 3, Some(0.5), None);
    assert_close(
        &tck_sm.t,
        &read_f64("smth_splrep_t"),
        1e-14,
        "splrep smoothing t",
    );
    assert_close(
        &tck_sm.c,
        &read_f64("smth_splrep_c"),
        1e-11,
        "splrep smoothing c",
    );
    assert_close(
        &splev(&xq, &tck_sm, 0, 0),
        &read_f64("smth_splrep_out"),
        1e-11,
        "splrep smoothing eval",
    );

    // Weighted smoothing splrep with default s = m - sqrt(2m)
    let tck_sm_w = splrep(&x, &y, Some(&w), 3, None, None);
    assert_close(
        &splev(&xq, &tck_sm_w, 0, 0),
        &read_f64("smth_w_out"),
        1e-10,
        "splrep weighted default s",
    );

    // make_splrep returning BSpline
    let bsp = make_splrep(&x, &y, Some(&w), 3, 1.2);
    assert_close(
        &bsp.eval(&xq),
        &read_f64("make_splrep_out"),
        1e-10,
        "make_splrep eval",
    );
}

#[test]
fn parity_make_splprep_parametric_3d() {
    let c0 = read_f64("prep_c0");
    let c1 = read_f64("prep_c1");
    let c2 = read_f64("prep_c2");
    let u_ref = read_f64("prep_u");
    let uq = read_f64("prep_uq");

    let (spls0, u0) = make_splprep(&[&c0, &c1, &c2], None, 3, 0.0);
    assert_eq!(spls0.len(), 3);
    assert_close(&u0, &u_ref, 1e-14, "make_splprep chord-length u");
    let mut flat0 = Vec::with_capacity(3 * uq.len());
    for spl in &spls0 {
        flat0.extend(spl.eval(&uq));
    }
    assert_close(&flat0, &read_f64("prep_s0_out"), 1e-12, "make_splprep s=0");

    let (spls_s, u_s) = make_splprep(&[&c0, &c1, &c2], None, 3, 0.05);
    assert_eq!(spls_s.len(), 3);
    assert_close(&u_s, &u_ref, 1e-14, "make_splprep s>0 u");
    assert_eq!(spls_s[0].t, spls_s[1].t);
    assert_eq!(spls_s[1].t, spls_s[2].t);
    let mut flat_s = Vec::with_capacity(3 * uq.len());
    for spl in &spls_s {
        flat_s.extend(spl.eval(&uq));
    }
    assert_close(
        &flat_s,
        &read_f64("prep_spos_out"),
        1e-10,
        "make_splprep s=0.05",
    );
}

#[test]
fn parity_univariate_spline_family() {
    let xs = read_f64("smth_x");
    let ys = read_f64("smth_y");
    let ws = read_f64("smth_w");
    let xqs = read_f64("smth_xq");

    let us = UnivariateSpline::new(&xs, &ys, Some(&ws), 3, Some(1.5), 0);
    assert_close(
        &us.eval(&xqs),
        &read_f64("univar_eval"),
        1e-10,
        "UnivariateSpline eval",
    );
    let expected_int = read_f64("univar_int")[0];
    assert!(
        (us.integral(-2.5, 2.5) - expected_int).abs() <= 1e-10,
        "UnivariateSpline integral mismatch"
    );
    // Verify smoothing condition sum((w*(y - g(x)))^2) <= s * (1 + tol)
    let fit_vals = us.eval(&xs);
    let fp: f64 = xs
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let d = ws[i] * (ys[i] - fit_vals[i]);
            d * d
        })
        .sum();
    assert!(
        (fp - 1.5).abs() <= 1.5 * 0.002,
        "smoothing fp={fp} not near s=1.5"
    );
    // Derivative / antiderivative consistency
    let dus = us.derivative(1);
    assert_close(
        &dus.eval(&xqs),
        &us.eval_deriv(&xqs, 1),
        1e-12,
        "UnivariateSpline derivative",
    );
    let aus = us.antiderivative(1);
    let fd_int = aus.eval(&[2.5])[0] - aus.eval(&[-2.5])[0];
    assert!((fd_int - expected_int).abs() <= 1e-10);

    // InterpolatedUnivariateSpline
    let xr = read_f64("sproot_x");
    let yr = read_f64("sproot_y");
    let ius = InterpolatedUnivariateSpline::new(&xr, &yr, None, 3, 0);
    let xqr: Vec<f64> = (0..100).map(|i| 12.0 * (i as f64) / 99.0).collect();
    assert_close(
        &ius.eval(&xqr),
        &read_f64("interp_univar_eval"),
        1e-12,
        "InterpolatedUnivariateSpline eval",
    );
    assert_close(
        &ius.roots(),
        &read_f64("interp_univar_roots"),
        1e-11,
        "InterpolatedUnivariateSpline roots",
    );

    // Unpadded Tck accepted everywhere
    let raw_tck = Tck {
        t: us.tck().t.clone(),
        c: us.get_coeffs(),
        k: 3,
    };
    assert_close(
        &splev(&xqs, &raw_tck, 0, 0),
        &us.eval(&xqs),
        1e-14,
        "unpadded Tck",
    );
}

// ============================================================================
// 2. 2D Delaunay Triangulation & Scattered Interpolators Parity
// ============================================================================

#[test]
fn parity_delaunay2d_invariants_and_regular_grid() {
    let pts = read_pts2("2d_pts");
    let tri = Delaunay2d::new(&pts);
    assert!(!tri.simplices.is_empty());

    // Verify every simplex is strictly CCW and satisfies the empty-circumcircle Delaunay property
    for (s_idx, &[a, b, c]) in tri.simplices.iter().enumerate() {
        let pa = tri.points[a];
        let pb = tri.points[b];
        let pc = tri.points[c];
        let area2 = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]);
        assert!(area2 > 0.0, "simplex {s_idx} is not CCW: area2={area2}");

        // Check circumcircle does not strictly contain any other vertex
        let ax = pa[0] - pc[0];
        let ay = pa[1] - pc[1];
        let bx = pb[0] - pc[0];
        let by = pb[1] - pc[1];
        let d = 2.0 * (ax * by - ay * bx);
        let ux = (by * (ax * ax + ay * ay) - ay * (bx * bx + by * by)) / d + pc[0];
        let uy = (ax * (bx * bx + by * by) - bx * (ax * ax + ay * ay)) / d + pc[1];
        let r2 = (pa[0] - ux) * (pa[0] - ux) + (pa[1] - uy) * (pa[1] - uy);
        for (v_idx, &pv) in tri.points.iter().enumerate() {
            if v_idx == a || v_idx == b || v_idx == c {
                continue;
            }
            let dist2 = (pv[0] - ux) * (pv[0] - ux) + (pv[1] - uy) * (pv[1] - uy);
            assert!(
                dist2 >= r2 - 1e-11 * (1.0 + r2),
                "Delaunay violation: point {v_idx} inside circumcircle of simplex {s_idx}"
            );
        }
    }

    // Verify co-circular regular grid (5x5) triangulates cleanly with 32 triangles and full coverage
    let mut grid_pts = Vec::new();
    for iy in 0..5 {
        for ix in 0..5 {
            grid_pts.push([ix as f64, iy as f64]);
        }
    }
    let grid_tri = Delaunay2d::new(&grid_pts);
    assert_eq!(grid_tri.simplices.len(), 32);
    for iy in 0..4 {
        for ix in 0..4 {
            let mid = [ix as f64 + 0.5, iy as f64 + 0.5];
            assert!(
                grid_tri.find_simplex(mid).is_some(),
                "missing grid cell center {mid:?}"
            );
        }
    }
}

#[test]
fn parity_linear_nd_clough_tocher_and_griddata_2d() {
    let pts = read_pts2("2d_pts");
    let vals = read_f64("2d_vals");
    let xi = read_pts2("2d_xi");

    let lin_ref = read_f64("2d_linear");
    let ct_ref = read_f64("2d_ct");
    let near_ref = read_f64("2d_nearest");

    let lin = LinearNdInterpolator2d::new(&pts, &vals, -999.0);
    assert_close(&lin.eval(&xi), &lin_ref, 1e-12, "LinearNdInterpolator2d");

    let ct = CloughTocher2dInterpolator::new(&pts, &vals, -999.0);
    assert_close(&ct.eval(&xi), &ct_ref, 1e-10, "CloughTocher2dInterpolator");

    // Exact interpolation at data sites
    assert_close(&lin.eval(&pts), &vals, 1e-13, "LinearND at data sites");
    assert_close(&ct.eval(&pts), &vals, 1e-13, "CloughTocher2D at data sites");

    // griddata_2d all three methods
    assert_close(
        &griddata_2d(&pts, &vals, &xi, GriddataMethod::Nearest, -999.0),
        &near_ref,
        1e-14,
        "griddata_2d Nearest",
    );
    assert_close(
        &griddata_2d(&pts, &vals, &xi, GriddataMethod::Linear, -999.0),
        &lin_ref,
        1e-12,
        "griddata_2d Linear",
    );
    assert_close(
        &griddata_2d(&pts, &vals, &xi, GriddataMethod::Cubic, -999.0),
        &ct_ref,
        1e-10,
        "griddata_2d Cubic",
    );

    // Verify C^1 continuity across an interior Delaunay edge for CloughTocher2dInterpolator
    let tri = ct.triangulation();
    let neigh = tri.neighbors();
    let mut checked_edge = false;
    'outer: for (s, &[v0, v1, v2]) in tri.simplices.iter().enumerate() {
        let verts = [v0, v1, v2];
        for opp in 0..3 {
            if neigh[s][opp].is_some() {
                let pa = tri.points[verts[(opp + 1) % 3]];
                let pb = tri.points[verts[(opp + 2) % 3]];
                let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
                let ex = pb[0] - pa[0];
                let ey = pb[1] - pa[1];
                let len = (ex * ex + ey * ey).sqrt();
                let nx = -ey / len;
                let ny = ex / len;
                let h = 1e-6;
                let fm = ct.eval_point(mid);
                let dp = (ct.eval_point([mid[0] + h * nx, mid[1] + h * ny]) - fm) / h;
                let dm = (fm - ct.eval_point([mid[0] - h * nx, mid[1] - h * ny])) / h;
                assert!(
                    (dp - dm).abs() <= 1e-4,
                    "C^1 normal derivative jump across interior edge: dp={dp}, dm={dm}"
                );
                checked_edge = true;
                break 'outer;
            }
        }
    }
    assert!(checked_edge);
}

// ============================================================================
// 3. Spherical Grid Bivariate Spline (`RectSphereBivariateSpline`) Parity
// ============================================================================

#[test]
fn parity_rect_sphere_bivariate_spline() {
    let u = read_f64("sph_u");
    let v = read_f64("sph_v");
    let r = read_f64("sph_r");
    let tq = read_f64("sph_tq");
    let pq = read_f64("sph_pq");

    let sp_ff = RectSphereBivariateSpline::new(&u, &v, &r, (false, false));
    let sp_tt = RectSphereBivariateSpline::new(&u, &v, &r, (true, true));
    let sp_tf = RectSphereBivariateSpline::new(&u, &v, &r, (true, false));

    // Exact interpolation on the input (u, v) rectangular grid
    assert_close(
        &sp_ff.eval_grid(&u, &v),
        &r,
        1e-13,
        "RectSphere FF grid interp",
    );
    assert_close(
        &sp_tt.eval_grid(&u, &v),
        &r,
        1e-13,
        "RectSphere TT grid interp",
    );
    assert_close(
        &sp_tf.eval_grid(&u, &v),
        &r,
        1e-13,
        "RectSphere TF grid interp",
    );

    // Parity against SciPy 1.18.1 across the whole sphere (including near poles)
    assert_close(
        &sp_ff.eval(&tq, &pq),
        &read_f64("sph_ff"),
        2e-3,
        "RectSphere FF vs SciPy",
    );
    assert_close(
        &sp_tt.eval(&tq, &pq),
        &read_f64("sph_tt"),
        2e-3,
        "RectSphere TT vs SciPy",
    );
    assert_close(
        &sp_tf.eval(&tq, &pq),
        &read_f64("sph_tf"),
        2e-3,
        "RectSphere TF vs SciPy",
    );

    // Tight interior parity away from the poles
    let interior_idx: Vec<usize> = tq
        .iter()
        .enumerate()
        .filter_map(|(i, &t)| {
            if t >= u[1] && t <= u[u.len() - 2] {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let tq_in: Vec<f64> = interior_idx.iter().map(|&i| tq[i]).collect();
    let pq_in: Vec<f64> = interior_idx.iter().map(|&i| pq[i]).collect();
    let ff_ref = read_f64("sph_ff");
    let tt_ref = read_f64("sph_tt");
    let ff_in_ref: Vec<f64> = interior_idx.iter().map(|&i| ff_ref[i]).collect();
    let tt_in_ref: Vec<f64> = interior_idx.iter().map(|&i| tt_ref[i]).collect();
    assert_close(
        &sp_ff.eval(&tq_in, &pq_in),
        &ff_in_ref,
        2e-4,
        "RectSphere FF interior vs SciPy",
    );
    assert_close(
        &sp_tt.eval(&tq_in, &pq_in),
        &tt_in_ref,
        2e-4,
        "RectSphere TT interior vs SciPy",
    );

    // Exact 2*pi periodicity in phi
    let pq_shifted: Vec<f64> = pq.iter().map(|&p| p + TAU).collect();
    let pq_neg: Vec<f64> = pq.iter().map(|&p| p - 2.0 * TAU).collect();
    assert_close(
        &sp_tt.eval(&tq, &pq_shifted),
        &sp_tt.eval(&tq, &pq),
        1e-13,
        "RectSphere +2pi periodicity",
    );
    assert_close(
        &sp_tt.eval(&tq, &pq_neg),
        &sp_tt.eval(&tq, &pq),
        1e-13,
        "RectSphere -4pi periodicity",
    );

    // Exact C^0 pole continuity (constant across phi at theta=0 and theta=pi)
    let phis = [0.0, 0.7, 1.9, 3.5, 5.2];
    let north_ff = sp_ff.eval(&[0.0; 5], &phis);
    let south_ff = sp_ff.eval(&[PI; 5], &phis);
    let north_tt = sp_tt.eval(&[0.0; 5], &phis);
    let south_tt = sp_tt.eval(&[PI; 5], &phis);
    for i in 1..5 {
        assert!((north_ff[i] - north_ff[0]).abs() <= 1e-13);
        assert!((south_ff[i] - south_ff[0]).abs() <= 1e-13);
        assert!((north_tt[i] - north_tt[0]).abs() <= 1e-13);
        assert!((south_tt[i] - south_tt[0]).abs() <= 1e-13);
    }

    // C^1 tangent-plane check at north pole for pole_continuity=(true, true):
    // dS/dtheta(0, phi) + dS/dtheta(0, phi + pi) == 0
    let eps = 1e-6;
    for &phi in &[0.0, 0.8, 1.7] {
        let d0 = (sp_tt.eval_point(eps, phi) - sp_tt.eval_point(0.0, phi)) / eps;
        let d_opp = (sp_tt.eval_point(eps, phi + PI) - sp_tt.eval_point(0.0, phi + PI)) / eps;
        assert!(
            (d0 + d_opp).abs() <= 1e-4,
            "RectSphere C^1 pole tangent mismatch at phi={phi}: d0={d0}, d_opp={d_opp}"
        );
    }
}

#[test]
fn edge_cases_splines_delaunay_and_sphere() {
    // 1. sproot exact cubic roots (including root sitting right on an interior knot)
    let x: Vec<f64> = (0..=10).map(|i| i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&v| (v - 1.0) * (v - 3.0) * (v - 7.0))
        .collect();
    let tck = splrep(&x, &y, None, 3, Some(0.0), None);
    let roots = sproot(&tck);
    assert_close(
        &roots,
        &[1.0, 3.0, 7.0],
        1e-12,
        "sproot exact cubic on knots",
    );

    // No-root spline
    let y_pos: Vec<f64> = x.iter().map(|&v| 2.5 + v.sin()).collect();
    let tck_pos = splrep(&x, &y_pos, None, 3, Some(0.0), None);
    assert!(sproot(&tck_pos).is_empty());

    // insert_knot m=0 identity & der > k returns 0
    let tck_m0 = insert_knot(2.5, &tck, 0);
    assert_eq!(tck_m0.t, tck.t);
    assert_close(
        &splev(&[2.5, 5.0], &tck, 4, 0),
        &[0.0, 0.0],
        1e-15,
        "splev der > k",
    );
    let der_oob_e2 = splev(&[-1.0], &tck, 4, 2);
    assert!(der_oob_e2[0].is_nan());

    // UnivariateSpline ext=3 derivative returns 0 outside bounds
    let ius3 = InterpolatedUnivariateSpline::new(&x, &y, None, 3, 3);
    let d_ius3 = ius3.derivative(1);
    assert_close(
        &d_ius3.eval(&[-1.0, 11.0]),
        &[0.0, 0.0],
        1e-15,
        "ext=3 derivative oob",
    );
    assert_eq!(ius3.get_knots().len(), x.len() - 2); // not-a-knot interior + 2 endpoints
    assert_eq!(ius3.get_coeffs().len(), x.len());

    // 2. Delaunay2d edge cases: collinear, duplicates, initial collinear chain, linear exactness
    let collinear = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
    let tri_col = Delaunay2d::new(&collinear);
    assert!(tri_col.simplices.is_empty());
    assert!(tri_col.find_simplex([1.5, 0.0]).is_none());

    let with_dups = [
        [0.0, 0.0],
        [0.0, 1.0],
        [0.0, 2.0],
        [1.0, 1.0],
        [0.0, 0.0],
        [2.0, 0.0],
        [2.0, 2.0],
    ];
    let lin_vals: Vec<f64> = with_dups
        .iter()
        .map(|&[px, py]| 2.5 * px - 1.3 * py + 0.7)
        .collect();
    let ct_lin = CloughTocher2dInterpolator::new(&with_dups, &lin_vals, f64::NAN);
    let q_in = [[0.5, 1.0], [1.0, 0.5], [1.5, 1.5], [0.25, 0.75]];
    let expected_lin: Vec<f64> = q_in
        .iter()
        .map(|&[px, py]| 2.5 * px - 1.3 * py + 0.7)
        .collect();
    assert_close(
        &ct_lin.eval(&q_in),
        &expected_lin,
        1e-12,
        "CloughTocher2D exact linear reproduction with collinear chain & dups",
    );
    assert!(ct_lin.eval_point([5.0, 5.0]).is_nan());

    // 3. RectSphereBivariateSpline with duplicate 2*pi endpoint, [-pi, pi) longitude, constant field
    let u_s: Vec<f64> = (1..=8).map(|i| PI * (i as f64) / 9.0).collect();
    let v_dup: Vec<f64> = (0..=12).map(|j| -PI + TAU * (j as f64) / 12.0).collect();
    let r_const = vec![3.25_f64; u_s.len() * v_dup.len()];
    let sp_ft = RectSphereBivariateSpline::new(&u_s, &v_dup, &r_const, (false, true));
    let tq = [0.0, 0.4, 1.5, 2.7, PI];
    let pq = [-PI, -1.2, 0.0, 2.3, PI];
    assert_close(
        &sp_ft.eval(&tq, &pq),
        &[3.25; 5],
        1e-12,
        "RectSphere constant field with duplicate 2pi endpoint and [-pi, pi)",
    );
}
