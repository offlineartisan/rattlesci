//! Frozen SciPy 1.18.1 oracle parity tests for `rattle_signal::design_ext`
//! (Surfaces 2 & 6: notch/peak/comb IIR, full order selection & design,
//! group delay, analog/ZPK frequency response, complex polyroots, ZPK/TF/SOS
//! & partial-fraction conversions, Kaiser, firwin2, firwin_2d, firls, remez,
//! minimum_phase, and gammatone).

use std::f64::consts::PI;
use std::path::PathBuf;

use rattle_signal::design::{BesselNorm, C64, FilterType, Zpk, sosfreqz};
use rattle_signal::design_ext::{
    CombType, IirFamily, MinPhaseMethod, RemezType, band_stop_obj, bilinear_tf, buttord, cheb1ord,
    cheb2ord, ellipord, findfreqs, firls, firwin_2d_circular, firwin_2d_separable, firwin2, freqs,
    freqs_zpk, freqz_zpk, gammatone_fir, gammatone_iir, group_delay, group_delay_n, iircomb,
    iirdesign_sos, iirfilter_sos, iirfilter_zpk, iirnotch, iirpeak, invres, invresz, kaiser_atten,
    kaiser_beta, kaiserord, lp2bp_tf, lp2bs_tf, lp2hp_tf, lp2lp_tf, minimum_phase, normalize_tf,
    polyroots, remez, residue, residuez, sos2zpk, tf2sos, tf2zpk, unique_roots,
};
use rattle_signal::windows::WindowType;

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("oracle")
}

fn read_f64(name: &str) -> Vec<f64> {
    let bytes = std::fs::read(oracle_dir().join(format!("w7_design_{name}.f64"))).expect(name);
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

fn read_c64(name: &str) -> Vec<C64> {
    let raw = read_f64(name);
    assert_eq!(raw.len() % 2, 0);
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| C64::new(re, im))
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

fn sort_c64_canonical(v: &[C64]) -> Vec<C64> {
    let mut out = v.to_vec();
    out.sort_by(|a, b| {
        let ra = (a.re * 1e6).round() as i64;
        let rb = (b.re * 1e6).round() as i64;
        ra.cmp(&rb)
            .then_with(|| a.re.total_cmp(&b.re))
            .then_with(|| a.im.total_cmp(&b.im))
    });
    out
}

fn max_root_set_err(got: &[C64], exp: &[C64]) -> f64 {
    assert_eq!(
        got.len(),
        exp.len(),
        "root count mismatch: {} vs {}",
        got.len(),
        exp.len()
    );
    let mut remaining = exp.to_vec();
    let mut worst = 0.0_f64;
    for &g in got {
        let mut best_i = 0usize;
        let mut best_d = f64::INFINITY;
        for (i, &e) in remaining.iter().enumerate() {
            let d = g.sub(e).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        remaining.remove(best_i);
        worst = worst.max(best_d);
    }
    worst
}

fn flatten_sos(sos: &[[f64; 6]]) -> Vec<f64> {
    sos.iter().flat_map(|s| s.iter().copied()).collect()
}

// ============================================================================
// 1. Notch, Peak & Comb IIR filters
// ============================================================================

#[test]
fn notch_peak_comb_parity_vs_scipy() {
    let (b, a) = iirnotch(60.0, 30.0, 200.0);
    let got = [b[0], b[1], b[2], a[0], a[1], a[2]];
    assert!(max_abs_err(&got, &read_f64("iirnotch_60_30_200")) < 1e-14);

    let (b, a) = iirnotch(0.25, 10.0, 2.0);
    let got = [b[0], b[1], b[2], a[0], a[1], a[2]];
    assert!(max_abs_err(&got, &read_f64("iirnotch_norm")) < 1e-14);

    let (b, a) = iirpeak(300.0, 30.0, 1000.0);
    let got = [b[0], b[1], b[2], a[0], a[1], a[2]];
    assert!(max_abs_err(&got, &read_f64("iirpeak_300_30_1000")) < 1e-14);

    let (b, a) = iirpeak(0.4, 12.0, 2.0);
    let got = [b[0], b[1], b[2], a[0], a[1], a[2]];
    assert!(max_abs_err(&got, &read_f64("iirpeak_norm")) < 1e-14);

    for (tag, w0, q, ft, fs, pz) in [
        (
            "iircomb_notch_pz0",
            60.0,
            35.0,
            CombType::Notch,
            600.0,
            false,
        ),
        (
            "iircomb_notch_pz1",
            60.0,
            35.0,
            CombType::Notch,
            600.0,
            true,
        ),
        ("iircomb_peak_pz0", 50.0, 20.0, CombType::Peak, 400.0, false),
        ("iircomb_peak_pz1", 50.0, 20.0, CombType::Peak, 400.0, true),
    ] {
        let (b, a) = iircomb(w0, q, ft, fs, pz);
        let eb = read_f64(&format!("{tag}_b"));
        let ea = read_f64(&format!("{tag}_a"));
        assert!(max_abs_err(&b, &eb) < 1e-14, "{tag} b mismatch");
        assert!(max_abs_err(&a, &ea) < 1e-14, "{tag} a mismatch");
        // Exact sparsity: interior taps must be identically 0.0
        for &v in &b[1..b.len() - 1] {
            assert_eq!(v, 0.0);
        }
        for &v in &a[1..a.len() - 1] {
            assert_eq!(v, 0.0);
        }
    }
}

// ============================================================================
// 2. band_stop_obj, buttord, cheb1ord, cheb2ord, ellipord
// ============================================================================

#[test]
fn order_selection_all_families_and_band_types_parity_vs_scipy() {
    let passb = [0.2, 0.8];
    let stopb = [0.35, 0.65];
    let got_bso = vec![
        band_stop_obj(0.25, 0, &passb, &stopb, 3.0, 40.0, IirFamily::Butter),
        band_stop_obj(0.75, 1, &passb, &stopb, 3.0, 40.0, IirFamily::Butter),
        band_stop_obj(0.25, 0, &passb, &stopb, 2.0, 50.0, IirFamily::Cheby1),
        band_stop_obj(0.75, 1, &passb, &stopb, 2.0, 50.0, IirFamily::Cheby2),
        band_stop_obj(0.25, 0, &passb, &stopb, 1.0, 60.0, IirFamily::Ellip),
        band_stop_obj(0.75, 1, &passb, &stopb, 1.0, 60.0, IirFamily::Ellip),
    ];
    let exp_bso = read_f64("band_stop_obj");
    assert!(
        max_abs_err(&got_bso, &exp_bso) < 1e-12,
        "band_stop_obj err={:e}",
        max_abs_err(&got_bso, &exp_bso)
    );

    struct OrdCase<'a> {
        name: &'a str,
        wp: &'a [f64],
        ws: &'a [f64],
        gpass: f64,
        gstop: f64,
        analog: bool,
    }

    let cases = [
        OrdCase {
            name: "lp_dig",
            wp: &[0.2],
            ws: &[0.3],
            gpass: 3.0,
            gstop: 40.0,
            analog: false,
        },
        OrdCase {
            name: "hp_dig",
            wp: &[0.4],
            ws: &[0.25],
            gpass: 2.0,
            gstop: 35.0,
            analog: false,
        },
        OrdCase {
            name: "bp_dig",
            wp: &[0.2, 0.5],
            ws: &[0.1, 0.6],
            gpass: 3.0,
            gstop: 40.0,
            analog: false,
        },
        OrdCase {
            name: "bs_dig",
            wp: &[0.15, 0.65],
            ws: &[0.25, 0.5],
            gpass: 3.0,
            gstop: 40.0,
            analog: false,
        },
        OrdCase {
            name: "lp_ana",
            wp: &[10.0],
            ws: &[30.0],
            gpass: 2.0,
            gstop: 40.0,
            analog: true,
        },
        OrdCase {
            name: "hp_ana",
            wp: &[50.0],
            ws: &[20.0],
            gpass: 1.5,
            gstop: 35.0,
            analog: true,
        },
        OrdCase {
            name: "bp_ana",
            wp: &[20.0, 50.0],
            ws: &[10.0, 80.0],
            gpass: 3.0,
            gstop: 40.0,
            analog: true,
        },
        OrdCase {
            name: "bs_ana",
            wp: &[10.0, 80.0],
            ws: &[25.0, 45.0],
            gpass: 2.5,
            gstop: 45.0,
            analog: true,
        },
    ];

    type OrdFn = fn(&[f64], &[f64], f64, f64, bool) -> (usize, Vec<f64>);
    let families: [(&str, OrdFn); 4] = [
        ("buttord", buttord),
        ("cheb1ord", cheb1ord),
        ("cheb2ord", cheb2ord),
        ("ellipord", ellipord),
    ];

    for (fname, f) in families {
        let exp = read_f64(&format!("{fname}_all"));
        for (idx, c) in cases.iter().enumerate() {
            let (ord, wn) = f(c.wp, c.ws, c.gpass, c.gstop, c.analog);
            let exp_ord = exp[3 * idx] as usize;
            assert_eq!(
                ord, exp_ord,
                "{fname}/{}: order mismatch got {ord} vs exp {exp_ord}",
                c.name
            );
            let tol = if c.name.starts_with("bs_") {
                1e-4
            } else {
                1e-12
            };
            let scale = exp[3 * idx + 1].abs().max(1.0);
            assert!(
                (wn[0] - exp[3 * idx + 1]).abs() < tol * scale,
                "{fname}/{}: wn[0] got {} vs exp {}",
                c.name,
                wn[0],
                exp[3 * idx + 1]
            );
            if c.wp.len() == 2 {
                assert_eq!(wn.len(), 2);
                let scale1 = exp[3 * idx + 2].abs().max(1.0);
                assert!(
                    (wn[1] - exp[3 * idx + 2]).abs() < tol * scale1,
                    "{fname}/{}: wn[1] got {} vs exp {}",
                    c.name,
                    wn[1],
                    exp[3 * idx + 2]
                );
            } else {
                assert_eq!(wn.len(), 1);
            }
        }
    }
}

// ============================================================================
// 3. iirfilter_zpk, iirfilter_sos, iirdesign_sos
// ============================================================================

#[test]
fn iirfilter_and_iirdesign_parity_vs_scipy() {
    struct FilterCase<'a> {
        tag: &'a str,
        order: usize,
        wn: &'a [f64],
        rp: Option<f64>,
        rs: Option<f64>,
        btype: FilterType,
        analog: bool,
        family: IirFamily,
        tol: f64,
    }

    let filter_cases = [
        FilterCase {
            tag: "iirfilter_butter_bp4_dig",
            order: 4,
            wn: &[0.2, 0.5],
            rp: None,
            rs: None,
            btype: FilterType::Bandpass,
            analog: false,
            family: IirFamily::Butter,
            tol: 1e-12,
        },
        FilterCase {
            tag: "iirfilter_cheby1_lp5_dig",
            order: 5,
            wn: &[0.3],
            rp: Some(1.0),
            rs: None,
            btype: FilterType::Lowpass,
            analog: false,
            family: IirFamily::Cheby1,
            tol: 1e-12,
        },
        FilterCase {
            tag: "iirfilter_cheby2_hp4_dig",
            order: 4,
            wn: &[0.35],
            rp: None,
            rs: Some(45.0),
            btype: FilterType::Highpass,
            analog: false,
            family: IirFamily::Cheby2,
            tol: 1e-12,
        },
        FilterCase {
            tag: "iirfilter_ellip_bs3_dig",
            order: 3,
            wn: &[0.2, 0.45],
            rp: Some(1.0),
            rs: Some(50.0),
            btype: FilterType::Bandstop,
            analog: false,
            family: IirFamily::Ellip,
            tol: 1e-11,
        },
        FilterCase {
            tag: "iirfilter_bessel_lp4_dig",
            order: 4,
            wn: &[0.25],
            rp: None,
            rs: None,
            btype: FilterType::Lowpass,
            analog: false,
            family: IirFamily::Bessel(BesselNorm::Phase),
            tol: 1e-11,
        },
        FilterCase {
            tag: "iirfilter_butter_lp4_ana",
            order: 4,
            wn: &[15.0],
            rp: None,
            rs: None,
            btype: FilterType::Lowpass,
            analog: true,
            family: IirFamily::Butter,
            tol: 1e-10,
        },
        FilterCase {
            tag: "iirfilter_ellip_bp4_ana",
            order: 4,
            wn: &[10.0, 40.0],
            rp: Some(1.0),
            rs: Some(40.0),
            btype: FilterType::Bandpass,
            analog: true,
            family: IirFamily::Ellip,
            tol: 1e-9,
        },
    ];

    for c in filter_cases {
        let zpk = iirfilter_zpk(c.order, c.wn, c.rp, c.rs, c.btype, c.analog, c.family);
        let ez = read_c64(&format!("{}_z", c.tag));
        let ep = read_c64(&format!("{}_p", c.tag));
        let ek = read_f64(&format!("{}_k", c.tag))[0];
        let z_err = max_root_set_err(&zpk.z, &ez);
        let p_err = max_root_set_err(&zpk.p, &ep);
        let k_err = (zpk.k - ek).abs() / ek.abs().max(1.0);
        assert!(
            z_err < c.tol && p_err < c.tol && k_err < c.tol,
            "{} zpk: z_err={z_err:e}, p_err={p_err:e}, k_err={k_err:e}",
            c.tag
        );

        let sos = iirfilter_sos(c.order, c.wn, c.rp, c.rs, c.btype, c.analog, c.family);
        let exp_sos_flat = read_f64(&format!("{}_sos", c.tag));
        let scale = exp_sos_flat
            .iter()
            .fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let coef_err = max_abs_err(&flatten_sos(&sos), &exp_sos_flat);
        assert!(
            coef_err < c.tol * scale,
            "{} sos: coef_err={coef_err:e} >= {:e}",
            c.tag,
            c.tol * scale
        );
    }

    struct DesignCase<'a> {
        tag: &'a str,
        wp: &'a [f64],
        ws: &'a [f64],
        gpass: f64,
        gstop: f64,
        analog: bool,
        family: IirFamily,
        tol: f64,
    }

    let design_cases = [
        DesignCase {
            tag: "iirdesign_butter_lp_dig",
            wp: &[0.2],
            ws: &[0.35],
            gpass: 3.0,
            gstop: 40.0,
            analog: false,
            family: IirFamily::Butter,
            tol: 1e-11,
        },
        DesignCase {
            tag: "iirdesign_cheby1_bp_dig",
            wp: &[0.2, 0.5],
            ws: &[0.1, 0.6],
            gpass: 2.0,
            gstop: 40.0,
            analog: false,
            family: IirFamily::Cheby1,
            tol: 1e-11,
        },
        DesignCase {
            tag: "iirdesign_cheby2_hp_dig",
            wp: &[0.4],
            ws: &[0.25],
            gpass: 2.0,
            gstop: 45.0,
            analog: false,
            family: IirFamily::Cheby2,
            tol: 1e-11,
        },
        DesignCase {
            tag: "iirdesign_ellip_bs_dig",
            wp: &[0.15, 0.65],
            ws: &[0.25, 0.5],
            gpass: 1.5,
            gstop: 50.0,
            analog: false,
            family: IirFamily::Ellip,
            tol: 1e-4,
        },
        DesignCase {
            tag: "iirdesign_ellip_lp_ana",
            wp: &[10.0],
            ws: &[25.0],
            gpass: 1.0,
            gstop: 40.0,
            analog: true,
            family: IirFamily::Ellip,
            tol: 1e-9,
        },
    ];

    for c in design_cases {
        let sos = iirdesign_sos(c.wp, c.ws, c.gpass, c.gstop, c.analog, c.family);
        let exp_flat = read_f64(&format!("{}_sos", c.tag));
        let scale = exp_flat.iter().fold(1.0_f64, |acc, &v| acc.max(v.abs()));
        let err = max_abs_err(&flatten_sos(&sos), &exp_flat);
        assert!(
            err < c.tol * scale,
            "{}: err={err:e} >= {:e}",
            c.tag,
            c.tol * scale
        );
    }
}

// ============================================================================
// 4. group_delay, freqz_zpk, freqs, freqs_zpk, findfreqs
// ============================================================================

#[test]
fn frequency_response_and_group_delay_parity_vs_scipy() {
    let (b, a) = rattle_signal::design::butter_ba(4, &[0.3], FilterType::Lowpass);
    let (w, gd) = group_delay_n(&b, &a, 128, false, 1000.0);
    assert!(max_abs_err(&w, &read_f64("gd_butter4_w")) < 1e-12);
    // butter(4, 0.3) has a 4th-order zero at Nyquist (z=-1), amplifying 1e-15 coeff
    // differences by ~(pi/128)^-4 near bin 127; interior and custom frequencies are < 1e-10.
    let gd_err = max_abs_err(&gd, &read_f64("gd_butter4_gd"));
    assert!(gd_err < 1e-8, "gd_butter4_gd err={gd_err:e}");

    let w_custom = [0.0, 50.0, 125.0, 250.0, 400.0, 499.0];
    let (wc, gdc) = group_delay(&b, &a, &w_custom, 1000.0);
    let exp_gdc = read_f64("gd_custom_gd");
    assert!(max_abs_err(&wc, &read_f64("gd_custom_w")) < 1e-12);
    assert!(max_abs_err(&gdc[..5], &exp_gdc[..5]) < 1e-11);
    // At 499 Hz (0.998 * Nyquist), butter(4, 0.3) has a 4th-order zero with |den| ~ 1.5e-9.
    assert!((gdc[5] - exp_gdc[5]).abs() < 1e-5);

    // Singular point at w = 0 must be zeroed!
    let w_sing = [0.0, 0.5, 1.0, 2.0];
    let (ws, gds) = group_delay(&[1.0, -1.0], &[1.0], &w_sing, 2.0 * PI);
    assert!(max_abs_err(&ws, &read_f64("gd_singular_w")) < 1e-14);
    assert_eq!(gds[0], 0.0, "singular group delay at w=0 must be 0.0");
    assert!(max_abs_err(&gds, &read_f64("gd_singular_gd")) < 1e-12);

    // freqz_zpk (half & whole)
    let zpk = iirfilter_zpk(
        4,
        &[0.3],
        Some(1.0),
        Some(40.0),
        FilterType::Lowpass,
        false,
        IirFamily::Ellip,
    );
    let (wf, hfr, hfi) = freqz_zpk(&zpk, 128, false);
    assert!(max_abs_err(&wf, &read_f64("freqz_zpk_w")) < 1e-14);
    assert!(max_abs_err(&hfr, &read_f64("freqz_zpk_re")) < 1e-11);
    assert!(max_abs_err(&hfi, &read_f64("freqz_zpk_im")) < 1e-11);

    let (wfw, hfwr, hfwi) = freqz_zpk(&zpk, 64, true);
    assert!(max_abs_err(&wfw, &read_f64("freqz_zpk_whole_w")) < 1e-14);
    assert!(max_abs_err(&hfwr, &read_f64("freqz_zpk_whole_re")) < 1e-11);
    assert!(max_abs_err(&hfwi, &read_f64("freqz_zpk_whole_im")) < 1e-11);

    // freqs & freqs_zpk
    let zpk_b_ana = iirfilter_zpk(
        4,
        &[25.0],
        None,
        None,
        FilterType::Lowpass,
        true,
        IirFamily::Butter,
    );
    let (ba_ana, aa_ana) = rattle_signal::design::zpk2tf(&zpk_b_ana);
    let w_ana = read_f64("freqs_w");
    let (wf_a, hr_a, hi_a) = freqs(&ba_ana, &aa_ana, &w_ana);
    assert!(max_abs_err(&wf_a, &w_ana) < 1e-15);
    assert!(max_abs_err(&hr_a, &read_f64("freqs_re")) < 1e-12);
    assert!(max_abs_err(&hi_a, &read_f64("freqs_im")) < 1e-12);

    let zpk_c1_ana = iirfilter_zpk(
        4,
        &[25.0],
        Some(1.5),
        None,
        FilterType::Lowpass,
        true,
        IirFamily::Cheby1,
    );
    let (wfz, hrz, hiz) = freqs_zpk(&zpk_c1_ana, &w_ana);
    assert!(max_abs_err(&wfz, &read_f64("freqs_zpk_w")) < 1e-15);
    assert!(max_abs_err(&hrz, &read_f64("freqs_zpk_re")) < 1e-12);
    assert!(max_abs_err(&hiz, &read_f64("freqs_zpk_im")) < 1e-12);

    // findfreqs (analog parity + digital sanity)
    let ff1 = findfreqs(&ba_ana, &aa_ana, 50, true);
    assert!(max_abs_err(&ff1, &read_f64("findfreqs_butter4")) < 1e-11);

    let zpk_e_bp = iirfilter_zpk(
        3,
        &[10.0, 50.0],
        Some(1.0),
        Some(40.0),
        FilterType::Bandpass,
        true,
        IirFamily::Ellip,
    );
    let (be, ae) = rattle_signal::design::zpk2tf(&zpk_e_bp);
    let ff2 = findfreqs(&be, &ae, 40, true);
    assert!(max_abs_err(&ff2, &read_f64("findfreqs_ellip_bp")) < 1e-11);

    let ff_dig = findfreqs(&b, &a, 32, false);
    assert_eq!(ff_dig.len(), 32);
    assert!(ff_dig[0] > 0.0 && *ff_dig.last().unwrap() <= PI + 1e-12);
}

// ============================================================================
// 5. polyroots, normalize_tf, tf2zpk, tf2sos, sos2zpk
// ============================================================================

#[test]
fn polyroots_and_tf_zpk_sos_conversions_parity_vs_scipy() {
    let p1 = read_f64("poly1_coeffs");
    let r1 = polyroots(&p1);
    let e1 = read_c64("poly1_roots");
    assert!(
        max_root_set_err(&r1, &e1) < 1e-12,
        "poly1 root err={:e}",
        max_root_set_err(&r1, &e1)
    );

    let p2 = read_f64("poly2_coeffs");
    let r2 = polyroots(&p2);
    let e2 = read_c64("poly2_roots");
    // Triple root (x-1)^3 has condition O(eps^(1/3)) ~ 1e-5
    assert!(
        max_root_set_err(&r2, &e2) < 1e-4,
        "poly2 repeated root err={:e}",
        max_root_set_err(&r2, &e2)
    );

    let (nb, na) = normalize_tf(&[0.0, 1e-16, 4.0, 6.0], &[0.0, 2.0, 3.0, 1.0]);
    assert!(max_abs_err(&nb, &read_f64("norm_b")) < 1e-15);
    assert!(max_abs_err(&na, &read_f64("norm_a")) < 1e-15);

    let tb = read_f64("tf_b");
    let ta = read_f64("tf_a");
    let zpk = tf2zpk(&tb, &ta);
    assert!(max_root_set_err(&zpk.z, &read_c64("tf2zpk_z")) < 1e-10);
    assert!(max_root_set_err(&zpk.p, &read_c64("tf2zpk_p")) < 1e-10);
    assert!((zpk.k - read_f64("tf2zpk_k")[0]).abs() < 1e-13);

    let sos = tf2sos(&tb, &ta);
    let exp_sos_flat = read_f64("tf2sos_out");
    let exp_sos: Vec<[f64; 6]> = exp_sos_flat.as_chunks::<6>().0.to_vec();
    let (_, gr, gi) = sosfreqz(&sos, 128, false);
    let (_, er, ei) = sosfreqz(&exp_sos, 128, false);
    assert!(max_abs_err(&flatten_sos(&sos), &exp_sos_flat) < 1e-9);
    assert!(max_abs_err(&gr, &er).max(max_abs_err(&gi, &ei)) < 1e-10);

    let szpk = sos2zpk(&exp_sos);
    assert!(max_root_set_err(&szpk.z, &read_c64("sos2zpk_z")) < 1e-11);
    assert!(max_root_set_err(&szpk.p, &read_c64("sos2zpk_p")) < 1e-11);
    assert!((szpk.k - read_f64("sos2zpk_k")[0]).abs() < 1e-13);
}

// ============================================================================
// 6. bilinear_tf, lp2lp_tf, lp2hp_tf, lp2bp_tf, lp2bs_tf
// ============================================================================

#[test]
fn tf_frequency_transforms_and_bilinear_parity_vs_scipy() {
    let b_lp = read_f64("proto_b");
    let a_lp = read_f64("proto_a");

    let (bb, aa) = bilinear_tf(&b_lp, &a_lp, 10.0);
    assert!(max_abs_err(&bb, &read_f64("bilinear_b")) < 1e-13);
    assert!(max_abs_err(&aa, &read_f64("bilinear_a")) < 1e-13);

    let (bb, aa) = lp2lp_tf(&b_lp, &a_lp, 2.5);
    assert!(max_abs_err(&bb, &read_f64("lp2lp_b")) < 1e-12);
    assert!(max_abs_err(&aa, &read_f64("lp2lp_a")) < 1e-12);

    let (bb, aa) = lp2hp_tf(&b_lp, &a_lp, 2.5);
    assert!(max_abs_err(&bb, &read_f64("lp2hp_b")) < 1e-12);
    assert!(max_abs_err(&aa, &read_f64("lp2hp_a")) < 1e-12);

    let (bb, aa) = lp2bp_tf(&b_lp, &a_lp, 3.0, 1.2);
    assert!(max_abs_err(&bb, &read_f64("lp2bp_b")) < 1e-10);
    assert!(max_abs_err(&aa, &read_f64("lp2bp_a")) < 1e-10);

    let (bb, aa) = lp2bs_tf(&b_lp, &a_lp, 3.0, 1.2);
    assert!(max_abs_err(&bb, &read_f64("lp2bs_b")) < 1e-10);
    assert!(max_abs_err(&aa, &read_f64("lp2bs_a")) < 1e-10);
}

// ============================================================================
// 7. unique_roots, residue, invres, residuez, invresz
// ============================================================================

type PartialFraction<'a> = (&'a [C64], &'a [C64], &'a [f64]);

fn assert_residue_pair_parity(
    got: PartialFraction<'_>,
    exp: PartialFraction<'_>,
    tol: f64,
    label: &str,
) {
    let (got_r, got_p, got_k) = got;
    let (exp_r, exp_p, exp_k) = exp;
    assert_eq!(got_r.len(), exp_r.len(), "{label}: r len mismatch");
    assert_eq!(got_p.len(), exp_p.len(), "{label}: p len mismatch");
    assert_eq!(got_k.len(), exp_k.len(), "{label}: k len mismatch");
    if !exp_k.is_empty() {
        assert!(max_abs_err(got_k, exp_k) < tol, "{label}: k mismatch");
    }
    // Match (p, r) pairs stably (handles conjugate pole tie-breaking cleanly).
    let mut pairs_g: Vec<(C64, C64)> = got_p.iter().copied().zip(got_r.iter().copied()).collect();
    let mut pairs_e: Vec<(C64, C64)> = exp_p.iter().copied().zip(exp_r.iter().copied()).collect();
    let cmp_pair = |x: &(C64, C64), y: &(C64, C64)| {
        let rx = (x.0.re * 1e4).round() as i64;
        let ry = (y.0.re * 1e4).round() as i64;
        let ix = (x.0.im * 1e4).round() as i64;
        let iy = (y.0.im * 1e4).round() as i64;
        rx.cmp(&ry).then_with(|| ix.cmp(&iy))
    };
    pairs_g.sort_by(cmp_pair);
    pairs_e.sort_by(cmp_pair);
    for (idx, ((pg, rg), (pe, re))) in pairs_g.iter().zip(pairs_e.iter()).enumerate() {
        assert!(
            pg.sub(*pe).abs() < tol,
            "{label}[{idx}]: pole got {pg:?} vs exp {pe:?}"
        );
        assert!(
            rg.sub(*re).abs() < tol,
            "{label}[{idx}]: res got {rg:?} vs exp {re:?}"
        );
    }
}

#[test]
fn unique_roots_and_partial_fractions_parity_vs_scipy() {
    let ur_in = read_c64("unique_roots_in");
    let (u, m) = unique_roots(&ur_in, 0.02);
    let exp_u = read_c64("unique_roots_u");
    let exp_m: Vec<usize> = read_f64("unique_roots_m")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    assert_eq!(m, exp_m);
    assert!(max_root_set_err(&sort_c64_canonical(&u), &sort_c64_canonical(&exp_u)) < 1e-14);

    // residue / invres case 1 (simple + complex poles + direct term)
    let b1 = read_f64("res1_b");
    let a1 = read_f64("res1_a");
    let (r1, p1, k1) = residue(&b1, &a1, 1e-3);
    assert_residue_pair_parity(
        (&r1, &p1, &k1),
        (
            &read_c64("res1_r"),
            &read_c64("res1_p"),
            &read_f64("res1_k"),
        ),
        1e-10,
        "res1",
    );
    let (ib1, ia1) = invres(&r1, &p1, &k1);
    assert!(max_abs_err(&ib1, &read_f64("invres1_b")) < 1e-10);
    assert!(max_abs_err(&ia1, &read_f64("invres1_a")) < 1e-10);

    // residue / invres case 2 (repeated pole multiplicity 3)
    let b2 = read_f64("res2_b");
    let a2 = read_f64("res2_a");
    let (r2, p2, k2) = residue(&b2, &a2, 1e-3);
    assert_residue_pair_parity(
        (&r2, &p2, &k2),
        (
            &read_c64("res2_r"),
            &read_c64("res2_p"),
            &read_f64("res2_k"),
        ),
        1e-5,
        "res2",
    );
    let (ib2, ia2) = invres(&r2, &p2, &k2);
    assert!(max_abs_err(&ib2, &read_f64("invres2_b")) < 1e-5);
    assert!(max_abs_err(&ia2, &read_f64("invres2_a")) < 1e-5);

    // residuez / invresz case 1 (repeated pole + direct term)
    let bz1 = read_f64("rz1_b");
    let az1 = read_f64("rz1_a");
    let (rz1, pz1, kz1) = residuez(&bz1, &az1, 1e-3);
    assert_residue_pair_parity(
        (&rz1, &pz1, &kz1),
        (&read_c64("rz1_r"), &read_c64("rz1_p"), &read_f64("rz1_k")),
        1e-5,
        "rz1",
    );
    let (ibz1, iaz1) = invresz(&rz1, &pz1, &kz1);
    assert!(max_abs_err(&ibz1, &read_f64("invresz1_b")) < 1e-5);
    assert!(max_abs_err(&iaz1, &read_f64("invresz1_a")) < 1e-5);

    // residuez / invresz case 2 (Butterworth 3rd order)
    let bz2 = read_f64("rz2_b");
    let az2 = read_f64("rz2_a");
    let (rz2, pz2, kz2) = residuez(&bz2, &az2, 1e-3);
    assert_residue_pair_parity(
        (&rz2, &pz2, &kz2),
        (&read_c64("rz2_r"), &read_c64("rz2_p"), &read_f64("rz2_k")),
        1e-10,
        "rz2",
    );
    let (ibz2, iaz2) = invresz(&rz2, &pz2, &kz2);
    assert!(max_abs_err(&ibz2, &read_f64("invresz2_b")) < 1e-10);
    assert!(max_abs_err(&iaz2, &read_f64("invresz2_a")) < 1e-10);
}

// ============================================================================
// 8. Kaiser, firwin2, firwin_2d, firls, remez, minimum_phase, gammatone
// ============================================================================

#[test]
fn kaiser_and_firwin2_and_firwin2d_parity_vs_scipy() {
    let exp_k = read_f64("kaiser_funcs");
    let mut got_k = vec![
        kaiser_atten(65, 0.05),
        kaiser_atten(31, 0.12),
        kaiser_beta(15.0),
        kaiser_beta(35.0),
        kaiser_beta(65.0),
    ];
    for (rip, wid) in [(60.0, 0.05), (30.0, 0.1), (15.0, 0.2)] {
        let (nt, beta) = kaiserord(rip, wid);
        got_k.push(nt as f64);
        got_k.push(beta);
    }
    assert!(max_abs_err(&got_k, &exp_k) < 1e-14);

    // firwin2 Types I, II, III, IV, discontinuity, window=None
    assert!(
        max_abs_err(
            &firwin2(
                65,
                &[0.0, 0.2, 0.3, 1.0],
                &[1.0, 1.0, 0.0, 0.0],
                None,
                Some(WindowType::Hamming),
                false,
            ),
            &read_f64("firwin2_t1"),
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin2(
                64,
                &[0.0, 0.25, 0.35, 1.0],
                &[1.0, 1.0, 0.0, 0.0],
                None,
                Some(WindowType::Hann),
                false,
            ),
            &read_f64("firwin2_t2"),
        ) < 1e-14
    );
    let t3 = firwin2(
        65,
        &[0.0, 0.1, 0.8, 1.0],
        &[0.0, 1.0, 1.0, 0.0],
        None,
        Some(WindowType::Hamming),
        true,
    );
    assert_eq!(t3[32], 0.0);
    assert!(max_abs_err(&t3, &read_f64("firwin2_t3")) < 1e-14);
    assert!(
        max_abs_err(
            &firwin2(
                64,
                &[0.0, 0.15, 0.85, 1.0],
                &[0.0, 1.0, 1.0, 1.0],
                None,
                Some(WindowType::Blackman),
                true,
            ),
            &read_f64("firwin2_t4"),
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin2(
                51,
                &[0.0, 0.3, 0.3, 1.0],
                &[1.0, 1.0, 0.0, 0.0],
                Some(257),
                Some(WindowType::Hamming),
                false,
            ),
            &read_f64("firwin2_disc"),
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin2(
                33,
                &[0.0, 0.4, 0.5, 1.0],
                &[0.0, 0.0, 1.0, 1.0],
                None,
                None,
                false,
            ),
            &read_f64("firwin2_nowin"),
        ) < 1e-14
    );

    // firwin_2d separable & circular
    assert!(
        max_abs_err(
            &firwin_2d_separable((7, 5), (WindowType::Hamming, WindowType::Hann), (0.3, 0.3)),
            &read_f64("firwin2d_sep"),
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin_2d_circular((9, 9), WindowType::Hamming, &[0.35], FilterType::Lowpass),
            &read_f64("firwin2d_circ_sq"),
        ) < 1e-14
    );
    assert!(
        max_abs_err(
            &firwin_2d_circular((7, 5), WindowType::Hann, &[0.3], FilterType::Lowpass),
            &read_f64("firwin2d_circ_rect"),
        ) < 1e-14
    );
}

#[test]
fn firls_and_remez_parity_vs_scipy() {
    assert!(
        max_abs_err(
            &firls(31, &[0.0, 0.2, 0.3, 1.0], &[1.0, 1.0, 0.0, 0.0], None, 2.0),
            &read_f64("firls_lp"),
        ) < 1e-12
    );
    assert!(
        max_abs_err(
            &firls(
                41,
                &[0.0, 0.1, 0.2, 0.5, 0.6, 1.0],
                &[0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                Some(&[1.0, 5.0, 2.0]),
                2.0,
            ),
            &read_f64("firls_bp_w"),
        ) < 1e-11
    );
    assert!(
        max_abs_err(
            &firls(
                25,
                &[0.0, 200.0, 300.0, 500.0],
                &[0.0, 1.0, 0.5, 0.0],
                None,
                1000.0,
            ),
            &read_f64("firls_slope"),
        ) < 1e-12
    );

    // Remez bandpass (odd & even), multiband weighted, differentiator (odd & even), hilbert (odd & even)
    let remez_cases: [(&str, Vec<f64>, f64); 7] = [
        (
            "remez_lp_odd",
            remez(
                31,
                &[0.0, 0.2, 0.3, 0.5],
                &[1.0, 0.0],
                None,
                RemezType::Bandpass,
                1.0,
                25,
                16,
            ),
            1e-9,
        ),
        (
            "remez_lp_even",
            remez(
                30,
                &[0.0, 0.2, 0.3, 0.5],
                &[1.0, 0.0],
                None,
                RemezType::Bandpass,
                1.0,
                25,
                16,
            ),
            1e-9,
        ),
        (
            "remez_bp_w",
            remez(
                41,
                &[0.0, 100.0, 150.0, 300.0, 350.0, 500.0],
                &[0.0, 1.0, 0.0],
                Some(&[1.0, 3.0, 2.0]),
                RemezType::Bandpass,
                1000.0,
                25,
                16,
            ),
            1e-8,
        ),
        (
            "remez_diff_odd",
            remez(
                21,
                &[0.05, 0.45],
                &[1.0],
                None,
                RemezType::Differentiator,
                1.0,
                25,
                16,
            ),
            1e-9,
        ),
        (
            "remez_diff_even",
            remez(
                20,
                &[0.05, 0.45],
                &[1.0],
                None,
                RemezType::Differentiator,
                1.0,
                25,
                16,
            ),
            1e-9,
        ),
        (
            "remez_hilb_odd",
            remez(
                21,
                &[0.05, 0.45],
                &[1.0],
                None,
                RemezType::Hilbert,
                1.0,
                25,
                16,
            ),
            1e-9,
        ),
        (
            "remez_hilb_even",
            remez(
                20,
                &[0.05, 0.45],
                &[1.0],
                None,
                RemezType::Hilbert,
                1.0,
                25,
                16,
            ),
            1e-9,
        ),
    ];

    for (name, got, tol) in remez_cases {
        let exp = read_f64(name);
        let err = max_abs_err(&got, &exp);
        assert!(err < tol, "{name}: max_err={err:e} >= {tol:e}");
    }
}

#[test]
fn minimum_phase_and_gammatone_parity_vs_scipy() {
    let h_lin = read_f64("minphase_in");
    assert!(
        max_abs_err(
            &minimum_phase(&h_lin, MinPhaseMethod::Homomorphic, None, true),
            &read_f64("minphase_hom_half"),
        ) < 1e-12
    );
    assert!(
        max_abs_err(
            &minimum_phase(&h_lin, MinPhaseMethod::Homomorphic, None, false),
            &read_f64("minphase_hom_full"),
        ) < 1e-12
    );
    // In SciPy's Hilbert method, sqrt((H + ds) * S) + 1e-10 amplifies 1-ULP (~1e-16)
    // FFT differences at conjugate stopband minima to sqrt(1e-16)=1e-8 >> 1e-10
    // (even numpy.fft vs scipy.fft differs by 3.2e-4 on this vector).
    let mh_got = minimum_phase(&h_lin, MinPhaseMethod::Hilbert, None, true);
    let mh_exp = read_f64("minphase_hilbert");
    let mh_err = max_abs_err(&mh_got, &mh_exp);
    assert!(mh_err < 5e-4, "minphase_hilbert err={mh_err:e}");
    // Verify minimum-phase property on homomorphic half-order filter: all zeros strictly inside unit circle.
    let hom_half = minimum_phase(&h_lin, MinPhaseMethod::Homomorphic, None, true);
    for z in polyroots(&hom_half) {
        assert!(
            z.abs() < 1.0,
            "minimum_phase(Homomorphic) root outside unit circle: |z|={}",
            z.abs()
        );
    }
    assert!(
        max_abs_err(
            &minimum_phase(&h_lin, MinPhaseMethod::Homomorphic, Some(512), true),
            &read_f64("minphase_hom_nfft"),
        ) < 1e-12
    );

    // Gammatone FIR & IIR
    let g_fir1 = gammatone_fir(440.0, 4, None, 16000.0);
    assert!(max_abs_err(&g_fir1, &read_f64("gammatone_fir_def")) < 1e-14);
    let g_fir2 = gammatone_fir(1000.0, 6, Some(128), 8000.0);
    assert!(max_abs_err(&g_fir2, &read_f64("gammatone_fir_ord6")) < 1e-14);

    let (gb, ga) = gammatone_iir(440.0, 16000.0);
    assert!(max_abs_err(&gb, &read_f64("gammatone_iir_b")) < 1e-14);
    assert!(max_abs_err(&ga, &read_f64("gammatone_iir_a")) < 1e-13);

    // Verify all ZPK fields work cleanly via Zpk construct
    let _zpk_check = Zpk {
        z: vec![C64::from_real(-1.0)],
        p: vec![C64::from_real(0.5)],
        k: 1.0,
    };
}
