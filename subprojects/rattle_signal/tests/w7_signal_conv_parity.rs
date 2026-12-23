//! Frozen SciPy 1.18.1 oracle parity tests for `signal_conv`:
//! - 1D convolution / correlation (direct, FFT, auto), lags, method choice, overlap-add
//! - Chirp Z-transform & zoom FFT
//! - `decimate`, `deconvolve`, `lfiltic`, `hilbert2`, `envelope`, `wiener`
//! - `medfilt`, `medfilt2d`, `order_filter`, `sepfir2d`, `symiirorder1`, `symiirorder2`
//!
//! Each `oracle/w7_conv_*.f64` output file concatenates the results of every case in the test's
//! table, in table order. Inputs are prefixes of the shared `sig` / `ker` vectors.

use std::f64::consts::PI;
use std::path::PathBuf;

use rattle_signal::signal_conv::{
    ConvMethod, CztPlan, DecimateType, ZoomFftPlan, choose_conv_method_1d, convolve_1d_f64,
    correlate_1d_f64, correlation_lags, czt_f64, czt_points, decimate_f64, deconvolve_f64,
    envelope_f64, hilbert2_f64, lfiltic_f64, medfilt_1d_f64, medfilt2d_f64, oaconvolve_1d_f64,
    order_filter_1d_f64, sepfir2d_f64, symiirorder1_f64, symiirorder2_f64, wiener_1d_f64,
    wiener_2d_f64, zoom_fft_f64,
};
use rattle_signal::{C64, ConvMode, fft_f64};

const MODES: [ConvMode; 3] = [ConvMode::Full, ConvMode::Same, ConvMode::Valid];

fn read_f64(name: &str) -> Vec<f64> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("oracle")
        .join(format!("w7_conv_{name}.f64"));
    let bytes = std::fs::read(path).expect(name);
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect()
}

/// Reads consecutive cases out of one concatenated oracle file and checks that all are used.
struct Oracle {
    name: &'static str,
    data: Vec<f64>,
    pos: usize,
}

impl Oracle {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            data: read_f64(name),
            pos: 0,
        }
    }

    fn take(&mut self, len: usize) -> Vec<f64> {
        assert!(
            self.pos + len <= self.data.len(),
            "{}: too short",
            self.name
        );
        self.pos += len;
        self.data[self.pos - len..self.pos].to_vec()
    }

    /// Next case, compared within absolute tolerance `tol`.
    fn close(&mut self, actual: &[f64], tol: f64, label: &str) {
        let expected = self.take(actual.len());
        assert_close(actual, &expected, tol, &format!("{} {label}", self.name));
    }

    /// Next case, compared bit for bit.
    fn exact(&mut self, actual: &[f64], label: &str) {
        let expected = self.take(actual.len());
        for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{} {label}: index {i}: {a:?} vs {e:?}",
                self.name
            );
        }
    }

    fn finish(self) {
        assert_eq!(self.pos, self.data.len(), "{}: unread data", self.name);
    }
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}: index {i}: {a:?} vs {e:?} (err {:e} > {tol:e})",
            (a - e).abs()
        );
    }
}

/// Compares split-complex cases within `tol` relative to the largest component of each case
/// (absolute when that is below 1).
fn check_complex(oracle: (&'static str, &'static str), cases: &[(Vec<f64>, Vec<f64>)], tol: f64) {
    let (mut re, mut im) = (Oracle::new(oracle.0), Oracle::new(oracle.1));
    for (i, (r, m)) in cases.iter().enumerate() {
        let scale = r.iter().chain(m).fold(1.0_f64, |s, v| s.max(v.abs()));
        re.close(r, tol * scale, &format!("case {i}"));
        im.close(m, tol * scale, &format!("case {i}"));
    }
    re.finish();
    im.finish();
}

// ============================================================================
// 1. Convolution, correlation & overlap-add
// ============================================================================

#[test]
fn convolve_and_correlate_all_methods() {
    let (sig, ker) = (read_f64("sig"), read_f64("ker"));
    let lens = [1usize, 2, 3, 4, 5, 8, 17, 32];
    let sweep: Vec<(usize, usize)> = lens
        .iter()
        .flat_map(|&n| lens.iter().map(move |&k| (n, k)))
        .collect();
    let long = vec![(1500, 301), (301, 700), (640, 640)];
    for (conv, corr, sizes, tol) in [
        ("conv_sweep", "corr_sweep", &sweep, 1e-13),
        ("conv_long", "corr_long", &long, 1e-12),
    ] {
        let (mut conv, mut corr) = (Oracle::new(conv), Oracle::new(corr));
        for &(n, k) in sizes {
            for mode in MODES {
                let (a, b) = (&sig[..n], &ker[..k]);
                let len = match mode {
                    ConvMode::Full => n + k - 1,
                    ConvMode::Same => n,
                    ConvMode::Valid => n.abs_diff(k) + 1,
                };
                let (cv, cr) = (conv.take(len), corr.take(len));
                for method in [ConvMethod::Direct, ConvMethod::Fft, ConvMethod::Auto] {
                    let label = format!("n={n} k={k} {mode:?} {method:?}");
                    assert_close(&convolve_1d_f64(a, b, mode, method), &cv, tol, &label);
                    assert_close(&correlate_1d_f64(a, b, mode, method), &cr, tol, &label);
                }
            }
        }
        conv.finish();
        corr.finish();
    }
    assert!(convolve_1d_f64(&[], &ker, ConvMode::Full, ConvMethod::Auto).is_empty());
    assert!(correlate_1d_f64(&sig, &[], ConvMode::Same, ConvMethod::Direct).is_empty());
}

#[test]
fn correlation_lags_exact() {
    let mut lags = Oracle::new("lags");
    let lens = [1usize, 2, 3, 4, 5, 8, 9];
    for n in lens {
        for k in lens {
            for mode in MODES {
                let got: Vec<f64> = correlation_lags(n, k, mode)
                    .iter()
                    .map(|&l| l as f64)
                    .collect();
                let expected = lags.take(got.len());
                assert_eq!(got, expected, "n={n} k={k} {mode:?}");
            }
        }
    }
    lags.finish();
}

#[test]
fn choose_conv_method_matches() {
    let mut choose = Oracle::new("choose");
    let lens = [
        1usize, 10, 63, 64, 100, 150, 200, 250, 300, 350, 400, 500, 700, 1000, 2000, 5000, 20000,
    ];
    let (mut n_fft, mut n_direct) = (0, 0);
    for n in lens {
        for k in lens {
            for mode in MODES {
                let expected = if choose.take(1)[0] == 1.0 {
                    n_fft += 1;
                    ConvMethod::Fft
                } else {
                    n_direct += 1;
                    ConvMethod::Direct
                };
                assert_eq!(
                    choose_conv_method_1d(n, k, mode),
                    expected,
                    "n={n} k={k} {mode:?}"
                );
            }
        }
    }
    choose.finish();
    assert!(n_fft > 100 && n_direct > 100);
}

#[test]
fn oaconvolve_matches() {
    let (sig, ker) = (read_f64("sig"), read_f64("ker"));
    let ker: Vec<f64> = ker.iter().cycle().take(4000).copied().collect();
    let mut oa = Oracle::new("oa");
    for (n, k) in [
        (4000, 2),
        (4000, 3),
        (4000, 37),
        (4000, 300),
        (37, 4000),
        (1000, 499),
        (1000, 500),
        (3999, 64),
        (1, 50),
        (50, 1),
        (200, 200),
    ] {
        for mode in MODES {
            let y = oaconvolve_1d_f64(&sig[..n], &ker[..k], mode);
            oa.close(&y, 1e-12, &format!("n={n} k={k} {mode:?}"));
        }
    }
    oa.finish();
    assert!(oaconvolve_1d_f64(&[], &ker, ConvMode::Full).is_empty());
}

// ============================================================================
// 2. Chirp Z-transform & zoom FFT
// ============================================================================

fn spiral() -> (Option<C64>, Option<C64>) {
    (
        Some(C64::exp_i(-PI * 0.05).scale(0.995)),
        Some(C64::exp_i(PI / 6.0).scale(0.8)),
    )
}

#[test]
fn czt_matches() {
    let (sig, im) = (read_f64("sig"), read_f64("cplx_im"));
    let (w, a) = spiral();
    let run = |n: usize, m, w, a| czt_f64(&sig[..n], &im[..n], m, w, a);
    let cases = [
        run(31, None, None, None),
        run(127, None, None, None),
        run(31, Some(50), None, None),
        run(100, Some(17), None, None),
        run(1, None, None, None),
        run(1, Some(5), None, None),
        run(6, Some(1), None, None),
        run(40, Some(50), w, a),
        run(64, Some(33), Some(C64::exp_i(-PI / 100.0)), None),
        run(64, Some(64), None, Some(C64::from_real(0.98))),
        czt_f64(&sig[..200], &[0.0; 200], None, None, None),
    ];
    check_complex(("czt_re", "czt_im"), &cases, 1e-13);
}

#[test]
fn czt_plan_is_reusable_and_defaults_to_dft() {
    let (sig, im) = (read_f64("sig"), read_f64("cplx_im"));
    let plan = CztPlan::new(97, None, None, None);
    for start in [0usize, 100] {
        let (x, y) = (&sig[start..start + 97], &im[start..start + 97]);
        let (r, i) = plan.transform(x, y);
        let (fr, fi) = fft_f64(x, y);
        assert_close(&r, &fr, 1e-12, "czt vs fft re");
        assert_close(&i, &fi, 1e-12, "czt vs fft im");
    }
    let zoom = ZoomFftPlan::new(97, (0.0, 2.0), None, 2.0, false);
    let (r, i) = zoom.transform(&sig[..97], &im[..97]);
    let (fr, fi) = fft_f64(&sig[..97], &im[..97]);
    assert_close(&r, &fr, 1e-11, "zoom vs fft re");
    assert_close(&i, &fi, 1e-11, "zoom vs fft im");
}

#[test]
fn zoom_fft_matches() {
    let (sig, im) = (read_f64("sig"), read_f64("cplx_im"));
    let run = |n: usize, f, m, fs, ep| zoom_fft_f64(&sig[..n], &im[..n], f, m, fs, ep);
    let cases = [
        run(128, (0.1, 0.4), None, 2.0, false),
        run(101, (5.0, 27.0), Some(77), 101.0, false),
        run(101, (5.0, 27.0), Some(77), 101.0, true),
        run(33, (0.0, 2.0), None, 2.0, false),
        run(33, (-0.5, 0.5), Some(2), 2.0, true),
        zoom_fft_f64(
            &sig[..1021],
            &[0.0; 1021],
            (3.0, 9.0),
            Some(300),
            1021.0,
            false,
        ),
    ];
    check_complex(("zoom_re", "zoom_im"), &cases, 1e-13);
}

#[test]
fn czt_points_match() {
    let (w, a) = spiral();
    let cases: Vec<(Vec<f64>, Vec<f64>)> = [
        czt_points(16, None, None),
        czt_points(91, w, a),
        czt_points(1, None, None),
        czt_points(7, None, a),
    ]
    .iter()
    .map(|p| p.iter().map(|z| (z.re, z.im)).unzip())
    .collect();
    check_complex(("czt_points_re", "czt_points_im"), &cases, 1e-14);
}

// ============================================================================
// 3. Decimation, deconvolution & lfilter initial conditions
// ============================================================================

#[test]
fn decimate_matches() {
    let sig = read_f64("sig");
    let cases = [
        (300usize, 2usize, None),
        (301, 3, None),
        (500, 7, Some(5usize)),
        (1000, 13, None),
        (299, 4, Some(30)),
        (300, 5, Some(31)),
        (120, 1, Some(4)),
    ];
    for (name, ftype, zero_phase, tol) in [
        ("dec_iir_zp", DecimateType::Iir, true, 1e-12),
        ("dec_iir", DecimateType::Iir, false, 1e-12),
        ("dec_fir_zp", DecimateType::Fir, true, 1e-13),
        ("dec_fir", DecimateType::Fir, false, 1e-13),
    ] {
        let mut oracle = Oracle::new(name);
        for (n, q, order) in cases {
            let order = match ftype {
                DecimateType::Iir => order.map(|o| o.min(8)),
                DecimateType::Fir if q == 1 => continue,
                DecimateType::Fir => order,
            };
            let y = decimate_f64(&sig[..n], q, order, ftype, zero_phase);
            assert_eq!(y.len(), n.div_ceil(q));
            oracle.close(&y, tol, &format!("n={n} q={q} order={order:?}"));
        }
        if ftype == DecimateType::Fir {
            let y = decimate_f64(&sig[..3], 2, None, ftype, zero_phase);
            oracle.close(&y, tol, "n=3 q=2");
        }
        oracle.finish();
    }
}

#[test]
fn deconvolve_matches() {
    let (sig, div) = (read_f64("sig"), read_f64("div"));
    let rec = read_f64("deconv_sig");
    let mut oracle = Oracle::new("deconv");
    let cases: [(&[f64], &[f64]); 6] = [
        (&rec, &div),
        (&sig[..50], &div),
        (&sig[..3], &div),
        (&sig[..5], &div),
        (&sig[..9], &[4.0]),
        (&sig[..900], &div),
    ];
    for (s, d) in cases {
        let (quot, rem) = deconvolve_f64(s, d);
        let label = format!("n={} d={}", s.len(), d.len());
        assert_eq!(quot.len(), (s.len() + 1).saturating_sub(d.len()));
        assert_eq!(rem.len(), s.len());
        oracle.close(&quot, 1e-13, &format!("quot {label}"));
        oracle.close(&rem, 1e-13, &format!("rem {label}"));
    }
    oracle.finish();
    assert_close(
        &deconvolve_f64(&rec, &div).0,
        &sig[..60],
        1e-13,
        "round trip",
    );
}

#[test]
fn lfiltic_bit_exact() {
    let (sig, ker) = (read_f64("sig"), read_f64("ker"));
    let b3 = &ker[..3];
    let a4 = [&[2.0], &ker[5..9]].concat();
    let a2 = [&[1.0], &ker[5..7]].concat();
    let filters: [(&[f64], &[f64]); 5] = [
        (b3, &a4),
        (&a4, b3),
        (b3, &[1.0]),
        (&[1.5], &a2),
        (&[1.5], &[2.0]),
    ];
    let mut oracle = Oracle::new("lfiltic");
    for (i, (b, a)) in filters.iter().enumerate() {
        let histories: [(&[f64], Option<&[f64]>); 4] = [
            (&sig[..6], None),
            (&sig[..6], Some(&sig[10..16])),
            (&sig[..1], Some(&sig[10..11])),
            (&[], Some(&[])),
        ];
        for (j, (y, x)) in histories.iter().enumerate() {
            let zi = lfiltic_f64(b, a, y, *x);
            assert_eq!(zi.len(), a.len().max(b.len()) - 1);
            // Adding +0.0 folds the sign of exact zeros.
            let zi: Vec<f64> = zi.iter().map(|v| v + 0.0).collect();
            let expected: Vec<f64> = oracle.take(zi.len()).iter().map(|v| v + 0.0).collect();
            assert_eq!(zi, expected, "filter {i} history {j}");
        }
    }
    oracle.finish();
}

// ============================================================================
// 4. 2D analytic signal, envelope & Wiener
// ============================================================================

#[test]
fn hilbert2_matches() {
    let sig = read_f64("sig");
    let cases: Vec<_> = [(8, 10), (9, 7), (1, 6), (7, 1), (12, 9), (2, 2)]
        .iter()
        .map(|&(r, c)| hilbert2_f64(&sig[..r * c], r, c))
        .collect();
    check_complex(("hilbert2_re", "hilbert2_im"), &cases, 1e-13);
}

#[test]
fn envelope_matches() {
    let sig = read_f64("sig");
    let (mut env, mut res) = (Oracle::new("env"), Oracle::new("env_res"));
    for n in [64usize, 65] {
        for bp in [
            (1, None),
            (0, None),
            (3, Some(12)),
            (0, Some(9)),
            (5, Some(6)),
        ] {
            for n_out in [None, Some(40), Some(41), Some(100), Some(129), Some(5)] {
                for all in [false, true] {
                    let label = format!("n={n} bp={bp:?} n_out={n_out:?} all={all}");
                    let (e, r) = envelope_f64(&sig[..n], bp, n_out, all);
                    env.close(&e, 1e-13, &label);
                    res.close(&r, 1e-13, &label);
                }
            }
        }
    }
    env.finish();
    res.finish();
}

#[test]
fn wiener_matches() {
    let sig = read_f64("sig");
    let mut one = Oracle::new("wiener1");
    for (n, size, noise) in [
        (60usize, 3usize, None),
        (60, 4, None),
        (60, 5, Some(0.2)),
        (400, 150, None),
        (5, 9, None),
        (300, 7, Some(0.0)),
        (60, 1, Some(0.1)),
    ] {
        let y = wiener_1d_f64(&sig[..n], size, noise);
        one.close(&y, 1e-13, &format!("n={n} size={size} noise={noise:?}"));
    }
    one.finish();

    let mut two = Oracle::new("wiener2");
    for (r, c, size, noise) in [
        (12usize, 15usize, (3usize, 3usize), None),
        (12, 15, (5, 2), None),
        (12, 15, (4, 3), Some(0.3)),
        (3, 20, (5, 5), None),
        (20, 1, (3, 1), None),
        (40, 50, (11, 9), None),
    ] {
        let y = wiener_2d_f64(&sig[..r * c], r, c, size, noise);
        two.close(&y, 1e-13, &format!("{r}x{c} size={size:?} noise={noise:?}"));
    }
    two.finish();

    // SciPy computes 0/0 when local variance and noise are both exactly zero.
    assert!(wiener_1d_f64(&[0.0; 6], 3, None).iter().all(|v| v.is_nan()));
}

// ============================================================================
// 5. Rank filters
// ============================================================================

#[test]
fn medfilt_bit_exact() {
    let (sig, quantized) = (read_f64("sig"), read_f64("rank_in"));
    let mut one = Oracle::new("medfilt1");
    let mut two = Oracle::new("medfilt2");
    // `quantized` has many ties.
    for x in [&quantized, &sig] {
        for (n, k) in [(50usize, 3usize), (50, 1), (50, 9), (5, 7), (3, 15), (1, 3)] {
            one.exact(&medfilt_1d_f64(&x[..n], k), &format!("n={n} k={k}"));
        }
        for (r, c, k) in [
            (9usize, 11usize, (3usize, 3usize)),
            (9, 11, (5, 5)),
            (9, 11, (1, 7)),
            (9, 11, (5, 3)),
            (2, 3, (5, 7)),
            (1, 8, (3, 3)),
            (6, 6, (1, 1)),
        ] {
            let y = medfilt2d_f64(&x[..r * c], r, c, k);
            two.exact(&y, &format!("{r}x{c} k={k:?}"));
        }
    }
    one.finish();
    two.finish();
}

#[test]
fn order_filter_bit_exact() {
    let sig = read_f64("sig");
    let mut oracle = Oracle::new("order");
    for n in [40usize, 5, 3, 1] {
        for dom in [
            "111",
            "101",
            "11111",
            "10101",
            "01100",
            "1101011",
            "1",
            "0000100",
            "11111111111",
        ] {
            let domain: Vec<bool> = dom.bytes().map(|b| b == b'1').collect();
            for rank in 0..domain.iter().filter(|&&d| d).count() {
                let y = order_filter_1d_f64(&sig[..n], &domain, rank);
                oracle.exact(&y, &format!("n={n} domain={dom} rank={rank}"));
            }
        }
    }
    oracle.finish();
}

/// Pins the upstream quirk documented on [`order_filter_1d_f64`]: interior ranks ignore the
/// holes of `domain`, extreme ranks honor them.
#[test]
fn order_filter_reproduces_scipy_footprint_quirk() {
    let x = [9.0, 1.0, 8.0, 2.0, 7.0, 3.0, 6.0];
    let holes = [true, false, true, false, true];
    let full = [true; 5];
    assert_eq!(
        order_filter_1d_f64(&x, &holes, 1),
        order_filter_1d_f64(&x, &full, 1)
    );
    // Window of x[2] with holes applied is {9, 8, 7}.
    assert_eq!(order_filter_1d_f64(&x, &holes, 0)[2], 7.0);
    assert_eq!(order_filter_1d_f64(&x, &holes, 2)[2], 9.0);
}

// ============================================================================
// 6. Separable FIR & mirror-symmetric IIR
// ============================================================================

#[test]
fn sepfir2d_bit_exact() {
    let (sig, ker) = (read_f64("sig"), read_f64("ker"));
    let mut oracle = Oracle::new("sepfir");
    for (r, c, nr, nc) in [
        (9usize, 11usize, 5usize, 7usize),
        (16, 16, 3, 3),
        (6, 4, 5, 7),
        (8, 8, 1, 9),
        (8, 8, 9, 1),
        (30, 41, 11, 5),
    ] {
        let y = sepfir2d_f64(&sig[..r * c], r, c, &ker[..nr], &ker[20..20 + nc]);
        oracle.exact(&y, &format!("{r}x{c} hrow={nr} hcol={nc}"));
    }
    oracle.finish();
    // Shorter than the filter: well defined here (SciPy reads out of bounds).
    assert_eq!(
        sepfir2d_f64(&[1.0, 2.0], 1, 2, &[1.0; 7], &[1.0; 3]),
        [33.0, 30.0]
    );
}

#[test]
fn symiirorder_matches() {
    let sig = read_f64("sig");
    let mut one = Oracle::new("sym1");
    for (n, c0, z1, precision) in [
        (200usize, 0.5, 0.1, -1.0),
        (200, 0.15, 0.85, -1.0),
        (200, 2.0, -0.6, 1e-4),
        (200, 1.0, 0.85, 0.5),
        (200, 1.0, 0.3, 2.0),
        (13, 0.5, 0.1, -1.0),
        (2, 0.5, 0.0, -1.0),
    ] {
        let y = symiirorder1_f64(&sig[..n], c0, z1, precision);
        one.close(
            &y,
            1e-14,
            &format!("n={n} c0={c0} z1={z1} prec={precision}"),
        );
    }
    one.finish();

    let mut two = Oracle::new("sym2");
    for (n, r, omega, precision) in [
        (200usize, 0.5, PI / 3.0, -1.0),
        (200, 0.7, 0.0, -1.0),
        (200, 0.7, PI, -1.0),
        (200, 0.8, -0.7, 1e-6),
        (200, 0.4, 2.9, 0.5),
        (200, -0.3, 1.1, 1e-3),
        (60, 0.3, PI / 2.0, 3.0),
        (3, 0.0, 0.4, -1.0),
    ] {
        let y = symiirorder2_f64(&sig[..n], r, omega, precision);
        two.close(
            &y,
            1e-13,
            &format!("n={n} r={r} w={omega} prec={precision}"),
        );
    }
    two.finish();
}

// ============================================================================
// 7. Inputs that SciPy rejects
// ============================================================================

#[test]
#[should_panic(expected = "did not converge")]
fn symiirorder1_rejects_short_signal() {
    // SciPy needs 13 samples for z1 = 0.1 at the default precision.
    symiirorder1_f64(&[1.0; 12], 0.5, 0.1, -1.0);
}

#[test]
#[should_panic(expected = "must be odd")]
fn medfilt_rejects_even_kernel() {
    medfilt_1d_f64(&[1.0; 8], 4);
}

#[test]
#[should_panic(expected = "bp_in must satisfy")]
fn envelope_rejects_empty_band() {
    envelope_f64(&[1.0; 16], (3, Some(3)), None, false);
}

#[test]
#[should_panic(expected = "rank not within filter footprint size")]
fn order_filter_rejects_rank_past_footprint() {
    order_filter_1d_f64(&[1.0; 8], &[true, false, true], 2);
}
