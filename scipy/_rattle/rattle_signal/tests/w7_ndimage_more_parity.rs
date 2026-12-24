//! Frozen SciPy 1.18.1 oracle parity tests for `rattle_signal::ndimage_more`.
//!
//! Each `oracle/w7_nd_*.f64` output file concatenates every case of one function; the tests replay
//! the same case order and require every oracle value to be consumed. Boolean, integer, rank, flat
//! greyscale, correlation, and labeled extrema results must be equal; everything else is within
//! `1e-12`.

use std::path::PathBuf;

use rattle_signal::NdMode;
use rattle_signal::ndimage_more::*;

const TOL: f64 = 1e-12;
const EXACT: f64 = 0.0;
const R: usize = 14;
const C: usize = 17;
const MODES: [NdMode; 5] = [
    NdMode::Reflect,
    NdMode::Constant(0.7),
    NdMode::Nearest,
    NdMode::Mirror,
    NdMode::Wrap,
];

fn read_f64(name: &str) -> Vec<f64> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("oracle/w7_nd_{name}.f64"));
    let bytes = std::fs::read(path).expect(name);
    let (chunks, rest) = bytes.as_chunks::<8>();
    assert!(rest.is_empty());
    chunks.iter().map(|&c| f64::from_le_bytes(c)).collect()
}

fn read_bool(name: &str) -> Vec<bool> {
    read_f64(name).iter().map(|&v| v != 0.0).collect()
}

fn read_u32(name: &str) -> Vec<u32> {
    read_f64(name).iter().map(|&v| v as u32).collect()
}

/// Sequential reader over one oracle file's concatenated cases.
struct Oracle {
    name: &'static str,
    data: Vec<f64>,
    pos: usize,
}

impl Oracle {
    fn new(name: &'static str) -> Self {
        let data = read_f64(name);
        assert!(!data.is_empty());
        Self { name, data, pos: 0 }
    }

    fn check(&mut self, actual: &[f64], tol: f64, case: &str) {
        let end = self.pos + actual.len();
        assert!(end <= self.data.len(), "{}: {case}: too long", self.name);
        for (i, (&a, &e)) in actual.iter().zip(&self.data[self.pos..end]).enumerate() {
            let ok = a == e || (a.is_nan() && e.is_nan()) || (a - e).abs() <= tol;
            assert!(ok, "{}: {case}: index {i}: {a:?} vs {e:?}", self.name);
        }
        self.pos = end;
    }

    fn check_bool(&mut self, actual: &[bool], case: &str) {
        let values: Vec<f64> = actual.iter().map(|&b| f64::from(u8::from(b))).collect();
        self.check(&values, EXACT, case);
    }

    fn check_pair(&mut self, actual: &(Vec<f64>, Vec<f64>), tol: f64, case: &str) {
        self.check(&actual.0, tol, case);
        self.check(&actual.1, tol, case);
    }

    fn finish(self) {
        assert_eq!(self.pos, self.data.len(), "{}: unread values", self.name);
    }
}

/// The main `R × C` image and a `3 × 4` one smaller than most windows.
fn images() -> [(Vec<f64>, usize, usize); 2] {
    [(read_f64("img"), R, C), (read_f64("small"), 3, 4)]
}

// ============================================================================
// 1. Gaussian derivatives
// ============================================================================

#[test]
fn gaussian_derivatives_1d() {
    let sig = read_f64("sig");
    let mut lap = Oracle::new("gauss_laplace_1d");
    let mut mag = Oracle::new("gauss_gradmag_1d");
    for m in MODES {
        for t in [4.0, 2.5] {
            let case = format!("{m:?} {t}");
            lap.check(&gaussian_laplace_1d_f64(&sig, 1.7, m, t), TOL, &case);
            let g = gaussian_gradient_magnitude_1d_f64(&sig, 1.7, m, t);
            mag.check(&g, TOL, &case);
        }
    }
    lap.finish();
    mag.finish();
}

#[test]
fn gaussian_derivatives_2d() {
    let [(img, ..), (small, ..)] = images();
    let mut lap = Oracle::new("gauss_laplace_2d");
    let mut mag = Oracle::new("gauss_gradmag_2d");
    for m in MODES {
        for (x, r, c, sr, sc) in [
            (&img, R, C, 1.3, 2.1),
            (&small, 3, 4, 1.3, 2.1),
            (&img, R, C, 0.0, 1.1),
        ] {
            let case = format!("{m:?} {r}x{c} sigma=({sr},{sc})");
            let l = gaussian_laplace_2d_f64(x, r, c, sr, sc, m, 4.0);
            lap.check(&l, TOL, &case);
            let g = gaussian_gradient_magnitude_2d_f64(x, r, c, sr, sc, m, 4.0);
            mag.check(&g, TOL, &case);
        }
    }
    lap.finish();
    mag.finish();
}

#[test]
fn gaussian_derivatives_3d() {
    let vol = read_f64("vol");
    let s = [0.9, 1.4, 1.1];
    let mut lap = Oracle::new("gauss_laplace_3d");
    let mut mag = Oracle::new("gauss_gradmag_3d");
    for m in MODES {
        let case = format!("{m:?}");
        let l = gaussian_laplace_3d_f64(&vol, 7, 9, 8, s, m, 3.0);
        lap.check(&l, TOL, &case);
        let g = gaussian_gradient_magnitude_3d_f64(&vol, 7, 9, 8, s, m, 3.0);
        mag.check(&g, TOL, &case);
    }
    lap.finish();
    mag.finish();
}

// ============================================================================
// 2. Geometric transforms
// ============================================================================

#[test]
fn affine_transform_all_orders_and_modes() {
    let img = read_f64("img");
    let mut o = Oracle::new("affine");
    let cases = [
        ([[0.9, 0.2], [-0.15, 1.1]], [1.3, -2.4], None),
        ([[1.7, -0.6], [0.8, 1.9]], [-4.5, -9.25], Some((19, 16))),
        ([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0], None),
        ([[3.1, 0.0], [0.0, -2.7]], [-31.7, 40.3], Some((15, 12))),
    ];
    for (matrix, offset, shape) in cases {
        for order in 0..=5 {
            for m in MODES {
                for pre in [true, false] {
                    let y =
                        affine_transform_2d_f64(&img, R, C, matrix, offset, shape, order, m, pre);
                    let case = format!("{matrix:?} order={order} {m:?} prefilter={pre}");
                    o.check(&y, TOL, &case);
                }
            }
        }
    }
    o.finish();
}

#[test]
fn rotate_shapes_and_values() {
    let img = read_f64("img");
    let mut o = Oracle::new("rotate");
    for angle in [0.0, 30.0, -47.5, 90.0, 180.0, 270.0, 45.0, 133.7, -725.25] {
        for reshape in [true, false] {
            for m in MODES {
                for order in [0, 1, 3, 4] {
                    let (y, r, c) = rotate_2d_f64(&img, R, C, angle, reshape, order, m, true);
                    let case = format!("angle={angle} reshape={reshape} order={order} {m:?}");
                    o.check(&[r as f64, c as f64], EXACT, &case);
                    o.check(&y, TOL, &case);
                }
            }
        }
    }
    o.finish();
}

#[test]
fn geometric_transform_callback() {
    let mapping = |r: usize, c: usize| {
        let (r, c) = (r as f64, c as f64);
        (
            0.8 * r + 1.5 * (c * 0.4).sin() - 2.0,
            1.1 * c + 0.05 * r * r - 3.0,
        )
    };
    let mut o = Oracle::new("geometric");
    for (x, r, c) in images() {
        for order in 0..=5 {
            for m in MODES {
                for pre in [true, false] {
                    let y = geometric_transform_2d_f64(&x, r, c, mapping, (12, 21), order, m, pre);
                    let case = format!("{r}x{c} order={order} {m:?} prefilter={pre}");
                    o.check(&y, TOL, &case);
                }
            }
        }
    }
    o.finish();
}

// ============================================================================
// 3. Fourier filters
// ============================================================================

fn spectrum(name: &str) -> (Vec<f64>, Vec<f64>) {
    let mut re = read_f64(name);
    let im = re.split_off(re.len() / 2);
    (re, im)
}

type Fourier1d = fn(&[f64], &[f64], f64, Option<usize>) -> (Vec<f64>, Vec<f64>);
type Fourier2d = fn(&[f64], &[f64], usize, usize, f64, f64, Option<usize>) -> (Vec<f64>, Vec<f64>);

#[test]
fn fourier_filters_1d() {
    let (f1, f2) = (spectrum("f1"), spectrum("f2"));
    let filters: [(&'static str, Fourier1d, f64, f64); 2] = [
        ("fourier_gaussian_1d", fourier_gaussian_1d_f64, 1.6, 5.5),
        ("fourier_uniform_1d", fourier_uniform_1d_f64, 3.6, 0.0),
    ];
    for (name, f, p1, p2) in filters {
        let mut o = Oracle::new(name);
        o.check_pair(&f(&f1.0, &f1.1, p1, None), TOL, "even");
        o.check_pair(&f(&f2.0, &f2.1, p2, None), TOL, "odd");
        o.check_pair(&f(&f1.0, &f1.1, p1, Some(46)), TOL, "real n=46");
        o.check_pair(&f(&f1.0, &f1.1, p1, Some(47)), TOL, "real n=47");
        o.finish();
    }
}

#[test]
fn fourier_filters_2d() {
    let (f1, f3, f4) = (spectrum("f1"), spectrum("f3"), spectrum("f4"));
    let filters: [(&'static str, Fourier2d); 3] = [
        ("fourier_gaussian_2d", fourier_gaussian_2d_f64),
        ("fourier_uniform_2d", fourier_uniform_2d_f64),
        ("fourier_ellipsoid_2d", fourier_ellipsoid_2d_f64),
    ];
    for (name, f) in filters {
        let mut o = Oracle::new(name);
        for (x, r, c, pr, pc, n) in [
            (&f3, 12, 15, 1.2, 2.3, None),
            (&f3, 12, 15, 7.0, 9.5, None),
            (&f4, 9, 8, 2.0, 3.1, Some(14)),
            (&f4, 9, 8, 2.0, 3.1, Some(15)),
            (&f1, 1, 24, 2.0, 3.0, None),
            (&f1, 24, 1, 2.0, 3.0, None),
            (&f3, 12, 15, 0.0, 0.0, None),
        ] {
            let case = format!("{r}x{c} ({pr},{pc}) n={n:?}");
            o.check_pair(&f(&x.0, &x.1, r, c, pr, pc, n), TOL, &case);
        }
        o.finish();
    }
}

// ============================================================================
// 4. Correlation, rank, generic filters
// ============================================================================

#[test]
fn correlate_convolve_nd_bit_exact() {
    let all = read_f64("weights");
    let kernels = [
        (3, 5, (0, 0)),
        (4, 2, (0, 0)),
        (4, 3, (1, -1)),
        (1, 1, (0, 0)),
        (5, 4, (-2, 1)),
    ];
    let mut corr = Oracle::new("correlate");
    let mut conv = Oracle::new("convolve");
    let mut start = 0;
    for (kr, kc, origin) in kernels {
        let w = &all[start..start + kr * kc];
        start += kr * kc;
        for m in MODES {
            for (x, r, c) in images() {
                let case = format!("{kr}x{kc} origin={origin:?} {m:?} {r}x{c}");
                let y = correlate_2d_nd_f64(&x, r, c, w, kr, kc, m, origin);
                corr.check(&y, EXACT, &case);
                let y = convolve_2d_nd_f64(&x, r, c, w, kr, kc, m, origin);
                conv.check(&y, EXACT, &case);
            }
        }
    }
    assert_eq!(start, all.len());
    corr.finish();
    conv.finish();
}

#[test]
fn rank_filters_exact() {
    let sig = read_f64("sig");
    let mut o = Oracle::new("rank_1d");
    for m in MODES {
        for size in [5, 6] {
            for rank in [0, 1, 2, 3, 4, -1, -2, -5] {
                let y = rank_filter1d_f64(&sig, rank, size, m);
                o.check(&y, EXACT, &format!("{m:?} size={size} rank={rank}"));
            }
        }
    }
    o.finish();

    let [(img, ..), (small, ..)] = images();
    let ties = read_f64("ties");
    let mut o = Oracle::new("rank_2d");
    for m in MODES {
        for (x, r, c) in [(&img, R, C), (&ties, R, C), (&small, 3, 4)] {
            for size in [(3, 3), (4, 5), (1, 6)] {
                for rank in [0, 1, 2, 3, 5, -1, -2, -6] {
                    let y = rank_filter2d_f64(x, r, c, rank, size, m);
                    let case = format!("{m:?} {r}x{c} size={size:?} rank={rank}");
                    o.check(&y, EXACT, &case);
                }
            }
        }
    }
    o.finish();
}

/// Order-sensitive reducer, so a wrong window layout cannot pass.
fn ramp(window: &[f64]) -> f64 {
    window
        .iter()
        .enumerate()
        .map(|(i, v)| v * (i + 1) as f64)
        .sum()
}

#[test]
fn generic_filters() {
    let sig = read_f64("sig");
    let mut o = Oracle::new("generic_1d");
    for m in MODES {
        for (size, origin) in [(5, 0), (4, 0), (4, 1), (5, -2)] {
            let y = generic_filter1d_f64(&sig, ramp, size, m, origin);
            o.check(&y, TOL, &format!("{m:?} size={size} origin={origin}"));
        }
    }
    o.finish();

    // SciPy's own `generic_filter1d` with a callback that walks the windows of each line.
    let mut o = Oracle::new("generic_1d_line");
    for m in MODES {
        let y = generic_filter1d_f64(&sig, ramp, 5, m, 0);
        o.check(&y, TOL, &format!("{m:?}"));
    }
    o.finish();

    let mut o = Oracle::new("generic_2d");
    for m in MODES {
        for (x, r, c) in images() {
            for (fp, origin) in [
                (None, (0, 0)),
                (Some(&FOOTPRINT[..]), (0, 0)),
                (Some(&FOOTPRINT[..]), (1, -1)),
            ] {
                let y = generic_filter2d_f64(&x, r, c, ramp, (3, 4), fp, m, origin);
                o.check(&y, TOL, &format!("{m:?} {r}x{c} origin={origin:?}"));
            }
        }
    }
    o.finish();
}

#[test]
fn generic_laplace_and_gradient_magnitude() {
    let img = read_f64("img");
    let along = |w: [f64; 3]| {
        move |x: &[f64], r: usize, c: usize, axis: usize, m: NdMode| {
            let (kr, kc) = if axis == 0 { (3, 1) } else { (1, 3) };
            correlate_2d_nd_f64(x, r, c, &w, kr, kc, m, (0, 0))
        }
    };
    let mut lap = Oracle::new("generic_laplace");
    let mut mag = Oracle::new("generic_gradmag");
    for m in MODES {
        let case = format!("{m:?}");
        let y = generic_laplace_2d_f64(&img, R, C, along([1.0, -2.0, 1.0]), m);
        lap.check(&y, TOL, &case);
        let y = generic_gradient_magnitude_2d_f64(&img, R, C, along([-1.0, 0.0, 1.0]), m);
        mag.check(&y, TOL, &case);
    }
    lap.finish();
    mag.finish();
}

// ============================================================================
// 5. Morphology, distance transforms, watershed
// ============================================================================

const T: bool = true;
const F: bool = false;
/// 3×4 footprint shared by the generic and greyscale cases.
const FOOTPRINT: [bool; 12] = [T, F, T, T, F, T, F, F, T, T, F, T];
const FULL: [bool; 9] = [T; 9];
const EVEN_COLS_LESS: [bool; 6] = [T, T, F, F, T, T];
const EVEN: [bool; 8] = [T, F, F, T, T, T, F, T];
const NO_CENTER: [bool; 9] = [T, F, T, F, F, T, F, T, F];
const WIDE: [bool; 15] = [T, F, F, F, T, F, T, F, T, F, F, F, T, F, F];
const LINE: [bool; 4] = [T; 4];

const STRUCTURES: [Option<Structure2d<'static>>; 7] = [
    None,
    Some((&FULL, 3, 3)),
    Some((&EVEN_COLS_LESS, 2, 3)),
    Some((&EVEN, 4, 2)),
    Some((&NO_CENTER, 3, 3)),
    Some((&WIDE, 3, 5)),
    Some((&LINE, 1, 4)),
];

fn center_set(s: Option<Structure2d<'_>>) -> bool {
    s.is_none_or(|(e, r, c)| e[(r / 2) * c + c / 2])
}

type BinaryOp = for<'a> fn(
    &[bool],
    usize,
    usize,
    Option<Structure2d<'a>>,
    isize,
    bool,
    Option<&[bool]>,
) -> Vec<bool>;

#[test]
fn binary_erosion_dilation_opening_closing() {
    let (dense, sparse) = (read_bool("bin_dense"), read_bool("bin_sparse"));
    let region = read_bool("bin_region");
    let ops: [(&'static str, BinaryOp, &[bool]); 4] = [
        ("bin_erosion", binary_erosion_2d_ext, &dense),
        ("bin_dilation", binary_dilation_2d_ext, &sparse),
        ("bin_opening", binary_opening_2d, &dense),
        ("bin_closing", binary_closing_2d, &sparse),
    ];
    for (name, op, x) in ops {
        let mut o = Oracle::new(name);
        for s in STRUCTURES {
            let iterations: &[isize] = if center_set(s) {
                &[1, 2, 3, -1, 0]
            } else {
                &[1, 2, 3]
            };
            for &n in iterations {
                for border in [false, true] {
                    for m in [None, Some(&region[..])] {
                        let case = format!("{s:?} n={n} border={border} mask={}", m.is_some());
                        o.check_bool(&op(x, R, C, s, n, border, m), &case);
                    }
                }
            }
        }
        o.finish();
    }
}

#[test]
fn binary_off_center_fixpoint_and_oversized_structure() {
    let mut o = Oracle::new("bin_edge");
    let mut corner = [F; 9];
    corner[0] = T;
    let shift = Some((&corner[..], 3, 3));
    let (dense, sparse) = (read_bool("bin_dense"), read_bool("bin_sparse"));
    let y = binary_erosion_2d_ext(&dense, R, C, shift, -1, false, None);
    o.check_bool(&y, "erosion fixpoint");
    let y = binary_dilation_2d_ext(&sparse, R, C, shift, -1, false, None);
    o.check_bool(&y, "dilation fixpoint");
    let small = read_bool("bin_small");
    let big = [T; 35];
    for op in [binary_erosion_2d_ext as BinaryOp, binary_dilation_2d_ext] {
        for border in [false, true] {
            let y = op(&small, 3, 4, Some((&big, 5, 7)), 1, border, None);
            o.check_bool(&y, "5x7 on 3x4");
        }
    }
    o.finish();
}

#[test]
fn binary_fill_propagation_hit_or_miss() {
    let rings = read_bool("bin_rings");
    let (dense, sparse) = (read_bool("bin_dense"), read_bool("bin_sparse"));
    let inverted: Vec<bool> = sparse.iter().map(|&v| !v).collect();
    let region = read_bool("bin_region");

    let mut o = Oracle::new("bin_fill");
    for (k, x) in [&rings, &dense, &inverted].into_iter().enumerate() {
        for s in &STRUCTURES[..2] {
            o.check_bool(&binary_fill_holes_2d(x, R, C, *s), &format!("{k} {s:?}"));
        }
    }
    o.finish();

    let mut o = Oracle::new("bin_propagation");
    for s in STRUCTURES.into_iter().filter(|&s| center_set(s)) {
        for m in [None, Some(&region[..])] {
            for border in [false, true] {
                let y = binary_propagation_2d(&sparse, R, C, s, m, border);
                o.check_bool(&y, &format!("{s:?} {} {border}", m.is_some()));
            }
        }
    }
    o.finish();

    let hit = [F, T, F, F, T, T, F, F, F];
    let miss = [F, F, F, T, F, F, T, T, F];
    let (hit, miss) = (Some((&hit[..], 3, 3)), Some((&miss[..], 3, 3)));
    let mut o = Oracle::new("bin_hitmiss");
    for x in [&rings, &dense, &sparse] {
        for (s1, s2) in [
            (None, None),
            (hit, None),
            (hit, miss),
            (STRUCTURES[2], None),
            (STRUCTURES[3], STRUCTURES[6]),
            (STRUCTURES[1], None),
        ] {
            let y = binary_hit_or_miss_2d(x, R, C, s1, s2);
            o.check_bool(&y, &format!("{s1:?} {s2:?}"));
        }
    }
    o.finish();
}

#[test]
fn structuring_elements() {
    let mut o = Oracle::new("structures");
    for k in 0..4 {
        o.check_bool(&generate_binary_structure_2d(k), &format!("{k}"));
    }
    o.finish();

    let cross = generate_binary_structure_2d(1);
    let mut o = Oracle::new("iterate_structure");
    for s in STRUCTURES {
        let (e, r, c) = s.unwrap_or((&cross, 3, 3));
        for n in 0..5 {
            let (y, yr, yc) = iterate_structure_2d(e, r, c, n);
            let case = format!("{s:?} n={n}");
            o.check(&[yr as f64, yc as f64], EXACT, &case);
            o.check_bool(&y, &case);
        }
    }
    o.finish();
}

type GreyOp =
    fn(&[f64], usize, usize, (usize, usize), Option<&[bool]>, Option<&[f64]>, NdMode) -> Vec<f64>;

#[test]
fn grey_morphology_2d_exact() {
    let heights = read_f64("grey_struct");
    let (h1, rest) = heights.split_at(12);
    let (h2, h3) = rest.split_at(12);
    let fp = Some(&FOOTPRINT[..]);
    let windows = [
        ((3, 3), None, None),
        ((4, 3), None, None),
        ((2, 6), None, None),
        ((3, 4), fp, None),
        ((3, 4), None, Some(h1)),
        ((3, 4), fp, Some(h2)),
        ((4, 2), None, Some(h3)),
        ((1, 5), None, None),
    ];
    let ops: [(&'static str, GreyOp); 8] = [
        ("grey_erosion_2d", grey_erosion_2d_f64),
        ("grey_dilation_2d", grey_dilation_2d_f64),
        ("grey_opening_2d", grey_opening_2d_f64),
        ("grey_closing_2d", grey_closing_2d_f64),
        ("white_tophat_2d", white_tophat_2d_f64),
        ("black_tophat_2d", black_tophat_2d_f64),
        ("morphological_gradient_2d", morphological_gradient_2d_f64),
        ("morphological_laplace_2d", morphological_laplace_2d_f64),
    ];
    for (name, op) in ops {
        let mut o = Oracle::new(name);
        for m in MODES {
            for (x, r, c) in images() {
                for (k, (size, fp, st)) in windows.into_iter().enumerate() {
                    let y = op(&x, r, c, size, fp, st, m);
                    o.check(&y, EXACT, &format!("{m:?} {r}x{c} window {k}"));
                }
            }
        }
        o.finish();
    }
}

#[test]
fn grey_morphology_1d_exact() {
    let sig = read_f64("sig");
    let heights = read_f64("grey_struct_1d");
    let (h1, h2) = heights.split_at(4);
    let windows = [
        (5, None, None),
        (4, None, None),
        (4, Some(&[T, F, T, T][..]), None),
        (4, None, Some(h1)),
        (5, Some(&[T, F, F, T, T][..]), Some(h2)),
    ];
    let mut erosion = Oracle::new("grey_erosion_1d");
    let mut dilation = Oracle::new("grey_dilation_1d");
    for m in MODES {
        for (k, (size, fp, st)) in windows.into_iter().enumerate() {
            let case = format!("{m:?} window {k}");
            erosion.check(&grey_erosion_1d_f64(&sig, size, fp, st, m), EXACT, &case);
            dilation.check(&grey_dilation_1d_f64(&sig, size, fp, st, m), EXACT, &case);
        }
    }
    erosion.finish();
    dilation.finish();
}

#[test]
fn distance_transforms_exact() {
    let rings = read_bool("bin_rings");
    let masks = [
        read_bool("bin_dense"),
        rings.iter().map(|&v| !v).collect(),
        read_bool("bin_sparse"),
        vec![true; R * C],
        vec![false; R * C],
    ];
    let mut cdt = Oracle::new("dt_cdt");
    let mut bf = Oracle::new("dt_bf");
    for (k, x) in masks.iter().enumerate() {
        for metric in [DistMetric::Taxicab, DistMetric::Chessboard] {
            let y = distance_transform_cdt_2d(x, R, C, metric);
            let y: Vec<f64> = y.into_iter().map(f64::from).collect();
            cdt.check(&y, EXACT, &format!("mask {k} {metric:?}"));
        }
        for metric in [
            DistMetric::Taxicab,
            DistMetric::Chessboard,
            DistMetric::Euclidean,
        ] {
            let y = distance_transform_bf_2d(x, R, C, metric);
            bf.check(&y, EXACT, &format!("mask {k} {metric:?}"));
        }
    }
    cdt.finish();
    bf.finish();
}

#[test]
fn watershed_ift_exact() {
    let input: Vec<u8> = read_f64("watershed_in").iter().map(|&v| v as u8).collect();
    let markers: Vec<i32> = read_f64("watershed_markers")
        .iter()
        .map(|&v| v as i32)
        .collect();
    let mut o = Oracle::new("watershed_out");
    let mut start = 0;
    for t in 0..24 {
        let (r, c) = [(R, C), (R, C), (1, 40), (40, 1)][t % 4];
        let range = start..start + r * c;
        start = range.end;
        for full in [false, true] {
            let y = watershed_ift_2d(&input[range.clone()], &markers[range.clone()], r, c, full);
            let y: Vec<f64> = y.into_iter().map(f64::from).collect();
            o.check(&y, EXACT, &format!("case {t} {r}x{c} full={full}"));
        }
    }
    assert_eq!(start, input.len());
    o.finish();
}

// ============================================================================
// 6. Labeled measurements
// ============================================================================

#[test]
fn find_objects_and_value_indices() {
    let labels = read_u32("labels");
    let flat: Vec<f64> = find_objects_2d(&labels, R, C)
        .into_iter()
        .flat_map(|b| match b {
            Some(b) => [b.row_start, b.row_end, b.col_start, b.col_end].map(|v| v as f64),
            None => [-1.0; 4],
        })
        .collect();
    let mut o = Oracle::new("find_objects");
    o.check(&flat, EXACT, "boxes");
    o.finish();
    assert!(find_objects_2d(&[0; 6], 2, 3).is_empty());

    let shifted: Vec<i32> = labels.iter().map(|&v| v as i32 - 3).collect();
    let mut o = Oracle::new("value_indices");
    for (value, points) in value_indices_2d(&shifted, R, C) {
        let mut flat = vec![f64::from(value), points.len() as f64];
        flat.extend(points.iter().map(|p| p.0 as f64));
        flat.extend(points.iter().map(|p| p.1 as f64));
        o.check(&flat, EXACT, &format!("value {value}"));
    }
    o.finish();
}

type LabelStat = fn(&[f64], &[u32], &[u32]) -> Vec<f64>;

#[test]
fn labeled_statistics() {
    let (img, ties) = (read_f64("img"), read_f64("ties"));
    let (labels, index) = (read_u32("labels"), read_u32("index"));
    // Labels too large for a direct lookup table.
    let sparse: Vec<u32> = labels.iter().map(|&v| v * 100_003).collect();
    let sparse_index: Vec<u32> = index.iter().map(|&v| v * 100_003).collect();
    let stats: [(&'static str, LabelStat, f64); 7] = [
        ("lab_sum_labels", sum_labels_f64, TOL),
        ("lab_mean", mean_labels_f64, TOL),
        ("lab_variance", variance_labels_f64, TOL),
        ("lab_standard_deviation", standard_deviation_labels_f64, TOL),
        ("lab_minimum", minimum_labels_f64, EXACT),
        ("lab_maximum", maximum_labels_f64, EXACT),
        ("lab_median", median_labels_f64, EXACT),
    ];
    for (name, f, tol) in stats {
        let mut o = Oracle::new(name);
        o.check(&f(&img, &labels, &index), tol, "img");
        o.check(&f(&ties, &labels, &index), tol, "ties");
        o.check(&f(&img, &sparse, &sparse_index), tol, "sparse labels");
        o.finish();
        assert!(f(&img, &labels, &[]).is_empty());
    }
}

#[test]
fn labeled_center_of_mass() {
    let (labels, index) = (read_u32("labels"), read_u32("index"));
    let mut o = Oracle::new("lab_center_of_mass");
    for x in ["ties", "img"] {
        let y = center_of_mass_2d(&read_f64(x), &labels, &index, R, C);
        let flat: Vec<f64> = y.into_iter().flat_map(|(r, c)| [r, c]).collect();
        o.check(&flat, TOL, x);
    }
    o.finish();
}

#[test]
fn labeled_extrema_first_occurrence() {
    let labels = read_u32("labels");
    let index = [5, 1, 2, 9, 0];
    let mut o = Oracle::new("lab_extrema");
    for x in ["img", "ties"] {
        let e = extrema_labels_f64(&read_f64(x), &labels, &index);
        for k in 0..index.len() {
            let row = [
                e.mins[k],
                e.maxs[k],
                e.min_pos[k] as f64,
                e.max_pos[k] as f64,
            ];
            o.check(&row, EXACT, &format!("{x} label {}", index[k]));
        }
    }
    o.finish();
}

#[test]
fn labeled_histogram_and_comprehension() {
    let (img, ties) = (read_f64("img"), read_f64("ties"));
    let (labels, index) = (read_u32("labels"), read_u32("index"));
    let (l, i) = (Some(&labels[..]), Some(&index[..]));
    let mut o = Oracle::new("lab_histogram");
    for (x, lo, hi, bins, l, i) in [
        (&ties, 0.0, 11.0, 11, None, None),
        (&img, -1.3, 1.7, 7, None, None),
        (&img, -1.3, 1.7, 7, l, None),
        (&ties, 0.0, 11.0, 11, l, i),
        (&img, -1.3, 1.7, 7, l, i),
    ] {
        let h = histogram_labels_f64(x, lo, hi, bins, l, i);
        if i.is_some() {
            // Labels 4 and 30 are absent: SciPy yields `None`.
            let absent: Vec<usize> = (0..h.len()).filter(|&k| h[k].is_empty()).collect();
            assert_eq!(absent, [2, 7]);
        }
        let flat: Vec<f64> = h.into_iter().flatten().map(|n| n as f64).collect();
        o.check(&flat, EXACT, &format!("bins={bins}"));
    }
    o.finish();

    let func = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>() + v.len() as f64;
    let mut o = Oracle::new("lab_comprehension");
    let y = labeled_comprehension_f64(&ties, &labels, &index, func, -5.0);
    o.check(&y, EXACT, "sum of squares + count");
    o.finish();
}
