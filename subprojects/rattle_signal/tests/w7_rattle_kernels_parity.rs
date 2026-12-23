//! Wave 7 kernel parity: every dispatched kernel must match its pure-Rust twin bit for bit
//! (0 ULP). Under `--features rattle` with `RATTLE_SIGNAL_RATTLE=opt` the dispatcher runs the
//! proved AVX2 kernel; otherwise both sides are pure Rust.
//!
//! Also guards the `BSpline::eval` and `istft_f64` scratch-buffer reuse: unchanged output bits and
//! an allocation count independent of the number of points or frames.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use rattle_signal::rattle_ffi::*;
use rattle_signal::{BSpline, WindowType, get_window, irfft_f64, istft_f64};

struct CountingAlloc;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    let before = ALLOCS.with(Cell::get);
    let r = f();
    (ALLOCS.with(Cell::get) - before, r)
}

/// Lengths around every 4/8/16-wide loop boundary, plus longer runs.
fn lengths() -> impl Iterator<Item = usize> {
    (0..=50).chain([63, 64, 65, 127, 255, 1000, 1027])
}

/// Deterministic finite `f64`s over ~80 binades, with signed zeros and subnormals mixed in.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn value(&mut self) -> f64 {
        let u = self.next_u64();
        match u % 23 {
            0 => 0.0,
            1 => -0.0,
            2 => f64::from_bits(u >> 13),
            _ => {
                let m = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 + 0.5;
                let e = ((u >> 8) % 80) as i32 - 40;
                if u >> 63 == 0 {
                    m * 2f64.powi(e)
                } else {
                    -m * 2f64.powi(e)
                }
            }
        }
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.value()).collect()
    }
}

#[track_caller]
fn assert_bits(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), e.to_bits(), "{label}[{i}]: {a:?} vs {e:?}");
    }
}

#[cfg(feature = "rattle")]
#[test]
fn rattle_build_exercises_the_selected_backend() {
    // `opt` is the default selector, so an unset variable must reach the proved kernels too.
    let var = std::env::var("RATTLE_SIGNAL_RATTLE").unwrap_or_else(|_| "opt".to_owned());
    if var == "opt" {
        assert_eq!(RattleSelector::from_env(), RattleSelector::Opt);
    }
}

#[test]
fn add_slice_bit_exact() {
    let mut rng = Rng(1);
    for n in lengths() {
        let (x, init) = (rng.vec(n), rng.vec(n));
        let (mut got, mut want) = (init.clone(), init.clone());
        add_slice_f64(&x, &mut got);
        add_slice_f64_rust(&x, &mut want);
        assert_bits(&got, &want, &format!("add_slice n={n}"));
        let naive: Vec<f64> = init.iter().zip(&x).map(|(o, v)| o + v).collect();
        assert_bits(&want, &naive, &format!("add_slice naive n={n}"));
    }
}

#[test]
fn sub_slice_bit_exact() {
    let mut rng = Rng(2);
    for n in lengths() {
        let (a, b) = (rng.vec(n), rng.vec(n));
        let (mut got, mut want) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        sub_slice_f64(&a, &b, &mut got);
        sub_slice_f64_rust(&a, &b, &mut want);
        assert_bits(&got, &want, &format!("sub_slice n={n}"));
        let naive: Vec<f64> = a.iter().zip(&b).map(|(p, q)| p - q).collect();
        assert_bits(&want, &naive, &format!("sub_slice naive n={n}"));
    }
}

#[test]
fn scale_complex_real_bit_exact() {
    let mut rng = Rng(3);
    for n in lengths() {
        let (re, im, s) = (rng.vec(n), rng.vec(n), rng.vec(n));
        let (mut gr, mut gi) = (vec![f64::NAN; n], vec![f64::NAN; n]);
        let (mut wr, mut wi) = (gr.clone(), gi.clone());
        scale_complex_real_f64(&re, &im, &s, &mut gr, &mut gi);
        scale_complex_real_f64_rust(&re, &im, &s, &mut wr, &mut wi);
        assert_bits(&gr, &wr, &format!("scale re n={n}"));
        assert_bits(&gi, &wi, &format!("scale im n={n}"));
        let naive: Vec<f64> = im.iter().zip(&s).map(|(p, q)| p * q).collect();
        assert_bits(&wi, &naive, &format!("scale naive n={n}"));
    }
}

#[test]
fn correlate1d_antisym_bit_exact() {
    let mut rng = Rng(4);
    for n in lengths() {
        for r in [0usize, 1, 2, 3, 8, 17] {
            // Slack past the required length must not change the result.
            let x = rng.vec(n + 2 * r + n % 3);
            let w = rng.vec(r);
            let (mut got, mut want) = (vec![f64::NAN; n], vec![f64::NAN; n]);
            correlate1d_antisym_f64(&x, &w, &mut got);
            correlate1d_antisym_f64_rust(&x, &w, &mut want);
            assert_bits(&got, &want, &format!("antisym n={n} r={r}"));
            let naive: Vec<f64> = (0..n)
                .map(|j| {
                    let mut acc = 0.0;
                    for (k, wk) in w.iter().enumerate() {
                        acc += (x[j + k] - x[j + 2 * r - k]) * wk;
                    }
                    acc
                })
                .collect();
            assert_bits(&want, &naive, &format!("antisym naive n={n} r={r}"));
        }
    }
}

#[test]
fn gradmag_sq_accum_bit_exact() {
    let mut rng = Rng(5);
    for n in lengths() {
        let (g, init) = (rng.vec(n), rng.vec(n));
        let (mut got, mut want) = (init.clone(), init.clone());
        gradmag_sq_accum_f64(&g, &mut got);
        gradmag_sq_accum_f64_rust(&g, &mut want);
        assert_bits(&got, &want, &format!("gradmag n={n}"));
        let naive: Vec<f64> = init.iter().zip(&g).map(|(a, v)| a + v * v).collect();
        assert_bits(&want, &naive, &format!("gradmag naive n={n}"));
    }
}

#[test]
fn horner_complex_step_bit_exact() {
    let mut rng = Rng(6);
    for n in lengths() {
        let (ar0, ai0, zr, zi) = (rng.vec(n), rng.vec(n), rng.vec(n), rng.vec(n));
        for (cr, ci) in [(rng.value(), rng.value()), (1.25, 0.0), (-0.0, -0.0)] {
            let (mut gr, mut gi) = (ar0.clone(), ai0.clone());
            let (mut wr, mut wi) = (ar0.clone(), ai0.clone());
            horner_complex_step_f64(&mut gr, &mut gi, &zr, &zi, cr, ci);
            horner_complex_step_f64_rust(&mut wr, &mut wi, &zr, &zi, cr, ci);
            assert_bits(&gr, &wr, &format!("horner re n={n}"));
            assert_bits(&gi, &wi, &format!("horner im n={n}"));
            for k in 0..n {
                let re = (ar0[k] * zr[k] - ai0[k] * zi[k]) + cr;
                let im = (ar0[k] * zi[k] + ai0[k] * zr[k]) + ci;
                assert_eq!(
                    (wr[k].to_bits(), wi[k].to_bits()),
                    (re.to_bits(), im.to_bits())
                );
            }
        }
    }
}

/// de Boor with a fresh heap buffer per point, as `eval_scalar` ran it before scratch reuse.
fn de_boor_reference(s: &BSpline, x: f64) -> f64 {
    let (k, n) = (s.k, s.c.len());
    let i = (k..n).rev().find(|&i| s.t[i] <= x).unwrap_or(k);
    let mut d: Vec<f64> = (0..=k).map(|j| s.c[i + j - k]).collect();
    for r in 1..=k {
        for j in (r..=k).rev() {
            let left = s.t[j + i - k];
            let denom = s.t[j + 1 + i - r] - left;
            let alpha = if denom != 0.0 {
                (x - left) / denom
            } else {
                0.0
            };
            d[j] = (1.0 - alpha) * d[j - 1] + alpha * d[j];
        }
    }
    d[k]
}

#[test]
fn bspline_eval_reuses_scratch_with_unchanged_bits() {
    for k in [0usize, 1, 3, 5, 16, 17, 20] {
        let n = k + 12;
        let t: Vec<f64> = (0..n + k + 1).map(|i| i as f64 * 0.5).collect();
        let c: Vec<f64> = (0..n).map(|i| ((i * i) as f64 * 0.37).sin()).collect();
        let s = BSpline::new(t, c, k, true);
        let (lo, hi) = (s.t[k], s.t[n]);
        let xq: Vec<f64> = (0..400)
            .map(|i| lo - 0.3 + (hi - lo + 0.2) * (i as f64) / 400.0)
            .filter(|&x| x < hi)
            .collect();
        let want: Vec<f64> = xq.iter().map(|&x| de_boor_reference(&s, x)).collect();
        assert_bits(&s.eval(&xq), &want, &format!("bspline eval k={k}"));
        let scalar: Vec<f64> = xq.iter().map(|&x| s.eval_scalar(x)).collect();
        assert_bits(&scalar, &want, &format!("bspline scalar k={k}"));

        let heap_scratch = usize::from(k > 16);
        assert_eq!(
            count_allocs(|| s.eval_scalar(xq[7])).0,
            heap_scratch,
            "k={k}"
        );
        assert_eq!(count_allocs(|| s.eval(&xq)).0, 1 + heap_scratch, "k={k}");
    }
}

#[test]
fn istft_reuses_scratch_with_unchanged_bits() {
    // (n_freq, nperseg, nfft): packed even, zero-padded, odd, spectrum shorter/longer than nfft/2+1.
    for (n_freq, nperseg, nfft) in [
        (33usize, 64usize, 64usize),
        (65, 100, 128),
        (31, 60, 60),
        (23, 45, 45),
        (20, 64, 64),
        (40, 64, 64),
        (38, 74, 74),
    ] {
        let run = |n_frames: usize| {
            let mut rng = Rng(7);
            let mut gen_bins = || -> Vec<f64> {
                (0..n_freq * n_frames)
                    .map(|_| (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 - 0.5)
                    .collect()
            };
            let (zr, zi) = (gen_bins(), gen_bins());
            let call = || {
                istft_f64(
                    &zr,
                    &zi,
                    n_freq,
                    n_frames,
                    1.0,
                    WindowType::Hann,
                    Some(nperseg),
                    None,
                    Some(nfft),
                    false,
                )
                .1
            };
            call(); // warm the thread-local FFT plan caches
            let (allocs, got) = count_allocs(call);

            let step = nperseg - nperseg / 2;
            let win = get_window(WindowType::Hann, nperseg, true);
            let win_sum: f64 = win.iter().sum();
            let len = nperseg + (n_frames - 1) * step;
            let (mut want, mut norm) = (vec![0.0; len], vec![0.0; len]);
            for frame in 0..n_frames {
                let col = |z: &[f64]| -> Vec<f64> {
                    (0..n_freq)
                        .map(|f| z[f * n_frames + frame] * win_sum)
                        .collect()
                };
                let td = irfft_f64(&col(&zr), &col(&zi), Some(nfft));
                for i in 0..nperseg {
                    want[frame * step + i] += td[i] * win[i];
                    norm[frame * step + i] += win[i] * win[i];
                }
            }
            for (x, &nrm) in want.iter_mut().zip(&norm) {
                if nrm > 1e-10 {
                    *x /= nrm;
                }
            }
            assert_bits(
                &got,
                &want,
                &format!("istft {n_freq}/{nperseg}/{nfft}x{n_frames}"),
            );
            allocs
        };
        let (few, many) = (run(3), run(40));
        // Bluestein lengths (37 = 74 / 2) still allocate inside `fft.rs`.
        if nfft != 74 {
            assert_eq!(few, many, "per-frame allocations at nfft={nfft}");
        }
    }
}
