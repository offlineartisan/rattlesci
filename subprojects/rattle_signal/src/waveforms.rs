//! Waveform generators matching SciPy 1.18.1 `scipy.signal` (pure Rust, zero external crates).

use std::f64::consts::PI;

/// Frequency sweep law for [`chirp_f64`] and [`chirp_complex_f64`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChirpMethod {
    Linear,
    Quadratic,
    Logarithmic,
    Hyperbolic,
}

/// Instantaneous phase in radians of a chirp, without the `phi` offset.
fn chirp_phase(
    t: &[f64],
    f0: f64,
    t1: f64,
    f1: f64,
    method: ChirpMethod,
    vertex_zero: bool,
) -> Vec<f64> {
    let map = |f: &dyn Fn(f64) -> f64| t.iter().map(|&t| f(t)).collect();
    match method {
        ChirpMethod::Linear => {
            let beta = (f1 - f0) / t1;
            map(&|t| 2.0 * PI * (f0 * t + 0.5 * beta * t * t))
        }
        ChirpMethod::Quadratic => {
            let beta = (f1 - f0) / (t1 * t1);
            if vertex_zero {
                map(&|t| 2.0 * PI * (f0 * t + beta * t.powf(3.0) / 3.0))
            } else {
                map(&|t| 2.0 * PI * (f1 * t + beta * ((t1 - t).powf(3.0) - t1.powf(3.0)) / 3.0))
            }
        }
        ChirpMethod::Logarithmic => {
            assert!(
                f0 * f1 > 0.0,
                "a logarithmic chirp needs nonzero f0 and f1 with the same sign"
            );
            if f0 == f1 {
                map(&|t| 2.0 * PI * f0 * t)
            } else {
                let beta = t1 / (f1 / f0).ln();
                map(&|t| 2.0 * PI * beta * f0 * ((f1 / f0).powf(t / t1) - 1.0))
            }
        }
        ChirpMethod::Hyperbolic => {
            assert!(
                f0 != 0.0 && f1 != 0.0,
                "a hyperbolic chirp needs nonzero f0 and f1"
            );
            if f0 == f1 {
                map(&|t| 2.0 * PI * f0 * t)
            } else {
                let sing = -f1 * t1 / (f0 - f1);
                map(&|t| 2.0 * PI * (-sing * f0) * (1.0 - t / sing).abs().ln())
            }
        }
    }
}

/// Frequency-swept cosine (`scipy.signal.chirp`) going from `f0` at `t = 0` to `f1` at `t1`.
///
/// `phi` is a phase offset in degrees. `vertex_zero` only affects [`ChirpMethod::Quadratic`]: it
/// puts the vertex of the frequency parabola at `t = 0` when true and at `t = t1` when false.
///
/// # Panics
/// If `f0` and `f1` are invalid for the logarithmic or hyperbolic method.
pub fn chirp_f64(
    t: &[f64],
    f0: f64,
    t1: f64,
    f1: f64,
    method: ChirpMethod,
    phi: f64,
    vertex_zero: bool,
) -> Vec<f64> {
    let phi = phi * (PI / 180.0);
    chirp_phase(t, f0, t1, f1, method, vertex_zero)
        .into_iter()
        .map(|p| (p + phi).cos())
        .collect()
}

/// Complex chirp `exp(j * phase)` as split `(re, im)` parts (`scipy.signal.chirp` with
/// `complex=True`). See [`chirp_f64`] for the parameters.
pub fn chirp_complex_f64(
    t: &[f64],
    f0: f64,
    t1: f64,
    f1: f64,
    method: ChirpMethod,
    phi: f64,
    vertex_zero: bool,
) -> (Vec<f64>, Vec<f64>) {
    let phi = phi * (PI / 180.0);
    chirp_phase(t, f0, t1, f1, method, vertex_zero)
        .into_iter()
        .map(|p| {
            let (s, c) = (p + phi).sin_cos();
            (c, s)
        })
        .unzip()
}

/// Gaussian-modulated sinusoid (`scipy.signal.gausspulse`), returned as
/// `(in_phase, quadrature, envelope)`.
///
/// `fc` is the center frequency in Hz, `bw` the fractional bandwidth, and `bwr` the level in dB
/// at which that bandwidth is measured.
///
/// # Panics
/// If `fc < 0`, `bw <= 0` or `bwr >= 0`.
pub fn gausspulse_f64(t: &[f64], fc: f64, bw: f64, bwr: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    assert!(fc >= 0.0, "center frequency must be >= 0");
    assert!(bw > 0.0, "fractional bandwidth must be > 0");
    assert!(bwr < 0.0, "bandwidth reference level must be < 0 dB");
    let reference = 10.0_f64.powf(bwr / 20.0);
    let width = PI * fc * bw;
    let a = -(width * width) / (4.0 * reference.ln());
    let env: Vec<f64> = t.iter().map(|&t| (-a * t * t).exp()).collect();
    let (in_phase, quadrature) = t
        .iter()
        .zip(&env)
        .map(|(&t, &e)| {
            let (s, c) = (2.0 * PI * fc * t).sin_cos();
            (e * c, e * s)
        })
        .unzip();
    (in_phase, quadrature, env)
}

/// Feedback taps of a maximal-length LFSR for `nbits` in `2..=32` (SciPy's `_mls_taps`).
fn mls_taps(nbits: usize) -> Option<&'static [usize]> {
    const TAPS: [&[usize]; 31] = [
        &[1],
        &[2],
        &[3],
        &[3],
        &[5],
        &[6],
        &[7, 6, 1],
        &[5],
        &[7],
        &[9],
        &[11, 10, 4],
        &[12, 11, 8],
        &[13, 12, 2],
        &[14],
        &[15, 13, 4],
        &[14],
        &[11],
        &[18, 17, 14],
        &[17],
        &[19],
        &[21],
        &[18],
        &[23, 22, 17],
        &[22],
        &[25, 24, 20],
        &[26, 25, 22],
        &[25],
        &[27],
        &[29, 28, 7],
        &[28],
        &[31, 30, 10],
    ];
    TAPS.get(nbits.checked_sub(2)?).copied()
}

/// Maximum-length binary sequence (`scipy.signal.max_len_seq`), bit-for-bit identical to SciPy.
///
/// Returns the sequence of `0`/`1` values and the final register state, which can be passed back
/// as `state` to continue the sequence. `state` defaults to all ones (any nonzero entry counts as
/// one), `length` to `2^nbits - 1`, and `taps` to SciPy's table.
///
/// # Panics
/// If `taps` is `None` and `nbits` is outside `2..=32`; if `taps` is empty or has a value above
/// `nbits`; or if `state` is all zeros or its length is not `nbits`.
pub fn max_len_seq(
    nbits: usize,
    state: Option<&[u8]>,
    length: Option<usize>,
    taps: Option<&[usize]>,
) -> (Vec<u8>, Vec<u8>) {
    let mut taps: Vec<usize> = match taps {
        Some(taps) => taps.to_vec(),
        None => mls_taps(nbits)
            .expect("nbits must be between 2 and 32 when taps is None")
            .to_vec(),
    };
    // A repeated tap would cancel itself under XOR, so duplicates are dropped as SciPy does.
    taps.sort_unstable();
    taps.dedup();
    assert!(
        taps.last().is_some_and(|&t| t <= nbits),
        "taps must be non-empty with values between 0 and nbits"
    );
    let mut state: Vec<u8> = match state {
        Some(state) => state.iter().map(|&s| u8::from(s != 0)).collect(),
        None => vec![1; nbits],
    };
    assert_eq!(state.len(), nbits, "state must have nbits entries");
    assert!(state.contains(&1), "state must not be all zeros");
    let length = length.unwrap_or_else(|| {
        u32::try_from(nbits)
            .ok()
            .and_then(|b| 1usize.checked_shl(b))
            .expect("2^nbits - 1 does not fit in usize")
            - 1
    });

    let mut idx = 0;
    let seq = (0..length)
        .map(|_| {
            let out = state[idx];
            state[idx] = taps
                .iter()
                .fold(out, |acc, &tap| acc ^ state[(tap + idx) % nbits]);
            idx = (idx + 1) % nbits;
            out
        })
        .collect();
    // Undo the circular indexing so the next call can start at index zero.
    state.rotate_left(idx);
    (seq, state)
}

/// Remainder with the sign of the divisor, as `numpy.remainder` computes it for `period > 0`.
fn floor_mod(t: f64, period: f64) -> f64 {
    let r = t % period;
    if r < 0.0 { r + period } else { r }
}

/// Periodic sawtooth or triangle wave with period `2*pi` (`scipy.signal.sawtooth`).
///
/// It rises from -1 to 1 over the fraction `width` of each period and falls back over the rest.
/// Every sample is NaN if `width` is outside `[0, 1]`.
pub fn sawtooth_f64(t: &[f64], width: f64) -> Vec<f64> {
    if !(0.0..=1.0).contains(&width) {
        return vec![f64::NAN; t.len()];
    }
    t.iter()
        .map(|&t| {
            let tmod = floor_mod(t, 2.0 * PI);
            if tmod < width * 2.0 * PI {
                tmod / (PI * width) - 1.0
            } else {
                (PI * (width + 1.0) - tmod) / (PI * (1.0 - width))
            }
        })
        .collect()
}

/// Periodic square wave with period `2*pi` (`scipy.signal.square`): `+1` over the fraction
/// `duty` of each period and `-1` over the rest. Every sample is NaN if `duty` is outside `[0, 1]`.
pub fn square_f64(t: &[f64], duty: f64) -> Vec<f64> {
    if !(0.0..=1.0).contains(&duty) {
        return vec![f64::NAN; t.len()];
    }
    t.iter()
        .map(|&t| {
            if floor_mod(t, 2.0 * PI) < duty * 2.0 * PI {
                1.0
            } else {
                -1.0
            }
        })
        .collect()
}

/// Cosine whose instantaneous frequency is the polynomial `poly` (`scipy.signal.sweep_poly`).
/// Coefficients run from the highest power down, and `phi` is a phase offset in degrees.
pub fn sweep_poly_f64(t: &[f64], poly: &[f64], phi: f64) -> Vec<f64> {
    let n = poly.len();
    let integral: Vec<f64> = poly
        .iter()
        .enumerate()
        .map(|(i, &c)| c / (n - i) as f64)
        .chain([0.0])
        .collect();
    let phi = phi * (PI / 180.0);
    t.iter()
        .map(|&t| {
            let cycles = integral.iter().fold(0.0, |acc, &c| acc * t + c);
            (2.0 * PI * cycles + phi).cos()
        })
        .collect()
}

/// Unit impulse of `len` samples (`scipy.signal.unit_impulse`) at `idx`, or at `0` if `None`.
/// SciPy's `idx='mid'` is `Some(len / 2)`.
///
/// # Panics
/// If the impulse position is not below `len`.
pub fn unit_impulse_f64(len: usize, idx: Option<usize>) -> Vec<f64> {
    let mut out = vec![0.0; len];
    out[idx.unwrap_or(0)] = 1.0;
    out
}
