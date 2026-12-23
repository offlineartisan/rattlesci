//! C ABI for the `sigfilt` area. Cython side: `scipy/_rattle/_c_sigfilt.pyx`.

use crate::abi::{OK, guard, slice, slice_mut};

/// Channels filtered per call: the width of the crate's widest interleaved bank.
const BANK: usize = 8;

type Sosfilt<T> = fn(&[[T; 6]], &[T], &mut [T], &mut [T], usize, usize);

/// The crate filters out of place and SciPy in place. Copying one bank at a time through a reused
/// buffer keeps the copy in cache; copying all of `x` first costs more than the filter saves.
unsafe fn sosfilt_in_place<T: Copy>(
    kernel: Sosfilt<T>,
    sos: *const T,
    n_sections: usize,
    x: *mut T,
    zi: *mut T,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    let (sos, x, zi) = unsafe {
        (
            slice(sos.cast::<[T; 6]>(), n_sections),
            slice_mut(x, n_signals * n_samples),
            slice_mut(zi, n_signals * n_sections * 2),
        )
    };
    let mut input = Vec::with_capacity(BANK.min(n_signals) * n_samples);
    for (x, zi) in x
        .chunks_mut(BANK * n_samples)
        .zip(zi.chunks_mut(BANK * n_sections * 2))
    {
        input.clear();
        input.extend_from_slice(x);
        kernel(sos, &input, x, zi, x.len() / n_samples, n_samples);
    }
    OK
}

/// `sos`: `n_sections * 6`. `x`: `n_signals * n_samples`, filtered in place. `zi`:
/// `n_signals * n_sections * 2`, updated in place. All C-contiguous; no length may be zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sosfilt_f64(
    sos: *const f64,
    n_sections: usize,
    x: *mut f64,
    zi: *mut f64,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        let kernel = rattle_signal::sosfilt_f64;
        sosfilt_in_place(kernel, sos, n_sections, x, zi, n_signals, n_samples)
    })
}

/// Single-precision [`rsci_sosfilt_f64`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rsci_sosfilt_f32(
    sos: *const f32,
    n_sections: usize,
    x: *mut f32,
    zi: *mut f32,
    n_signals: usize,
    n_samples: usize,
) -> i32 {
    guard(|| unsafe {
        let kernel = rattle_signal::sosfilt_f32;
        sosfilt_in_place(kernel, sos, n_sections, x, zi, n_signals, n_samples)
    })
}
