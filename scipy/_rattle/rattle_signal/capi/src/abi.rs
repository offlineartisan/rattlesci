//! Status codes, the panic boundary, and raw-pointer-to-slice helpers.

use std::panic::{AssertUnwindSafe, catch_unwind};

/// The call completed and every output was written.
pub const OK: i32 = 0;
/// The arguments are outside what the crate covers. No output was touched; the caller falls back
/// to SciPy's own kernel.
pub const DECLINED: i32 = 1;
/// The kernel panicked. Outputs may be partly written, so the caller must raise, not fall back.
pub const PANICKED: i32 = 2;

/// Runs `f` without letting a panic unwind into C.
pub fn guard(f: impl FnOnce() -> i32) -> i32 {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or(PANICKED)
}

/// Whether no value is NaN or infinite.
///
/// For kernels that also multiply by padding or go through an FFT, where the reach of a NaN is not
/// SciPy's. They decline such input.
pub fn all_finite<T: Copy + Into<f64>>(x: &[T]) -> bool {
    // Fixed blocks without an early exit inside, so that the loop vectorizes.
    x.chunks(1024)
        .all(|block| block.iter().fold(true, |ok, &v| ok & v.into().is_finite()))
}

/// `slice::from_raw_parts` that accepts a null or dangling pointer when `len == 0`.
pub unsafe fn slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

/// `slice::from_raw_parts_mut` that accepts a null or dangling pointer when `len == 0`.
pub unsafe fn slice_mut<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

/// 1 when the library was linked against the proved Rattle AVX2 kernels and this CPU runs them.
#[unsafe(no_mangle)]
pub extern "C" fn rsci_proved_kernels_active() -> i32 {
    i32::from(rattle_signal::RattleSelector::from_env() != rattle_signal::RattleSelector::Rust)
}
