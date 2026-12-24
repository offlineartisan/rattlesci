//! C ABI over `rattle-signal` for the Cython modules in `scipy/_rattle`.
//!
//! Every exported symbol starts with `rsci_` and returns one of the status codes in [`abi`].
//! One file per area; an area's Cython counterpart is `scipy/_rattle/_c_<area>.pyx`.
#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

pub mod abi;
pub mod nd;

pub mod design;
pub mod fft;
pub mod interp1d;
pub mod interpnd;
pub mod ndfilters;
pub mod ndgeom;
pub mod sigconv;
pub mod sigfilt;
