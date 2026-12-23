//! Runtime dispatch between pure Rust and optional proved Rattle AVX2 `.so`.
//!
//! Selector env var (when built with `--features rattle`):
//!   `RATTLE_SIGNAL_RATTLE=rust|sosfilt|lfilter|fir|ndimage|fft|interp|all|opt`
//! When built without `--features rattle`, every entry point calls pure Rust with
//! zero Rattle or Bazel dependency.

use crate::dsp::{
    ConvBoundary, ConvMode, PadType, convolve2d_f32_rust, convolve2d_f64_rust,
    correlate2d_f32_rust, correlate2d_f64_rust, lfilter_f32_rust, lfilter_f64_rust,
    resample_poly_f64_with, sosfilt_f32_rust, sosfilt_f64_rust, sosfiltfilt_f64_with,
    upfirdn_f32_rust, upfirdn_f64_rust,
};
use crate::fft::{
    fft_radix2_bfly_f64_rust, fft_stockham_radix3_group_f64_rust,
    fft_stockham_radix4_group_f64_rust, fft_stockham_radix5_group_f64_rust,
    fft_stockham_radix8_group_f64_rust,
};
use crate::fft_ext::fft_stockham_radix7_group_f64_rust;
use crate::interpolate::{horner_cubic_const_f64_rust, horner_cubic_f64_rust};
use crate::ndimage::{
    cmul_split_f64_rust, correlate1d_sym_f64_rust, fourier_shift_row_f64_rust,
    spline_anticausal_bank4_f64_rust, spline_anticausal_f64_rust, spline_causal_bank4_f64_rust,
    spline_causal_f64_rust, sym_pair_mac_f64_rust, uniform_col_step_f64_rust,
};
use crate::spectral::{
    csd_accum_f64_rust, lombscargle_step_f64_rust, psd_accum_f64_rust, window_mul_f64_rust,
    window_sub_mul_f64_rust,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RattleSelector {
    Rust,
    Sosfilt,
    Lfilter,
    Fir,
    Ndimage,
    Fft,
    Interp,
    Spectral,
    All,
    Opt,
}

impl RattleSelector {
    #[inline]
    pub fn from_env() -> Self {
        #[cfg(not(feature = "rattle"))]
        {
            Self::Rust
        }
        #[cfg(feature = "rattle")]
        {
            static CACHED: std::sync::OnceLock<RattleSelector> = std::sync::OnceLock::new();
            *CACHED.get_or_init(|| {
                // The proved kernels are AVX2 machine code: never enter them on a CPU without it.
                #[cfg(target_arch = "x86_64")]
                if !std::arch::is_x86_feature_detected!("avx2") {
                    return Self::Rust;
                }
                match std::env::var("RATTLE_SIGNAL_RATTLE")
                    .unwrap_or_else(|_| "opt".to_owned())
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "rust" => Self::Rust,
                    "sosfilt" => Self::Sosfilt,
                    "lfilter" => Self::Lfilter,
                    "fir" => Self::Fir,
                    "ndimage" => Self::Ndimage,
                    "fft" => Self::Fft,
                    "interp" => Self::Interp,
                    "spectral" => Self::Spectral,
                    "all" => Self::All,
                    _ => Self::Opt,
                }
            })
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Sosfilt => "rattle:sosfilt",
            Self::Lfilter => "rattle:lfilter",
            Self::Fir => "rattle:fir",
            Self::Ndimage => "rattle:ndimage",
            Self::Fft => "rattle:fft",
            Self::Interp => "rattle:interp",
            Self::Spectral => "rattle:spectral",
            Self::All => "rattle:base",
            Self::Opt => "rattle:opt",
        }
    }
}

pub fn has_rattle_feature() -> bool {
    cfg!(feature = "rattle")
}

#[cfg(feature = "rattle")]
mod ffi {
    unsafe extern "C" {
        pub fn rs_sos_section_f32_base(
            coeffs: *const f32,
            state: *mut f32,
            input: *const f32,
            in_len: usize,
            output: *mut f32,
            out_len: usize,
        );
        pub fn rs_sos_section_f64_base(
            coeffs: *const f64,
            state: *mut f64,
            input: *const f64,
            in_len: usize,
            output: *mut f64,
            out_len: usize,
        );
        pub fn rs_sos_section_f32_opt(
            coeffs: *const f32,
            state: *mut f32,
            input: *const f32,
            in_len: usize,
            output: *mut f32,
            out_len: usize,
        );
        pub fn rs_sos_section_f64_opt(
            coeffs: *const f64,
            state: *mut f64,
            input: *const f64,
            in_len: usize,
            output: *mut f64,
            out_len: usize,
        );
        pub fn rs_sos_section_bank8_f32_opt(
            coeffs: *const f32,
            states: *mut f32,
            input: *const f32,
            n_in: usize,
            output: *mut f32,
            n_out: usize,
        );
        pub fn rs_sos_section_bank4_f64_opt(
            coeffs: *const f64,
            states: *mut f64,
            input: *const f64,
            n_in: usize,
            output: *mut f64,
            n_out: usize,
        );
        pub fn rs_sos_cascade2_f64_opt(
            coeffs: *const f64,
            state: *mut f64,
            input: *const f64,
            in_len: usize,
            output: *mut f64,
            out_len: usize,
        );
        pub fn rs_sos_cascade4_f64_opt(
            coeffs: *const f64,
            state: *mut f64,
            input: *const f64,
            in_len: usize,
            output: *mut f64,
            out_len: usize,
        );
        pub fn rs_sos_cascade2_bank8_f32_opt(
            coeffs: *const f32,
            states: *mut f32,
            input: *const f32,
            n_in: usize,
            output: *mut f32,
            n_out: usize,
        );
        pub fn rs_sos_cascade2_bank4_f64_opt(
            coeffs: *const f64,
            states: *mut f64,
            input: *const f64,
            n_in: usize,
            output: *mut f64,
            n_out: usize,
        );
        pub fn rs_lfilter_biquad_f32_base(
            coeffs: *const f32,
            state: *mut f32,
            input: *const f32,
            in_len: usize,
            output: *mut f32,
            out_len: usize,
        );
        pub fn rs_lfilter_biquad_f64_base(
            coeffs: *const f64,
            state: *mut f64,
            input: *const f64,
            in_len: usize,
            output: *mut f64,
            out_len: usize,
        );
        pub fn rs_lfilter_biquad_f32_opt(
            coeffs: *const f32,
            state: *mut f32,
            input: *const f32,
            in_len: usize,
            output: *mut f32,
            out_len: usize,
        );
        pub fn rs_lfilter_biquad_f64_opt(
            coeffs: *const f64,
            state: *mut f64,
            input: *const f64,
            in_len: usize,
            output: *mut f64,
            out_len: usize,
        );
        pub fn rs_lfilter_biquad_bank8_f32_opt(
            coeffs: *const f32,
            states: *mut f32,
            input: *const f32,
            n_in: usize,
            output: *mut f32,
            n_out: usize,
        );
        pub fn rs_lfilter_biquad_bank4_f64_opt(
            coeffs: *const f64,
            states: *mut f64,
            input: *const f64,
            n_in: usize,
            output: *mut f64,
            n_out: usize,
        );
        pub fn rs_fir_row_accum_f32_base(
            x: *const f32,
            x_len: usize,
            h: *const f32,
            h_len: usize,
            out: *mut f32,
            out_len: usize,
        );
        pub fn rs_fir_row_accum_f64_base(
            x: *const f64,
            x_len: usize,
            h: *const f64,
            h_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_fir_row_accum_f32_opt(
            x: *const f32,
            x_len: usize,
            h: *const f32,
            h_len: usize,
            out: *mut f32,
            out_len: usize,
        );
        pub fn rs_fir_row_accum_f64_opt(
            x: *const f64,
            x_len: usize,
            h: *const f64,
            h_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_cmul_split_f64_base(
            ar: *const f64,
            ar_len: usize,
            ai: *const f64,
            ai_len: usize,
            br: *const f64,
            br_len: usize,
            bi: *const f64,
            bi_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
        );
        pub fn rs_cmul_split_f64_opt(
            ar: *const f64,
            ar_len: usize,
            ai: *const f64,
            ai_len: usize,
            br: *const f64,
            br_len: usize,
            bi: *const f64,
            bi_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
        );
        pub fn rs_fft_radix2_bfly_f64_base(
            ur: *mut f64,
            ur_len: usize,
            ui: *mut f64,
            ui_len: usize,
            vr: *mut f64,
            vr_len: usize,
            vi: *mut f64,
            vi_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
        );
        pub fn rs_fft_radix2_bfly_f64_opt(
            ur: *mut f64,
            ur_len: usize,
            ui: *mut f64,
            ui_len: usize,
            vr: *mut f64,
            vr_len: usize,
            vi: *mut f64,
            vi_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
        );
        pub fn rs_correlate1d_sym_f64_base(
            x: *const f64,
            x_len: usize,
            w_center: f64,
            w_half: *const f64,
            w_half_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_correlate1d_sym_f64_opt(
            x: *const f64,
            x_len: usize,
            w_center: f64,
            w_half: *const f64,
            w_half_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_spline_causal_f64_base(pole: f64, data: *mut f64, data_len: usize);
        pub fn rs_spline_anticausal_f64_base(pole: f64, data: *mut f64, data_len: usize);
        pub fn rs_spline_causal_bank4_f64_opt(pole: f64, data: *mut [f64; 4], data_len: usize);
        pub fn rs_spline_anticausal_bank4_f64_opt(pole: f64, data: *mut [f64; 4], data_len: usize);
        pub fn rs_horner_cubic_f64_base(
            c0: *const f64,
            c0_len: usize,
            c1: *const f64,
            c1_len: usize,
            c2: *const f64,
            c2_len: usize,
            c3: *const f64,
            c3_len: usize,
            t: *const f64,
            t_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_horner_cubic_f64_opt(
            c0: *const f64,
            c0_len: usize,
            c1: *const f64,
            c1_len: usize,
            c2: *const f64,
            c2_len: usize,
            c3: *const f64,
            c3_len: usize,
            t: *const f64,
            t_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_fft_stockham_radix4_group_f64_base(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m: usize,
            qm: usize,
            s: f64,
            ns: f64,
        );
        pub fn rs_fft_stockham_radix4_group_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m4: usize,
            qm: usize,
            s: f64,
            ns: f64,
        );
        pub fn rs_fft_stockham_radix8_group_f64_base(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m: usize,
            qm: usize,
            s: f64,
            ns: f64,
            c8: f64,
        );
        pub fn rs_fft_stockham_radix8_group_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m4: usize,
            qm: usize,
            s: f64,
            ns: f64,
            c8: f64,
        );
        pub fn rs_fft_stockham_radix8_m1_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            q4: usize,
            s: f64,
            ns: f64,
            c8: f64,
        );
        pub fn rs_sos_cascade2_bank4x2_f64_opt(
            coeffs: *const f64,
            states_a: *mut f64,
            states_b: *mut f64,
            in_a: *const f64,
            in_a_len: usize,
            in_b: *const f64,
            in_b_len: usize,
            out_a: *mut f64,
            out_a_len: usize,
            out_b: *mut f64,
            out_b_len: usize,
        );
        pub fn rs_sos_cascade2_bank8x2_f32_opt(
            coeffs: *const f32,
            states_a: *mut f32,
            states_b: *mut f32,
            in_a: *const f32,
            in_a_len: usize,
            in_b: *const f32,
            in_b_len: usize,
            out_a: *mut f32,
            out_a_len: usize,
            out_b: *mut f32,
            out_b_len: usize,
        );
        pub fn rs_lfilter_biquad_bank4x4_f64_opt(
            coeffs: *const f64,
            st0: *mut f64,
            st1: *mut f64,
            st2: *mut f64,
            st3: *mut f64,
            in0: *const f64,
            in0_len: usize,
            in1: *const f64,
            in1_len: usize,
            in2: *const f64,
            in2_len: usize,
            in3: *const f64,
            in3_len: usize,
            out0: *mut f64,
            out0_len: usize,
            out1: *mut f64,
            out1_len: usize,
            out2: *mut f64,
            out2_len: usize,
            out3: *mut f64,
            out3_len: usize,
        );
        pub fn rs_lfilter_biquad_bank8x4_f32_opt(
            coeffs: *const f32,
            st0: *mut f32,
            st1: *mut f32,
            st2: *mut f32,
            st3: *mut f32,
            in0: *const f32,
            in0_len: usize,
            in1: *const f32,
            in1_len: usize,
            in2: *const f32,
            in2_len: usize,
            in3: *const f32,
            in3_len: usize,
            out0: *mut f32,
            out0_len: usize,
            out1: *mut f32,
            out1_len: usize,
            out2: *mut f32,
            out2_len: usize,
            out3: *mut f32,
            out3_len: usize,
        );
        pub fn rs_spline_causal_bank4x4_f64_opt(
            pole: f64,
            d0: *mut [f64; 4],
            d0_len: usize,
            d1: *mut [f64; 4],
            d1_len: usize,
            d2: *mut [f64; 4],
            d2_len: usize,
            d3: *mut [f64; 4],
            d3_len: usize,
        );
        pub fn rs_spline_anticausal_bank4x4_f64_opt(
            pole: f64,
            d0: *mut [f64; 4],
            d0_len: usize,
            d1: *mut [f64; 4],
            d1_len: usize,
            d2: *mut [f64; 4],
            d2_len: usize,
            d3: *mut [f64; 4],
            d3_len: usize,
        );
        pub fn rs_sym_pair_mac_f64_opt(
            a: *const f64,
            a_len: usize,
            b: *const f64,
            b_len: usize,
            w: f64,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_uniform_col_step_f64_opt(
            acc: *mut f64,
            acc_len: usize,
            add_row: *const f64,
            add_row_len: usize,
            sub_row: *const f64,
            sub_row_len: usize,
            inv_size: f64,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_fourier_shift_row_f64_opt(
            re: *const f64,
            re_len: usize,
            im: *const f64,
            im_len: usize,
            cos_c: *const f64,
            cos_c_len: usize,
            sin_c: *const f64,
            sin_c_len: usize,
            cr: f64,
            sr: f64,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
        );
        pub fn rs_horner_cubic_const_f64_opt(
            c0: f64,
            c1: f64,
            c2: f64,
            c3: f64,
            x0: f64,
            xq: *const f64,
            xq_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_window_mul_f64_opt(
            x: *const f64,
            x_len: usize,
            w: *const f64,
            w_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_window_sub_mul_f64_opt(
            x: *const f64,
            x_len: usize,
            mean: f64,
            w: *const f64,
            w_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_psd_accum_f64_opt(
            re: *const f64,
            re_len: usize,
            im: *const f64,
            im_len: usize,
            acc: *mut f64,
            acc_len: usize,
        );
        pub fn rs_csd_accum_f64_opt(
            xr: *const f64,
            xr_len: usize,
            xi: *const f64,
            xi_len: usize,
            yr: *const f64,
            yr_len: usize,
            yi: *const f64,
            yi_len: usize,
            acc_r: *mut f64,
            acc_r_len: usize,
            acc_i: *mut f64,
            acc_i_len: usize,
        );
        pub fn rs_lombscargle_step_f64_opt(
            y: *const [f64; 4],
            y_len: usize,
            c_in: *const [f64; 4],
            c_in_len: usize,
            s_in: *const [f64; 4],
            s_in_len: usize,
            dc: *const [f64; 4],
            dc_len: usize,
            ds: *const [f64; 4],
            ds_len: usize,
            c_out: *mut [f64; 4],
            c_out_len: usize,
            s_out: *mut [f64; 4],
            s_out_len: usize,
            acc: *mut [f64; 4],
        );
        pub fn rs_fft_stockham_radix3_group_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m4: usize,
            qm: usize,
            c3: f64,
            s3: f64,
            ns3: f64,
        );
        pub fn rs_fft_stockham_radix5_group_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m4: usize,
            qm: usize,
            c51: f64,
            c52: f64,
            s51: f64,
            ns51: f64,
            s52: f64,
            ns52: f64,
        );
        pub fn rs_add_slice_f64_opt(x: *const f64, x_len: usize, out: *mut f64, out_len: usize);
        pub fn rs_sub_slice_f64_opt(
            a: *const f64,
            a_len: usize,
            b: *const f64,
            b_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_scale_complex_real_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            s: *const f64,
            s_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
        );
        pub fn rs_correlate1d_antisym_f64_opt(
            x: *const f64,
            x_len: usize,
            w_half: *const f64,
            w_half_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_gradmag_sq_accum_f64_opt(
            g: *const f64,
            g_len: usize,
            acc: *mut f64,
            acc_len: usize,
        );
        pub fn rs_horner_complex_step_f64_opt(
            ar: *mut f64,
            ar_len: usize,
            ai: *mut f64,
            ai_len: usize,
            zr: *const f64,
            zr_len: usize,
            zi: *const f64,
            zi_len: usize,
            cr: f64,
            ci: f64,
        );
        pub fn rs_fft_stockham_radix7_group_f64_opt(
            in_r: *const f64,
            in_r_len: usize,
            in_i: *const f64,
            in_i_len: usize,
            out_r: *mut f64,
            out_r_len: usize,
            out_i: *mut f64,
            out_i_len: usize,
            wr: *const f64,
            wr_len: usize,
            wi: *const f64,
            wi_len: usize,
            m4: usize,
            qm: usize,
            c71: f64,
            c72: f64,
            c73: f64,
            s71: f64,
            ns71: f64,
            s72: f64,
            ns72: f64,
            s73: f64,
            ns73: f64,
        );
        pub fn rs_window_accum_f64_opt(
            x: *const f64,
            x_len: usize,
            w: *const f64,
            w_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_poly_root_mul_step_f64_opt(
            ar: *mut f64,
            ar_len: usize,
            ai: *mut f64,
            ai_len: usize,
            zr: *const f64,
            zr_len: usize,
            zi: *const f64,
            zi_len: usize,
            rr: f64,
            ri: f64,
        );
        pub fn rs_min_slice_f64_opt(
            a: *const f64,
            a_len: usize,
            b: *const f64,
            b_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_max_slice_f64_opt(
            a: *const f64,
            a_len: usize,
            b: *const f64,
            b_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_trilinear_interp_f64_opt(
            v000: *const f64,
            v000_len: usize,
            v001: *const f64,
            v001_len: usize,
            v010: *const f64,
            v010_len: usize,
            v011: *const f64,
            v011_len: usize,
            v100: *const f64,
            v100_len: usize,
            v101: *const f64,
            v101_len: usize,
            v110: *const f64,
            v110_len: usize,
            v111: *const f64,
            v111_len: usize,
            tx: *const f64,
            tx_len: usize,
            ty: *const f64,
            ty_len: usize,
            tz: *const f64,
            tz_len: usize,
            out: *mut f64,
            out_len: usize,
        );
        pub fn rs_sqdist_accum_f64_opt(
            x: *const f64,
            x_len: usize,
            c: f64,
            acc: *mut f64,
            acc_len: usize,
        );
    }
}

#[cfg(feature = "rattle")]
const TILE_1CH: usize = 512;
#[cfg(feature = "rattle")]
const TILE_SOS: usize = 120;
#[cfg(feature = "rattle")]
const TILE_BANK: usize = 120;

#[cfg(feature = "rattle")]
fn sosfilt_1ch_f64_rattle(
    sos: &[[f64; 6]],
    x: &[f64],
    out: &mut [f64],
    zi: &mut [f64],
    use_opt: bool,
) {
    let n_sections = sos.len();
    let n_samples = x.len();
    if n_samples == 0 || n_sections == 0 {
        if n_samples > 0 {
            out.copy_from_slice(x);
        }
        return;
    }
    let mut c_flat = Vec::with_capacity(n_sections * 5);
    for s in sos {
        c_flat.extend_from_slice(&[s[0], s[1], s[2], s[4], s[5]]);
    }
    if use_opt {
        if n_sections == 4 {
            unsafe {
                ffi::rs_sos_cascade4_f64_opt(
                    c_flat.as_ptr(),
                    zi.as_mut_ptr(),
                    x.as_ptr(),
                    n_samples,
                    out.as_mut_ptr(),
                    n_samples,
                );
            }
            return;
        }
        if n_sections == 2 {
            unsafe {
                ffi::rs_sos_cascade2_f64_opt(
                    c_flat.as_ptr(),
                    zi.as_mut_ptr(),
                    x.as_ptr(),
                    n_samples,
                    out.as_mut_ptr(),
                    n_samples,
                );
            }
            return;
        }
        if n_sections == 1 {
            unsafe {
                ffi::rs_sos_section_f64_opt(
                    c_flat.as_ptr(),
                    zi.as_mut_ptr(),
                    x.as_ptr(),
                    n_samples,
                    out.as_mut_ptr(),
                    n_samples,
                );
            }
            return;
        }
    } else if n_sections == 1 {
        unsafe {
            ffi::rs_sos_section_f64_base(
                c_flat.as_ptr(),
                zi.as_mut_ptr(),
                x.as_ptr(),
                n_samples,
                out.as_mut_ptr(),
                n_samples,
            );
        }
        return;
    }

    let mut buf_a = [0.0_f64; TILE_1CH];
    let mut buf_b = [0.0_f64; TILE_1CH];
    let mut t = 0usize;
    while t < n_samples {
        let len = (n_samples - t).min(TILE_1CH);
        let mut s = 0usize;
        let mut ping = false;
        let mut first = true;
        while s < n_sections {
            let rem = n_sections - s;
            let step = if !use_opt {
                1
            } else if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            let is_last = s + step == n_sections;
            let src_ptr = if first {
                x[t..].as_ptr()
            } else if ping {
                buf_a.as_ptr()
            } else {
                buf_b.as_ptr()
            };
            let dst_ptr = if is_last {
                out[t..].as_mut_ptr()
            } else if ping {
                buf_b.as_mut_ptr()
            } else {
                buf_a.as_mut_ptr()
            };
            unsafe {
                match (use_opt, step) {
                    (false, _) => ffi::rs_sos_section_f64_base(
                        c_flat[s * 5..].as_ptr(),
                        zi[s * 2..].as_mut_ptr(),
                        src_ptr,
                        len,
                        dst_ptr,
                        len,
                    ),
                    (true, 4) => ffi::rs_sos_cascade4_f64_opt(
                        c_flat[s * 5..].as_ptr(),
                        zi[s * 2..].as_mut_ptr(),
                        src_ptr,
                        len,
                        dst_ptr,
                        len,
                    ),
                    (true, 2) => ffi::rs_sos_cascade2_f64_opt(
                        c_flat[s * 5..].as_ptr(),
                        zi[s * 2..].as_mut_ptr(),
                        src_ptr,
                        len,
                        dst_ptr,
                        len,
                    ),
                    _ => ffi::rs_sos_section_f64_opt(
                        c_flat[s * 5..].as_ptr(),
                        zi[s * 2..].as_mut_ptr(),
                        src_ptr,
                        len,
                        dst_ptr,
                        len,
                    ),
                }
            }
            first = false;
            ping = !ping;
            s += step;
        }
        t += len;
    }
}

#[cfg(feature = "rattle")]
fn sosfilt_f64_rattle(
    sos: &[[f64; 6]],
    x: &[f64],
    out: &mut [f64],
    zi: &mut [f64],
    n_signals: usize,
    n_samples: usize,
    use_opt: bool,
) {
    let n_sections = sos.len();
    if n_signals == 0 || n_samples == 0 {
        return;
    }
    if n_sections == 0 {
        out[..n_signals * n_samples].copy_from_slice(&x[..n_signals * n_samples]);
        return;
    }
    let mut sig = 0usize;
    if use_opt && sig + 4 <= n_signals {
        let mut sec_coeffs = Vec::with_capacity(n_sections * 5);
        for s in sos {
            sec_coeffs.extend_from_slice(&[s[0], s[1], s[2], s[4], s[5]]);
        }
        let mut last_coeffs = [0.0_f64; 20];
        if n_sections % 2 == 1 {
            let last = n_sections - 1;
            for ch in 0..4 {
                last_coeffs[ch] = sec_coeffs[last * 5];
                last_coeffs[4 + ch] = sec_coeffs[last * 5 + 1];
                last_coeffs[8 + ch] = sec_coeffs[last * 5 + 2];
                last_coeffs[12 + ch] = sec_coeffs[last * 5 + 3];
                last_coeffs[16 + ch] = sec_coeffs[last * 5 + 4];
            }
        }
        let mut sec_states_a = vec![0.0_f64; n_sections * 8];
        let mut sec_states_b = vec![0.0_f64; n_sections * 8];
        let mut tile_a0 = [0.0_f64; TILE_SOS * 4];
        let mut tile_b0 = [0.0_f64; TILE_SOS * 4];
        let mut tile_a1 = [0.0_f64; TILE_SOS * 4];
        let mut tile_b1 = [0.0_f64; TILE_SOS * 4];

        // Dual-stream 8-channel path (4 concurrent feedback chains hide Zen 4 12c latency).
        while sig + 8 <= n_signals {
            for s in 0..n_sections {
                for ch in 0..4 {
                    sec_states_a[s * 8 + ch] = zi[((sig + ch) * n_sections + s) * 2];
                    sec_states_a[s * 8 + 4 + ch] = zi[((sig + ch) * n_sections + s) * 2 + 1];
                    sec_states_b[s * 8 + ch] = zi[((sig + 4 + ch) * n_sections + s) * 2];
                    sec_states_b[s * 8 + 4 + ch] = zi[((sig + 4 + ch) * n_sections + s) * 2 + 1];
                }
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_SOS);
                let (x0, x1, x2, x3) = (
                    &x[(sig) * n_samples + t..(sig) * n_samples + t + len],
                    &x[(sig + 1) * n_samples + t..(sig + 1) * n_samples + t + len],
                    &x[(sig + 2) * n_samples + t..(sig + 2) * n_samples + t + len],
                    &x[(sig + 3) * n_samples + t..(sig + 3) * n_samples + t + len],
                );
                for k in 0..len {
                    tile_a0[k * 4] = x0[k];
                    tile_a0[k * 4 + 1] = x1[k];
                    tile_a0[k * 4 + 2] = x2[k];
                    tile_a0[k * 4 + 3] = x3[k];
                }
                let (x4, x5, x6, x7) = (
                    &x[(sig + 4) * n_samples + t..(sig + 4) * n_samples + t + len],
                    &x[(sig + 5) * n_samples + t..(sig + 5) * n_samples + t + len],
                    &x[(sig + 6) * n_samples + t..(sig + 6) * n_samples + t + len],
                    &x[(sig + 7) * n_samples + t..(sig + 7) * n_samples + t + len],
                );
                for k in 0..len {
                    tile_a1[k * 4] = x4[k];
                    tile_a1[k * 4 + 1] = x5[k];
                    tile_a1[k * 4 + 2] = x6[k];
                    tile_a1[k * 4 + 3] = x7[k];
                }
                let mut src_is_a = true;
                let mut s = 0usize;
                while s + 2 <= n_sections {
                    let (sa0, da0, sa1, da1) = if src_is_a {
                        (
                            tile_a0.as_ptr(),
                            tile_b0.as_mut_ptr(),
                            tile_a1.as_ptr(),
                            tile_b1.as_mut_ptr(),
                        )
                    } else {
                        (
                            tile_b0.as_ptr(),
                            tile_a0.as_mut_ptr(),
                            tile_b1.as_ptr(),
                            tile_a1.as_mut_ptr(),
                        )
                    };
                    unsafe {
                        ffi::rs_sos_cascade2_bank4x2_f64_opt(
                            sec_coeffs[s * 5..].as_ptr(),
                            sec_states_a[s * 8..].as_mut_ptr(),
                            sec_states_b[s * 8..].as_mut_ptr(),
                            sa0,
                            len,
                            sa1,
                            len,
                            da0,
                            len,
                            da1,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                    s += 2;
                }
                if s < n_sections {
                    let (sa0, da0, sa1, da1) = if src_is_a {
                        (
                            tile_a0.as_ptr(),
                            tile_b0.as_mut_ptr(),
                            tile_a1.as_ptr(),
                            tile_b1.as_mut_ptr(),
                        )
                    } else {
                        (
                            tile_b0.as_ptr(),
                            tile_a0.as_mut_ptr(),
                            tile_b1.as_ptr(),
                            tile_a1.as_mut_ptr(),
                        )
                    };
                    unsafe {
                        ffi::rs_sos_section_bank4_f64_opt(
                            last_coeffs.as_ptr(),
                            sec_states_a[s * 8..].as_mut_ptr(),
                            sa0,
                            len,
                            da0,
                            len,
                        );
                        ffi::rs_sos_section_bank4_f64_opt(
                            last_coeffs.as_ptr(),
                            sec_states_b[s * 8..].as_mut_ptr(),
                            sa1,
                            len,
                            da1,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                }
                let (res0, res1) = if src_is_a {
                    (&tile_a0, &tile_a1)
                } else {
                    (&tile_b0, &tile_b1)
                };
                for (b_idx, res) in [res0, res1].iter().enumerate() {
                    for ch in 0..4 {
                        let dst = &mut out[(sig + b_idx * 4 + ch) * n_samples + t
                            ..(sig + b_idx * 4 + ch) * n_samples + t + len];
                        for k in 0..len {
                            dst[k] = res[k * 4 + ch];
                        }
                    }
                }
                t += len;
            }
            for s in 0..n_sections {
                for ch in 0..4 {
                    zi[((sig + ch) * n_sections + s) * 2] = sec_states_a[s * 8 + ch];
                    zi[((sig + ch) * n_sections + s) * 2 + 1] = sec_states_a[s * 8 + 4 + ch];
                    zi[((sig + 4 + ch) * n_sections + s) * 2] = sec_states_b[s * 8 + ch];
                    zi[((sig + 4 + ch) * n_sections + s) * 2 + 1] = sec_states_b[s * 8 + 4 + ch];
                }
            }
            sig += 8;
        }

        let sec_states = &mut sec_states_a;
        let tile_a = &mut tile_a0;
        let tile_b = &mut tile_b0;

        while sig + 4 <= n_signals {
            for s in 0..n_sections {
                for ch in 0..4 {
                    sec_states[s * 8 + ch] = zi[((sig + ch) * n_sections + s) * 2];
                    sec_states[s * 8 + 4 + ch] = zi[((sig + ch) * n_sections + s) * 2 + 1];
                }
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_SOS);
                for k in 0..len {
                    tile_a[k * 4] = x[(sig) * n_samples + t + k];
                    tile_a[k * 4 + 1] = x[(sig + 1) * n_samples + t + k];
                    tile_a[k * 4 + 2] = x[(sig + 2) * n_samples + t + k];
                    tile_a[k * 4 + 3] = x[(sig + 3) * n_samples + t + k];
                }
                let mut src_is_a = true;
                let mut s = 0usize;
                while s + 2 <= n_sections {
                    let (src_ptr, dst_ptr) = if src_is_a {
                        (tile_a.as_ptr(), tile_b.as_mut_ptr())
                    } else {
                        (tile_b.as_ptr(), tile_a.as_mut_ptr())
                    };
                    unsafe {
                        ffi::rs_sos_cascade2_bank4_f64_opt(
                            sec_coeffs[s * 5..].as_ptr(),
                            sec_states[s * 8..].as_mut_ptr(),
                            src_ptr,
                            len,
                            dst_ptr,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                    s += 2;
                }
                if s < n_sections {
                    let (src_ptr, dst_ptr) = if src_is_a {
                        (tile_a.as_ptr(), tile_b.as_mut_ptr())
                    } else {
                        (tile_b.as_ptr(), tile_a.as_mut_ptr())
                    };
                    unsafe {
                        ffi::rs_sos_section_bank4_f64_opt(
                            last_coeffs.as_ptr(),
                            sec_states[s * 8..].as_mut_ptr(),
                            src_ptr,
                            len,
                            dst_ptr,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                }
                let res = if src_is_a { &tile_a } else { &tile_b };
                for k in 0..len {
                    out[(sig) * n_samples + t + k] = res[k * 4];
                    out[(sig + 1) * n_samples + t + k] = res[k * 4 + 1];
                    out[(sig + 2) * n_samples + t + k] = res[k * 4 + 2];
                    out[(sig + 3) * n_samples + t + k] = res[k * 4 + 3];
                }
                t += len;
            }
            for s in 0..n_sections {
                for ch in 0..4 {
                    zi[((sig + ch) * n_sections + s) * 2] = sec_states[s * 8 + ch];
                    zi[((sig + ch) * n_sections + s) * 2 + 1] = sec_states[s * 8 + 4 + ch];
                }
            }
            sig += 4;
        }
    }
    while sig < n_signals {
        sosfilt_1ch_f64_rattle(
            sos,
            &x[sig * n_samples..(sig + 1) * n_samples],
            &mut out[sig * n_samples..(sig + 1) * n_samples],
            &mut zi[sig * n_sections * 2..(sig + 1) * n_sections * 2],
            use_opt,
        );
        sig += 1;
    }
}

#[cfg(feature = "rattle")]
fn sosfilt_f32_rattle(
    sos: &[[f32; 6]],
    x: &[f32],
    out: &mut [f32],
    zi: &mut [f32],
    n_signals: usize,
    n_samples: usize,
    use_opt: bool,
) {
    let n_sections = sos.len();
    if n_signals == 0 || n_samples == 0 {
        return;
    }
    if n_sections == 0 {
        out[..n_signals * n_samples].copy_from_slice(&x[..n_signals * n_samples]);
        return;
    }
    let mut sig = 0usize;
    if use_opt && sig + 8 <= n_signals {
        let mut sec_coeffs = Vec::with_capacity(n_sections * 5);
        for s in sos {
            sec_coeffs.extend_from_slice(&[s[0], s[1], s[2], s[4], s[5]]);
        }
        let mut last_coeffs = [0.0_f32; 40];
        if n_sections % 2 == 1 {
            let last = n_sections - 1;
            for ch in 0..8 {
                last_coeffs[ch] = sec_coeffs[last * 5];
                last_coeffs[8 + ch] = sec_coeffs[last * 5 + 1];
                last_coeffs[16 + ch] = sec_coeffs[last * 5 + 2];
                last_coeffs[24 + ch] = sec_coeffs[last * 5 + 3];
                last_coeffs[32 + ch] = sec_coeffs[last * 5 + 4];
            }
        }
        let mut sec_states_a = vec![0.0_f32; n_sections * 16];
        let mut sec_states_b = vec![0.0_f32; n_sections * 16];
        let mut tile_a0 = [0.0_f32; TILE_SOS * 8];
        let mut tile_b0 = [0.0_f32; TILE_SOS * 8];
        let mut tile_a1 = [0.0_f32; TILE_SOS * 8];
        let mut tile_b1 = [0.0_f32; TILE_SOS * 8];

        // Dual-stream 16-channel path (4 concurrent feedback chains hide Zen 4 12c latency).
        while sig + 16 <= n_signals {
            for s in 0..n_sections {
                for ch in 0..8 {
                    sec_states_a[s * 16 + ch] = zi[((sig + ch) * n_sections + s) * 2];
                    sec_states_a[s * 16 + 8 + ch] = zi[((sig + ch) * n_sections + s) * 2 + 1];
                    sec_states_b[s * 16 + ch] = zi[((sig + 8 + ch) * n_sections + s) * 2];
                    sec_states_b[s * 16 + 8 + ch] = zi[((sig + 8 + ch) * n_sections + s) * 2 + 1];
                }
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_SOS);
                for ch in 0..8 {
                    let s0 = &x[(sig + ch) * n_samples + t..(sig + ch) * n_samples + t + len];
                    for k in 0..len {
                        tile_a0[k * 8 + ch] = s0[k];
                    }
                }
                for ch in 0..8 {
                    let s1 =
                        &x[(sig + 8 + ch) * n_samples + t..(sig + 8 + ch) * n_samples + t + len];
                    for k in 0..len {
                        tile_a1[k * 8 + ch] = s1[k];
                    }
                }
                let mut src_is_a = true;
                let mut s = 0usize;
                while s + 2 <= n_sections {
                    let (sa0, da0, sa1, da1) = if src_is_a {
                        (
                            tile_a0.as_ptr(),
                            tile_b0.as_mut_ptr(),
                            tile_a1.as_ptr(),
                            tile_b1.as_mut_ptr(),
                        )
                    } else {
                        (
                            tile_b0.as_ptr(),
                            tile_a0.as_mut_ptr(),
                            tile_b1.as_ptr(),
                            tile_a1.as_mut_ptr(),
                        )
                    };
                    unsafe {
                        ffi::rs_sos_cascade2_bank8x2_f32_opt(
                            sec_coeffs[s * 5..].as_ptr(),
                            sec_states_a[s * 16..].as_mut_ptr(),
                            sec_states_b[s * 16..].as_mut_ptr(),
                            sa0,
                            len,
                            sa1,
                            len,
                            da0,
                            len,
                            da1,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                    s += 2;
                }
                if s < n_sections {
                    let (sa0, da0, sa1, da1) = if src_is_a {
                        (
                            tile_a0.as_ptr(),
                            tile_b0.as_mut_ptr(),
                            tile_a1.as_ptr(),
                            tile_b1.as_mut_ptr(),
                        )
                    } else {
                        (
                            tile_b0.as_ptr(),
                            tile_a0.as_mut_ptr(),
                            tile_b1.as_ptr(),
                            tile_a1.as_mut_ptr(),
                        )
                    };
                    unsafe {
                        ffi::rs_sos_section_bank8_f32_opt(
                            last_coeffs.as_ptr(),
                            sec_states_a[s * 16..].as_mut_ptr(),
                            sa0,
                            len,
                            da0,
                            len,
                        );
                        ffi::rs_sos_section_bank8_f32_opt(
                            last_coeffs.as_ptr(),
                            sec_states_b[s * 16..].as_mut_ptr(),
                            sa1,
                            len,
                            da1,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                }
                let (res0, res1) = if src_is_a {
                    (&tile_a0, &tile_a1)
                } else {
                    (&tile_b0, &tile_b1)
                };
                for (b_idx, res) in [res0, res1].iter().enumerate() {
                    for ch in 0..8 {
                        let dst = &mut out[(sig + b_idx * 8 + ch) * n_samples + t
                            ..(sig + b_idx * 8 + ch) * n_samples + t + len];
                        for k in 0..len {
                            dst[k] = res[k * 8 + ch];
                        }
                    }
                }
                t += len;
            }
            for s in 0..n_sections {
                for ch in 0..8 {
                    zi[((sig + ch) * n_sections + s) * 2] = sec_states_a[s * 16 + ch];
                    zi[((sig + ch) * n_sections + s) * 2 + 1] = sec_states_a[s * 16 + 8 + ch];
                    zi[((sig + 8 + ch) * n_sections + s) * 2] = sec_states_b[s * 16 + ch];
                    zi[((sig + 8 + ch) * n_sections + s) * 2 + 1] = sec_states_b[s * 16 + 8 + ch];
                }
            }
            sig += 16;
        }

        let sec_states = &mut sec_states_a;
        let tile_a = &mut tile_a0;
        let tile_b = &mut tile_b0;

        while sig + 8 <= n_signals {
            for s in 0..n_sections {
                for ch in 0..8 {
                    sec_states[s * 16 + ch] = zi[((sig + ch) * n_sections + s) * 2];
                    sec_states[s * 16 + 8 + ch] = zi[((sig + ch) * n_sections + s) * 2 + 1];
                }
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_SOS);
                for k in 0..len {
                    for ch in 0..8 {
                        tile_a[k * 8 + ch] = x[(sig + ch) * n_samples + t + k];
                    }
                }
                let mut src_is_a = true;
                let mut s = 0usize;
                while s + 2 <= n_sections {
                    let (src_ptr, dst_ptr) = if src_is_a {
                        (tile_a.as_ptr(), tile_b.as_mut_ptr())
                    } else {
                        (tile_b.as_ptr(), tile_a.as_mut_ptr())
                    };
                    unsafe {
                        ffi::rs_sos_cascade2_bank8_f32_opt(
                            sec_coeffs[s * 5..].as_ptr(),
                            sec_states[s * 16..].as_mut_ptr(),
                            src_ptr,
                            len,
                            dst_ptr,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                    s += 2;
                }
                if s < n_sections {
                    let (src_ptr, dst_ptr) = if src_is_a {
                        (tile_a.as_ptr(), tile_b.as_mut_ptr())
                    } else {
                        (tile_b.as_ptr(), tile_a.as_mut_ptr())
                    };
                    unsafe {
                        ffi::rs_sos_section_bank8_f32_opt(
                            last_coeffs.as_ptr(),
                            sec_states[s * 16..].as_mut_ptr(),
                            src_ptr,
                            len,
                            dst_ptr,
                            len,
                        );
                    }
                    src_is_a = !src_is_a;
                }
                let res = if src_is_a { &tile_a } else { &tile_b };
                for k in 0..len {
                    for ch in 0..8 {
                        out[(sig + ch) * n_samples + t + k] = res[k * 8 + ch];
                    }
                }
                t += len;
            }
            for s in 0..n_sections {
                for ch in 0..8 {
                    zi[((sig + ch) * n_sections + s) * 2] = sec_states[s * 16 + ch];
                    zi[((sig + ch) * n_sections + s) * 2 + 1] = sec_states[s * 16 + 8 + ch];
                }
            }
            sig += 8;
        }
    }
    let mut buf_a = [0.0_f32; TILE_1CH];
    let mut buf_b = [0.0_f32; TILE_1CH];
    while sig < n_signals {
        let xs = &x[sig * n_samples..(sig + 1) * n_samples];
        let ys = &mut out[sig * n_samples..(sig + 1) * n_samples];
        let zs = &mut zi[sig * n_sections * 2..(sig + 1) * n_sections * 2];
        let mut t = 0usize;
        while t < n_samples {
            let len = (n_samples - t).min(TILE_1CH);
            for s in 0..n_sections {
                let c = [sos[s][0], sos[s][1], sos[s][2], sos[s][4], sos[s][5]];
                let src_ptr = if s == 0 {
                    xs[t..].as_ptr()
                } else if s % 2 == 1 {
                    buf_a.as_ptr()
                } else {
                    buf_b.as_ptr()
                };
                let dst_ptr = if s + 1 == n_sections {
                    ys[t..].as_mut_ptr()
                } else if s % 2 == 0 {
                    buf_a.as_mut_ptr()
                } else {
                    buf_b.as_mut_ptr()
                };
                unsafe {
                    if use_opt {
                        ffi::rs_sos_section_f32_opt(
                            c.as_ptr(),
                            zs[s * 2..].as_mut_ptr(),
                            src_ptr,
                            len,
                            dst_ptr,
                            len,
                        );
                    } else {
                        ffi::rs_sos_section_f32_base(
                            c.as_ptr(),
                            zs[s * 2..].as_mut_ptr(),
                            src_ptr,
                            len,
                            dst_ptr,
                            len,
                        );
                    }
                }
            }
            t += len;
        }
        sig += 1;
    }
}

#[cfg(feature = "rattle")]
#[allow(clippy::too_many_arguments)]
fn lfilter_f64_rattle(
    b_in: &[f64],
    a_in: &[f64],
    x: &[f64],
    out: &mut [f64],
    z: &mut [f64],
    n_signals: usize,
    n_samples: usize,
    use_opt: bool,
) {
    let len_b = b_in.len().max(a_in.len());
    if len_b != 3 || n_signals == 0 || n_samples == 0 {
        lfilter_f64_rust(b_in, a_in, x, out, z, n_signals, n_samples);
        return;
    }
    let a0 = a_in[0];
    let b0 = b_in.first().copied().unwrap_or(0.0) / a0;
    let b1 = b_in.get(1).copied().unwrap_or(0.0) / a0;
    let b2 = b_in.get(2).copied().unwrap_or(0.0) / a0;
    let a1 = a_in.get(1).copied().unwrap_or(0.0) / a0;
    let a2 = a_in.get(2).copied().unwrap_or(0.0) / a0;
    let c1 = [b0, b1, b2, a1, a2];

    let mut sig = 0usize;
    if use_opt && n_signals >= 16 {
        let mut in0 = [0.0_f64; TILE_BANK * 4];
        let mut in1 = [0.0_f64; TILE_BANK * 4];
        let mut in2 = [0.0_f64; TILE_BANK * 4];
        let mut in3 = [0.0_f64; TILE_BANK * 4];
        let mut out0 = [0.0_f64; TILE_BANK * 4];
        let mut out1 = [0.0_f64; TILE_BANK * 4];
        let mut out2 = [0.0_f64; TILE_BANK * 4];
        let mut out3 = [0.0_f64; TILE_BANK * 4];
        while sig + 16 <= n_signals {
            let mut st0 = [0.0_f64; 8];
            let mut st1 = [0.0_f64; 8];
            let mut st2 = [0.0_f64; 8];
            let mut st3 = [0.0_f64; 8];
            for ch in 0..4 {
                st0[ch] = z[(sig + ch) * 2];
                st0[4 + ch] = z[(sig + ch) * 2 + 1];
                st1[ch] = z[(sig + 4 + ch) * 2];
                st1[4 + ch] = z[(sig + 4 + ch) * 2 + 1];
                st2[ch] = z[(sig + 8 + ch) * 2];
                st2[4 + ch] = z[(sig + 8 + ch) * 2 + 1];
                st3[ch] = z[(sig + 12 + ch) * 2];
                st3[4 + ch] = z[(sig + 12 + ch) * 2 + 1];
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_BANK);
                for (b_idx, buf) in [&mut in0, &mut in1, &mut in2, &mut in3]
                    .iter_mut()
                    .enumerate()
                {
                    let base = sig + b_idx * 4;
                    let x0 = &x[(base) * n_samples + t..(base) * n_samples + t + len];
                    let x1 = &x[(base + 1) * n_samples + t..(base + 1) * n_samples + t + len];
                    let x2 = &x[(base + 2) * n_samples + t..(base + 2) * n_samples + t + len];
                    let x3 = &x[(base + 3) * n_samples + t..(base + 3) * n_samples + t + len];
                    for k in 0..len {
                        buf[k * 4] = x0[k];
                        buf[k * 4 + 1] = x1[k];
                        buf[k * 4 + 2] = x2[k];
                        buf[k * 4 + 3] = x3[k];
                    }
                }
                unsafe {
                    ffi::rs_lfilter_biquad_bank4x4_f64_opt(
                        c1.as_ptr(),
                        st0.as_mut_ptr(),
                        st1.as_mut_ptr(),
                        st2.as_mut_ptr(),
                        st3.as_mut_ptr(),
                        in0.as_ptr(),
                        len,
                        in1.as_ptr(),
                        len,
                        in2.as_ptr(),
                        len,
                        in3.as_ptr(),
                        len,
                        out0.as_mut_ptr(),
                        len,
                        out1.as_mut_ptr(),
                        len,
                        out2.as_mut_ptr(),
                        len,
                        out3.as_mut_ptr(),
                        len,
                    );
                }
                for (b_idx, buf) in [&out0, &out1, &out2, &out3].iter().enumerate() {
                    for ch in 0..4 {
                        let dst = &mut out[(sig + b_idx * 4 + ch) * n_samples + t
                            ..(sig + b_idx * 4 + ch) * n_samples + t + len];
                        for k in 0..len {
                            dst[k] = buf[k * 4 + ch];
                        }
                    }
                }
                t += len;
            }
            for ch in 0..4 {
                z[(sig + ch) * 2] = st0[ch];
                z[(sig + ch) * 2 + 1] = st0[4 + ch];
                z[(sig + 4 + ch) * 2] = st1[ch];
                z[(sig + 4 + ch) * 2 + 1] = st1[4 + ch];
                z[(sig + 8 + ch) * 2] = st2[ch];
                z[(sig + 8 + ch) * 2 + 1] = st2[4 + ch];
                z[(sig + 12 + ch) * 2] = st3[ch];
                z[(sig + 12 + ch) * 2 + 1] = st3[4 + ch];
            }
            sig += 16;
        }
    }
    if use_opt && sig + 4 <= n_signals {
        let mut c4 = [0.0_f64; 20];
        for ch in 0..4 {
            c4[ch] = b0;
            c4[4 + ch] = b1;
            c4[8 + ch] = b2;
            c4[12 + ch] = a1;
            c4[16 + ch] = a2;
        }
        let mut tile_in = [0.0_f64; TILE_BANK * 4];
        let mut tile_out = [0.0_f64; TILE_BANK * 4];
        while sig + 4 <= n_signals {
            let mut st4 = [0.0_f64; 8];
            for ch in 0..4 {
                st4[ch] = z[(sig + ch) * 2];
                st4[4 + ch] = z[(sig + ch) * 2 + 1];
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_BANK);
                for k in 0..len {
                    for ch in 0..4 {
                        tile_in[k * 4 + ch] = x[(sig + ch) * n_samples + t + k];
                    }
                }
                unsafe {
                    ffi::rs_lfilter_biquad_bank4_f64_opt(
                        c4.as_ptr(),
                        st4.as_mut_ptr(),
                        tile_in.as_ptr(),
                        len,
                        tile_out.as_mut_ptr(),
                        len,
                    );
                }
                for k in 0..len {
                    for ch in 0..4 {
                        out[(sig + ch) * n_samples + t + k] = tile_out[k * 4 + ch];
                    }
                }
                t += len;
            }
            for ch in 0..4 {
                z[(sig + ch) * 2] = st4[ch];
                z[(sig + ch) * 2 + 1] = st4[4 + ch];
            }
            sig += 4;
        }
    }
    while sig < n_signals {
        unsafe {
            if use_opt {
                ffi::rs_lfilter_biquad_f64_opt(
                    c1.as_ptr(),
                    z[sig * 2..].as_mut_ptr(),
                    x[sig * n_samples..].as_ptr(),
                    n_samples,
                    out[sig * n_samples..].as_mut_ptr(),
                    n_samples,
                );
            } else {
                ffi::rs_lfilter_biquad_f64_base(
                    c1.as_ptr(),
                    z[sig * 2..].as_mut_ptr(),
                    x[sig * n_samples..].as_ptr(),
                    n_samples,
                    out[sig * n_samples..].as_mut_ptr(),
                    n_samples,
                );
            }
        }
        sig += 1;
    }
}

#[cfg(feature = "rattle")]
#[allow(clippy::too_many_arguments)]
fn lfilter_f32_rattle(
    b_in: &[f32],
    a_in: &[f32],
    x: &[f32],
    out: &mut [f32],
    z: &mut [f32],
    n_signals: usize,
    n_samples: usize,
    use_opt: bool,
) {
    let len_b = b_in.len().max(a_in.len());
    if len_b != 3 || n_signals == 0 || n_samples == 0 {
        lfilter_f32_rust(b_in, a_in, x, out, z, n_signals, n_samples);
        return;
    }
    let a0 = a_in[0];
    let b0 = b_in.first().copied().unwrap_or(0.0) / a0;
    let b1 = b_in.get(1).copied().unwrap_or(0.0) / a0;
    let b2 = b_in.get(2).copied().unwrap_or(0.0) / a0;
    let a1 = a_in.get(1).copied().unwrap_or(0.0) / a0;
    let a2 = a_in.get(2).copied().unwrap_or(0.0) / a0;
    let c1 = [b0, b1, b2, a1, a2];

    let mut sig = 0usize;
    if use_opt && n_signals >= 32 {
        let mut in0 = [0.0_f32; TILE_BANK * 8];
        let mut in1 = [0.0_f32; TILE_BANK * 8];
        let mut in2 = [0.0_f32; TILE_BANK * 8];
        let mut in3 = [0.0_f32; TILE_BANK * 8];
        let mut out0 = [0.0_f32; TILE_BANK * 8];
        let mut out1 = [0.0_f32; TILE_BANK * 8];
        let mut out2 = [0.0_f32; TILE_BANK * 8];
        let mut out3 = [0.0_f32; TILE_BANK * 8];
        while sig + 32 <= n_signals {
            let mut st0 = [0.0_f32; 16];
            let mut st1 = [0.0_f32; 16];
            let mut st2 = [0.0_f32; 16];
            let mut st3 = [0.0_f32; 16];
            for ch in 0..8 {
                st0[ch] = z[(sig + ch) * 2];
                st0[8 + ch] = z[(sig + ch) * 2 + 1];
                st1[ch] = z[(sig + 8 + ch) * 2];
                st1[8 + ch] = z[(sig + 8 + ch) * 2 + 1];
                st2[ch] = z[(sig + 16 + ch) * 2];
                st2[8 + ch] = z[(sig + 16 + ch) * 2 + 1];
                st3[ch] = z[(sig + 24 + ch) * 2];
                st3[8 + ch] = z[(sig + 24 + ch) * 2 + 1];
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_BANK);
                for (b_idx, buf) in [&mut in0, &mut in1, &mut in2, &mut in3]
                    .iter_mut()
                    .enumerate()
                {
                    for ch in 0..8 {
                        let s = &x[(sig + b_idx * 8 + ch) * n_samples + t
                            ..(sig + b_idx * 8 + ch) * n_samples + t + len];
                        for k in 0..len {
                            buf[k * 8 + ch] = s[k];
                        }
                    }
                }
                unsafe {
                    ffi::rs_lfilter_biquad_bank8x4_f32_opt(
                        c1.as_ptr(),
                        st0.as_mut_ptr(),
                        st1.as_mut_ptr(),
                        st2.as_mut_ptr(),
                        st3.as_mut_ptr(),
                        in0.as_ptr(),
                        len,
                        in1.as_ptr(),
                        len,
                        in2.as_ptr(),
                        len,
                        in3.as_ptr(),
                        len,
                        out0.as_mut_ptr(),
                        len,
                        out1.as_mut_ptr(),
                        len,
                        out2.as_mut_ptr(),
                        len,
                        out3.as_mut_ptr(),
                        len,
                    );
                }
                for (b_idx, buf) in [&out0, &out1, &out2, &out3].iter().enumerate() {
                    for ch in 0..8 {
                        let dst = &mut out[(sig + b_idx * 8 + ch) * n_samples + t
                            ..(sig + b_idx * 8 + ch) * n_samples + t + len];
                        for k in 0..len {
                            dst[k] = buf[k * 8 + ch];
                        }
                    }
                }
                t += len;
            }
            for ch in 0..8 {
                z[(sig + ch) * 2] = st0[ch];
                z[(sig + ch) * 2 + 1] = st0[8 + ch];
                z[(sig + 8 + ch) * 2] = st1[ch];
                z[(sig + 8 + ch) * 2 + 1] = st1[8 + ch];
                z[(sig + 16 + ch) * 2] = st2[ch];
                z[(sig + 16 + ch) * 2 + 1] = st2[8 + ch];
                z[(sig + 24 + ch) * 2] = st3[ch];
                z[(sig + 24 + ch) * 2 + 1] = st3[8 + ch];
            }
            sig += 32;
        }
    }
    if use_opt && sig + 8 <= n_signals {
        let mut c8 = [0.0_f32; 40];
        for ch in 0..8 {
            c8[ch] = b0;
            c8[8 + ch] = b1;
            c8[16 + ch] = b2;
            c8[24 + ch] = a1;
            c8[32 + ch] = a2;
        }
        let mut tile_in = [0.0_f32; TILE_BANK * 8];
        let mut tile_out = [0.0_f32; TILE_BANK * 8];
        while sig + 8 <= n_signals {
            let mut st8 = [0.0_f32; 16];
            for ch in 0..8 {
                st8[ch] = z[(sig + ch) * 2];
                st8[8 + ch] = z[(sig + ch) * 2 + 1];
            }
            let mut t = 0usize;
            while t < n_samples {
                let len = (n_samples - t).min(TILE_BANK);
                for k in 0..len {
                    for ch in 0..8 {
                        tile_in[k * 8 + ch] = x[(sig + ch) * n_samples + t + k];
                    }
                }
                unsafe {
                    ffi::rs_lfilter_biquad_bank8_f32_opt(
                        c8.as_ptr(),
                        st8.as_mut_ptr(),
                        tile_in.as_ptr(),
                        len,
                        tile_out.as_mut_ptr(),
                        len,
                    );
                }
                for k in 0..len {
                    for ch in 0..8 {
                        out[(sig + ch) * n_samples + t + k] = tile_out[k * 8 + ch];
                    }
                }
                t += len;
            }
            for ch in 0..8 {
                z[(sig + ch) * 2] = st8[ch];
                z[(sig + ch) * 2 + 1] = st8[8 + ch];
            }
            sig += 8;
        }
    }
    while sig < n_signals {
        unsafe {
            if use_opt {
                ffi::rs_lfilter_biquad_f32_opt(
                    c1.as_ptr(),
                    z[sig * 2..].as_mut_ptr(),
                    x[sig * n_samples..].as_ptr(),
                    n_samples,
                    out[sig * n_samples..].as_mut_ptr(),
                    n_samples,
                );
            } else {
                ffi::rs_lfilter_biquad_f32_base(
                    c1.as_ptr(),
                    z[sig * 2..].as_mut_ptr(),
                    x[sig * n_samples..].as_ptr(),
                    n_samples,
                    out[sig * n_samples..].as_mut_ptr(),
                    n_samples,
                );
            }
        }
        sig += 1;
    }
}

#[cfg(feature = "rattle")]
#[allow(clippy::too_many_arguments)]
fn conv_corr_2d_f64_rattle(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f64,
    convolve: bool,
    use_opt: bool,
) -> (Vec<f64>, usize, usize) {
    if h == 0 || w == 0 || kh == 0 || kw == 0 {
        return (Vec::new(), 0, 0);
    }
    let (out_h, out_w, pad_top, pad_bottom, pad_left, pad_right) =
        crate::dsp::conv2d_layout(h, w, kh, kw, mode, convolve);
    let k_eff = crate::dsp::prepare_kernel_2d(ker, kh, kw, convolve);
    let (padded, pad_w) = crate::dsp::pad_2d(
        img, h, w, pad_top, pad_bottom, pad_left, pad_right, boundary, fillvalue,
    );
    let mut out = vec![0.0_f64; out_h * out_w];
    for r in 0..out_h {
        let out_row = &mut out[r * out_w..(r + 1) * out_w];
        for kr in 0..kh {
            let in_row = &padded[(r + kr) * pad_w..(r + kr + 1) * pad_w];
            let k_row = &k_eff[kr * kw..(kr + 1) * kw];
            unsafe {
                if use_opt {
                    ffi::rs_fir_row_accum_f64_opt(
                        in_row.as_ptr(),
                        pad_w,
                        k_row.as_ptr(),
                        kw,
                        out_row.as_mut_ptr(),
                        out_w,
                    );
                } else {
                    ffi::rs_fir_row_accum_f64_base(
                        in_row.as_ptr(),
                        pad_w,
                        k_row.as_ptr(),
                        kw,
                        out_row.as_mut_ptr(),
                        out_w,
                    );
                }
            }
        }
    }
    (out, out_h, out_w)
}

#[cfg(feature = "rattle")]
#[allow(clippy::too_many_arguments)]
fn conv_corr_2d_f32_rattle(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f32,
    convolve: bool,
    use_opt: bool,
) -> (Vec<f32>, usize, usize) {
    if h == 0 || w == 0 || kh == 0 || kw == 0 {
        return (Vec::new(), 0, 0);
    }
    let (out_h, out_w, pad_top, pad_bottom, pad_left, pad_right) =
        crate::dsp::conv2d_layout(h, w, kh, kw, mode, convolve);
    let k_eff = crate::dsp::prepare_kernel_2d(ker, kh, kw, convolve);
    let (padded, pad_w) = crate::dsp::pad_2d(
        img, h, w, pad_top, pad_bottom, pad_left, pad_right, boundary, fillvalue,
    );
    let mut out = vec![0.0_f32; out_h * out_w];
    for r in 0..out_h {
        let out_row = &mut out[r * out_w..(r + 1) * out_w];
        for kr in 0..kh {
            let in_row = &padded[(r + kr) * pad_w..(r + kr + 1) * pad_w];
            let k_row = &k_eff[kr * kw..(kr + 1) * kw];
            unsafe {
                if use_opt {
                    ffi::rs_fir_row_accum_f32_opt(
                        in_row.as_ptr(),
                        pad_w,
                        k_row.as_ptr(),
                        kw,
                        out_row.as_mut_ptr(),
                        out_w,
                    );
                } else {
                    ffi::rs_fir_row_accum_f32_base(
                        in_row.as_ptr(),
                        pad_w,
                        k_row.as_ptr(),
                        kw,
                        out_row.as_mut_ptr(),
                        out_w,
                    );
                }
            }
        }
    }
    (out, out_h, out_w)
}

#[cfg(feature = "rattle")]
fn upfirdn_f64_rattle(
    h: &[f64],
    x: &[f64],
    n_signals: usize,
    len_x: usize,
    up: usize,
    down: usize,
    use_opt: bool,
) -> Vec<f64> {
    if up == 1 && down == 1 && n_signals > 0 && len_x > 0 && !h.is_empty() {
        let (h_tf, h_per_phase) = crate::dsp::pad_h_scipy_f64(h, 1);
        let len_out = crate::dsp::upfirdn_out_len(len_x, h.len(), 1, 1);
        let pad_left = h_per_phase - 1;
        let pad_right = (len_out - 1).saturating_sub(len_x - 1);
        let stride = pad_left + len_x + pad_right;
        let mut x_pad = vec![0.0_f64; n_signals * stride];
        for s in 0..n_signals {
            x_pad[s * stride + pad_left..s * stride + pad_left + len_x]
                .copy_from_slice(&x[s * len_x..(s + 1) * len_x]);
        }
        let mut out = vec![0.0_f64; n_signals * len_out];
        for s in 0..n_signals {
            let xs = &x_pad[s * stride..(s + 1) * stride];
            let ys = &mut out[s * len_out..(s + 1) * len_out];
            unsafe {
                if use_opt {
                    ffi::rs_fir_row_accum_f64_opt(
                        xs.as_ptr(),
                        stride,
                        h_tf.as_ptr(),
                        h_per_phase,
                        ys.as_mut_ptr(),
                        len_out,
                    );
                } else {
                    ffi::rs_fir_row_accum_f64_base(
                        xs.as_ptr(),
                        stride,
                        h_tf.as_ptr(),
                        h_per_phase,
                        ys.as_mut_ptr(),
                        len_out,
                    );
                }
            }
        }
        return out;
    }
    upfirdn_f64_rust(h, x, n_signals, len_x, up, down)
}

#[cfg(feature = "rattle")]
fn upfirdn_f32_rattle(
    h: &[f32],
    x: &[f32],
    n_signals: usize,
    len_x: usize,
    up: usize,
    down: usize,
    use_opt: bool,
) -> Vec<f32> {
    if up == 1 && down == 1 && n_signals > 0 && len_x > 0 && !h.is_empty() {
        let (h_tf, h_per_phase) = crate::dsp::pad_h_scipy_f32(h, 1);
        let len_out = crate::dsp::upfirdn_out_len(len_x, h.len(), 1, 1);
        let pad_left = h_per_phase - 1;
        let pad_right = (len_out - 1).saturating_sub(len_x - 1);
        let stride = pad_left + len_x + pad_right;
        let mut x_pad = vec![0.0_f32; n_signals * stride];
        for s in 0..n_signals {
            x_pad[s * stride + pad_left..s * stride + pad_left + len_x]
                .copy_from_slice(&x[s * len_x..(s + 1) * len_x]);
        }
        let mut out = vec![0.0_f32; n_signals * len_out];
        for s in 0..n_signals {
            let xs = &x_pad[s * stride..(s + 1) * stride];
            let ys = &mut out[s * len_out..(s + 1) * len_out];
            unsafe {
                if use_opt {
                    ffi::rs_fir_row_accum_f32_opt(
                        xs.as_ptr(),
                        stride,
                        h_tf.as_ptr(),
                        h_per_phase,
                        ys.as_mut_ptr(),
                        len_out,
                    );
                } else {
                    ffi::rs_fir_row_accum_f32_base(
                        xs.as_ptr(),
                        stride,
                        h_tf.as_ptr(),
                        h_per_phase,
                        ys.as_mut_ptr(),
                        len_out,
                    );
                }
            }
        }
        return out;
    }
    upfirdn_f32_rust(h, x, n_signals, len_x, up, down)
}

// ============================================================================
// Public dispatched entry points
// ============================================================================

pub fn sosfilt_f64(
    sos: &[[f64; 6]],
    x: &[f64],
    out: &mut [f64],
    zi: &mut [f64],
    n_signals: usize,
    n_samples: usize,
) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Sosfilt => {
            sosfilt_f64_rattle(sos, x, out, zi, n_signals, n_samples, true);
            return;
        }
        RattleSelector::All => {
            sosfilt_f64_rattle(sos, x, out, zi, n_signals, n_samples, false);
            return;
        }
        _ => {}
    }
    sosfilt_f64_rust(sos, x, out, zi, n_signals, n_samples);
}

pub fn sosfilt_f32(
    sos: &[[f32; 6]],
    x: &[f32],
    out: &mut [f32],
    zi: &mut [f32],
    n_signals: usize,
    n_samples: usize,
) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Sosfilt => {
            sosfilt_f32_rattle(sos, x, out, zi, n_signals, n_samples, true);
            return;
        }
        RattleSelector::All => {
            sosfilt_f32_rattle(sos, x, out, zi, n_signals, n_samples, false);
            return;
        }
        _ => {}
    }
    sosfilt_f32_rust(sos, x, out, zi, n_signals, n_samples);
}

/// Forward-backward zero-phase SOS filtering (`f64`, odd extension), matching `scipy.signal.sosfiltfilt`.
pub fn sosfiltfilt_f64(
    sos: &[[f64; 6]],
    x: &[f64],
    n_signals: usize,
    n_samples: usize,
    padlen: Option<usize>,
) -> Vec<f64> {
    sosfiltfilt_f64_with(
        sos,
        x,
        n_signals,
        n_samples,
        PadType::Odd,
        padlen,
        sosfilt_f64,
    )
}

/// Forward-backward zero-phase SOS filtering (`f64`) with explicit [`PadType`].
pub fn sosfiltfilt_f64_ext(
    sos: &[[f64; 6]],
    x: &[f64],
    n_signals: usize,
    n_samples: usize,
    padtype: PadType,
    padlen: Option<usize>,
) -> Vec<f64> {
    sosfiltfilt_f64_with(sos, x, n_signals, n_samples, padtype, padlen, sosfilt_f64)
}

pub fn lfilter_f64(
    b: &[f64],
    a: &[f64],
    x: &[f64],
    out: &mut [f64],
    z: &mut [f64],
    n_signals: usize,
    n_samples: usize,
) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Lfilter => {
            lfilter_f64_rattle(b, a, x, out, z, n_signals, n_samples, true);
            return;
        }
        RattleSelector::All => {
            lfilter_f64_rattle(b, a, x, out, z, n_signals, n_samples, false);
            return;
        }
        _ => {}
    }
    lfilter_f64_rust(b, a, x, out, z, n_signals, n_samples);
}

pub fn lfilter_f32(
    b: &[f32],
    a: &[f32],
    x: &[f32],
    out: &mut [f32],
    z: &mut [f32],
    n_signals: usize,
    n_samples: usize,
) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Lfilter => {
            lfilter_f32_rattle(b, a, x, out, z, n_signals, n_samples, true);
            return;
        }
        RattleSelector::All => {
            lfilter_f32_rattle(b, a, x, out, z, n_signals, n_samples, false);
            return;
        }
        _ => {}
    }
    lfilter_f32_rust(b, a, x, out, z, n_signals, n_samples);
}

pub fn upfirdn_f64(
    h: &[f64],
    x: &[f64],
    n_signals: usize,
    len_x: usize,
    up: usize,
    down: usize,
) -> Vec<f64> {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Fir => {
            return upfirdn_f64_rattle(h, x, n_signals, len_x, up, down, true);
        }
        RattleSelector::All => {
            return upfirdn_f64_rattle(h, x, n_signals, len_x, up, down, false);
        }
        _ => {}
    }
    upfirdn_f64_rust(h, x, n_signals, len_x, up, down)
}

pub fn upfirdn_f32(
    h: &[f32],
    x: &[f32],
    n_signals: usize,
    len_x: usize,
    up: usize,
    down: usize,
) -> Vec<f32> {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Fir => {
            return upfirdn_f32_rattle(h, x, n_signals, len_x, up, down, true);
        }
        RattleSelector::All => {
            return upfirdn_f32_rattle(h, x, n_signals, len_x, up, down, false);
        }
        _ => {}
    }
    upfirdn_f32_rust(h, x, n_signals, len_x, up, down)
}

pub fn resample_poly_f64(
    x: &[f64],
    n_signals: usize,
    n_in: usize,
    up: usize,
    down: usize,
) -> (Vec<f64>, usize) {
    resample_poly_f64_with(x, n_signals, n_in, up, down, upfirdn_f64)
}

#[allow(clippy::too_many_arguments)]
pub fn convolve2d_f64(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f64,
) -> (Vec<f64>, usize, usize) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Fir => {
            return conv_corr_2d_f64_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, true, true,
            );
        }
        RattleSelector::All => {
            return conv_corr_2d_f64_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, true, false,
            );
        }
        _ => {}
    }
    convolve2d_f64_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue)
}

#[allow(clippy::too_many_arguments)]
pub fn convolve2d_f32(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f32,
) -> (Vec<f32>, usize, usize) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Fir => {
            return conv_corr_2d_f32_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, true, true,
            );
        }
        RattleSelector::All => {
            return conv_corr_2d_f32_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, true, false,
            );
        }
        _ => {}
    }
    convolve2d_f32_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue)
}

#[allow(clippy::too_many_arguments)]
pub fn correlate2d_f64(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f64,
) -> (Vec<f64>, usize, usize) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Fir => {
            return conv_corr_2d_f64_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, false, true,
            );
        }
        RattleSelector::All => {
            return conv_corr_2d_f64_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, false, false,
            );
        }
        _ => {}
    }
    correlate2d_f64_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue)
}

#[allow(clippy::too_many_arguments)]
pub fn correlate2d_f32(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
    mode: ConvMode,
    boundary: ConvBoundary,
    fillvalue: f32,
) -> (Vec<f32>, usize, usize) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Fir => {
            return conv_corr_2d_f32_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, false, true,
            );
        }
        RattleSelector::All => {
            return conv_corr_2d_f32_rattle(
                img, h, w, ker, kh, kw, mode, boundary, fillvalue, false, false,
            );
        }
        _ => {}
    }
    correlate2d_f32_rust(img, h, w, ker, kh, kw, mode, boundary, fillvalue)
}

pub fn convolve2d_same_f64(
    img: &[f64],
    h: usize,
    w: usize,
    ker: &[f64],
    kh: usize,
    kw: usize,
) -> Vec<f64> {
    convolve2d_f64(
        img,
        h,
        w,
        ker,
        kh,
        kw,
        ConvMode::Same,
        ConvBoundary::Fill,
        0.0,
    )
    .0
}

pub fn convolve2d_same_f32(
    img: &[f32],
    h: usize,
    w: usize,
    ker: &[f32],
    kh: usize,
    kw: usize,
) -> Vec<f32> {
    convolve2d_f32(
        img,
        h,
        w,
        ker,
        kh,
        kw,
        ConvMode::Same,
        ConvBoundary::Fill,
        0.0,
    )
    .0
}

// ============================================================================
// Section 2 kernel dispatchers (`ndimage`, `fft`, `interpolate`)
// ============================================================================

/// Dispatched split-complex multiply (`ndimage::fourier_shift` & `fft` Bluestein).
pub fn cmul_split_f64(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
) {
    #[cfg(feature = "rattle")]
    {
        let n = out_r.len();
        assert_eq!(ar.len(), n);
        assert_eq!(ai.len(), n);
        assert_eq!(br.len(), n);
        assert_eq!(bi.len(), n);
        assert_eq!(out_i.len(), n);
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Ndimage | RattleSelector::Fft => {
                unsafe {
                    ffi::rs_cmul_split_f64_opt(
                        ar.as_ptr(),
                        n,
                        ai.as_ptr(),
                        n,
                        br.as_ptr(),
                        n,
                        bi.as_ptr(),
                        n,
                        out_r.as_mut_ptr(),
                        n,
                        out_i.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
            RattleSelector::All => {
                unsafe {
                    ffi::rs_cmul_split_f64_base(
                        ar.as_ptr(),
                        n,
                        ai.as_ptr(),
                        n,
                        br.as_ptr(),
                        n,
                        bi.as_ptr(),
                        n,
                        out_r.as_mut_ptr(),
                        n,
                        out_i.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    cmul_split_f64_rust(ar, ai, br, bi, out_r, out_i);
}

/// Dispatched Cooley-Tukey radix-2 FFT butterfly stage.
pub fn fft_radix2_bfly_f64(
    ur: &mut [f64],
    ui: &mut [f64],
    vr: &mut [f64],
    vi: &mut [f64],
    wr: &[f64],
    wi: &[f64],
) {
    #[cfg(feature = "rattle")]
    {
        let n = ur.len();
        assert_eq!(ui.len(), n);
        assert_eq!(vr.len(), n);
        assert_eq!(vi.len(), n);
        assert_eq!(wr.len(), n);
        assert_eq!(wi.len(), n);
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Fft => {
                unsafe {
                    ffi::rs_fft_radix2_bfly_f64_opt(
                        ur.as_mut_ptr(),
                        n,
                        ui.as_mut_ptr(),
                        n,
                        vr.as_mut_ptr(),
                        n,
                        vi.as_mut_ptr(),
                        n,
                        wr.as_ptr(),
                        n,
                        wi.as_ptr(),
                        n,
                    );
                }
                return;
            }
            RattleSelector::All => {
                unsafe {
                    ffi::rs_fft_radix2_bfly_f64_base(
                        ur.as_mut_ptr(),
                        n,
                        ui.as_mut_ptr(),
                        n,
                        vr.as_mut_ptr(),
                        n,
                        vi.as_mut_ptr(),
                        n,
                        wr.as_ptr(),
                        n,
                        wi.as_ptr(),
                        n,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    fft_radix2_bfly_f64_rust(ur, ui, vr, vi, wr, wi);
}

/// Dispatched symmetric folded 1D correlation (`ndimage::correlate1d` / `gaussian_filter`).
pub fn correlate1d_sym_f64(x: &[f64], w_center: f64, w_half: &[f64], out: &mut [f64]) {
    #[cfg(feature = "rattle")]
    {
        assert!(x.len() >= out.len() + 2 * w_half.len());
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Ndimage => {
                unsafe {
                    ffi::rs_correlate1d_sym_f64_opt(
                        x.as_ptr(),
                        x.len(),
                        w_center,
                        w_half.as_ptr(),
                        w_half.len(),
                        out.as_mut_ptr(),
                        out.len(),
                    );
                }
                return;
            }
            RattleSelector::All => {
                unsafe {
                    ffi::rs_correlate1d_sym_f64_base(
                        x.as_ptr(),
                        x.len(),
                        w_center,
                        w_half.as_ptr(),
                        w_half.len(),
                        out.as_mut_ptr(),
                        out.len(),
                    );
                }
                return;
            }
            _ => {}
        }
    }
    correlate1d_sym_f64_rust(x, w_center, w_half, out);
}

/// Dispatched single-line causal 1-pole B-spline IIR pass.
pub fn spline_causal_f64(pole: f64, data: &mut [f64]) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Ndimage | RattleSelector::All => {
            unsafe {
                ffi::rs_spline_causal_f64_base(pole, data.as_mut_ptr(), data.len());
            }
            return;
        }
        _ => {}
    }
    spline_causal_f64_rust(pole, data);
}

/// Dispatched single-line anticausal 1-pole B-spline IIR pass.
pub fn spline_anticausal_f64(pole: f64, data: &mut [f64]) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Ndimage | RattleSelector::All => {
            unsafe {
                ffi::rs_spline_anticausal_f64_base(pole, data.as_mut_ptr(), data.len());
            }
            return;
        }
        _ => {}
    }
    spline_anticausal_f64_rust(pole, data);
}

/// Dispatched 4-line simultaneous causal 1-pole B-spline IIR pass.
pub fn spline_causal_bank4_f64(pole: f64, data: &mut [[f64; 4]]) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Ndimage => {
            unsafe {
                ffi::rs_spline_causal_bank4_f64_opt(pole, data.as_mut_ptr(), data.len());
            }
            return;
        }
        RattleSelector::All => {
            let n = data.len();
            let mut line = vec![0.0_f64; n];
            for ch in 0..4 {
                for (i, frame) in data.iter().enumerate() {
                    line[i] = frame[ch];
                }
                unsafe {
                    ffi::rs_spline_causal_f64_base(pole, line.as_mut_ptr(), n);
                }
                for (i, frame) in data.iter_mut().enumerate() {
                    frame[ch] = line[i];
                }
            }
            return;
        }
        _ => {}
    }
    spline_causal_bank4_f64_rust(pole, data);
}

/// Dispatched 4-line simultaneous anticausal 1-pole B-spline IIR pass.
pub fn spline_anticausal_bank4_f64(pole: f64, data: &mut [[f64; 4]]) {
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Ndimage => {
            unsafe {
                ffi::rs_spline_anticausal_bank4_f64_opt(pole, data.as_mut_ptr(), data.len());
            }
            return;
        }
        RattleSelector::All => {
            let n = data.len();
            let mut line = vec![0.0_f64; n];
            for ch in 0..4 {
                for (i, frame) in data.iter().enumerate() {
                    line[i] = frame[ch];
                }
                unsafe {
                    ffi::rs_spline_anticausal_f64_base(pole, line.as_mut_ptr(), n);
                }
                for (i, frame) in data.iter_mut().enumerate() {
                    frame[ch] = line[i];
                }
            }
            return;
        }
        _ => {}
    }
    spline_anticausal_bank4_f64_rust(pole, data);
}

/// Dispatched 16-line (`4 × 4`) simultaneous causal 1-pole B-spline IIR pass.
pub fn spline_causal_bank4x4_f64(
    pole: f64,
    d0: &mut [[f64; 4]],
    d1: &mut [[f64; 4]],
    d2: &mut [[f64; 4]],
    d3: &mut [[f64; 4]],
) {
    let n = d0.len();
    assert_eq!(d1.len(), n);
    assert_eq!(d2.len(), n);
    assert_eq!(d3.len(), n);
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Ndimage => {
            unsafe {
                ffi::rs_spline_causal_bank4x4_f64_opt(
                    pole,
                    d0.as_mut_ptr(),
                    n,
                    d1.as_mut_ptr(),
                    n,
                    d2.as_mut_ptr(),
                    n,
                    d3.as_mut_ptr(),
                    n,
                );
            }
            return;
        }
        RattleSelector::All => {
            spline_causal_bank4_f64(pole, d0);
            spline_causal_bank4_f64(pole, d1);
            spline_causal_bank4_f64(pole, d2);
            spline_causal_bank4_f64(pole, d3);
            return;
        }
        _ => {}
    }
    crate::ndimage::spline_causal_bank4x4_f64_rust(pole, d0, d1, d2, d3);
}

/// Dispatched 16-line (`4 × 4`) simultaneous anticausal 1-pole B-spline IIR pass.
pub fn spline_anticausal_bank4x4_f64(
    pole: f64,
    d0: &mut [[f64; 4]],
    d1: &mut [[f64; 4]],
    d2: &mut [[f64; 4]],
    d3: &mut [[f64; 4]],
) {
    let n = d0.len();
    assert_eq!(d1.len(), n);
    assert_eq!(d2.len(), n);
    assert_eq!(d3.len(), n);
    #[cfg(feature = "rattle")]
    match RattleSelector::from_env() {
        RattleSelector::Opt | RattleSelector::Ndimage => {
            unsafe {
                ffi::rs_spline_anticausal_bank4x4_f64_opt(
                    pole,
                    d0.as_mut_ptr(),
                    n,
                    d1.as_mut_ptr(),
                    n,
                    d2.as_mut_ptr(),
                    n,
                    d3.as_mut_ptr(),
                    n,
                );
            }
            return;
        }
        RattleSelector::All => {
            spline_anticausal_bank4_f64(pole, d0);
            spline_anticausal_bank4_f64(pole, d1);
            spline_anticausal_bank4_f64(pole, d2);
            spline_anticausal_bank4_f64(pole, d3);
            return;
        }
        _ => {}
    }
    crate::ndimage::spline_anticausal_bank4x4_f64_rust(pole, d0, d1, d2, d3);
}

/// Dispatched batched cubic Horner evaluation (`interpolate::PPoly`).
pub fn horner_cubic_f64(
    c0: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
    t: &[f64],
    out: &mut [f64],
) {
    #[cfg(feature = "rattle")]
    {
        let n = out.len();
        assert_eq!(c0.len(), n);
        assert_eq!(c1.len(), n);
        assert_eq!(c2.len(), n);
        assert_eq!(c3.len(), n);
        assert_eq!(t.len(), n);
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Interp => {
                unsafe {
                    ffi::rs_horner_cubic_f64_opt(
                        c0.as_ptr(),
                        n,
                        c1.as_ptr(),
                        n,
                        c2.as_ptr(),
                        n,
                        c3.as_ptr(),
                        n,
                        t.as_ptr(),
                        n,
                        out.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
            RattleSelector::All => {
                unsafe {
                    ffi::rs_horner_cubic_f64_base(
                        c0.as_ptr(),
                        n,
                        c1.as_ptr(),
                        n,
                        c2.as_ptr(),
                        n,
                        c3.as_ptr(),
                        n,
                        t.as_ptr(),
                        n,
                        out.as_mut_ptr(),
                        n,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    horner_cubic_f64_rust(c0, c1, c2, c3, t, out);
}

/// Dispatched Stockham radix-4 group pass (`m` sub-DFT elements, `4 * m` output).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix4_group_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    s: f64,
    ns: f64,
) {
    #[cfg(feature = "rattle")]
    {
        assert!(m <= qm);
        assert!(in_r.len() >= 3 * qm + m);
        assert!(in_i.len() >= 3 * qm + m);
        assert_eq!(out_r.len(), 4 * m);
        assert_eq!(out_i.len(), 4 * m);
        assert_eq!(wr.len(), 3 * m);
        assert_eq!(wi.len(), 3 * m);
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Fft => {
                if m.is_multiple_of(4) {
                    unsafe {
                        ffi::rs_fft_stockham_radix4_group_f64_opt(
                            in_r.as_ptr(),
                            in_r.len(),
                            in_i.as_ptr(),
                            in_i.len(),
                            out_r.as_mut_ptr(),
                            out_r.len(),
                            out_i.as_mut_ptr(),
                            out_i.len(),
                            wr.as_ptr(),
                            wr.len(),
                            wi.as_ptr(),
                            wi.len(),
                            m / 4,
                            qm,
                            s,
                            ns,
                        );
                    }
                } else {
                    unsafe {
                        ffi::rs_fft_stockham_radix4_group_f64_base(
                            in_r.as_ptr(),
                            in_r.len(),
                            in_i.as_ptr(),
                            in_i.len(),
                            out_r.as_mut_ptr(),
                            out_r.len(),
                            out_i.as_mut_ptr(),
                            out_i.len(),
                            wr.as_ptr(),
                            wr.len(),
                            wi.as_ptr(),
                            wi.len(),
                            m,
                            qm,
                            s,
                            ns,
                        );
                    }
                }
                return;
            }
            RattleSelector::All => {
                unsafe {
                    ffi::rs_fft_stockham_radix4_group_f64_base(
                        in_r.as_ptr(),
                        in_r.len(),
                        in_i.as_ptr(),
                        in_i.len(),
                        out_r.as_mut_ptr(),
                        out_r.len(),
                        out_i.as_mut_ptr(),
                        out_i.len(),
                        wr.as_ptr(),
                        wr.len(),
                        wi.as_ptr(),
                        wi.len(),
                        m,
                        qm,
                        s,
                        ns,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    fft_stockham_radix4_group_f64_rust(in_r, in_i, out_r, out_i, wr, wi, m, qm, s, ns);
}

/// Dispatched Stockham radix-8 group pass (`m` sub-DFT elements, `8 * m` output).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix8_group_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    s: f64,
    ns: f64,
    c8: f64,
) {
    #[cfg(feature = "rattle")]
    {
        assert!(m <= qm);
        assert!(in_r.len() >= 7 * qm + m);
        assert!(in_i.len() >= 7 * qm + m);
        assert_eq!(out_r.len(), 8 * m);
        assert_eq!(out_i.len(), 8 * m);
        assert_eq!(wr.len(), 7 * m);
        assert_eq!(wi.len(), 7 * m);
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Fft => {
                if m.is_multiple_of(4) {
                    unsafe {
                        ffi::rs_fft_stockham_radix8_group_f64_opt(
                            in_r.as_ptr(),
                            in_r.len(),
                            in_i.as_ptr(),
                            in_i.len(),
                            out_r.as_mut_ptr(),
                            out_r.len(),
                            out_i.as_mut_ptr(),
                            out_i.len(),
                            wr.as_ptr(),
                            wr.len(),
                            wi.as_ptr(),
                            wi.len(),
                            m / 4,
                            qm,
                            s,
                            ns,
                            c8,
                        );
                    }
                } else {
                    unsafe {
                        ffi::rs_fft_stockham_radix8_group_f64_base(
                            in_r.as_ptr(),
                            in_r.len(),
                            in_i.as_ptr(),
                            in_i.len(),
                            out_r.as_mut_ptr(),
                            out_r.len(),
                            out_i.as_mut_ptr(),
                            out_i.len(),
                            wr.as_ptr(),
                            wr.len(),
                            wi.as_ptr(),
                            wi.len(),
                            m,
                            qm,
                            s,
                            ns,
                            c8,
                        );
                    }
                }
                return;
            }
            RattleSelector::All => {
                unsafe {
                    ffi::rs_fft_stockham_radix8_group_f64_base(
                        in_r.as_ptr(),
                        in_r.len(),
                        in_i.as_ptr(),
                        in_i.len(),
                        out_r.as_mut_ptr(),
                        out_r.len(),
                        out_i.as_mut_ptr(),
                        out_i.len(),
                        wr.as_ptr(),
                        wr.len(),
                        wi.as_ptr(),
                        wi.len(),
                        m,
                        qm,
                        s,
                        ns,
                        c8,
                    );
                }
                return;
            }
            _ => {}
        }
    }
    fft_stockham_radix8_group_f64_rust(in_r, in_i, out_r, out_i, wr, wi, m, qm, s, ns, c8);
}

/// Dispatched full Stockham radix-4 stage (`q` groups of size `m`, `n = 4 * q * m`).
///
/// Hoists selector lookup and slice validation once per stage instead of `q` times.
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix4_stage_f64(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    q: usize,
    m: usize,
    s: f64,
    ns: f64,
) {
    let qm = q * m;
    let rm = 4 * m;
    let n = 4 * qm;
    assert!(src_r.len() >= n && src_i.len() >= n);
    assert!(dst_r.len() >= n && dst_i.len() >= n);
    assert_eq!(wr.len(), 3 * m);
    assert_eq!(wi.len(), 3 * m);

    #[cfg(feature = "rattle")]
    {
        let wr_ptr = wr.as_ptr();
        let wi_ptr = wi.as_ptr();
        let w_len = wr.len();
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Fft => {
                if m.is_multiple_of(4) {
                    let m4 = m / 4;
                    for k in 0..q {
                        let in_off = k * m;
                        let out_off = k * rm;
                        unsafe {
                            ffi::rs_fft_stockham_radix4_group_f64_opt(
                                src_r.as_ptr().add(in_off),
                                n - in_off,
                                src_i.as_ptr().add(in_off),
                                n - in_off,
                                dst_r.as_mut_ptr().add(out_off),
                                rm,
                                dst_i.as_mut_ptr().add(out_off),
                                rm,
                                wr_ptr,
                                w_len,
                                wi_ptr,
                                w_len,
                                m4,
                                qm,
                                s,
                                ns,
                            );
                        }
                    }
                } else {
                    for k in 0..q {
                        let in_off = k * m;
                        let out_off = k * rm;
                        unsafe {
                            ffi::rs_fft_stockham_radix4_group_f64_base(
                                src_r.as_ptr().add(in_off),
                                n - in_off,
                                src_i.as_ptr().add(in_off),
                                n - in_off,
                                dst_r.as_mut_ptr().add(out_off),
                                rm,
                                dst_i.as_mut_ptr().add(out_off),
                                rm,
                                wr_ptr,
                                w_len,
                                wi_ptr,
                                w_len,
                                m,
                                qm,
                                s,
                                ns,
                            );
                        }
                    }
                }
                return;
            }
            RattleSelector::All => {
                for k in 0..q {
                    let in_off = k * m;
                    let out_off = k * rm;
                    unsafe {
                        ffi::rs_fft_stockham_radix4_group_f64_base(
                            src_r.as_ptr().add(in_off),
                            n - in_off,
                            src_i.as_ptr().add(in_off),
                            n - in_off,
                            dst_r.as_mut_ptr().add(out_off),
                            rm,
                            dst_i.as_mut_ptr().add(out_off),
                            rm,
                            wr_ptr,
                            w_len,
                            wi_ptr,
                            w_len,
                            m,
                            qm,
                            s,
                            ns,
                        );
                    }
                }
                return;
            }
            _ => {}
        }
    }

    for k in 0..q {
        let in_off = k * m;
        let out_off = k * rm;
        fft_stockham_radix4_group_f64_rust(
            &src_r[in_off..],
            &src_i[in_off..],
            &mut dst_r[out_off..out_off + rm],
            &mut dst_i[out_off..out_off + rm],
            wr,
            wi,
            m,
            qm,
            s,
            ns,
        );
    }
}

/// Dispatched full Stockham radix-8 stage (`q` groups of size `m`, `n = 8 * q * m`).
///
/// Hoists selector lookup and slice validation once per stage instead of `q` times.
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix8_stage_f64(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    q: usize,
    m: usize,
    s: f64,
    ns: f64,
    c8: f64,
) {
    let qm = q * m;
    let rm = 8 * m;
    let n = 8 * qm;
    assert!(src_r.len() >= n && src_i.len() >= n);
    assert!(dst_r.len() >= n && dst_i.len() >= n);
    assert_eq!(wr.len(), 7 * m);
    assert_eq!(wi.len(), 7 * m);

    #[cfg(feature = "rattle")]
    {
        let wr_ptr = wr.as_ptr();
        let wi_ptr = wi.as_ptr();
        let w_len = wr.len();
        match RattleSelector::from_env() {
            RattleSelector::Opt | RattleSelector::Fft => {
                if m.is_multiple_of(4) {
                    let m4 = m / 4;
                    for k in 0..q {
                        let in_off = k * m;
                        let out_off = k * rm;
                        unsafe {
                            ffi::rs_fft_stockham_radix8_group_f64_opt(
                                src_r.as_ptr().add(in_off),
                                n - in_off,
                                src_i.as_ptr().add(in_off),
                                n - in_off,
                                dst_r.as_mut_ptr().add(out_off),
                                rm,
                                dst_i.as_mut_ptr().add(out_off),
                                rm,
                                wr_ptr,
                                w_len,
                                wi_ptr,
                                w_len,
                                m4,
                                qm,
                                s,
                                ns,
                                c8,
                            );
                        }
                    }
                } else {
                    for k in 0..q {
                        let in_off = k * m;
                        let out_off = k * rm;
                        unsafe {
                            ffi::rs_fft_stockham_radix8_group_f64_base(
                                src_r.as_ptr().add(in_off),
                                n - in_off,
                                src_i.as_ptr().add(in_off),
                                n - in_off,
                                dst_r.as_mut_ptr().add(out_off),
                                rm,
                                dst_i.as_mut_ptr().add(out_off),
                                rm,
                                wr_ptr,
                                w_len,
                                wi_ptr,
                                w_len,
                                m,
                                qm,
                                s,
                                ns,
                                c8,
                            );
                        }
                    }
                }
                return;
            }
            RattleSelector::All => {
                for k in 0..q {
                    let in_off = k * m;
                    let out_off = k * rm;
                    unsafe {
                        ffi::rs_fft_stockham_radix8_group_f64_base(
                            src_r.as_ptr().add(in_off),
                            n - in_off,
                            src_i.as_ptr().add(in_off),
                            n - in_off,
                            dst_r.as_mut_ptr().add(out_off),
                            rm,
                            dst_i.as_mut_ptr().add(out_off),
                            rm,
                            wr_ptr,
                            w_len,
                            wi_ptr,
                            w_len,
                            m,
                            qm,
                            s,
                            ns,
                            c8,
                        );
                    }
                }
                return;
            }
            _ => {}
        }
    }

    for k in 0..q {
        let in_off = k * m;
        let out_off = k * rm;
        fft_stockham_radix8_group_f64_rust(
            &src_r[in_off..],
            &src_i[in_off..],
            &mut dst_r[out_off..out_off + rm],
            &mut dst_i[out_off..out_off + rm],
            wr,
            wi,
            m,
            qm,
            s,
            ns,
            c8,
        );
    }
}

/// Dispatched Stockham Stage-0 (`m = 1`) radix-8 pass (`q` butterflies, `N = 8 * q`).
///
/// When built with `--features rattle` and `q % 4 == 0`, dispatches directly to the
/// formally proved AVX2 kernel `rs_fft_stockham_radix8_m1_f64_opt` (`0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix8_m1_f64(
    src_r: &[f64],
    src_i: &[f64],
    dst_r: &mut [f64],
    dst_i: &mut [f64],
    q: usize,
    s: f64,
    ns: f64,
    c8: f64,
) -> bool {
    #[cfg(feature = "rattle")]
    {
        let n = 8 * q;
        assert!(src_r.len() >= n && src_i.len() >= n);
        assert_eq!(dst_r.len(), n);
        assert_eq!(dst_i.len(), n);
        if q.is_multiple_of(4)
            && matches!(
                RattleSelector::from_env(),
                RattleSelector::Opt | RattleSelector::Fft
            )
        {
            unsafe {
                ffi::rs_fft_stockham_radix8_m1_f64_opt(
                    src_r.as_ptr(),
                    src_r.len(),
                    src_i.as_ptr(),
                    src_i.len(),
                    dst_r.as_mut_ptr(),
                    dst_r.len(),
                    dst_i.as_mut_ptr(),
                    dst_i.len(),
                    q / 4,
                    s,
                    ns,
                    c8,
                );
            }
            return true;
        }
    }
    let _ = (src_r, src_i, dst_r, dst_i, q, s, ns, c8);
    false
}

/// Dispatched symmetric pair MAC (`out[k] += (a[k] + b[k]) * w`, `0 ULP` exact).
pub fn sym_pair_mac_f64(a: &[f64], b: &[f64], w: f64, out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_sym_pair_mac_f64_opt(a.as_ptr(), n, b.as_ptr(), n, w, out.as_mut_ptr(), n);
        }
        return;
    }
    sym_pair_mac_f64_rust(a, b, w, out);
}

/// Dispatched transpose-free boxcar column step (`acc[k] += add[k] - sub[k]; out[k] = acc[k] * inv`).
pub fn uniform_col_step_f64(
    acc: &mut [f64],
    add_row: &[f64],
    sub_row: &[f64],
    inv_size: f64,
    out: &mut [f64],
) {
    let n = acc.len();
    assert_eq!(add_row.len(), n);
    assert_eq!(sub_row.len(), n);
    assert_eq!(out.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_uniform_col_step_f64_opt(
                acc.as_mut_ptr(),
                n,
                add_row.as_ptr(),
                n,
                sub_row.as_ptr(),
                n,
                inv_size,
                out.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    uniform_col_step_f64_rust(acc, add_row, sub_row, inv_size, out);
}

/// Dispatched fused 2D Fourier-shift row pass (`0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn fourier_shift_row_f64(
    re: &[f64],
    im: &[f64],
    cos_c: &[f64],
    sin_c: &[f64],
    cr: f64,
    sr: f64,
    out_r: &mut [f64],
    out_i: &mut [f64],
) {
    let n = out_r.len();
    assert_eq!(re.len(), n);
    assert_eq!(im.len(), n);
    assert_eq!(cos_c.len(), n);
    assert_eq!(sin_c.len(), n);
    assert_eq!(out_i.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_fourier_shift_row_f64_opt(
                re.as_ptr(),
                n,
                im.as_ptr(),
                n,
                cos_c.as_ptr(),
                n,
                sin_c.as_ptr(),
                n,
                cr,
                sr,
                out_r.as_mut_ptr(),
                n,
                out_i.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    fourier_shift_row_f64_rust(re, im, cos_c, sin_c, cr, sr, out_r, out_i);
}

/// Dispatched zero-gather constant-coefficient cubic Horner pass (`0 ULP` exact).
pub fn horner_cubic_const_f64(
    c0: f64,
    c1: f64,
    c2: f64,
    c3: f64,
    x0: f64,
    xq: &[f64],
    out: &mut [f64],
) {
    let n = out.len();
    assert_eq!(xq.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Interp
    ) {
        unsafe {
            ffi::rs_horner_cubic_const_f64_opt(
                c0,
                c1,
                c2,
                c3,
                x0,
                xq.as_ptr(),
                n,
                out.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    horner_cubic_const_f64_rust(c0, c1, c2, c3, x0, xq, out);
}

/// Dispatched elementwise window multiply (`out[k] = x[k] * w[k]`, 0 ULP exact).
pub fn window_mul_f64(x: &[f64], w: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    assert_eq!(w.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_window_mul_f64_opt(x.as_ptr(), n, w.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    window_mul_f64_rust(x, w, out);
}

/// Dispatched fused constant-detrend + windowing (`out[k] = (x[k] - mean) * w[k]`, 0 ULP exact).
pub fn window_sub_mul_f64(x: &[f64], mean: f64, w: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    assert_eq!(w.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_window_sub_mul_f64_opt(x.as_ptr(), n, mean, w.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    window_sub_mul_f64_rust(x, mean, w, out);
}

/// Dispatched PSD accumulation (`acc[k] += re[k]*re[k] + im[k]*im[k]`, 0 ULP exact).
pub fn psd_accum_f64(re: &[f64], im: &[f64], acc: &mut [f64]) {
    let n = acc.len();
    assert_eq!(re.len(), n);
    assert_eq!(im.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_psd_accum_f64_opt(re.as_ptr(), n, im.as_ptr(), n, acc.as_mut_ptr(), n);
        }
        return;
    }
    psd_accum_f64_rust(re, im, acc);
}

/// Dispatched cross-spectral accumulation (`conj(X) * Y`, 0 ULP exact).
pub fn csd_accum_f64(
    xr: &[f64],
    xi: &[f64],
    yr: &[f64],
    yi: &[f64],
    acc_r: &mut [f64],
    acc_i: &mut [f64],
) {
    let n = acc_r.len();
    assert_eq!(xr.len(), n);
    assert_eq!(xi.len(), n);
    assert_eq!(yr.len(), n);
    assert_eq!(yi.len(), n);
    assert_eq!(acc_i.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_csd_accum_f64_opt(
                xr.as_ptr(),
                n,
                xi.as_ptr(),
                n,
                yr.as_ptr(),
                n,
                yi.as_ptr(),
                n,
                acc_r.as_mut_ptr(),
                n,
                acc_i.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    csd_accum_f64_rust(xr, xi, yr, yi, acc_r, acc_i);
}

/// Dispatched 4-lane Lomb-Scargle fused trig-advance + dot-accumulation step (`0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn lombscargle_step_f64(
    y: &[[f64; 4]],
    c_in: &[[f64; 4]],
    s_in: &[[f64; 4]],
    dc: &[[f64; 4]],
    ds: &[[f64; 4]],
    c_out: &mut [[f64; 4]],
    s_out: &mut [[f64; 4]],
    acc: &mut [[f64; 4]; 4],
) {
    let n = y.len();
    assert_eq!(c_in.len(), n);
    assert_eq!(s_in.len(), n);
    assert_eq!(dc.len(), n);
    assert_eq!(ds.len(), n);
    assert_eq!(c_out.len(), n);
    assert_eq!(s_out.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_lombscargle_step_f64_opt(
                y.as_ptr(),
                n,
                c_in.as_ptr(),
                n,
                s_in.as_ptr(),
                n,
                dc.as_ptr(),
                n,
                ds.as_ptr(),
                n,
                c_out.as_mut_ptr(),
                n,
                s_out.as_mut_ptr(),
                n,
                acc.as_mut_ptr(),
            );
        }
        return;
    }
    lombscargle_step_f64_rust(y, c_in, s_in, dc, ds, c_out, s_out, acc);
}

/// Dispatched Stockham radix-3 group pass (`0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix3_group_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    c3: f64,
    s3: f64,
    ns3: f64,
) {
    #[cfg(feature = "rattle")]
    if m.is_multiple_of(4)
        && m > 0
        && matches!(
            RattleSelector::from_env(),
            RattleSelector::Opt | RattleSelector::Fft
        )
    {
        let m4 = m / 4;
        unsafe {
            ffi::rs_fft_stockham_radix3_group_f64_opt(
                in_r.as_ptr(),
                in_r.len(),
                in_i.as_ptr(),
                in_i.len(),
                out_r.as_mut_ptr(),
                out_r.len(),
                out_i.as_mut_ptr(),
                out_i.len(),
                wr.as_ptr(),
                wr.len(),
                wi.as_ptr(),
                wi.len(),
                m4,
                qm,
                c3,
                s3,
                ns3,
            );
        }
        return;
    }
    fft_stockham_radix3_group_f64_rust(in_r, in_i, out_r, out_i, wr, wi, m, qm, c3, s3, ns3);
}

/// Dispatched Stockham radix-3 full stage (`q` groups of `m` elements, `0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix3_stage_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    q: usize,
    m: usize,
    c3: f64,
    s3: f64,
    ns3: f64,
) {
    let qm = q * m;
    let r_m = 3 * m;
    #[cfg(feature = "rattle")]
    if m.is_multiple_of(4)
        && m > 0
        && matches!(
            RattleSelector::from_env(),
            RattleSelector::Opt | RattleSelector::Fft
        )
    {
        let m4 = m / 4;
        for k in 0..q {
            let in_off = k * m;
            let out_off = k * r_m;
            unsafe {
                ffi::rs_fft_stockham_radix3_group_f64_opt(
                    in_r.as_ptr().add(in_off),
                    in_r.len() - in_off,
                    in_i.as_ptr().add(in_off),
                    in_i.len() - in_off,
                    out_r.as_mut_ptr().add(out_off),
                    r_m,
                    out_i.as_mut_ptr().add(out_off),
                    r_m,
                    wr.as_ptr(),
                    wr.len(),
                    wi.as_ptr(),
                    wi.len(),
                    m4,
                    qm,
                    c3,
                    s3,
                    ns3,
                );
            }
        }
        return;
    }
    for k in 0..q {
        let in_off = k * m;
        let out_off = k * r_m;
        fft_stockham_radix3_group_f64_rust(
            &in_r[in_off..],
            &in_i[in_off..],
            &mut out_r[out_off..out_off + r_m],
            &mut out_i[out_off..out_off + r_m],
            wr,
            wi,
            m,
            qm,
            c3,
            s3,
            ns3,
        );
    }
}

/// Dispatched Stockham radix-5 group pass (`0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix5_group_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    c51: f64,
    c52: f64,
    s51: f64,
    ns51: f64,
    s52: f64,
    ns52: f64,
) {
    #[cfg(feature = "rattle")]
    if m.is_multiple_of(4)
        && m > 0
        && matches!(
            RattleSelector::from_env(),
            RattleSelector::Opt | RattleSelector::Fft
        )
    {
        let m4 = m / 4;
        unsafe {
            ffi::rs_fft_stockham_radix5_group_f64_opt(
                in_r.as_ptr(),
                in_r.len(),
                in_i.as_ptr(),
                in_i.len(),
                out_r.as_mut_ptr(),
                out_r.len(),
                out_i.as_mut_ptr(),
                out_i.len(),
                wr.as_ptr(),
                wr.len(),
                wi.as_ptr(),
                wi.len(),
                m4,
                qm,
                c51,
                c52,
                s51,
                ns51,
                s52,
                ns52,
            );
        }
        return;
    }
    fft_stockham_radix5_group_f64_rust(
        in_r, in_i, out_r, out_i, wr, wi, m, qm, c51, c52, s51, ns51, s52, ns52,
    );
}

/// Dispatched Stockham radix-5 full stage (`q` groups of `m` elements, `0 ULP` exact).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix5_stage_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    q: usize,
    m: usize,
    c51: f64,
    c52: f64,
    s51: f64,
    ns51: f64,
    s52: f64,
    ns52: f64,
) {
    let qm = q * m;
    let r_m = 5 * m;
    #[cfg(feature = "rattle")]
    if m.is_multiple_of(4)
        && m > 0
        && matches!(
            RattleSelector::from_env(),
            RattleSelector::Opt | RattleSelector::Fft
        )
    {
        let m4 = m / 4;
        for k in 0..q {
            let in_off = k * m;
            let out_off = k * r_m;
            unsafe {
                ffi::rs_fft_stockham_radix5_group_f64_opt(
                    in_r.as_ptr().add(in_off),
                    in_r.len() - in_off,
                    in_i.as_ptr().add(in_off),
                    in_i.len() - in_off,
                    out_r.as_mut_ptr().add(out_off),
                    r_m,
                    out_i.as_mut_ptr().add(out_off),
                    r_m,
                    wr.as_ptr(),
                    wr.len(),
                    wi.as_ptr(),
                    wi.len(),
                    m4,
                    qm,
                    c51,
                    c52,
                    s51,
                    ns51,
                    s52,
                    ns52,
                );
            }
        }
        return;
    }
    for k in 0..q {
        let in_off = k * m;
        let out_off = k * r_m;
        fft_stockham_radix5_group_f64_rust(
            &in_r[in_off..],
            &in_i[in_off..],
            &mut out_r[out_off..out_off + r_m],
            &mut out_i[out_off..out_off + r_m],
            wr,
            wi,
            m,
            qm,
            c51,
            c52,
            s51,
            ns51,
            s52,
            ns52,
        );
    }
}

// ============================================================================
// Wave 7: slice arithmetic, antisymmetric correlation & complex Horner
// (pure-Rust kernels and dispatchers, 0 ULP exact to the proved AVX2 kernels)
// ============================================================================

/// Pure-Rust `out[k] += x[k]` (0 ULP exact to `rs_add_slice_f64_opt`).
pub fn add_slice_f64_rust(x: &[f64], out: &mut [f64]) {
    assert_eq!(x.len(), out.len());
    for (o, &v) in out.iter_mut().zip(x) {
        *o += v;
    }
}

/// Dispatched in-place elementwise sum (`out[k] += x[k]`, 0 ULP exact).
pub fn add_slice_f64(x: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_add_slice_f64_opt(x.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    add_slice_f64_rust(x, out);
}

/// Pure-Rust `out[k] = a[k] - b[k]` (0 ULP exact to `rs_sub_slice_f64_opt`).
pub fn sub_slice_f64_rust(a: &[f64], b: &[f64], out: &mut [f64]) {
    assert_eq!(a.len(), out.len());
    assert_eq!(b.len(), out.len());
    for ((o, &va), &vb) in out.iter_mut().zip(a).zip(b) {
        *o = va - vb;
    }
}

/// Dispatched elementwise difference (`out[k] = a[k] - b[k]`, 0 ULP exact).
pub fn sub_slice_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_sub_slice_f64_opt(a.as_ptr(), n, b.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    sub_slice_f64_rust(a, b, out);
}

/// Pure-Rust split-complex by real scaling (0 ULP exact to `rs_scale_complex_real_f64_opt`).
pub fn scale_complex_real_f64_rust(
    in_r: &[f64],
    in_i: &[f64],
    s: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
) {
    let n = out_r.len();
    assert_eq!(in_r.len(), n);
    assert_eq!(in_i.len(), n);
    assert_eq!(s.len(), n);
    assert_eq!(out_i.len(), n);
    for k in 0..n {
        out_r[k] = in_r[k] * s[k];
        out_i[k] = in_i[k] * s[k];
    }
}

/// Dispatched split-complex by real scaling
/// (`out_r[k] = in_r[k] * s[k]`, `out_i[k] = in_i[k] * s[k]`, 0 ULP exact).
pub fn scale_complex_real_f64(
    in_r: &[f64],
    in_i: &[f64],
    s: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
) {
    let n = out_r.len();
    assert_eq!(in_r.len(), n);
    assert_eq!(in_i.len(), n);
    assert_eq!(s.len(), n);
    assert_eq!(out_i.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_scale_complex_real_f64_opt(
                in_r.as_ptr(),
                n,
                in_i.as_ptr(),
                n,
                s.as_ptr(),
                n,
                out_r.as_mut_ptr(),
                n,
                out_i.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    scale_complex_real_f64_rust(in_r, in_i, s, out_r, out_i);
}

/// Pure-Rust antisymmetric folded 1D correlation (0 ULP exact to
/// `rs_correlate1d_antisym_f64_opt`).
///
/// With `r = w_half.len()`, `out[j] = sum_k (x[j + k] - x[j + 2r - k]) * w_half[k]`, accumulated
/// outer-to-inner from `+0.0`. The centre tap of an antisymmetric kernel is zero and is not read.
///
/// Requires `x.len() >= out.len() + 2 * w_half.len()`.
pub fn correlate1d_antisym_f64_rust(x: &[f64], w_half: &[f64], out: &mut [f64]) {
    let n_out = out.len();
    let r2 = 2 * w_half.len();
    assert!(x.len() >= n_out + r2);
    let (blocks, tail) = out.as_chunks_mut::<16>();
    let tail_start = n_out - tail.len();
    for (b, block) in blocks.iter_mut().enumerate() {
        let j = 16 * b;
        let mut acc = [0.0_f64; 16];
        for (k, &wk) in w_half.iter().enumerate() {
            let xl = &x[j + k..j + k + 16];
            let xr = &x[j + r2 - k..j + r2 - k + 16];
            for l in 0..16 {
                acc[l] += (xl[l] - xr[l]) * wk;
            }
        }
        *block = acc;
    }
    for (l, o) in tail.iter_mut().enumerate() {
        let j = tail_start + l;
        let mut acc = 0.0_f64;
        for (k, &wk) in w_half.iter().enumerate() {
            acc += (x[j + k] - x[j + r2 - k]) * wk;
        }
        *o = acc;
    }
}

/// Dispatched antisymmetric folded 1D correlation (Gaussian order-1 passes, 0 ULP exact).
/// See [`correlate1d_antisym_f64_rust`] for the weight and sign convention.
pub fn correlate1d_antisym_f64(x: &[f64], w_half: &[f64], out: &mut [f64]) {
    assert!(x.len() >= out.len() + 2 * w_half.len());
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_correlate1d_antisym_f64_opt(
                x.as_ptr(),
                x.len(),
                w_half.as_ptr(),
                w_half.len(),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        return;
    }
    correlate1d_antisym_f64_rust(x, w_half, out);
}

/// Pure-Rust `acc[k] += g[k] * g[k]` (0 ULP exact to `rs_gradmag_sq_accum_f64_opt`).
pub fn gradmag_sq_accum_f64_rust(g: &[f64], acc: &mut [f64]) {
    assert_eq!(g.len(), acc.len());
    for (a, &v) in acc.iter_mut().zip(g) {
        *a += v * v;
    }
}

/// Dispatched sum-of-squares accumulation (`acc[k] += g[k] * g[k]`, 0 ULP exact).
pub fn gradmag_sq_accum_f64(g: &[f64], acc: &mut [f64]) {
    let n = acc.len();
    assert_eq!(g.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_gradmag_sq_accum_f64_opt(g.as_ptr(), n, acc.as_mut_ptr(), n);
        }
        return;
    }
    gradmag_sq_accum_f64_rust(g, acc);
}

/// Pure-Rust complex Horner step (0 ULP exact to `rs_horner_complex_step_f64_opt`).
pub fn horner_complex_step_f64_rust(
    ar: &mut [f64],
    ai: &mut [f64],
    zr: &[f64],
    zi: &[f64],
    cr: f64,
    ci: f64,
) {
    let n = ar.len();
    assert_eq!(ai.len(), n);
    assert_eq!(zr.len(), n);
    assert_eq!(zi.len(), n);
    for k in 0..n {
        let (r, i) = (ar[k], ai[k]);
        ar[k] = (r * zr[k] - i * zi[k]) + cr;
        ai[k] = (r * zi[k] + i * zr[k]) + ci;
    }
}

/// Dispatched complex Horner step over a grid of points `z` with one shared coefficient:
/// `(ar[k], ai[k]) = (ar[k], ai[k]) * (zr[k], zi[k]) + (cr, ci)` (0 ULP exact).
pub fn horner_complex_step_f64(
    ar: &mut [f64],
    ai: &mut [f64],
    zr: &[f64],
    zi: &[f64],
    cr: f64,
    ci: f64,
) {
    let n = ar.len();
    assert_eq!(ai.len(), n);
    assert_eq!(zr.len(), n);
    assert_eq!(zi.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_horner_complex_step_f64_opt(
                ar.as_mut_ptr(),
                n,
                ai.as_mut_ptr(),
                n,
                zr.as_ptr(),
                n,
                zi.as_ptr(),
                n,
                cr,
                ci,
            );
        }
        return;
    }
    horner_complex_step_f64_rust(ar, ai, zr, zi, cr, ci);
}

// ============================================================================
// Direct FIR row-accumulate dispatcher (reuses proved `rs_fir_row_accum_f64_opt`)
// ============================================================================

/// Pure-Rust FIR row accumulation: `out[j] += sum_k x[j + k] * h[k]` (0 ULP exact to
/// `rs_fir_row_accum_f64_opt`).
pub fn fir_row_accum_f64_rust(x: &[f64], h: &[f64], out: &mut [f64]) {
    let n_out = out.len();
    let n_h = h.len();
    assert!(n_out + n_h <= x.len() + 1);
    let (blocks, tail) = out.as_chunks_mut::<16>();
    let tail_start = n_out - tail.len();
    for (b, block) in blocks.iter_mut().enumerate() {
        let j = 16 * b;
        let mut acc = *block;
        for (k, &hk) in h.iter().enumerate() {
            let xs = &x[j + k..j + k + 16];
            for l in 0..16 {
                acc[l] += xs[l] * hk;
            }
        }
        *block = acc;
    }
    for (l, o) in tail.iter_mut().enumerate() {
        let j = tail_start + l;
        let mut acc = *o;
        for (k, &hk) in h.iter().enumerate() {
            acc += x[j + k] * hk;
        }
        *o = acc;
    }
}

/// Dispatched FIR row accumulation (`out[j] += sum_k x[j + k] * h[k]`, 0 ULP exact).
pub fn fir_row_accum_f64(x: &[f64], h: &[f64], out: &mut [f64]) {
    let n_out = out.len();
    let n_h = h.len();
    assert!(n_out + n_h <= x.len() + 1);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::All | RattleSelector::Fir | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_fir_row_accum_f64_opt(
                x.as_ptr(),
                x.len(),
                h.as_ptr(),
                n_h,
                out.as_mut_ptr(),
                n_out,
            );
        }
        return;
    }
    fir_row_accum_f64_rust(x, h, out);
}

// ============================================================================
// Wave 8: Stockham radix-7, window overlap-add, ZPK root-product, min/max slice,
// trilinear interpolation & squared-distance accumulation (0 ULP exact)
// ============================================================================

/// Dispatched Stockham radix-7 group pass (0 ULP exact to `fft_stockham_radix7_group_f64_rust`).
#[allow(clippy::too_many_arguments)]
pub fn fft_stockham_radix7_group_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    m: usize,
    qm: usize,
    c71: f64,
    c72: f64,
    c73: f64,
    s71: f64,
    ns71: f64,
    s72: f64,
    ns72: f64,
    s73: f64,
    ns73: f64,
) {
    assert!(m <= qm);
    assert!(in_r.len() >= 6 * qm + m);
    assert!(in_i.len() >= 6 * qm + m);
    assert_eq!(out_r.len(), 7 * m);
    assert_eq!(out_i.len(), 7 * m);
    assert_eq!(wr.len(), 6 * m);
    assert_eq!(wi.len(), 6 * m);
    #[cfg(feature = "rattle")]
    if m.is_multiple_of(4)
        && matches!(
            RattleSelector::from_env(),
            RattleSelector::Opt | RattleSelector::Fft
        )
    {
        unsafe {
            ffi::rs_fft_stockham_radix7_group_f64_opt(
                in_r.as_ptr(),
                in_r.len(),
                in_i.as_ptr(),
                in_i.len(),
                out_r.as_mut_ptr(),
                out_r.len(),
                out_i.as_mut_ptr(),
                out_i.len(),
                wr.as_ptr(),
                wr.len(),
                wi.as_ptr(),
                wi.len(),
                m / 4,
                qm,
                c71,
                c72,
                c73,
                s71,
                ns71,
                s72,
                ns72,
                s73,
                ns73,
            );
        }
        return;
    }
    fft_stockham_radix7_group_f64_rust(
        in_r, in_i, out_r, out_i, wr, wi, m, qm, c71, c72, c73, s71, ns71, s72, ns72, s73, ns73,
    );
}

/// Hoisted Stockham radix-7 full stage pass across all `q` groups.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fft_stockham_radix7_stage_f64(
    in_r: &[f64],
    in_i: &[f64],
    out_r: &mut [f64],
    out_i: &mut [f64],
    wr: &[f64],
    wi: &[f64],
    q: usize,
    m: usize,
    c71: f64,
    c72: f64,
    c73: f64,
    s71: f64,
    ns71: f64,
    s72: f64,
    ns72: f64,
    s73: f64,
    ns73: f64,
) {
    let qm = q * m;
    let r_m = 7 * m;
    assert_eq!(in_r.len(), 7 * qm);
    assert_eq!(in_i.len(), 7 * qm);
    assert_eq!(out_r.len(), 7 * qm);
    assert_eq!(out_i.len(), 7 * qm);
    assert_eq!(wr.len(), 6 * m);
    assert_eq!(wi.len(), 6 * m);
    #[cfg(feature = "rattle")]
    if m.is_multiple_of(4)
        && matches!(
            RattleSelector::from_env(),
            RattleSelector::Opt | RattleSelector::Fft
        )
    {
        let m4 = m / 4;
        for k in 0..q {
            let in_off = k * m;
            let out_off = k * r_m;
            unsafe {
                ffi::rs_fft_stockham_radix7_group_f64_opt(
                    in_r.as_ptr().add(in_off),
                    in_r.len() - in_off,
                    in_i.as_ptr().add(in_off),
                    in_i.len() - in_off,
                    out_r.as_mut_ptr().add(out_off),
                    r_m,
                    out_i.as_mut_ptr().add(out_off),
                    r_m,
                    wr.as_ptr(),
                    wr.len(),
                    wi.as_ptr(),
                    wi.len(),
                    m4,
                    qm,
                    c71,
                    c72,
                    c73,
                    s71,
                    ns71,
                    s72,
                    ns72,
                    s73,
                    ns73,
                );
            }
        }
        return;
    }
    for k in 0..q {
        let in_off = k * m;
        let out_off = k * r_m;
        fft_stockham_radix7_group_f64_rust(
            &in_r[in_off..],
            &in_i[in_off..],
            &mut out_r[out_off..out_off + r_m],
            &mut out_i[out_off..out_off + r_m],
            wr,
            wi,
            m,
            qm,
            c71,
            c72,
            c73,
            s71,
            ns71,
            s72,
            ns72,
            s73,
            ns73,
        );
    }
}

/// Pure-Rust weighted overlap-add: `out[k] += x[k] * w[k]` (0 ULP exact to `rs_window_accum_f64_opt`).
pub fn window_accum_f64_rust(x: &[f64], w: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    assert_eq!(w.len(), n);
    for ((o, &vx), &vw) in out.iter_mut().zip(x).zip(w) {
        *o += vx * vw;
    }
}

/// Dispatched weighted overlap-add (`out[k] += x[k] * w[k]`, 0 ULP exact).
pub fn window_accum_f64(x: &[f64], w: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(x.len(), n);
    assert_eq!(w.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_window_accum_f64_opt(x.as_ptr(), n, w.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    window_accum_f64_rust(x, w, out);
}

/// Pure-Rust complex root-product step (0 ULP exact to `rs_poly_root_mul_step_f64_opt`).
pub fn poly_root_mul_step_f64_rust(
    ar: &mut [f64],
    ai: &mut [f64],
    zr: &[f64],
    zi: &[f64],
    rr: f64,
    ri: f64,
) {
    let n = ar.len();
    assert_eq!(ai.len(), n);
    assert_eq!(zr.len(), n);
    assert_eq!(zi.len(), n);
    for k in 0..n {
        let dr = zr[k] - rr;
        let di = zi[k] - ri;
        let (r, i) = (ar[k], ai[k]);
        ar[k] = r * dr - i * di;
        ai[k] = r * di + i * dr;
    }
}

/// Dispatched complex root-product step (`acc *= (z - r)`, 0 ULP exact).
pub fn poly_root_mul_step_f64(
    ar: &mut [f64],
    ai: &mut [f64],
    zr: &[f64],
    zi: &[f64],
    rr: f64,
    ri: f64,
) {
    let n = ar.len();
    assert_eq!(ai.len(), n);
    assert_eq!(zr.len(), n);
    assert_eq!(zi.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Spectral
    ) {
        unsafe {
            ffi::rs_poly_root_mul_step_f64_opt(
                ar.as_mut_ptr(),
                n,
                ai.as_mut_ptr(),
                n,
                zr.as_ptr(),
                n,
                zi.as_ptr(),
                n,
                rr,
                ri,
            );
        }
        return;
    }
    poly_root_mul_step_f64_rust(ar, ai, zr, zi, rr, ri);
}

/// Pure-Rust elementwise minimum (IEEE `minNum`, 0 ULP exact to `rs_min_slice_f64_opt`).
pub fn min_slice_f64_rust(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    for ((o, &va), &vb) in out.iter_mut().zip(a).zip(b) {
        *o = if (va < vb) | vb.is_nan() { va } else { vb };
    }
}

/// Dispatched elementwise minimum (`out[k] = a[k].min(b[k])`, 0 ULP exact).
pub fn min_slice_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_min_slice_f64_opt(a.as_ptr(), n, b.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    min_slice_f64_rust(a, b, out);
}

/// Pure-Rust elementwise maximum (IEEE `maxNum`, 0 ULP exact to `rs_max_slice_f64_opt`).
pub fn max_slice_f64_rust(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    for ((o, &va), &vb) in out.iter_mut().zip(a).zip(b) {
        *o = if (va > vb) | vb.is_nan() { va } else { vb };
    }
}

/// Dispatched elementwise maximum (`out[k] = a[k].max(b[k])`, 0 ULP exact).
pub fn max_slice_f64(a: &[f64], b: &[f64], out: &mut [f64]) {
    let n = out.len();
    assert_eq!(a.len(), n);
    assert_eq!(b.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Ndimage
    ) {
        unsafe {
            ffi::rs_max_slice_f64_opt(a.as_ptr(), n, b.as_ptr(), n, out.as_mut_ptr(), n);
        }
        return;
    }
    max_slice_f64_rust(a, b, out);
}

/// Pure-Rust trilinear interpolation (0 ULP exact to `rs_trilinear_interp_f64_opt`).
#[allow(clippy::too_many_arguments)]
pub fn trilinear_interp_f64_rust(
    v000: &[f64],
    v001: &[f64],
    v010: &[f64],
    v011: &[f64],
    v100: &[f64],
    v101: &[f64],
    v110: &[f64],
    v111: &[f64],
    tx: &[f64],
    ty: &[f64],
    tz: &[f64],
    out: &mut [f64],
) {
    let n = out.len();
    assert_eq!(v000.len(), n);
    assert_eq!(v001.len(), n);
    assert_eq!(v010.len(), n);
    assert_eq!(v011.len(), n);
    assert_eq!(v100.len(), n);
    assert_eq!(v101.len(), n);
    assert_eq!(v110.len(), n);
    assert_eq!(v111.len(), n);
    assert_eq!(tx.len(), n);
    assert_eq!(ty.len(), n);
    assert_eq!(tz.len(), n);
    for i in 0..n {
        let tzi = tz[i];
        let c00 = v000[i] + (v001[i] - v000[i]) * tzi;
        let c01 = v010[i] + (v011[i] - v010[i]) * tzi;
        let c10 = v100[i] + (v101[i] - v100[i]) * tzi;
        let c11 = v110[i] + (v111[i] - v110[i]) * tzi;
        let tyi = ty[i];
        let c0 = c00 + (c01 - c00) * tyi;
        let c1 = c10 + (c11 - c10) * tyi;
        out[i] = c0 + (c1 - c0) * tx[i];
    }
}

/// Dispatched trilinear interpolation over 8 corner arrays and 3 normalized coordinates (0 ULP exact).
#[allow(clippy::too_many_arguments)]
pub fn trilinear_interp_f64(
    v000: &[f64],
    v001: &[f64],
    v010: &[f64],
    v011: &[f64],
    v100: &[f64],
    v101: &[f64],
    v110: &[f64],
    v111: &[f64],
    tx: &[f64],
    ty: &[f64],
    tz: &[f64],
    out: &mut [f64],
) {
    let n = out.len();
    assert_eq!(v000.len(), n);
    assert_eq!(v001.len(), n);
    assert_eq!(v010.len(), n);
    assert_eq!(v011.len(), n);
    assert_eq!(v100.len(), n);
    assert_eq!(v101.len(), n);
    assert_eq!(v110.len(), n);
    assert_eq!(v111.len(), n);
    assert_eq!(tx.len(), n);
    assert_eq!(ty.len(), n);
    assert_eq!(tz.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Interp
    ) {
        unsafe {
            ffi::rs_trilinear_interp_f64_opt(
                v000.as_ptr(),
                n,
                v001.as_ptr(),
                n,
                v010.as_ptr(),
                n,
                v011.as_ptr(),
                n,
                v100.as_ptr(),
                n,
                v101.as_ptr(),
                n,
                v110.as_ptr(),
                n,
                v111.as_ptr(),
                n,
                tx.as_ptr(),
                n,
                ty.as_ptr(),
                n,
                tz.as_ptr(),
                n,
                out.as_mut_ptr(),
                n,
            );
        }
        return;
    }
    trilinear_interp_f64_rust(
        v000, v001, v010, v011, v100, v101, v110, v111, tx, ty, tz, out,
    );
}

/// Pure-Rust squared-distance accumulation: `acc[k] += (x[k] - c)^2` (0 ULP exact to
/// `rs_sqdist_accum_f64_opt`).
pub fn sqdist_accum_f64_rust(x: &[f64], c: f64, acc: &mut [f64]) {
    let n = acc.len();
    assert_eq!(x.len(), n);
    for (a, &vx) in acc.iter_mut().zip(x) {
        let d = vx - c;
        *a += d * d;
    }
}

/// Dispatched squared-distance accumulation (`acc[k] += (x[k] - c)^2`, 0 ULP exact).
pub fn sqdist_accum_f64(x: &[f64], c: f64, acc: &mut [f64]) {
    let n = acc.len();
    assert_eq!(x.len(), n);
    #[cfg(feature = "rattle")]
    if matches!(
        RattleSelector::from_env(),
        RattleSelector::Opt | RattleSelector::Interp
    ) {
        unsafe {
            ffi::rs_sqdist_accum_f64_opt(x.as_ptr(), n, c, acc.as_mut_ptr(), n);
        }
        return;
    }
    sqdist_accum_f64_rust(x, c, acc);
}
