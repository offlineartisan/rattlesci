//! Standalone, zero-dependency Rust alternative to SciPy's hot DSP and DSP-adjacent kernels.
//!
//! # Provided Subpackages
//! - **`scipy.signal` ([`dsp`]):**
//!   - Cascaded second-order sections: [`sosfilt_f64`], [`sosfilt_f32`], [`sosfilt_zi`],
//!     [`sosfiltfilt_f64`], [`sosfiltfilt_f64_ext`]
//!   - Direct Form II Transposed IIR/FIR filtering: [`lfilter_f64`], [`lfilter_f32`],
//!     [`lfilter_zi`], [`lfilter_zi_biquad`]
//!   - Polyphase rational resampling & FIR design: [`upfirdn_f64`], [`upfirdn_f32`],
//!     [`resample_poly_f64`], [`firwin_kaiser`], [`upfirdn_out_len`]
//!   - 2D direct convolution & correlation: [`convolve2d_f64`], [`convolve2d_f32`],
//!     [`convolve2d_same_f64`], [`convolve2d_same_f32`], [`correlate2d_f64`], [`correlate2d_f32`]
//! - **`scipy.ndimage` ([`ndimage`], [`ndimage_ext`]):**
//!   - Separable 1D/2D/3D correlation & convolution: [`correlate1d_f64`], [`convolve1d_f64`],
//!     [`gaussian_kernel1d`], [`gaussian_filter1d_f64`], [`gaussian_filter2d_f64`],
//!     [`gaussian_filter3d_f64`], [`uniform_filter1d_f64`], [`uniform_filter2d_f64`],
//!     [`uniform_filter3d_f64`], [`sobel_2d_f64`], [`prewitt_2d_f64`], [`laplace_2d_f64`]
//!   - Fourier phase shifting: [`fourier_shift_1d_f64`], [`fourier_shift_2d_f64`]
//!   - B-spline prefilter, interpolation & geometric transforms: [`spline_filter1d_f64`],
//!     [`spline_filter2d_f64`], [`spline_filter3d_f64`], [`map_coordinates_2d_f64`],
//!     [`map_coordinates_3d_f64`], [`zoom_2d_f64`], [`shift_2d_f64`]
//!   - Rank/median filters, binary morphology, labeling & EDT: [`minimum_filter1d_f64`],
//!     [`maximum_filter1d_f64`], [`minimum_filter2d_f64`], [`maximum_filter2d_f64`],
//!     [`median_filter1d_f64`], [`median_filter2d_f64`], [`percentile_filter1d_f64`],
//!     [`binary_erosion_2d`], [`binary_dilation_2d`], [`label_2d`],
//!     [`distance_transform_edt_2d`]
//! - **`scipy.fft` ([`fft`]):**
//!   - 1D/2D complex & real FFT/IFFT (mixed-radix 2/3/4/5/8 Stockham + Bluestein):
//!     [`fft_f64`], [`ifft_f64`], [`fft_inplace_f64`], [`ifft_inplace_f64`], [`rfft_f64`],
//!     [`irfft_f64`], [`fft2_f64`], [`ifft2_f64`], [`rfft2_f64`], [`irfft2_f64`]
//!   - Discrete Cosine & Sine Transforms (Type-II / Type-III): [`dct_f64`], [`idct_f64`],
//!     [`dst_f64`], [`idst_f64`], [`DctNorm`]
//!   - Frequency grids & length helpers: [`fftfreq`], [`rfftfreq`], [`fftshift`], [`ifftshift`],
//!     [`next_fast_len`], [`is_5smooth`]
//! - **`scipy.interpolate` ([`interpolate`]):**
//!   - Piecewise polynomials & splines: [`PPoly`], [`CubicSpline`], [`CubicBcType`],
//!     [`PchipInterpolator`], [`BSpline`], [`interp1d_linear`]
//!
//! # Backends
//! - **Default (`std` only, zero external crates, zero `unsafe`):** Pure-Rust implementations in
//!   [`dsp`], [`ndimage`], [`fft`], and [`interpolate`] validated empirically against frozen
//!   SciPy 1.18.1 oracle vectors.
//! - **Optional `--features rattle`:** Links AVX2 kernels from proved Rattle source
//!   in `rattle_opt/` (`69` exported `rs_*` kernels, `0` axioms), selectable at runtime
//!   via `RATTLE_SIGNAL_RATTLE=rust|sosfilt|lfilter|fir|ndimage|fft|interp|spectral|all|opt`.

pub mod design;
pub mod design_ext;
pub mod dsp;
pub mod fft;
pub mod fft_ext;
pub mod interp_bivar;
pub mod interp_delaunay;
pub mod interpolate;
pub mod interpolate_ext;
pub mod lti;
pub mod ndimage;
pub mod ndimage_ext;
pub mod ndimage_more;
pub mod ndimage_vec;
pub mod rattle_ffi;
pub mod signal_conv;
pub mod spectral;
pub mod spectral_ext;
pub mod waveforms;
pub mod wavfile;
pub mod windows;
pub mod windows_ext;

pub use design::{
    BesselNorm, C64, FilterType, SavgolMode, Zpk, bessel_sos, besselap, bilinear_zpk, buttap,
    butter_ba, butter_sos, buttord_lp_hp, cheb1ap, cheb1ord_lp_hp, cheb2ap, cheb2ord_lp_hp,
    cheby1_sos, cheby2_sos, ellip_sos, ellipap, filtfilt_f64, firwin, freqz, lp2bp_zpk, lp2bs_zpk,
    lp2hp_zpk, lp2lp_zpk, savgol_coeffs, savgol_filter_f64, sos2tf, sosfreqz, zpk2sos, zpk2tf,
};

pub use design_ext::{
    CombType, IirFamily, MinPhaseMethod, RemezType, band_stop_obj, bilinear_tf, buttord, cheb1ord,
    cheb2ord, ellipord, findfreqs, firls, firwin_2d_circular, firwin_2d_separable, firwin2, freqs,
    freqs_zpk, freqz_zpk, gammatone_fir, gammatone_iir, group_delay, group_delay_n, iircomb,
    iirdesign_sos, iirfilter_sos, iirfilter_zpk, iirnotch, iirpeak, invres, invresz, kaiser_atten,
    kaiser_beta, kaiserord, lp2bp_tf, lp2bs_tf, lp2hp_tf, lp2lp_tf, minimum_phase, normalize_tf,
    polyroots, remez, residue, residuez, sos2zpk, tf2sos, tf2zpk, unique_roots,
};
pub use dsp::{
    ConvBoundary, ConvMode, PadType, firwin_kaiser, lfilter_zi, lfilter_zi_biquad, pad_h_scipy_f32,
    pad_h_scipy_f64, sosfilt_zi, upfirdn_out_len,
};
pub use fft::{
    DctNorm, dct_f64, dst_f64, fft_f64, fft_inplace_f64, fft_into_f64, fft2_f64, fftfreq, fftshift,
    idct_f64, idst_f64, ifft_f64, ifft_inplace_f64, ifft2_f64, ifftshift, irfft_f64, irfft2_f64,
    is_5smooth, next_fast_len, rfft_f64, rfft2_f64, rfftfreq,
};
pub use fft_ext::{
    DctNormExt, DctType, dct_type_f64, dctn_f64, dst_type_f64, dstn_f64, fft_7smooth_f64, fftn_f64,
    fht_f64, fhtoffset, hfft_f64, hfft2_f64, hfftn_f64, idct_type_f64, idctn_f64, idst_type_f64,
    idstn_f64, ifft_7smooth_f64, ifftn_f64, ifht_f64, ihfft_f64, ihfft2_f64, ihfftn_f64,
    irfftn_f64, is_7smooth, next_fast_len_scipy, prev_fast_len, rfftn_f64,
};
pub use interp_bivar::{
    BivarTck, LegacyRbf, LegacyRbfFunc, LsqBivariateSpline, SmoothBivariateSpline, bisplev,
    bisplev_points, bisplrep, generate_knots, pchip_interpolate,
};
pub use interp_delaunay::{
    CloughTocher2dInterpolator, Delaunay2d, GriddataMethod, InterpolatedUnivariateSpline,
    LinearNdInterpolator2d, LsqUnivariateSpline, RectSphereBivariateSpline, Tck, UnivariateSpline,
    griddata_2d, insert_knot, make_splprep, make_splrep, spalde, splantider, splder, splev, splint,
    splrep, sproot,
};
pub use interpolate::{
    BSpline, CubicBcType, CubicSpline, PPoly, PchipInterpolator, interp1d_linear,
};
pub use interpolate_ext::{
    AaaInterpolator, Akima1DInterpolator, AkimaMethod, BPoly, BarycentricInterpolator,
    CubicHermiteSpline, FloaterHormannInterpolator, KroghInterpolator, NdBSpline, NdPPoly,
    NearestNdInterpolator, RbfInterpolator, RbfKernel, RectBivariateSpline,
    RegularGridInterpolator, RgiMethod, approximate_taylor_polynomial, bspline_antiderivative,
    bspline_basis_element, bspline_derivative, bspline_integrate, interpn, lagrange_poly,
    make_interp_spline, make_lsq_spline, make_smoothing_spline, pade_approx,
};
pub use lti::{
    DiscretizeMethod, StateSpace, abcd_normalize, bode, cont2discrete_ss, cspline1d,
    cspline1d_eval, cspline2d, dbode, dfreqresp, dimpulse, dlsim, dstep, freqresp, gauss_spline,
    impulse, lsim, qspline1d, qspline1d_eval, qspline2d, ss2tf, step, tf2ss, whittaker_henderson,
    zpk2ss,
};
pub use ndimage::{
    NdMode, convolve1d_f64, correlate1d_f64, fourier_shift_1d_f64, fourier_shift_2d_f64,
    gaussian_filter1d_f64, gaussian_filter2d_f64, gaussian_filter2d_f64_into, gaussian_kernel1d,
    laplace_2d_f64, laplace_2d_f64_into, map_coordinates_2d_f64, prewitt_2d_f64,
    prewitt_2d_f64_into, sobel_2d_f64, sobel_2d_f64_into, spline_filter1d_f64, spline_filter2d_f64,
    uniform_filter1d_f64, uniform_filter2d_f64, uniform_filter2d_f64_into,
};
pub use ndimage_ext::{
    binary_dilation_2d, binary_erosion_2d, distance_transform_edt_2d,
    distance_transform_edt_2d_into, gaussian_filter3d_f64, label_2d, map_coordinates_3d_f64,
    maximum_filter1d_f64, maximum_filter2d_f64, maximum_filter2d_f64_into, median_filter1d_f64,
    median_filter2d_f64, median_filter2d_f64_into, minimum_filter1d_f64, minimum_filter2d_f64,
    minimum_filter2d_f64_into, percentile_filter1d_f64, shift_2d_f64, spline_filter3d_f64,
    uniform_filter3d_f64, zoom_2d_f64,
};
pub use ndimage_more::{
    BoundingBox2d, DistMetric, ExtremaResult, Structure2d, affine_transform_2d_f64,
    binary_closing_2d, binary_dilation_2d_ext, binary_erosion_2d_ext, binary_fill_holes_2d,
    binary_hit_or_miss_2d, binary_opening_2d, binary_propagation_2d, black_tophat_2d_f64,
    center_of_mass_2d, convolve_2d_nd_f64, correlate_2d_nd_f64, distance_transform_bf_2d,
    distance_transform_cdt_2d, extrema_labels_f64, find_objects_2d, fourier_ellipsoid_2d_f64,
    fourier_gaussian_1d_f64, fourier_gaussian_2d_f64, fourier_uniform_1d_f64,
    fourier_uniform_2d_f64, gaussian_gradient_magnitude_1d_f64, gaussian_gradient_magnitude_2d_f64,
    gaussian_gradient_magnitude_2d_f64_into, gaussian_gradient_magnitude_3d_f64,
    gaussian_laplace_1d_f64, gaussian_laplace_2d_f64, gaussian_laplace_2d_f64_into,
    gaussian_laplace_3d_f64, generate_binary_structure_2d, generic_filter1d_f64,
    generic_filter2d_f64, generic_gradient_magnitude_2d_f64, generic_laplace_2d_f64,
    geometric_transform_2d_f64, grey_closing_2d_f64, grey_dilation_1d_f64, grey_dilation_2d_f64,
    grey_erosion_1d_f64, grey_erosion_2d_f64, grey_opening_2d_f64, histogram_labels_f64,
    iterate_structure_2d, labeled_comprehension_f64, maximum_labels_f64, mean_labels_f64,
    median_labels_f64, minimum_labels_f64, morphological_gradient_2d_f64,
    morphological_laplace_2d_f64, rank_filter1d_f64, rank_filter2d_f64, rotate_2d_f64,
    standard_deviation_labels_f64, sum_labels_f64, value_indices_2d, variance_labels_f64,
    watershed_ift_2d, white_tophat_2d_f64,
};
pub use ndimage_vec::{VecFilterMode, vectorized_filter_1d_f64, vectorized_filter_2d_f64};
pub use rattle_ffi::{
    RattleSelector, add_slice_f64, cmul_split_f64, convolve2d_f32, convolve2d_f64,
    convolve2d_same_f32, convolve2d_same_f64, correlate1d_antisym_f64, correlate1d_sym_f64,
    correlate2d_f32, correlate2d_f64, csd_accum_f64, fft_radix2_bfly_f64,
    fft_stockham_radix3_group_f64, fft_stockham_radix4_group_f64, fft_stockham_radix5_group_f64,
    fft_stockham_radix7_group_f64, fft_stockham_radix8_group_f64, fft_stockham_radix8_m1_f64,
    fir_row_accum_f64, fourier_shift_row_f64, gradmag_sq_accum_f64, has_rattle_feature,
    horner_complex_step_f64, horner_cubic_const_f64, horner_cubic_f64, lfilter_f32, lfilter_f64,
    lombscargle_step_f64, max_slice_f64, min_slice_f64, poly_root_mul_step_f64, psd_accum_f64,
    resample_poly_f64, scale_complex_real_f64, sosfilt_f32, sosfilt_f64, sosfiltfilt_f64,
    sosfiltfilt_f64_ext, spline_anticausal_bank4_f64, spline_anticausal_bank4x4_f64,
    spline_anticausal_f64, spline_causal_bank4_f64, spline_causal_bank4x4_f64, spline_causal_f64,
    sqdist_accum_f64, sub_slice_f64, sym_pair_mac_f64, trilinear_interp_f64, uniform_col_step_f64,
    upfirdn_f32, upfirdn_f64, window_accum_f64, window_mul_f64, window_sub_mul_f64,
};
pub use signal_conv::{
    ConvMethod, CztPlan, DecimateType, ZoomFftPlan, choose_conv_method_1d, convolve_1d_f64,
    correlate_1d_f64, correlation_lags, czt_f64, czt_points, decimate_f64, deconvolve_f64,
    envelope_f64, hilbert2_f64, lfiltic_f64, medfilt_1d_f64, medfilt2d_f64, oaconvolve_1d_f64,
    order_filter_1d_f64, sepfir2d_f64, symiirorder1_f64, symiirorder2_f64, wiener_1d_f64,
    wiener_2d_f64, zoom_fft_f64,
};
pub use spectral::{
    DetrendType, FindPeaksOptions, PeakProminences, SpectralScaling, StftOutput, coherence_f64,
    csd_f64, detrend_f64, fftconvolve_1d_f64, fftconvolve_2d_f64, find_peaks_f64, hilbert_f64,
    istft_f64, lombscargle_f64, peak_prominences_f64, periodogram_f64, resample_f64,
    spectrogram_f64, stft_f64, welch_f64,
};
pub use spectral_ext::{
    ExtremaMode, PeakWidths, ShortTimeFFT, StftFftMode, StftScaling, argrelextrema_f64,
    argrelmax_f64, argrelmin_f64, check_cola, check_nola, closest_stft_dual_window,
    find_peaks_cwt_f64, peak_widths_f64, vectorstrength,
};
pub use waveforms::{
    ChirpMethod, chirp_complex_f64, chirp_f64, gausspulse_f64, max_len_seq, sawtooth_f64,
    square_f64, sweep_poly_f64, unit_impulse_f64,
};
pub use wavfile::{WavFile, WavSamples, read_wav, read_wav_bytes, write_wav, write_wav_bytes};
pub use windows::{
    WindowType, bartlett, blackman, blackmanharris, boxcar, flattop, gaussian_window, get_window,
    hamming, hann, kaiser, tukey,
};
pub use windows_ext::{
    barthann, bohman, chebwin, cosine_window, dpss, exponential_window, general_cosine,
    general_gaussian, general_hamming, kaiser_bessel_derived, lanczos, nuttall, parzen, taylor,
    triang,
};
